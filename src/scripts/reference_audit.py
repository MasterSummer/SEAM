#!/usr/bin/env python3
"""Pre-flight Reference audit: validate input generation & reference outputs before agent work.

Runs ONLY input generation and the official reference implementation (no candidate
needed) in isolated blocking subprocesses on representative workloads (tiny, edge,
largest). Flags broken references, input-gen timeouts, and reference NaN/Inf cases
into task_card/reference_audit.json and task_card/reference_audit.md.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import install_sigterm_exit, npu_lease, run_with_pg_timeout  # noqa: E402


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default

DEFAULT_VENV_PYTHON = "/home/yiding/npu-kernelbench/.venv/bin/python"
PYTHON = os.environ.get(
    "FAST_PYTHON",
    DEFAULT_VENV_PYTHON if Path(DEFAULT_VENV_PYTHON).is_file() else sys.executable,
)


INPUT_GEN_TB_MARKERS = (
    "gen_inputs",
    "generate_inputs",
    "custom_inputs",
    "aclnnInplaceUniform",
    "DsaRandomUniform",
    "evaluator/generator.py",
)


def classify_baseline_error_stage(stage: str, tb_text: str) -> str:
    if stage != "reference":
        return stage
    if "_run_reference" not in tb_text and any(m in tb_text for m in INPUT_GEN_TB_MARKERS):
        return "input_gen"
    return stage


def _select_workloads(task: Path, limit: int, workloads_arg: str, audit_all: bool) -> list[tuple[str, dict]]:
    all_workloads = [
        json.loads(line)
        for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_uuid = {str(w.get("uuid")): w for w in all_workloads if w.get("uuid")}
    if workloads_arg:
        wanted = [item.strip() for item in workloads_arg.split(",") if item.strip()]
        return [("selected", by_uuid[u]) for u in wanted if u in by_uuid]
    if audit_all:
        return [("all", w) for w in all_workloads]

    selected: list[tuple[str, dict]] = []
    seen: set[str] = set()
    req = task / "task_card" / "required_cases.csv"
    if req.is_file():
        rows = []
        with req.open(newline="", encoding="utf-8") as stream:
            for idx, row in enumerate(csv.DictReader(stream)):
                tier = int(row.get("tier") or 2)
                rows.append((tier, idx, str(row.get("reason") or ""), str(row.get("uuid") or "")))
        rows.sort(key=lambda item: (item[0], item[1]))
        for _, _, reason, uid in rows:
            if uid in by_uuid and uid not in seen:
                seen.add(uid)
                selected.append((reason, by_uuid[uid]))
    if not selected and all_workloads:
        selected.append(("first", all_workloads[0]))
        if len(all_workloads) > 1:
            selected.append(("last", all_workloads[-1]))
    if limit > 0 and len(selected) > limit:
        if limit == 1:
            selected = selected[:1]
        else:
            # Always preserve first (tiny) and last (largest) when truncating
            selected = selected[: limit - 1] + [selected[-1]]
    return selected


def _worker_run_one(task: Path, workload_json: str, device_str: str) -> dict:
    import torch
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pass
    from npu_kernelbench.cli.config import BenchmarkConfig
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.workload import Workload
    from npu_kernelbench.evaluator.default import DefaultEvaluator, _run_reference

    def _sync() -> None:
        if hasattr(torch, "npu") and hasattr(torch.npu, "synchronize"):
            torch.npu.synchronize()

    definition = Definition.model_validate(json.loads((task / "definition.json").read_text(encoding="utf-8")))
    module_path = task / "task_card" / "validation" / "module.py"
    if module_path.is_file():
        definition = definition.model_copy(update={"reference": module_path.read_text(encoding="utf-8")})
    workload = Workload.model_validate(json.loads(workload_json))
    output_keys = list(definition.outputs.keys())

    prepare = None
    prepare_path = task / "task_card" / "validation" / "prepare_inputs.py"
    if prepare_path.is_file():
        prep_spec = importlib.util.spec_from_file_location("audit_prepare_inputs", prepare_path)
        if prep_spec and prep_spec.loader:
            prep_module = importlib.util.module_from_spec(prep_spec)
            prep_spec.loader.exec_module(prep_module)
            prepare = getattr(prep_module, "prepare", None)

    config = BenchmarkConfig(
        benchmark_reference=False,
        warmup_runs=0,
        iterations=1,
        npu_id=0,
        npu_ids=[0],
        enable_anti_hack=[],
    )
    started = time.time()
    stage = "input_gen"
    try:
        inputs = None
        if callable(prepare):
            inputs = prepare(workload, device_str, config.seed)
            _sync()
        if inputs is not None:
            if not isinstance(inputs, (list, tuple)):
                inputs = [inputs]
            stage = "reference"
            outputs = _run_reference(definition.reference, list(inputs), output_keys)
            _sync()
        else:
            # Always use official DefaultEvaluator.build_baseline() so L4 custom-input tasks work faithfully.
            stage = "reference"
            baseline = DefaultEvaluator().build_baseline(definition, workload, device_str, config)
            _sync()
            outputs = baseline.outputs

        out_summary = []
        any_nan = False
        any_inf = False
        if isinstance(outputs, dict):
            iter_outputs = [(k, outputs[k]) for k in output_keys if k in outputs]
        elif torch.is_tensor(outputs):
            iter_outputs = [("out", outputs)]
        elif isinstance(outputs, (list, tuple)):
            iter_outputs = [(f"out_{i}", t) for i, t in enumerate(outputs)]
        else:
            iter_outputs = []

        for name, tensor in iter_outputs:
            if not torch.is_tensor(tensor):
                continue
            cpu_t = tensor.detach().cpu()
            numel = int(cpu_t.numel())
            has_nan = bool(torch.isnan(cpu_t).any().item()) if cpu_t.is_floating_point() and numel > 0 else False
            has_inf = bool(torch.isinf(cpu_t).any().item()) if cpu_t.is_floating_point() and numel > 0 else False
            any_nan = any_nan or has_nan
            any_inf = any_inf or has_inf
            finite_min = None
            finite_max = None
            if numel > 0:
                try:
                    f64 = cpu_t.to(torch.float64)
                    finite = f64[torch.isfinite(f64)]
                    if finite.numel() > 0:
                        finite_min = round(float(finite.min().item()), 6)
                        finite_max = round(float(finite.max().item()), 6)
                except Exception:  # noqa: BLE001
                    pass
            out_summary.append({
                "name": name,
                "shape": list(cpu_t.shape),
                "dtype": str(cpu_t.dtype).replace("torch.", ""),
                "numel": numel,
                "has_nan": has_nan,
                "has_inf": has_inf,
                "finite_min": finite_min,
                "finite_max": finite_max,
            })

        status = "reference_nan_inf" if (any_nan or any_inf) else "ok"
        return {
            "uuid": workload.uuid,
            "status": status,
            "stage": "done",
            "duration_s": round(time.time() - started, 2),
            "has_nan": any_nan,
            "has_inf": any_inf,
            "outputs": out_summary,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        tb_text = traceback.format_exc()
        stage = classify_baseline_error_stage(stage, tb_text)
        return {
            "uuid": workload.uuid,
            "status": f"{stage}_error",
            "stage": stage,
            "duration_s": round(time.time() - started, 2),
            "has_nan": False,
            "has_inf": False,
            "outputs": [],
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "traceback": tb_text[-800:],
        }


def run_audit(
    task: Path,
    device: int | str,
    limit: int = 6,
    per_case_timeout: int = 60,
    workloads_arg: str = "",
    audit_all: bool = False,
    kernelbench_root: str = "/home/yiding/npu-kernelbench",
) -> dict:
    kb_src = Path(kernelbench_root) / "src"
    if not kb_src.is_dir():
        return {
            "overall_status": "skipped",
            "reason": f"npu_kernelbench source not found: {kb_src}",
            "audited": 0,
            "ok_count": 0,
            "flagged_uuids": [],
            "cases": [],
        }
    selected = _select_workloads(task, limit, workloads_arg, audit_all)
    if not selected:
        return {
            "overall_status": "skipped",
            "reason": "no workloads found",
            "audited": 0,
            "ok_count": 0,
            "flagged_uuids": [],
            "cases": [],
        }

    cases: list[dict] = []
    self_path = str(Path(__file__).resolve())
    with npu_lease(device, kind="fast", owner=f"ref_audit:{task.name}") as actual_device:
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(actual_device)
        if os.environ.get("SEAM_REF_AUDIT_BLOCKING", "").strip() == "1":
            env["ASCEND_LAUNCH_BLOCKING"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        kb_src_s = str(Path(kernelbench_root) / "src")
        if Path(kb_src_s).is_dir():
            env["PYTHONPATH"] = kb_src_s + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        for reason, workload in selected:
            uid = str(workload.get("uuid") or "unknown")
            cmd = [
                PYTHON,
                self_path,
                "--task", str(task),
                "--device", str(actual_device),
                "--worker-uuid", uid,
            ]
            rc, out_s, err_s, timed_out = run_with_pg_timeout(
                cmd,
                cwd=task,
                env=env,
                timeout=max(10, int(per_case_timeout)),
                capture_output=True,
            )
            if timed_out:
                cases.append({
                    "uuid": uid,
                    "reason": reason,
                    "status": "reference_timeout",
                    "stage": "reference",
                    "duration_s": float(per_case_timeout),
                    "has_nan": False,
                    "has_inf": False,
                    "outputs": [],
                    "error": f"reference audit timed out after {per_case_timeout}s",
                })
                continue
            parsed = None
            for line in reversed((out_s or "").splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        parsed = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            if parsed is None:
                err = (err_s or out_s or f"worker exited {rc}")[-500:]
                if "No module named" in err and ("npu_kernelbench" in err or "torch" in err):
                    return {
                        "overall_status": "skipped",
                        "reason": f"missing runtime dependency: {err.splitlines()[-1][:200]}",
                        "audited": 0,
                        "ok_count": 0,
                        "flagged_uuids": [],
                        "cases": [],
                    }
                parsed = {
                    "uuid": uid,
                    "status": "reference_error",
                    "stage": "unknown",
                    "duration_s": 0.0,
                    "has_nan": False,
                    "has_inf": False,
                    "outputs": [],
                    "error": err,
                }
            parsed["reason"] = reason
            cases.append(parsed)

    return classify_audit_cases(cases)


def classify_audit_cases(cases: list[dict]) -> dict:
    """Classify audited reference cases, separating timeouts and NaN/Inf from hard crashes.

    Only returns overall_status == 'all_failed' when EVERY audited case deterministically
    crashed with an exception (reference_error / input_gen_error) and zero ok, zero timeouts,
    and zero nan_inf outputs. Slow L4 references become 'timeout_inconclusive', and valid
    masked/overflowing outputs (e.g. -inf in attention/indexer masks) become 'nan_inf_detected'
    so pre-flight never falsely kills valid tasks.
    """
    if not cases:
        return {
            "overall_status": "skipped",
            "audited": 0,
            "ok_count": 0,
            "timeout_count": 0,
            "nan_inf_count": 0,
            "hard_fail_count": 0,
            "flagged_count": 0,
            "flagged_uuids": [],
            "timeout_uuids": [],
            "nan_inf_uuids": [],
            "hard_failed_uuids": [],
            "flagged": [],
            "cases": [],
        }

    ok_count = sum(1 for c in cases if c.get("status") == "ok")
    timeout_cases = [c for c in cases if c.get("status") == "reference_timeout"]
    nan_inf_cases = [c for c in cases if c.get("status") in ("reference_nan_inf", "reference_nan", "reference_inf")]
    hard_fail_cases = [
        c for c in cases
        if c.get("status") not in ("ok", "reference_timeout", "reference_nan_inf", "reference_nan", "reference_inf")
    ]
    timeout_count = len(timeout_cases)
    nan_inf_count = len(nan_inf_cases)
    hard_fail_count = len(hard_fail_cases)
    flagged = [
        {"uuid": c["uuid"], "reason": c.get("reason", ""), "status": c["status"], "error": c.get("error", "")}
        for c in cases
        if c.get("status") != "ok"
    ]

    if ok_count == len(cases):
        overall = "ok"
    elif hard_fail_count == 0 and nan_inf_count == 0:
        overall = "timeout_inconclusive" if ok_count == 0 else "partial_timeout"
    elif hard_fail_count == 0 and nan_inf_count > 0:
        overall = "nan_inf_detected"
    elif ok_count == 0 and timeout_count == 0 and nan_inf_count == 0:
        overall = "all_failed"
    else:
        overall = "partial_invalid"

    return {
        "overall_status": overall,
        "audited": len(cases),
        "ok_count": ok_count,
        "timeout_count": timeout_count,
        "nan_inf_count": nan_inf_count,
        "hard_fail_count": hard_fail_count,
        "flagged_count": len(flagged),
        "flagged_uuids": [item["uuid"] for item in flagged],
        "timeout_uuids": [c["uuid"] for c in timeout_cases],
        "nan_inf_uuids": [c["uuid"] for c in nan_inf_cases],
        "hard_failed_uuids": [c["uuid"] for c in hard_fail_cases],
        "flagged": flagged,
        "cases": cases,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Reference Pre-flight Audit",
        "",
        f"- overall_status: `{report.get('overall_status')}`",
        (
            f"- audited: {report.get('audited', 0)} "
            f"(ok={report.get('ok_count', 0)}, timeout={report.get('timeout_count', 0)}, "
            f"hard_fail={report.get('hard_fail_count', 0)}, flagged={report.get('flagged_count', 0)})"
        ),
    ]
    if report.get("reason"):
        lines.append(f"- note: {report['reason']}")
    if report.get("flagged"):
        lines += [
            "",
            "## Flagged cases (do NOT distort candidate math to match broken/NaN reference)",
            "",
            "| uuid | tier/reason | status | error |",
            "|---|---|---|---|",
        ]
        for item in report["flagged"]:
            err = str(item.get("error") or "").replace("\n", " ").replace("|", "/")[:160]
            lines.append(f"| `{item['uuid']}` | {item.get('reason', '')} | `{item['status']}` | {err} |")
    if report.get("cases"):
        lines += [
            "",
            "## Audited cases summary",
            "",
            "| uuid | reason | status | duration_s | outputs |",
            "|---|---|---|---:|---|",
        ]
        for c in report["cases"]:
            outs = ", ".join(
                f"{o['shape']}:{o['dtype']}(nan={o['has_nan']},inf={o['has_inf']})"
                for o in (c.get("outputs") or [])
            )
            lines.append(
                f"| `{c['uuid']}` | {c.get('reason', '')} | `{c['status']}` | {c.get('duration_s', 0)} | {outs} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    install_sigterm_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
    parser.add_argument("--limit", type=int, default=_env_int("SEAM_REF_AUDIT_LIMIT", 4))
    parser.add_argument("--per-case-timeout", type=int, default=_env_int("SEAM_REF_AUDIT_TIMEOUT", 180))
    parser.add_argument("--workloads", default="")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--kernelbench-root", default="/home/yiding/npu-kernelbench")
    parser.add_argument("--output", default="")
    parser.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    parser.add_argument("--worker-uuid", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    task = Path(args.task).expanduser().resolve()
    if args.worker_uuid:
        wl_line = ""
        for ln in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                if str(json.loads(ln).get("uuid")) == args.worker_uuid:
                    wl_line = ln
                    break
            except json.JSONDecodeError:
                continue
        if not wl_line:
            print(json.dumps({"uuid": args.worker_uuid, "status": "input_gen_error", "stage": "input_gen", "error": "uuid not found in workload.jsonl"}, ensure_ascii=False), flush=True)
            return 0
        result = _worker_run_one(task, wl_line, "npu:0")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    if args.worker_case:
        result = _worker_run_one(task, args.worker_case, "npu:0")
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 0

    report = run_audit(
        task=task,
        device=args.device,
        limit=args.limit,
        per_case_timeout=args.per_case_timeout,
        workloads_arg=args.workloads,
        audit_all=args.all,
        kernelbench_root=args.kernelbench_root,
    )
    out_json = Path(args.output).expanduser().resolve() if args.output else task / "task_card" / "reference_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md = out_json.with_suffix(".md")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "overall_status": report["overall_status"],
        "audited": report["audited"],
        "ok_count": report["ok_count"],
        "timeout_count": report.get("timeout_count", 0),
        "hard_fail_count": report.get("hard_fail_count", 0),
        "flagged_uuids": report["flagged_uuids"],
        "json": str(out_json),
        "md": str(out_md),
    }, ensure_ascii=False))
    return 2 if report["overall_status"] == "all_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
