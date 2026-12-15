#!/usr/bin/env python3
"""CANN Bench (hicann/cann-bench) adapter for SEAM.

Supports:
  - Discovering tasks under tasks/level{1..5}/<op>/
  - Parsing desc.md, proto.yaml/json, golden.py, cases.yaml/csv/json
  - Generating SEAM task_card/ files compatible with Ascend C, TileLang, and PyPTO tracks
  - Running scripts/run_evaluation.sh with NPU pool lease and process-group timeout
  - Translating CANN Bench accuracy + HAP/msprof reports into SEAM FeedbackEnvelope JSON
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_adapters.base import (  # noqa: E402
    BenchmarkAdapter,
    CanonicalTask,
    CaseSpec,
    EvalResult,
    PerfMetrics,
)
from npu_pool import npu_lease, run_with_pg_timeout  # noqa: E402

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback parser handles common YAML cleanly
    yaml = None


def _load_structured_file(path: Path) -> Any:
    """Load JSON or YAML with a lightweight stdlib fallback when PyYAML is absent."""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if yaml is not None:
        return yaml.safe_load(text)
    # Lightweight fallback for simple key: value / list YAML used in proto.yaml & cases.yaml
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    out: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    current_item: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if re.match(r"^\s*-\s+", line):
            body = re.sub(r"^\s*-\s+", "", line).strip()
            if ":" in body:
                k, v = body.split(":", 1)
                current_item = {k.strip(): _coerce_scalar(v.strip())}
                items.append(current_item)
            else:
                items.append({"value": _coerce_scalar(body)})
                current_item = None
        elif ":" in line:
            k, v = line.split(":", 1)
            key = k.strip()
            val = v.strip()
            if current_item is not None and raw_line.startswith(("  ", "\t")):
                current_item[key] = _coerce_scalar(val)
            else:
                current_item = None
                out[key] = _coerce_scalar(val)
    if items and not out:
        return items
    if items:
        out["cases"] = items
    return out


def _coerce_scalar(raw: str) -> Any:
    if not raw:
        return ""
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return raw[1:-1]
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if raw.startswith("[") or raw.startswith("{"):
        try:
            return json.loads(raw.replace("'", '"'))
        except json.JSONDecodeError:
            return raw
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _find_first_existing(base: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = base / name
        if candidate.is_file():
            return candidate
    return None


def _extract_shape_and_dtype(raw_case: dict[str, Any]) -> tuple[str, str]:
    raw_dtype = (
        raw_case.get("dtype")
        or raw_case.get("data_type")
        or raw_case.get("input_dtype")
        or ""
    )
    if isinstance(raw_dtype, str) and raw_dtype.strip().startswith("["):
        try:
            raw_dtype = json.loads(raw_dtype)
        except json.JSONDecodeError:
            pass
    if isinstance(raw_dtype, list):
        seen_dt: list[str] = []
        for x in raw_dtype:
            s = str(x).strip()
            if s and s not in seen_dt:
                seen_dt.append(s)
        dtype = ",".join(seen_dt)
    else:
        dtype = str(raw_dtype).strip()

    shape = raw_case.get("input_shape")
    if shape is None:
        shape = raw_case.get("shape") or raw_case.get("shapes")
    if isinstance(shape, (list, dict)):
        shape_str = json.dumps(shape, ensure_ascii=False)
    elif shape is not None:
        shape_str = str(shape)
    else:
        shape_str = ""
    if not dtype and isinstance(raw_case.get("inputs"), list):
        dtypes = sorted({str(x.get("dtype")) for x in raw_case["inputs"] if isinstance(x, dict) and x.get("dtype")})
        dtype = ",".join(dtypes)
    if not shape_str and isinstance(raw_case.get("inputs"), list):
        shapes = [x.get("shape") for x in raw_case["inputs"] if isinstance(x, dict) and x.get("shape") is not None]
        if shapes:
            shape_str = json.dumps(shapes, ensure_ascii=False)
    return shape_str, dtype


def _classify_case_tier(idx: int, shape_summary: str) -> str:
    nums = [int(x) for x in re.findall(r"\d+", shape_summary)]
    if not nums:
        return "tiny" if idx == 0 else "medium"
    prod = 1
    for n in nums[:6]:
        if n > 0:
            prod *= n
    if prod <= 1024:
        return "tiny"
    if prod <= 65536:
        return "small"
    if prod <= 1048576:
        return "medium"
    return "large"


_HARNESS_META_FILES = {
    "replay.json", "review.json", "triage.json", "config.json", "run.json",
    "golden.py", "reference.py", "ref.py", "generator.py",
}


def _candidate_fingerprint(workspace: Path, track: str) -> str:
    h = hashlib.sha256()
    h.update(track.encode("utf-8"))
    exts = {".cpp", ".cc", ".h", ".hpp", ".py", ".cmake", ".txt"}
    scan_root = workspace / "submission" if (workspace / "submission").is_dir() else workspace
    files = sorted(
        p for p in scan_root.rglob("*")
        if p.is_file()
        and (p.suffix in exts or p.name in {"CMakeLists.txt", "build.sh", "setup.py"})
        and p.name not in _HARNESS_META_FILES
        and not any(
            part in {"task_card", "evaluations", "analysis", "fast_eval", "checkpoints", "best", "best_correct", "best_perf", "build_tmp", "build", "dist", ".git", "__pycache__"}
            for part in p.relative_to(workspace).parts
        )
    )
    for fp in files[:128]:
        rel = fp.relative_to(workspace).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()[:12]


def _select_representative_cases(cases: list[CaseSpec], limit: int = 8) -> list[CaseSpec]:
    if len(cases) <= limit:
        return list(cases)
    selected: list[CaseSpec] = []
    seen: set[str] = set()
    # Cover distinct tiers & dtypes first
    for tier in ("tiny", "small", "medium", "large"):
        for c in cases:
            if c.tier == tier and c.case_id not in seen:
                selected.append(c)
                seen.add(c.case_id)
                break
    seen_dtypes = {c.dtype for c in selected if c.dtype}
    for c in cases:
        if len(selected) >= limit:
            break
        if c.dtype and c.dtype not in seen_dtypes and c.case_id not in seen:
            selected.append(c)
            seen.add(c.case_id)
            seen_dtypes.add(c.dtype)
    for c in cases:
        if len(selected) >= limit:
            break
        if c.case_id not in seen:
            selected.append(c)
            seen.add(c.case_id)
    return selected[:limit]


def _extract_float(mapping: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = mapping.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            continue
    return None


_DEVICE_TRAP_RE = re.compile(
    r"(?:rtDeviceSynchronize(?:WithTimeout)?|rtStreamSynchronize(?:WithTimeout)?|"
    r"aicore exception|aivec exception|Vector core execution timed out|"
    r"MTE (?:read|write) address out of range|Illegal instruction|unaligned UUB|"
    r"ez9999|507014|507015|507033|507034|507035)",
    re.I,
)

_COMPILE_OK_RE = re.compile(
    r"(?:Wheel package built successfully|Successfully built\s+cann_bench|Successfully installed\s+cann[_-]bench)",
    re.I,
)

_COMPILE_FAIL_RE = re.compile(
    r"(?:(?:compile|build)\s+(?:failed|error)|CMake Error|error:\s+no matching|fatal error:|"
    r"undeclared identifier|was not declared in this scope|ld returned \d+ exit status)",
    re.I,
)

_TRAP_CODE_HINTS = (
    ("507014", "507014 (AICore timeout/deadlock: check host-vs-kernel tiling POD layout, loop bounds, or AIC/AIV KFC/SyncAll handshake)"),
    ("507015", "507015 (MTE/GM out-of-range or illegal instruction: check GM offset arithmetic, broadcast/strided indexing, and UUB alignment)"),
    ("507034", "507034 (Vector core execution timeout: avoid byte-level LocalTensor::GetValue loops or unbounded scalar polls on UB)"),
    ("507035", "507035 (AIV illegal instruction / unaligned UB: ensure 32B/256B alignment on DataCopy/DataCopyPad/Brcb buffers)"),
)


def _decode_trap_hints(text: str) -> list[str]:
    hints: list[str] = []
    for code, hint in _TRAP_CODE_HINTS:
        if code in text:
            hints.append(hint)
    return hints


def _ensure_card_venv(venv_base: Path, card_id: int) -> Path | None:
    """Create (once, flock-protected) an isolated per-card venv inheriting system site-packages."""
    venv_base.mkdir(parents=True, exist_ok=True)
    card_venv = venv_base / f"card_{card_id}"
    if (card_venv / "bin" / "python3").is_file() or (card_venv / "bin" / "python").is_file():
        return card_venv
    lock_file = venv_base / f".card_{card_id}.lock"
    with lock_file.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if not ((card_venv / "bin" / "python3").is_file() or (card_venv / "bin" / "python").is_file()):
            proc = subprocess.run(
                [sys.executable, "-m", "venv", "--system-site-packages", str(card_venv)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return None
    return card_venv


def parse_cann_bench_report(
    report: dict[str, Any] | None,
    *,
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
    track: str = "ascendc",
    mode: str = "full",
    duration_s: float = 0.0,
    raw_report_path: str = "",
    candidate_id: str = "",
) -> EvalResult:
    """Normalize diverse CANN Bench JSON/text report formats into EvalResult."""
    data = report if isinstance(report, dict) else {}
    # Unwrap single-operator nested envelopes if present (e.g. {"operators": [{...}]} or {"results": [{...}]})
    if not any(k in data for k in ("cases", "case_results", "passed", "compile_ok", "compile_status")):
        for list_key in ("operators", "results", "tasks"):
            seq = data.get(list_key)
            if isinstance(seq, list) and seq and isinstance(seq[0], dict):
                data = seq[0]
                break

    combined_logs = f"{stdout}\n{stderr}".strip()
    raw_cases = data.get("cases") or data.get("case_results") or data.get("workloads") or []
    case_error_blob = "\n".join(
        str(c.get("error_msg") or c.get("message") or c.get("error") or "")
        for c in raw_cases
        if isinstance(c, dict)
    )
    all_diag_text = "\n".join(
        part for part in (
            combined_logs,
            str(data.get("error_summary") or ""),
            str(data.get("error") or ""),
            str(data.get("message") or ""),
            case_error_blob,
        )
        if part
    )
    saw_device_trap = bool(_DEVICE_TRAP_RE.search(all_diag_text))
    saw_wheel_built = bool(_COMPILE_OK_RE.search(all_diag_text))
    saw_compile_fail = bool(_COMPILE_FAIL_RE.search(all_diag_text))

    raw_compile = data.get("compile_ok")
    if raw_compile is None:
        c_status = str(data.get("compile_status") or data.get("build_status") or "").lower()
        comp_score = _extract_float(data, "compile_runtime_score", "compilation_score")
        comp_fails = int(data.get("compile_runtime_fail_cases") or 0)
        if c_status in {"pass", "passed", "ok", "success", "succeeded"}:
            compile_ok = True
        elif c_status in {"fail", "failed", "error", "compile_error", "build_error"}:
            compile_ok = False
        elif saw_device_trap and not saw_compile_fail:
            # Device-side NPU traps (507014/507015/507034/aicore exception) happen AFTER successful build!
            compile_ok = True
        elif saw_wheel_built and not saw_compile_fail:
            compile_ok = True
        elif comp_score is not None:
            # Note: CANN Bench's compile_runtime_score combines compile + runtime failures;
            # only treat as build failure if no case ran and no device trap occurred.
            has_ran_cases = isinstance(raw_cases, list) and len(raw_cases) > 0
            compile_ok = not (
                comp_score <= 0.0
                and (comp_fails > 0 or int(data.get("passed_cases") or 0) == 0)
                and (saw_compile_fail or not has_ran_cases)
            )
        else:
            compile_ok = not saw_compile_fail
    else:
        compile_ok = bool(raw_compile)
    passed = 0
    total = 0
    tested_ids: list[str] = []
    failed_cases: list[dict[str, Any]] = []
    case_elapsed_us: list[float] = []
    case_perf_msgs: list[str] = []
    case_timings: list[dict[str, Any]] = []
    if isinstance(raw_cases, list) and raw_cases:
        total = len(raw_cases)
        for idx, item in enumerate(raw_cases):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("case_id") or item.get("id") or item.get("uuid") or f"case-{idx}")
            tested_ids.append(cid)
            st = str(item.get("status") or "").lower()
            is_ok = item.get("passed") if isinstance(item.get("passed"), bool) else (st in {"pass", "passed", "ok", "success"})
            el = _extract_float(item, "elapsed_us", "latency_us", "mean_us")
            if el is not None and el > 0:
                case_elapsed_us.append(el)
            pmsg = str(item.get("performance_error_msg") or "").strip()
            if pmsg and pmsg not in case_perf_msgs:
                case_perf_msgs.append(pmsg)
            if el is not None or item.get("op_times") or pmsg:
                case_timings.append(
                    {
                        "case_id": cid,
                        "status": str(item.get("status") or ""),
                        "elapsed_us": el,
                        "op_times": item.get("op_times") if isinstance(item.get("op_times"), dict) else {},
                        "performance_error_msg": pmsg,
                    }
                )
            if is_ok:
                passed += 1
            else:
                failed_cases.append(
                    {
                        "case_id": cid,
                        "uuid": cid,
                        "status": str(item.get("status") or "FAILED"),
                        "max_abs_err": item.get("max_abs_err", item.get("max_abs_error")),
                        "max_rel_err": item.get("max_rel_err", item.get("max_rel_error")),
                        "max_ulp": item.get("max_ulp", item.get("ulp_error")),
                        "message": str(item.get("error_msg") or item.get("message") or item.get("error") or ""),
                    }
                )
    else:
        total = int(data.get("total_cases") or data.get("total") or 0)
        passed = int(data.get("passed_cases") or data.get("passed") or 0)
        for item in data.get("failed_cases") or data.get("failures") or []:
            if isinstance(item, dict):
                cid = str(item.get("case_id") or item.get("id") or item.get("uuid") or "unknown")
                failed_cases.append({**item, "case_id": cid, "uuid": cid})

    perf_blob = data.get("performance") if isinstance(data.get("performance"), dict) else data.get("perf")
    if not isinstance(perf_blob, dict):
        perf_blob = data
    hints_raw = perf_blob.get("bottleneck_hints") or perf_blob.get("bottlenecks") or []
    if isinstance(hints_raw, str):
        hints = [hints_raw] if hints_raw.strip() else []
    elif isinstance(hints_raw, list):
        hints = [str(x) for x in hints_raw if str(x).strip()]
    else:
        hints = []
    for pm in case_perf_msgs:
        if pm not in hints:
            hints.append(pm)

    latency_us = _extract_float(perf_blob, "latency_us", "mean_us", "avg_us", "kernel_time_us", "elapsed_us")
    if latency_us is None and case_elapsed_us:
        latency_us = round(sum(case_elapsed_us) / len(case_elapsed_us), 4)

    # Only populate hap_score / speedup from official OperatorReport when perf was actually collected
    # (or explicitly present in nested performance/perf dict).
    has_perf_evidence = (
        perf_blob is not data
        or bool(case_elapsed_us)
        or mode == "perf"
        or any(k in perf_blob for k in ("hap_score", "hap", "HAP", "latency_us", "mean_us"))
    )
    perf_score_val = _extract_float(perf_blob, "hap_score", "hap", "HAP", "performance_score") if has_perf_evidence else None
    speedup_val = _extract_float(perf_blob, "speedup", "speedup_vs_ref", "avg_speedup") if has_perf_evidence else None
    raw_perf_meta: dict[str, Any] = dict(perf_blob) if perf_blob is not data else {}
    for k in ("score", "compilation_score", "compile_runtime_score", "function_score", "performance_score"):
        if k in data and k not in raw_perf_meta:
            raw_perf_meta[k] = data[k]
    if case_timings:
        raw_perf_meta["case_timings"] = case_timings

    perf = PerfMetrics(
        latency_us=latency_us,
        reference_us=_extract_float(perf_blob, "reference_us", "golden_us", "baseline_us"),
        roofline_us=_extract_float(perf_blob, "roofline_us", "hardware_bound_us", "theoretical_us"),
        hap_score=perf_score_val,
        speedup=speedup_val,
        bottleneck_hints=hints,
        raw=raw_perf_meta,
    )

    if returncode == 124:
        status = "timeout"
        error_stage = "timeout"
    elif not compile_ok:
        status = "build_error"
        error_stage = "build"
    elif total > 0 and passed == total and returncode == 0:
        status = "passed"
        error_stage = ""
    elif saw_device_trap:
        status = "device_trap"
        error_stage = "device_trap"
    elif total > 0 and passed < total:
        status = "failed"
        error_stage = "accuracy"
        if any(_DEVICE_TRAP_RE.search(str(fc.get("message", ""))) for fc in failed_cases):
            status = "device_trap"
            error_stage = "device_trap"
        elif any("runtime" in str(fc.get("status", "")).lower() for fc in failed_cases):
            error_stage = "runtime"
    elif returncode == 0 and str(data.get("status") or "").lower() in {"pass", "passed", "ok"}:
        status = "passed"
        error_stage = ""
    else:
        status = "infra_error" if not data and returncode != 0 else "failed"
        error_stage = "infra" if status == "infra_error" else "runtime"

    err_summary = str(data.get("error_summary") or data.get("error") or data.get("message") or "")
    if not err_summary and status != "passed":
        if failed_cases:
            first_msg = next((str(fc.get("message") or "").strip() for fc in failed_cases if fc.get("message")), "")
            if first_msg:
                err_summary = first_msg[:800]
        if not err_summary:
            tail = [ln.strip() for ln in combined_logs.splitlines() if ln.strip()][-6:]
            err_summary = " | ".join(tail)[:800]
    if error_stage == "device_trap":
        trap_hints = _decode_trap_hints(all_diag_text)
        if trap_hints:
            err_summary = f"{err_summary} | HINTS: {'; '.join(trap_hints)}"[:1000]

    return EvalResult(
        benchmark="cann_bench",
        track=track,
        mode=mode,
        status=status,
        compile_ok=compile_ok,
        passed=passed,
        total=total,
        failed_cases=failed_cases,
        error_stage=error_stage,
        error_summary=err_summary,
        duration_s=duration_s,
        tested_case_ids=tested_ids,
        perf=perf,
        raw_report_path=raw_report_path,
        candidate_id=candidate_id,
    )


def _load_task_baselines(task_dir: Path, level: str, op_dir_name: str, bench_root: Path | None = None) -> tuple[str, dict[str, dict[str, float]]]:
    """Load per-case {baseline_perf_us, t_hw_us} from tasks/metadata/<hw>.json if present."""
    hw_pref = [
        os.environ.get("SEAM_CANN_BENCH_HARDWARE", "").strip(),
        "910b3",
        "Ascend910B3",
        "910b2",
    ]
    search_roots: list[Path] = []
    if bench_root is not None:
        search_roots.append(Path(bench_root) / "tasks" / "metadata")
        search_roots.append(Path(bench_root) / "metadata")
    cur = Path(task_dir).resolve()
    for _ in range(5):
        search_roots.append(cur / "metadata")
        search_roots.append(cur / "tasks" / "metadata")
        if cur.parent == cur:
            break
        cur = cur.parent

    seen_dirs: set[Path] = set()
    for mdir in search_roots:
        if mdir in seen_dirs or not mdir.is_dir():
            continue
        seen_dirs.add(mdir)
        for hw in hw_pref:
            if not hw:
                continue
            cand = mdir / f"{hw}.json"
            if not cand.is_file():
                continue
            try:
                blob = json.loads(cand.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            lvl_map = blob.get(level) if isinstance(blob, dict) else None
            op_map = lvl_map.get(op_dir_name) if isinstance(lvl_map, dict) else None
            if isinstance(op_map, dict) and op_map:
                out: dict[str, dict[str, float]] = {}
                for cid, entry in op_map.items():
                    if isinstance(entry, dict):
                        b_us = _extract_float(entry, "baseline_perf_us")
                        t_hw = _extract_float(entry, "t_hw_us")
                        if b_us is not None:
                            out[str(cid)] = {"baseline_perf_us": b_us, "t_hw_us": t_hw or 0.0}
                if out:
                    return hw, out
    return "", {}


def write_perf_summary_md(
    result: EvalResult,
    output_path: Path,
    *,
    task_name: str,
    baselines: dict[str, dict[str, float]] | None = None,
) -> str:
    """Write an actionable per-case performance & bottleneck summary markdown for the agent."""
    baselines = baselines or {}
    timings = result.perf.raw.get("case_timings") if isinstance(result.perf.raw, dict) else None
    timings = timings if isinstance(timings, list) else []

    lines = [
        f"# Performance Summary — {task_name} ({result.track}, mode={result.mode})",
        "",
        f"- Accuracy gate: `{result.passed}/{result.total}` (`status={result.status}`)",
        f"- Performance score (HAP): `{result.perf.hap_score}`",
        f"- Mean latency: `{result.perf.latency_us} us` | Avg speedup: `{result.perf.speedup}`",
        "",
        "Scoring intuition (with `t_hw = baseline/3`): `0.5x -> 25`, `1.0x -> 50`, `2.0x -> 80`, `3.0x -> 100`.",
        "",
    ]
    rows: list[tuple[float, str, float | None, float | None, float | None, str]] = []
    for item in timings:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("case_id") or "")
        el = _extract_float(item, "elapsed_us")
        b_us = baselines.get(cid, {}).get("baseline_perf_us")
        sp = (b_us / el) if (b_us and el and el > 0) else None
        op_times = item.get("op_times") if isinstance(item.get("op_times"), dict) else {}
        kernels = ", ".join(f"{k}:{v}" for k, v in list(op_times.items())[:4])
        note = str(item.get("performance_error_msg") or "")
        if not note and el is not None:
            if sp is not None and sp < 0.2:
                note = "VERY SLOW (<0.2x): check multi-core blockDim split, UB vectorization & scalar loops"
            elif el > 2000.0 and sp is None:
                note = "HIGH LATENCY (>2ms): check multi-core split / UB tiling / redundant GM roundtrips"
            elif len(op_times) >= 3:
                note = f"{len(op_times)} kernels launched: consider fusing stages to cut GM roundtrips"
        sort_key = (sp if sp is not None else (1.0 / max(el, 1.0) if el else 9999.0))
        rows.append((sort_key, cid, el, b_us, sp, f"{kernels} {note}".strip()))

    if rows:
        rows.sort(key=lambda r: r[0])
        lines += [
            "## Slowest / Lowest-Speedup Cases First",
            "",
            "| case_id | cand_us | baseline_us | speedup | kernels / bottleneck note |",
            "|---|---:|---:|---:|---|",
        ]
        for _sk, cid, el, b_us, sp, note in rows[:12]:
            el_s = f"{el:.2f}" if el is not None else "-"
            b_s = f"{b_us:.2f}" if b_us is not None else "-"
            sp_s = f"{sp:.2f}x" if sp is not None else "-"
            lines.append(f"| {cid} | {el_s} | {b_s} | {sp_s} | {note[:160]} |")
        lines.append("")

    if result.perf.bottleneck_hints:
        lines += ["## Profiler / Harness Notes", ""]
        for h in result.perf.bottleneck_hints[:8]:
            lines.append(f"- {h}")
        lines.append("")

    text = "\n".join(lines).strip() + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return text


class CannBenchAdapter(BenchmarkAdapter):
    name = "cann_bench"

    def discover_tasks(self, root: Path, levels: list[str] | None = None) -> list[tuple[str, str, Path]]:
        root = Path(root).resolve()
        tasks_root = root / "tasks" if (root / "tasks").is_dir() else root
        want_levels = set(levels) if levels else None
        out: list[tuple[str, str, Path]] = []
        for level_dir in sorted(tasks_root.iterdir()):
            if not level_dir.is_dir() or not level_dir.name.startswith("level"):
                continue
            if want_levels and level_dir.name not in want_levels:
                continue
            for task_dir in sorted(level_dir.iterdir()):
                if not task_dir.is_dir():
                    continue
                if _find_first_existing(
                    task_dir,
                    ("desc.md", "proto.yaml", "proto.json", "golden.py", "cases.yaml", "cases.csv", "cases.json"),
                ):
                    out.append((level_dir.name, task_dir.name, task_dir))
        return out

    def load_task(self, task_dir: Path) -> CanonicalTask:
        task_dir = Path(task_dir).resolve()
        desc_file = _find_first_existing(task_dir, ("desc.md", "README.md", "description.md"))
        proto_file = _find_first_existing(task_dir, ("proto.yaml", "proto.yml", "proto.json", "op_proto.yaml"))
        golden_file = _find_first_existing(task_dir, ("golden.py", "reference.py", "ref.py"))
        cases_file = _find_first_existing(task_dir, ("cases.yaml", "cases.yml", "cases.csv", "cases.json", "test_cases.csv"))

        description = desc_file.read_text(encoding="utf-8", errors="replace") if desc_file else ""
        proto_loaded = _load_structured_file(proto_file) if proto_file else {}
        proto = proto_loaded if isinstance(proto_loaded, dict) else {"raw": proto_loaded}
        reference_code = golden_file.read_text(encoding="utf-8", errors="replace") if golden_file else ""

        cases: list[CaseSpec] = []
        if cases_file is not None:
            if cases_file.suffix.lower() == ".csv":
                with cases_file.open(newline="", encoding="utf-8", errors="replace") as fh:
                    for idx, row in enumerate(csv.DictReader(fh)):
                        cid = str(row.get("case_id") or row.get("id") or row.get("uuid") or idx)
                        shape_s, dtype_s = _extract_shape_and_dtype(row)
                        cases.append(
                            CaseSpec(
                                case_id=cid,
                                shape_summary=shape_s,
                                dtype=dtype_s,
                                tier=_classify_case_tier(idx, shape_s),
                                raw=dict(row),
                            )
                        )
            else:
                loaded = _load_structured_file(cases_file)
                seq = loaded if isinstance(loaded, list) else (
                    loaded.get("cases") or loaded.get("test_cases") or [] if isinstance(loaded, dict) else []
                )
                for idx, item in enumerate(seq):
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get("case_id") or item.get("id") or item.get("uuid") or idx)
                    shape_s, dtype_s = _extract_shape_and_dtype(item)
                    cases.append(
                        CaseSpec(
                            case_id=cid,
                            shape_summary=shape_s,
                            dtype=dtype_s,
                            tier=_classify_case_tier(idx, shape_s),
                            raw=item,
                        )
                    )

        level = task_dir.parent.name if task_dir.parent.name.startswith("level") else "unknown"
        op_section = proto.get("operator") if isinstance(proto.get("operator"), dict) else proto
        op_name = str(
            op_section.get("name")
            or op_section.get("op_name")
            or proto.get("name")
            or proto.get("op_name")
            or task_dir.name
        )
        return CanonicalTask(
            benchmark=self.name,
            level=level,
            name=op_name,
            task_dir=task_dir,
            description=description,
            proto=proto,
            reference_code=reference_code,
            cases=cases,
            metadata={
                "desc_file": desc_file.name if desc_file else "",
                "proto_file": proto_file.name if proto_file else "",
                "golden_file": golden_file.name if golden_file else "",
                "cases_file": cases_file.name if cases_file else "",
                "schema": str(op_section.get("schema") or ""),
                "difficulty": str(op_section.get("difficulty") or ""),
            },
        )

    def build_task_card(
        self,
        task: CanonicalTask,
        output_dir: Path,
        *,
        track: str = "ascendc",
        kb_db: Path | None = None,
        no_kb: bool = False,
        no_reference_unfold: bool = False,
    ) -> dict[str, Any]:
        from tracks import get_track  # noqa: E402

        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        track_spec = get_track(track)

        # 1. api_desc.md
        api_desc_parts = [
            f"# {task.name} (CANN Bench / {task.level})",
            "",
            f"- Benchmark: `{task.benchmark}`",
            f"- Active track: `{track_spec.name}`",
            f"- Total cases: `{len(task.cases)}`",
            "",
        ]
        if task.description.strip():
            api_desc_parts += ["## Specification", "", task.description.strip(), ""]
        if task.proto:
            api_desc_parts += [
                "## Operator Prototype",
                "",
                "```json",
                json.dumps(task.proto, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        (output_dir / "api_desc.md").write_text("\n".join(api_desc_parts), encoding="utf-8")

        # 2. reference.py
        if task.reference_code.strip() and not no_reference_unfold:
            (output_dir / "reference.py").write_text(task.reference_code, encoding="utf-8")

        # 3. cases.csv & required_cases.csv (with optional 910b3 baseline_perf_us target!)
        bl_hw, baselines = _load_task_baselines(task.task_dir, task.level, task.task_dir.name)
        with (output_dir / "cases.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["uuid", "tier", "dtype", "shape", "baseline_perf_us"])
            for c in task.cases:
                b_us = baselines.get(str(c.case_id), {}).get("baseline_perf_us")
                w.writerow([c.case_id, c.tier, c.dtype, c.shape_summary, f"{b_us:.3f}" if b_us is not None else ""])

        rep_cases = _select_representative_cases(task.cases, limit=8)
        with (output_dir / "required_cases.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["uuid", "tier", "reason"])
            for c in rep_cases:
                w.writerow([c.case_id, c.tier, f"representative_{c.tier}_{c.dtype or 'default'}"])

        # 4. boundary_profile.json
        tiers = sorted({c.tier for c in task.cases})
        dtypes = sorted({c.dtype for c in task.cases if c.dtype})
        profile = {
            "schema": "seam.cann_bench.boundary.v1",
            "benchmark": self.name,
            "track": track_spec.name,
            "task": task.name,
            "level": task.level,
            "total_cases": len(task.cases),
            "tiers": tiers,
            "dtypes": dtypes,
            "baseline_hardware": bl_hw,
            "baseline_cases_available": len(baselines),
            "representative_case_ids": [c.case_id for c in rep_cases],
        }
        (output_dir / "boundary_profile.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # 5. checklist.md
        checklist = [
            f"# Checklist — {task.name} ({track_spec.name})",
            "",
            "- Read `task_card/api_desc.md`, `task_card/reference.py` (if present), and `task_card/cases.csv`.",
            f"- Follow track `{track_spec.name}` packaging and anti-cheat rules (no torch/torch_npu math fallback).",
            "- **Entrypoint parity**: test directly via `torch.ops.cann_bench.<op>` (not only Python wrapper) so broadcasting/contig/casting live in C++/kernel or match evaluator invocation.",
            "- **Golden rounding parity**: match `golden.py`'s fp32 accumulation & bias-addition order; do NOT introduce extra TwoSum/Kahan re-association that flips 1-ULP cancellation points under MARE.",
            "- **Mandatory 5 boundary self-checks**: (1) NaN/Inf propagation & all-masked rows, (2) broadcast / zero-stride inputs, (3) non-last & negative `dim` axes, (4) large `num_segments` / multi-block offsets, (5) non-32B aligned tails + Host/Kernel tiling POD exact layout + `V_S` sync before scalar UB reads.",
            "- Iterate fast on 1–2 cases (`--mode fast --case-ids 1`) before running `--mode full` (`--no-perf`); NEVER re-run `--mode full` without editing code.",
            "- After full accuracy passes 100%, collect HAP / latency baseline (`--mode perf`) before any performance tuning.",
        ]
        (output_dir / "checklist.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")

        # 6. kb_context.md (delegated to track starter cards + optional Ascend C KB query)
        kb_written = False
        if not no_kb:
            kb_sections = [track_spec.load_kb_context(task.name, kb_db=kb_db)]
            kb_text = "\n\n".join(s for s in kb_sections if s.strip())
            if kb_text.strip():
                (output_dir / "kb_context.md").write_text(kb_text + "\n", encoding="utf-8")
                kb_written = True

        return {
            "task": task.name,
            "track": track_spec.name,
            "cases": len(task.cases),
            "required_cases": len(rep_cases),
            "kb_written": kb_written,
            "output_dir": str(output_dir),
        }

    def _run_eval_script(
        self,
        workspace: Path,
        *,
        bench_root: Path,
        track: str,
        mode: str,
        case_ids: list[str] | None,
        device: str,
        timeout: int,
        with_perf: bool,
        feedback_path: Path | None,
        allow_duplicate: bool = True,
        warmup: int = 0,
        repeat: int = 0,
    ) -> EvalResult:
        workspace = Path(workspace).resolve()
        bench_root = Path(bench_root).resolve()
        eval_script = bench_root / "scripts" / "run_evaluation.sh"
        task_meta = self.load_task(workspace)
        op_name = task_meta.name
        cand_id = _candidate_fingerprint(workspace, track)

        is_partial_perf = bool(mode == "perf" and case_ids)
        eval_dir = workspace / ("fast_eval" if (mode == "fast" or is_partial_perf) else "evaluations")
        report_tag = "perf_fast" if is_partial_perf else mode
        reports_dir = eval_dir / f"reports_{report_tag}"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_json = reports_dir / f"cann_bench_{report_tag}_report.json"

        # Prevent wasting 10+ min re-running authoritative full on unchanged source code
        if mode == "full" and not allow_duplicate:
            prev_file = eval_dir / "result.json"
            if prev_file.is_file():
                try:
                    prev = json.loads(prev_file.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(prev, dict) and prev.get("candidate_id") == cand_id and cand_id:
                        return EvalResult(
                            benchmark=self.name,
                            track=track,
                            mode="full",
                            status="duplicate_skipped",
                            compile_ok=bool(prev.get("compile_ok")),
                            passed=int(prev.get("passed") or 0),
                            total=int(prev.get("total") or 0),
                            failed_cases=list(prev.get("failed_cases") or []),
                            error_stage="duplicate_skipped",
                            error_summary=(
                                f"Skipped redundant full eval: source fingerprint {cand_id} is identical to previous full run "
                                f"({prev.get('passed', 0)}/{prev.get('total', 0)}). Edit kernel/host code before re-running full."
                            ),
                            duration_s=0.0,
                            tested_case_ids=[str(x) for x in (prev.get("tested_case_ids") or [])],
                            candidate_id=cand_id,
                        )
                except (OSError, json.JSONDecodeError):
                    pass

        source_dir = workspace / "submission" if (workspace / "submission").is_dir() else workspace
        per_proc_timeout = max(30, min(timeout, int(os.environ.get("SEAM_WORKLOAD_TIMEOUT", "300") or "300")))
        build_timeout = max(60, int(os.environ.get("SEAM_COMPILE_TIMEOUT", "600") or "600"))

        if not eval_script.is_file():
            res = EvalResult(
                benchmark=self.name,
                track=track,
                mode=mode,
                status="infra_error",
                compile_ok=False,
                passed=0,
                total=len(task_meta.cases),
                error_stage="infra",
                error_summary=f"CANN Bench evaluation script not found: {eval_script}",
                duration_s=0.0,
                candidate_id=cand_id,
            )
            self._persist_result(workspace, res, op_name, eval_dir, feedback_path)
            return res

        started = time.time()
        with npu_lease(device, kind="fast" if mode == "fast" else "full") as leased_dev:
            # CRITICAL: When ASCEND_RT_VISIBLE_DEVICES isolates a single physical card,
            # the child process sees that card as logical device index 0 (not leased_dev!).
            cmd = [
                "bash",
                str(eval_script),
                "--source-dir", str(source_dir),
                "--operator", op_name,
                "--device", "npu",
                "--device-id", "0",
                "--reports-dir", str(reports_dir),
                "--processes-per-card", "1",
                "--timeout-per-process", str(per_proc_timeout),
                "--build-timeout", str(build_timeout),
            ]
            if case_ids:
                if len(case_ids) == 1:
                    cmd += ["--case-id", str(case_ids[0])]
                else:
                    # Prefer official --case-id-range a-b so all selected fast cases run in one build.
                    try:
                        nums = sorted(int(str(c)) for c in case_ids)
                        cmd += ["--case-id-range", f"{nums[0]}-{nums[-1]}"]
                    except ValueError:
                        cmd += ["--case-id", str(case_ids[0])]
            if not with_perf:
                cmd.append("--no-perf")
            else:
                if warmup > 0:
                    cmd += ["--warmup", str(warmup)]
                if repeat > 0:
                    cmd += ["--repeat", str(repeat)]
            extra_args = os.environ.get("SEAM_CANN_BENCH_EXTRA_ARGS", "").strip()
            if extra_args:
                cmd.extend(extra_args.split())

            env = os.environ.copy()
            env["ASCEND_RT_VISIBLE_DEVICES"] = str(leased_dev)
            env["SEAM_CANN_BENCH_TRACK"] = track
            env["SEAM_CANN_BENCH_REPORT_OUT"] = str(report_json)
            # Isolated per-card venv prevents concurrent --source-dir wheel uninstall races across 8 cards.
            venv_override = os.environ.get("SEAM_CANN_BENCH_VENV", "").strip()
            venv_base = os.environ.get("SEAM_CANN_BENCH_VENV_BASE", "").strip()
            venv_path: Path | None = None
            if venv_override:
                venv_path = Path(venv_override)
            elif venv_base:
                venv_path = _ensure_card_venv(Path(venv_base), int(leased_dev))
            if venv_path and (venv_path / "bin").is_dir():
                env["VIRTUAL_ENV"] = str(venv_path)
                env["PATH"] = f"{venv_path / 'bin'}:{env.get('PATH', '')}"
            rc, stdout, stderr, timed_out = run_with_pg_timeout(
                cmd,
                timeout=timeout,
                cwd=str(bench_root),
                env=env,
            )
            if timed_out:
                rc = 124
        dur = time.time() - started

        # Locate newest JSON report under --reports-dir (or stdout path hint) produced during this run
        parsed_json: dict[str, Any] | None = None
        actual_report = ""
        candidate_reports: list[Path] = []
        if reports_dir.is_dir():
            fresh = sorted(
                (p for p in reports_dir.rglob("*.json") if p.is_file() and p.stat().st_mtime >= started - 2.0),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            candidate_reports.extend(fresh)
        if report_json not in candidate_reports:
            candidate_reports.append(report_json)
        for match in re.findall(r"(/[^\s\"']+\.json)", stdout + "\n" + stderr):
            p = Path(match)
            if p.is_file() and p not in candidate_reports:
                candidate_reports.append(p)
        for rp in candidate_reports:
            if rp.is_file():
                try:
                    loaded = json.loads(rp.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(loaded, dict):
                        parsed_json = loaded
                        actual_report = str(rp)
                        break
                except json.JSONDecodeError:
                    continue

        result = parse_cann_bench_report(
            parsed_json,
            stdout=stdout,
            stderr=stderr,
            returncode=rc,
            track=track,
            mode=mode,
            duration_s=dur,
            raw_report_path=actual_report,
            candidate_id=cand_id,
        )
        self._persist_result(
            workspace,
            result,
            op_name,
            eval_dir,
            feedback_path,
            partial_perf=is_partial_perf,
            bench_root=bench_root,
            task_meta=task_meta,
        )
        return result

    def _persist_result(
        self,
        workspace: Path,
        result: EvalResult,
        task_name: str,
        eval_dir: Path,
        feedback_path: Path | None,
        *,
        partial_perf: bool = False,
        bench_root: Path | None = None,
        task_meta: CanonicalTask | None = None,
    ) -> None:
        # Keep perf-phase results separate so PerfIntegrityError or partial perf probes never
        # overwrite an already-passed accuracy evaluations/result.json or authoritative perf_result.json!
        if result.mode == "perf":
            summary_name = "perf_fast_result.json" if partial_perf else "perf_result.json"
        else:
            summary_name = "result.json"
        summary_file = eval_dir / summary_name
        summary_file.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if result.mode == "perf":
            op_dir_name = task_meta.task_dir.name if task_meta else workspace.name
            lvl = task_meta.level if task_meta else ""
            bp_file = workspace / "task_card" / "boundary_profile.json"
            if bp_file.is_file():
                try:
                    bp = json.loads(bp_file.read_text(encoding="utf-8", errors="replace"))
                    lvl = str(bp.get("level") or lvl)
                except (OSError, json.JSONDecodeError):
                    pass
            snake_op = re.sub(r"(?<!^)(?=[A-Z])", "_", task_name).lower()
            _hw, baselines = _load_task_baselines(workspace, lvl, snake_op, bench_root=bench_root)
            if not baselines:
                _hw, baselines = _load_task_baselines(workspace, lvl, op_dir_name, bench_root=bench_root)
            md_name = "perf_fast_summary.md" if partial_perf else "perf_summary.md"
            write_perf_summary_md(result, eval_dir / md_name, task_name=task_name, baselines=baselines)
        envelope = result.to_feedback_envelope(task_name=task_name)
        if feedback_path is not None:
            feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with feedback_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(envelope, ensure_ascii=False) + "\n")
        if result.mode == "full":
            replay = {
                "benchmark": self.name,
                "track": result.track,
                "operator_passed": result.operator_passed,
                "passed": result.passed,
                "total": result.total,
                "error_stage": result.error_stage,
                "failed_uuids": [
                    str(fc.get("case_id") or fc.get("uuid"))
                    for fc in result.failed_cases
                    if fc.get("case_id") or fc.get("uuid")
                ],
                "perf": result.perf.to_dict() if result.perf.has_data() else {},
            }
            (workspace / "replay.json").write_text(json.dumps(replay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fast_eval(
        self,
        workspace: Path,
        *,
        bench_root: Path,
        track: str = "ascendc",
        case_ids: list[str] | None = None,
        device: str = "0",
        timeout: int = 300,
        feedback_path: Path | None = None,
    ) -> EvalResult:
        selected_ids = list(case_ids) if case_ids else []
        if not selected_ids:
            # Fast single-case probe by default (keeps feedback loop ~30-60s instead of 5-10 min);
            # callers can pass --case-ids 1-5 or 1,2,3 to widen coverage before full.
            task_meta = self.load_task(Path(workspace))
            numeric_ids = [c.case_id for c in task_meta.cases if str(c.case_id).isdigit()]
            if numeric_ids:
                selected_ids = [numeric_ids[0]]
            else:
                req_csv = Path(workspace) / "task_card" / "required_cases.csv"
                if req_csv.is_file():
                    with req_csv.open(newline="", encoding="utf-8") as fh:
                        selected_ids = [r["uuid"] for r in csv.DictReader(fh) if r.get("uuid")][:1]
        return self._run_eval_script(
            workspace,
            bench_root=bench_root,
            track=track,
            mode="fast",
            case_ids=selected_ids or None,
            device=device,
            timeout=timeout,
            with_perf=False,
            feedback_path=feedback_path,
            allow_duplicate=True,
        )

    def full_eval(
        self,
        workspace: Path,
        *,
        bench_root: Path,
        track: str = "ascendc",
        device: str = "0",
        timeout: int = 2400,
        with_perf: bool = False,
        feedback_path: Path | None = None,
        allow_duplicate: bool = True,
        case_ids: list[str] | None = None,
        warmup: int = 0,
        repeat: int = 0,
    ) -> EvalResult:
        return self._run_eval_script(
            workspace,
            bench_root=bench_root,
            track=track,
            mode="perf" if with_perf else "full",
            case_ids=case_ids if with_perf else None,
            device=device,
            timeout=timeout,
            with_perf=with_perf,
            feedback_path=feedback_path,
            allow_duplicate=allow_duplicate,
            warmup=warmup,
            repeat=repeat,
        )


def _expand_case_ids_arg(raw: str) -> list[str]:
    out: list[str] = []
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^(\d+)-(\d+)$", tok)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo <= hi:
                out.extend(str(i) for i in range(lo, hi + 1))
                continue
        out.append(tok)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_card = sub.add_parser("task-card", help="Build SEAM task_card/ from a CANN Bench task dir")
    p_card.add_argument("--task", required=True)
    p_card.add_argument("--output", required=True)
    p_card.add_argument("--track", default="ascendc")
    p_card.add_argument("--kb-db", default="")
    p_card.add_argument("--no-kb", action="store_true")
    p_card.add_argument("--no-reference-unfold", action="store_true")

    p_eval = sub.add_parser("eval", help="Run CANN Bench fast/full/perf evaluation")
    p_eval.add_argument("--task", required=True)
    p_eval.add_argument("--bench-root", required=True)
    p_eval.add_argument("--track", default="ascendc")
    p_eval.add_argument("--mode", choices=("fast", "full", "perf"), default="full")
    p_eval.add_argument("--case-ids", default="", help="Comma-separated case IDs or range (e.g. 1 or 1-5) for fast or quick perf mode")
    p_eval.add_argument("--warmup", type=int, default=0, help="Warmup iterations for --mode perf (0 = cann-bench default)")
    p_eval.add_argument("--repeat", type=int, default=0, help="Repeat iterations for --mode perf (0 = cann-bench default)")
    p_eval.add_argument("--device", default="0")
    p_eval.add_argument("--timeout", type=int, default=0)
    p_eval.add_argument("--feedback", default="")
    p_eval.add_argument("--allow-duplicate", action="store_true",
                        help="Allow re-running full eval even when workspace source hash is unchanged")

    args = parser.parse_args()
    adapter = CannBenchAdapter()

    if args.cmd == "task-card":
        task = adapter.load_task(Path(args.task))
        info = adapter.build_task_card(
            task,
            Path(args.output),
            track=args.track,
            kb_db=Path(args.kb_db) if args.kb_db else None,
            no_kb=args.no_kb,
            no_reference_unfold=args.no_reference_unfold,
        )
        print(json.dumps(info, ensure_ascii=False))
        return 0

    fb = Path(args.feedback) if args.feedback else None
    cids = _expand_case_ids_arg(args.case_ids) or None
    if args.mode == "fast":
        res = adapter.fast_eval(
            Path(args.task),
            bench_root=Path(args.bench_root),
            track=args.track,
            case_ids=cids,
            device=args.device,
            timeout=args.timeout or 300,
            feedback_path=fb,
        )
    else:
        default_to = 600 if (args.mode == "perf" and cids) else 2400
        res = adapter.full_eval(
            Path(args.task),
            bench_root=Path(args.bench_root),
            track=args.track,
            device=args.device,
            timeout=args.timeout or default_to,
            with_perf=(args.mode == "perf"),
            feedback_path=fb,
            allow_duplicate=args.allow_duplicate,
            case_ids=cids if args.mode == "perf" else None,
            warmup=args.warmup,
            repeat=args.repeat,
        )
    print(json.dumps(res.to_dict(), ensure_ascii=False))
    if res.status == "duplicate_skipped":
        return 2
    return 0 if res.operator_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
