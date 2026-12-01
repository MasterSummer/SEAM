#!/usr/bin/env python3
"""Build a compact, high-evidence failure card from a task workspace (mid-run or post-run)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ERROR_RE = re.compile(r"(?P<file>[^\s:]+\.(?:cpp|cc|cxx|h|hpp)):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<msg>.+)")
FAULT_KERNEL_RE = re.compile(r"(?:fault\s+)?kernel_name\s*=\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
ASCEND_ERR_RE = re.compile(r"\b(507014|507015|507033|507034|500002|107020)\b")
DEFAULT_VENV_PYTHON = "/home/yiding/npu-kernelbench/.venv/bin/python"


def _python_bin() -> str:
    return os.environ.get(
        "FAST_PYTHON",
        DEFAULT_VENV_PYTHON if Path(DEFAULT_VENV_PYTHON).is_file() else sys.executable,
    )


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def last_jsonl(path: Path) -> dict:
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                result = item
        except json.JSONDecodeError:
            pass
    return result


def load_active_feedback(task: Path) -> tuple[str, dict]:
    """Load the most authoritative available feedback (final > feedback.jsonl > fast_eval)."""
    final = last_jsonl(task / "final-feedback.jsonl")
    if final:
        return "final", final
    fb = last_jsonl(task / "feedback.jsonl")
    if fb:
        return str(fb.get("kind") or "feedback"), fb
    local = read_json(task / "fast_eval" / "result.json")
    if local:
        return "local_smoke", {
            "kind": "local_smoke",
            "status": local.get("status"),
            "summary": f"local smoke {local.get('passed', 0)}/{local.get('tested', 0)} passed",
            "attribution": "local",
            "metrics": {
                "statuses": local.get("statuses") or {},
                "tested_uuids": local.get("tested_uuids") or [],
                "passed_workloads": local.get("passed", 0),
                "total_workloads": local.get("tested", 0),
            },
            "failures": local.get("failures") or [],
        }
    return "none", {}


def evidence(task: Path) -> dict:
    run = read_json(task.parent / "run.json")
    source_kind, active = load_active_feedback(task)
    metrics = active.get("metrics", {}) or {}
    failures = active.get("failures") or []
    local = read_json(task / "fast_eval" / "result.json")
    ref_audit = read_json(task / "task_card" / "reference_audit.json")
    notes = task / "notes.md"
    return {
        "task": run.get("task") or task.parent.name,
        "feedback_source": source_kind,
        "agent_exit": run.get("agent_exit"),
        "duration_s": run.get("agent_duration_s"),
        "build_gate": run.get("build_gate"),
        "full_exit": run.get("full_exit"),
        "summary": active.get("summary"),
        "attribution": active.get("attribution"),
        "statuses": metrics.get("statuses") or {},
        "origins": metrics.get("failure_origins") or {},
        "local_status": local.get("status"),
        "local_tested": local.get("tested"),
        "local_passed": local.get("passed"),
        "notes_bytes": notes.stat().st_size if notes.is_file() else 0,
        "reference_audit_status": ref_audit.get("overall_status"),
        "reference_flagged_uuids": ref_audit.get("flagged_uuids") or [],
        "failure_count": len(failures),
        "failures": failures,
        "tested_uuids": metrics.get("tested_uuids") or local.get("tested_uuids") or [],
    }


def parse_build_error(task: Path) -> dict:
    candidates = [
        task / "fast_bootstrap.log",
        task / "fast_build" / "fast-build.log",
        task / "fast_build" / "cmake_compile.log",
    ]
    candidates += sorted(task.glob("evaluations/*/stderr.log"), reverse=True)
    candidates += sorted(task.glob("evaluations/*/stdout.log"), reverse=True)
    for path in candidates:
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for index, line in enumerate(lines):
            match = ERROR_RE.search(line)
            if not match:
                continue
            # Prefer actual compiler errors over warnings
            msg = match.group("msg").strip()
            if msg.lower().startswith("warning:") or msg.lower().startswith("note:"):
                continue
            source = Path(match.group("file"))
            start = max(0, index - 2)
            snippet = lines[start:index + 4]
            context = []
            if source.is_file():
                src_lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
                line_no = int(match.group("line"))
                context = [
                    f"{n + 1}: {src_lines[n]}"
                    for n in range(max(0, line_no - 3), min(len(src_lines), line_no + 2))
                ]
            return {
                "log": str(path),
                "file": match.group("file"),
                "line": int(match.group("line")),
                "column": int(match.group("col")) if match.group("col") else None,
                "message": msg,
                "log_context": snippet,
                "source_context": context,
            }
    return {}


def parse_runtime_error(task: Path, failure: dict) -> dict:
    """Extract Ascend error codes, fault kernel name, and failing stage from logs."""
    candidates = [
        task / "fast_eval" / "stderr.log",
        task / "fast_eval" / "stdout.log",
    ]
    candidates += sorted(task.glob("evaluations/*/stderr.log"), reverse=True)[:2]
    candidates += sorted(task.glob("evaluations/*/stdout.log"), reverse=True)[:2]

    info: dict = {
        "stage": failure.get("stage") or "",
        "fault_kernel": failure.get("fault_kernel") or "",
        "is_candidate_kernel": False,
        "ascend_codes": [],
        "matched_lines": [],
    }
    blob_parts = [str(failure.get("message") or ""), str(failure.get("log") or "")]
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            blob_parts.append(text[-12000:])
    combined = "\n".join(blob_parts)

    if not info["fault_kernel"]:
        m = FAULT_KERNEL_RE.search(combined)
        if m:
            info["fault_kernel"] = m.group(1)
    if info["fault_kernel"]:
        fk_low = info["fault_kernel"].lower()
        info["is_candidate_kernel"] = not fk_low.startswith(("aclnn", "dsarandom", "te_"))

    codes = sorted(set(ASCEND_ERR_RE.findall(combined)))
    info["ascend_codes"] = codes

    if not info["stage"]:
        low = combined.lower()
        if info["is_candidate_kernel"]:
            info["stage"] = "candidate"
        elif any(k in low for k in ("aclnninplaceuniform", "dsarandomuniform", "gen_inputs")):
            info["stage"] = "input_gen"
        elif any(k in low for k in ("reference run() failed", "aclnnsub", "aclnnreplicationpad", "build_baseline")):
            info["stage"] = "reference"

    for line in combined.splitlines():
        low = line.lower()
        if any(k in low for k in ("fault kernel", "kernel_name=", "507014", "507015", "507033", "507034", "aicore exception", "out of bounds")):
            trimmed = line.strip()[:260]
            if trimmed and trimmed not in info["matched_lines"]:
                info["matched_lines"].append(trimmed)
                if len(info["matched_lines"]) >= 6:
                    break
    return info


def pass_vs_fail_diff(task: Path, ev: dict) -> dict:
    """Compare attributes of passed vs failed workloads using task_card/cases.csv."""
    cases_csv = task / "task_card" / "cases.csv"
    if not cases_csv.is_file():
        return {"patterns": []}
    rows_by_uuid: dict[str, dict] = {}
    with cases_csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            uid = str(row.get("uuid") or "")
            if uid:
                rows_by_uuid[uid] = row

    failed_uuids = {str(f.get("workload") or "") for f in ev.get("failures") or [] if f.get("workload")}
    if not failed_uuids:
        return {"patterns": []}

    # Determine tested pool: either tested_uuids or all cases if full ran
    tested_pool = set(str(u) for u in (ev.get("tested_uuids") or []) if u)
    if not tested_pool and ev.get("feedback_source") == "final":
        tested_pool = set(rows_by_uuid.keys())
    passed_uuids = (tested_pool - failed_uuids) & set(rows_by_uuid.keys())
    failed_rows = [rows_by_uuid[u] for u in failed_uuids if u in rows_by_uuid]
    passed_rows = [rows_by_uuid[u] for u in passed_uuids if u in rows_by_uuid]

    if not failed_rows or not passed_rows:
        return {
            "passed_count": len(passed_rows),
            "failed_count": len(failed_rows),
            "patterns": [],
        }

    patterns: list[str] = []

    def _collect(rows: list[dict], col: str) -> set[str]:
        vals: set[str] = set()
        for r in rows:
            for part in str(r.get(col) or "").split(","):
                part = part.strip()
                if part:
                    vals.add(part)
        return vals

    for col, label in (("dtypes", "dtype"), ("ranks", "rank")):
        f_vals = _collect(failed_rows, col)
        p_vals = _collect(passed_rows, col)
        only_fail = sorted(f_vals - p_vals)
        if only_fail:
            patterns.append(f"failed-only {label}: {', '.join(only_fail)}")
        elif len(f_vals) == 1 and len(p_vals) > 1:
            patterns.append(f"all failures share {label}={next(iter(f_vals))} (passed cover {', '.join(sorted(p_vals))})")

    for flag, desc in (("tail", "non-32B tail"), ("empty", "empty tensor"), ("non_last", "non-last dim")):
        f_on = sum(1 for r in failed_rows if int(r.get(flag) or 0) == 1)
        p_on = sum(1 for r in passed_rows if int(r.get(flag) or 0) == 1)
        if f_on == len(failed_rows) and p_on < len(passed_rows):
            patterns.append(f"all {len(failed_rows)} failures have {desc}=1 (passed: {p_on}/{len(passed_rows)})")
        elif f_on > 0 and p_on == 0:
            patterns.append(f"{f_on}/{len(failed_rows)} failures have {desc}=1 while 0 passed cases do")

    f_numels = [int(r.get("max_numel") or 0) for r in failed_rows]
    p_numels = [int(r.get("max_numel") or 0) for r in passed_rows]
    if f_numels and p_numels:
        if min(f_numels) > max(p_numels):
            patterns.append(f"size separation: all failures max_numel>={min(f_numels)} > max passed ({max(p_numels)})")
        elif max(f_numels) < min(p_numels):
            patterns.append(f"size separation: all failures max_numel<={max(f_numels)} < min passed ({min(p_numels)})")

    f_attrs = {str(r.get("attrs") or "{}") for r in failed_rows}
    p_attrs = {str(r.get("attrs") or "{}") for r in passed_rows}
    only_fail_attrs = sorted(f_attrs - p_attrs)
    if only_fail_attrs and only_fail_attrs != ["{}"]:
        patterns.append(f"failed-only scalar attrs: {'; '.join(only_fail_attrs[:3])}")

    return {
        "passed_count": len(passed_rows),
        "failed_count": len(failed_rows),
        "failed_max_numel_range": [min(f_numels), max(f_numels)] if f_numels else [],
        "passed_max_numel_range": [min(p_numels), max(p_numels)] if p_numels else [],
        "patterns": patterns,
    }


def _tiny_uuid(task: Path) -> str:
    req = task / "task_card" / "required_cases.csv"
    if req.is_file():
        with req.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("reason") == "tiny" and row.get("uuid"):
                    return str(row["uuid"])
    cases_csv = task / "task_card" / "cases.csv"
    if cases_csv.is_file():
        with cases_csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            if rows:
                smallest = min(rows, key=lambda r: int(r.get("max_numel") or 0))
                return str(smallest.get("uuid") or "")
    return ""


def probe_one(task: Path, uuid: str, device: int, timeout: int = 120) -> dict:
    if not uuid:
        return {}
    cmd = [
        _python_bin(), str(Path(__file__).with_name("fast_iter.py")), "run",
        "--task", str(task), "--workloads", uuid, "--limit", "1",
        "--device", str(device), "--timeout", str(timeout), "--isolate",
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
    except Exception as exc:  # noqa: BLE001
        return {"uuid": uuid, "error": f"{type(exc).__name__}: {exc}"}
    result = read_json(task / "fast_eval" / "result.json")
    for record in result.get("records") or []:
        if str(record.get("workload")) == uuid:
            return {
                "uuid": uuid,
                "status": record.get("status"),
                "stage": record.get("stage"),
                "candidate_outputs": record.get("candidate_outputs"),
                "reference_outputs": record.get("reference_outputs"),
                "candidate_error": record.get("candidate_error") or record.get("error"),
                "error_details": record.get("error_details"),
            }
    return {"uuid": uuid, "error": "no probe record"}


def first_by_status(failures: list[dict], *statuses: str) -> dict:
    wanted = set(statuses)
    for failure in failures:
        if failure.get("status") in wanted:
            return failure
    return failures[0] if failures else {}


def _has_active_build_failure(ev: dict) -> bool:
    if ev.get("build_gate") not in (None, 0):
        return True
    statuses = ev.get("statuses") or {}
    if "COMPILE_ERROR" in statuses or ev.get("attribution") == "build":
        return True
    # Only scan build logs when no workload has executed in the active feedback
    executed_statuses = {k for k in statuses if k != "COMPILE_ERROR"}
    return not executed_statuses


def classify(ev: dict, build_error: dict, runtime_info: dict) -> tuple[str, str]:
    if ev.get("build_gate") not in (None, 0) or "COMPILE_ERROR" in ev["statuses"] or ev["attribution"] == "build" or (build_error and _has_active_build_failure(ev)):
        return "E0_build", "compile/build failure"
    if runtime_info.get("stage") == "input_gen":
        return "E4_environment", "input generation failure (not candidate math)"
    if runtime_info.get("stage") == "reference" or ev["attribution"] == "reference":
        return "E5_reference", "reference implementation failure"
    if runtime_info.get("is_candidate_kernel"):
        return "E1_runtime", f"candidate kernel runtime/timeout ({runtime_info.get('fault_kernel')})"
    if ev["attribution"] == "environment":
        return "E4_environment", "device/stream environment failure"
    if "RUNTIME_ERROR" in ev["statuses"] or "LAUNCH_ERROR" in ev["statuses"] or "TIMEOUT" in ev["statuses"]:
        return "E1_runtime", "runtime/launch/timeout failure"
    if "INCORRECT_SHAPE" in ev["statuses"]:
        return "E2_shape", "output/input shape failure"
    if "INCORRECT_NUMERICAL" in ev["statuses"]:
        return "E3_numerical", "numerical failure with shape/runtime not blocking"
    return "E6_process", "no usable final result"


def process_flags(task: Path, ev: dict) -> list[str]:
    flags = []
    if ev["notes_bytes"] == 0:
        flags.append("notes_empty")
    if not ev["summary"] or ev["full_exit"] == 2:
        flags.append("no_final")
    if ev.get("build_gate") not in (None, 0):
        flags.append("build_gate_failed")
    if not (task / "fast_eval" / "result.json").is_file():
        flags.append("no_local_smoke")
    solution = task / "solution.json"
    if solution.is_file() and ev["statuses"].get("COMPILE_ERROR"):
        flags.append("build_failed_after_last_rewrite")
    if solution.is_file():
        data = read_json(solution)
        for entry in data.get("sources") or []:
            path = task / entry.get("path", "")
            if not path.is_file() or path.read_text(encoding="utf-8", errors="replace") != entry.get("content", ""):
                flags.append("source_drift")
                break
    return flags


def build_questions(klass: str, build_error: dict, failure: dict, runtime_info: dict) -> list[str]:
    if klass == "E0_build":
        return [
            f"Which source line emits the first error: {build_error.get('file', '?')}:{build_error.get('line', '?')}?",
            "Is it a missing include, undeclared type, template/type error, or link error?",
            "Did the last rewrite remove an extern C/AscendC entry or required header?",
        ]
    if klass == "E2_shape":
        shape = failure.get("shape") or {}
        return [
            "What is candidate output shape/dtype vs reference on one tiny case?",
            f"Input dim/shape: {json.dumps(shape, ensure_ascii=False)[:500]}",
            "Is negative dim normalized, and is the 2D/3D/4D branch correct?",
            "Does TilingFunc/GET_TILING_DATA carry the same rank and output shape?",
        ]
    if klass == "E1_runtime":
        fk = runtime_info.get("fault_kernel")
        lead = f"Fault kernel '{fk}' failed — does tiny case pass or also timeout/fail?" if fk else "Does the tiny case pass or also timeout/fail (deadlock vs large-shape)?"
        return [
            lead,
            "Check EventID Fetch/Release pairing and cross-core SyncAll/CrossCoreWaitFlag branches.",
            "Check int64 offset/numel overflow, workspace size, blockDim, UB/queue size, and 32B alignment.",
        ]
    if klass == "E3_numerical":
        return [
            "Inspect mismatch_count, first_mismatch_coord, max_error_coord, and (cand, ref) values.",
            "Compare passed vs failed case attributes (tail, dtype, size, scalar attrs).",
            "Which single change fixes this case without regressing passed cases?",
        ]
    if klass == "E5_reference":
        return ["Check task_card/reference_audit.json; do not distort candidate math for a broken reference."]
    if klass == "E4_environment":
        return ["Retry the same workspace on a clean card; do not edit numerics yet."]
    return ["Resume the task or collect a final result first."]


def build_unknowns(klass: str, failure: dict, tiny_bisection: dict) -> dict:
    if klass == "E0_build":
        return {
            "known": ["build failed before any workload ran"],
            "unknown": ["which source line/type/header causes the first compiler error"],
            "rejected": [],
            "next_discriminating_experiment": "open the first file:line and test only that include/type fix",
        }
    if klass == "E2_shape":
        return {
            "known": ["candidate/reference metadata is captured below"],
            "unknown": ["which rank/dim/tiling branch produces the shape mismatch"],
            "rejected": [],
            "next_discriminating_experiment": "compare one tiny case output shape/dtype, then one non-last-dim case",
        }
    if klass == "E1_runtime":
        known = ["failure is runtime/timeout, not a numerical comparison"]
        if tiny_bisection.get("tiny_status"):
            known.append(f"tiny bisection ({tiny_bisection.get('tiny_uuid')}): {tiny_bisection.get('tiny_status')} -> {tiny_bisection.get('interpretation')}")
        return {
            "known": known,
            "unknown": ["whether failure is sync/EventID deadlock vs int32/UB/workspace overflow vs clean-card issue"],
            "rejected": [],
            "next_discriminating_experiment": "run isolated tiny vs failing UUID with ASCEND_LAUNCH_BLOCKING=1 and check stage/plog",
        }
    if klass == "E5_reference":
        return {
            "known": ["reference itself failed or produced invalid baseline"],
            "unknown": ["whether only this UUID or all workloads have invalid reference"],
            "rejected": ["editing candidate math to match a failing reference"],
            "next_discriminating_experiment": "run reference_audit.py on the failing UUID",
        }
    if klass == "E4_environment":
        return {
            "known": ["candidate was not compared; input/device/stream failed first"],
            "unknown": ["whether a clean card changes the result"],
            "rejected": ["numerical debugging before environment is excluded"],
            "next_discriminating_experiment": "retry the same solution on a clean card; do not edit numerics",
        }
    if klass == "E3_numerical":
        return {
            "known": ["shape/dtype and error coordinates are reported below"],
            "unknown": ["whether error comes from tail/boundary indexing, fp16/HF32 precision, or reduction/mask edge case"],
            "rejected": [],
            "next_discriminating_experiment": "inspect candidate vs reference at first_mismatch_coord and max_error_coord",
        }
    return {
        "known": ["no authoritative failure evidence yet"],
        "unknown": ["whether the task has a final result"],
        "rejected": [],
        "next_discriminating_experiment": "collect a final result or resume the task",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--uuid", default="")
    parser.add_argument("--no-notes", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    task = Path(args.task).resolve()
    ev = evidence(task)
    build_error = parse_build_error(task) if _has_active_build_failure(ev) else {}
    failure = first_by_status(ev["failures"], "RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR", "INCORRECT_SHAPE", "INCORRECT_NUMERICAL")
    if args.uuid:
        failure = next((f for f in ev["failures"] if f.get("workload") == args.uuid), failure)
    runtime_info = parse_runtime_error(task, failure)
    klass, reason = classify(ev, build_error, runtime_info)
    flags = process_flags(task, ev)
    attr_diff = pass_vs_fail_diff(task, ev)

    shape_evidence = {}
    tiny_bisection = {}
    fail_uuid = str(failure.get("workload") or args.uuid or "")
    if args.probe and klass not in ("E0_build", "E4_environment", "E5_reference") and fail_uuid:
        shape_evidence = probe_one(task, fail_uuid, args.device)
        if shape_evidence.get("stage") in ("input_gen", "reference"):
            runtime_info["stage"] = shape_evidence["stage"]
            klass, reason = classify(ev, build_error, runtime_info)
        if klass == "E1_runtime":
            t_uid = _tiny_uuid(task)
            if t_uid and t_uid != fail_uuid:
                t_res = probe_one(task, t_uid, args.device, timeout=60)
                t_status = str(t_res.get("status") or "UNKNOWN")
                interp = (
                    "tiny_passed_so_large_shape_or_branch_issue"
                    if t_status == "PASSED"
                    else "tiny_also_failed_so_deadlock_sync_or_core_bug_likely"
                )
                tiny_bisection = {
                    "tiny_uuid": t_uid,
                    "tiny_status": t_status,
                    "tiny_stage": t_res.get("stage"),
                    "tiny_error": t_res.get("candidate_error") or t_res.get("error"),
                    "interpretation": interp,
                }

    ref_flagged = bool(fail_uuid and fail_uuid in set(ev.get("reference_flagged_uuids") or []))
    questions = build_questions(klass, build_error, failure, runtime_info)
    unknowns = build_unknowns(klass, failure, tiny_bisection)
    out_dir = Path(args.output).resolve() if args.output else task / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "class": klass,
        "reason": reason,
        "first_failure": {
            "uuid": fail_uuid or None,
            "status": failure.get("status"),
            "stage": shape_evidence.get("stage") or runtime_info.get("stage") or failure.get("stage"),
            "shape": failure.get("shape"),
            "max_abs": failure.get("max_absolute_error") or failure.get("max_abs"),
            "max_rel": failure.get("max_relative_error") or failure.get("max_rel"),
            "reference_audit_flagged": ref_flagged,
        },
        "build_error": build_error,
        "runtime_info": runtime_info,
        "shape_evidence": shape_evidence,
        "tiny_bisection": tiny_bisection,
        "pass_vs_fail_diff": attr_diff,
        "evidence": ev,
        "process_flags": flags,
        "questions": questions,
        "next_single_check": questions[0] if questions else "",
        "known": unknowns["known"],
        "unknown": unknowns["unknown"],
        "rejected": unknowns["rejected"],
        "next_discriminating_experiment": unknowns["next_discriminating_experiment"],
    }
    (out_dir / "evidence.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "unknowns.json").write_text(json.dumps(unknowns, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    err_details = shape_evidence.get("error_details") or failure.get("error_details")
    card = [
        f"### {ev['task']}/{fail_uuid or '?'}", "",
        f"- class: {klass}",
        f"- reason: {reason}",
        f"- feedback_source: {ev['feedback_source']}",
        f"- first_error: {failure.get('status')} (stage={payload['first_failure']['stage'] or 'unknown'})",
        f"- reference_audit_flagged: {ref_flagged} (overall={ev.get('reference_audit_status')})",
        f"- first_message: {failure.get('message') or failure.get('log') or ''}",
        f"- fault_kernel: {runtime_info.get('fault_kernel') or ''} (candidate={runtime_info.get('is_candidate_kernel')}, codes={runtime_info.get('ascend_codes')})",
        f"- build_file_line: {build_error.get('file', '')}:{build_error.get('line', '')}",
        f"- build_message: {build_error.get('message', '')}",
        f"- candidate_output: {json.dumps((shape_evidence.get('candidate_outputs') if shape_evidence else None), ensure_ascii=False)}",
        f"- reference_output: {json.dumps((shape_evidence.get('reference_outputs') if shape_evidence else None), ensure_ascii=False)}",
        f"- candidate_error: {shape_evidence.get('candidate_error') if shape_evidence else None}",
        f"- local_result: {ev['local_status']} tested={ev['local_tested']} passed={ev['local_passed']}",
        f"- process_flags: {', '.join(flags) if flags else 'none'}",
        f"- next_single_check: {payload['next_single_check']}",
        f"- next_discriminating_experiment: {payload['next_discriminating_experiment']}",
    ]
    if tiny_bisection:
        card += [
            "",
            "#### Tiny vs Large Bisection",
            "",
            f"- tiny_uuid: `{tiny_bisection.get('tiny_uuid')}` -> `{tiny_bisection.get('tiny_status')}` ({tiny_bisection.get('interpretation')})",
        ]
    if attr_diff.get("patterns"):
        card += ["", "#### Pass vs Fail Attribute Diff", ""] + [f"- {p}" for p in attr_diff["patterns"]]
    if err_details:
        card += [
            "",
            "#### Tensor Error Coordinates",
            "",
            "```json",
            json.dumps(err_details, ensure_ascii=False, indent=2)[:2000],
            "```",
        ]
    card += [
        "",
        "#### Known / Unknown / Rejected",
        "",
        *[f"- known: {x}" for x in payload["known"]],
        *[f"- unknown: {x}" for x in payload["unknown"]],
        *[f"- rejected: {x}" for x in payload["rejected"]],
        "", "#### First failure shape", "",
        "```json", json.dumps(failure.get("shape") or {}, ensure_ascii=False, indent=2)[:3000], "```",
    ]
    if build_error:
        card += ["", "#### Build error", "", "```text", build_error.get("message", ""), "```"]
        if build_error.get("source_context"):
            card += ["", "```cpp", *build_error["source_context"], "```"]
    if runtime_info.get("matched_lines"):
        card += ["", "#### Runtime log lines", "", "```text", *runtime_info["matched_lines"], "```"]
    card += ["", "#### Questions", ""] + [f"- {q}" for q in questions]
    (out_dir / "failure-card.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    if not args.no_notes:
        notes = task / "notes.md"
        with notes.open("a", encoding="utf-8") as stream:
            stream.write("\n\n---\n\n")
            stream.write((out_dir / "failure-card.md").read_text(encoding="utf-8"))
    print(json.dumps({
        "class": klass,
        "card": str(out_dir / "failure-card.md"),
        "flags": flags,
        "patterns": attr_diff.get("patterns", []),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
