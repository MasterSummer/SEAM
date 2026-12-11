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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import run_with_pg_timeout  # noqa: E402

ERROR_RE = re.compile(r"(?P<file>[^\s:]+\.(?:cpp|cc|cxx|h|hpp)):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<msg>.+)")
FAULT_KERNEL_RE = re.compile(r"(?:fault\s+)?kernel_name\s*=\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
GLOBAL_KERNEL_ENTRY_RE = re.compile(r"__global__\s+__aicore__\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
CANN_BUILTIN_KERNEL_PREFIXES = (
    "aclnn", "dsarandom", "te_", "statelessrandom", "reducemax", "reducemin",
    "reducesum", "reducemean", "clipbyvalue", "nonzero", "cast_", "mul_", "add_", "sub_",
    "div_", "fill_", "fills_", "broadcastto", "transpose", "axpy", "copy_",
    "dropout", "zeroslike", "oneslike", "equal_", "greater_", "less_",
    "abs_", "square_", "sqrt_", "rsqrt_", "exp_", "log_", "maximum_", "minimum_",
)
ASCEND_ERR_RE = re.compile(r"\b(507014|507015|507033|507034|507035|500002|107020)\b")
HW_UNIT_RE = re.compile(r"\b(MTE2|MTE3|MTE1|VEC|VECTOR|CUBE|FIXP|SCALAR|AICPU)\b", re.IGNORECASE)
ASCEND_CODE_MEANINGS = {
    "507014": "AICore execution timeout (deadlock/sync mismatch or huge slow kernel)",
    "507015": "AICore exception (GM/UB out-of-bounds, alignment, or illegal instruction)",
    "507033": "Vector core exception (UB/GM out-of-bounds or invalid vector instruction)",
    "507034": "Vector core execution timeout",
    "507035": "AIV exception / illegal instruction (often unaligned UB address, e.g. Brcb 256B alignment)",
    "500002": "ACL/CANN internal execution error",
    "107020": "Runtime stream synchronization timeout/error",
}
EXCEPTION_REASON_PATTERNS = (
    (re.compile(r"ub\s+out\s+of\s+bounds|ub\s+address\s+out\s+of\s+range", re.IGNORECASE), "UB out of bounds"),
    (re.compile(r"gm\s+address|out\s+of\s+bounds|address\s+invalid|illegal\s+address", re.IGNORECASE), "GM/address out of bounds"),
    (re.compile(r"illegal\s+instruction|invalid\s+instruction", re.IGNORECASE), "illegal instruction"),
    (re.compile(r"unaligned|alignment\s+error|not\s+32\s*b", re.IGNORECASE), "32B alignment error"),
    (re.compile(r"vector\s+core\s+execution\s+timed\s+out", re.IGNORECASE), "vector core execution timeout"),
    (re.compile(r"aicore\s+timeout|aicore\s+execution\s+timed\s+out", re.IGNORECASE), "AICore execution timeout"),
    (re.compile(r"aicore\s+exception", re.IGNORECASE), "AICore hardware exception"),
    (re.compile(r"rtstreamsynchronizewithtimeout", re.IGNORECASE), "stream synchronize timeout"),
)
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


def _file_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime if path.is_file() else 0.0
    except OSError:
        return 0.0


def load_active_feedback(task: Path) -> tuple[str, dict]:
    """Load the most authoritative fresh feedback (final unless newer feedback/local exists)."""
    final_path = task / "final-feedback.jsonl"
    fb_path = task / "feedback.jsonl"
    local_path = task / "fast_eval" / "result.json"

    final = last_jsonl(final_path)
    fb = last_jsonl(fb_path)
    local = read_json(local_path)

    # Prefer final-feedback.jsonl unless a newer mid-run feedback/local result was produced
    # after final-feedback.jsonl (e.g. mid-session diagnosis during Repair Round 1 or --resume).
    final_mt = _file_mtime(final_path)
    fb_mt = _file_mtime(fb_path)
    local_mt = _file_mtime(local_path)

    if final and final_mt >= fb_mt and final_mt >= local_mt:
        return "final", final
    if fb and fb_mt >= local_mt and fb_mt > final_mt:
        return str(fb.get("kind") or "feedback"), fb
    if local and local_mt > final_mt:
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
    if final:
        return "final", final
    if fb:
        return str(fb.get("kind") or "feedback"), fb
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
    run_path = task.parent / "run.json"
    run = read_json(run_path)
    source_kind, active = load_active_feedback(task)
    metrics = active.get("metrics", {}) or {}
    failures = active.get("failures") or []
    local = read_json(task / "fast_eval" / "result.json")
    ref_audit = read_json(task / "task_card" / "reference_audit.json")
    notes = task / "notes.md"
    # Ignore stale run.json build_gate from a previous attempt if a newer kernel.so was built since run.json
    run_build_gate = run.get("build_gate")
    kernel_so = task / "fast_build" / "kernel.so"
    if run_build_gate not in (None, 0) and _file_mtime(kernel_so) > _file_mtime(run_path):
        run_build_gate = 0
    if source_kind == "final":
        tested_uuids = metrics.get("tested_uuids") or []
    else:
        tested_uuids = metrics.get("tested_uuids") or local.get("tested_uuids") or []
    missing_workloads = (metrics.get("coverage") or {}).get("missing_workloads") or []
    return {
        "task": run.get("task") or task.parent.name,
        "feedback_source": source_kind,
        "agent_exit": run.get("agent_exit"),
        "duration_s": run.get("agent_duration_s"),
        "build_gate": run_build_gate,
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
        "tested_uuids": tested_uuids,
        "missing_workloads": missing_workloads,
    }


def parse_build_error(task: Path) -> dict:
    candidates = [
        task / "fast_bootstrap.log",
        task / "fast_build" / "fast-build.log",
        task / "fast_build" / "cmake_compile.log",
    ]
    candidates += list(task.glob("evaluations/*/stderr.log"))
    candidates += list(task.glob("evaluations/*/stdout.log"))
    existing = [p for p in candidates if p.is_file()]
    existing.sort(key=lambda p: _file_mtime(p), reverse=True)
    for path in existing:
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


def _collect_plog_files(task: Path, failure: dict) -> list[Path]:
    """Collect isolated CANN plog files for the failing UUID (or batch fallback)."""
    plog_files: list[Path] = []
    seen: set[Path] = set()
    search_dirs: list[Path] = []
    if failure.get("plog_dir"):
        search_dirs.append(Path(str(failure["plog_dir"])))
    uid = str(failure.get("workload") or "")
    if uid:
        safe_uid = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in uid)[:80]
        search_dirs.append(task / "fast_eval" / "plog" / safe_uid)
    search_dirs.append(task / "fast_eval" / "plog" / "batch")
    search_dirs.append(task / "fast_eval" / "plog")

    for d in search_dirs:
        if not d.is_dir():
            continue
        found = sorted(
            (p for p in d.rglob("*.log") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in found[:4]:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                plog_files.append(rp)
                if len(plog_files) >= 4:
                    return plog_files
    return plog_files


def extract_candidate_kernel_names(task: Path) -> set[str]:
    """Extract declared __global__ __aicore__ kernel entry names from workspace op_kernel sources."""
    names: set[str] = set()
    kernel_dir = task / "op_kernel"
    if kernel_dir.is_dir():
        for cpp in kernel_dir.glob("*.cpp"):
            try:
                txt = cpp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for m in GLOBAL_KERNEL_ENTRY_RE.finditer(txt):
                names.add(m.group(1).lower())
    if not names:
        sol = read_json(task / "solution.json")
        for entry in sol.get("sources") or []:
            p = str(entry.get("path") or "")
            if "op_kernel" in p and p.endswith((".cpp", ".h", ".hpp")):
                for m in GLOBAL_KERNEL_ENTRY_RE.finditer(str(entry.get("content") or "")):
                    names.add(m.group(1).lower())
    return names


def is_candidate_fault_kernel(task: Path, fault_kernel: str) -> bool:
    """Distinguish workspace candidate Ascend C kernels from CANN/PyTorch builtin kernels."""
    fk = (fault_kernel or "").strip()
    if not fk:
        return False
    fk_low = fk.lower()
    declared = extract_candidate_kernel_names(task)
    if declared:
        for name in declared:
            if fk_low == name or fk_low.startswith(name + "_"):
                return True
        # When workspace declares explicit kernel entries, CANN builtin kernels (e.g. ReduceMax_*, ClipByValueV2_*)
        # must NEVER be misclassified as candidate kernels.
        if fk_low.startswith(CANN_BUILTIN_KERNEL_PREFIXES):
            return False
        # Also match normalized task/definition name (e.g. SampleOp -> sample_op_0_mix_aiv)
        defn = read_json(task / "definition.json")
        def_norm = re.sub(r"[^a-z0-9]", "", str(defn.get("name") or task.name).lower())
        fk_norm = re.sub(r"[^a-z0-9]", "", fk_low)
        if def_norm and len(def_norm) >= 4 and fk_norm.startswith(def_norm):
            return True
        return False
    return not fk_low.startswith(CANN_BUILTIN_KERNEL_PREFIXES)


def _empty_runtime_info() -> dict:
    return {
        "stage": "",
        "fault_kernel": "",
        "is_candidate_kernel": False,
        "ascend_codes": [],
        "ascend_code_meanings": {},
        "hw_units": [],
        "exception_reasons": [],
        "plog_files": [],
        "matched_lines": [],
    }


def parse_runtime_error(task: Path, failure: dict) -> dict:
    """Extract Ascend error codes, hardware unit, exception reason, fault kernel, and stage from logs & plogs."""
    candidates = [
        task / "fast_eval" / "stderr.log",
        task / "fast_eval" / "stdout.log",
    ]
    plog_files = _collect_plog_files(task, failure)
    candidates.extend(plog_files)
    candidates += sorted(task.glob("evaluations/*/stderr.log"), reverse=True)[:2]
    candidates += sorted(task.glob("evaluations/*/stdout.log"), reverse=True)[:2]

    info: dict = {
        "stage": failure.get("stage") or "",
        "fault_kernel": failure.get("fault_kernel") or "",
        "is_candidate_kernel": False,
        "ascend_codes": [],
        "ascend_code_meanings": {},
        "hw_units": [],
        "exception_reasons": [],
        "plog_files": [str(p) for p in plog_files],
        "matched_lines": [],
    }
    blob_parts = [str(failure.get("message") or ""), str(failure.get("log") or "")]
    for path in candidates:
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            blob_parts.append(text[-16000:])
    combined = "\n".join(blob_parts)

    if not info["fault_kernel"]:
        m = FAULT_KERNEL_RE.search(combined)
        if m:
            info["fault_kernel"] = m.group(1)
    if info["fault_kernel"]:
        info["is_candidate_kernel"] = is_candidate_fault_kernel(task, info["fault_kernel"])

    codes = sorted(set(ASCEND_ERR_RE.findall(combined)))
    info["ascend_codes"] = codes
    info["ascend_code_meanings"] = {c: ASCEND_CODE_MEANINGS.get(c, "") for c in codes if c in ASCEND_CODE_MEANINGS}

    for pat, label in EXCEPTION_REASON_PATTERNS:
        if pat.search(combined) and label not in info["exception_reasons"]:
            info["exception_reasons"].append(label)

    if not info["stage"]:
        low = combined.lower()
        if info["is_candidate_kernel"]:
            info["stage"] = "candidate"
        elif any(k in low for k in ("aclnninplaceuniform", "dsarandomuniform", "gen_inputs")):
            info["stage"] = "input_gen"
        elif any(k in low for k in ("reference run() failed", "aclnnsub", "aclnnreplicationpad", "build_baseline")):
            info["stage"] = "reference"

    hw_units: list[str] = []
    for line in combined.splitlines():
        low = line.lower()
        if any(k in low for k in (
            "[error]", "fault kernel", "kernel_name=", "507014", "507015", "507033", "507034", "507035",
            "aicore exception", "out of bounds", "illegal instruction", "unaligned",
        )):
            for m_u in HW_UNIT_RE.finditer(line):
                unit = m_u.group(1).upper()
                if unit == "VECTOR":
                    unit = "VEC"
                if unit not in hw_units:
                    hw_units.append(unit)
            trimmed = line.strip()[:260]
            if trimmed and trimmed not in info["matched_lines"]:
                info["matched_lines"].append(trimmed)
                if len(info["matched_lines"]) >= 8:
                    break
    info["hw_units"] = hw_units[:6]
    return info


def choose_sanitizer_tool(runtime_info: dict, failure: dict) -> str:
    codes = set(runtime_info.get("ascend_codes") or [])
    reasons = " ".join(runtime_info.get("exception_reasons") or []).lower()
    msg = (str(failure.get("message") or "") + " " + str(failure.get("log") or "")).lower()
    if codes & {"507015", "507033", "507035"} or any(k in (reasons + " " + msg) for k in ("out of bounds", "address", "alignment", "illegal")):
        return "memcheck"
    if codes & {"507014", "507034"} or "timeout" in (reasons + " " + msg) or str(failure.get("status")) == "TIMEOUT":
        return "synccheck"
    return "memcheck"


def _extract_build_symbols(build_error: dict) -> list[str]:
    """Extract likely Ascend C / C++ type or API identifiers from the first compiler error."""
    msg = str(build_error.get("message") or "")
    src = "\n".join(build_error.get("source_context") or [])
    quoted = re.findall(r"['`‘]([A-Za-z_][A-Za-z0-9_:]{2,60})['`’]", msg)
    camel = re.findall(r"\b([A-Z][A-Za-z0-9_]{3,50})\b", msg + "\n" + src)
    ignore = {"error", "note", "warning", "struct", "class", "const", "void", "bool", "char", "float", "double", "uint32_t", "int32_t", "int64_t", "uint64_t", "GM_ADDR"}
    out: list[str] = []
    for raw in quoted + camel:
        sym = raw.split("::")[-1]
        if sym and sym not in ignore and sym not in out:
            out.append(sym)
        if len(out) >= 3:
            break
    return out


def lookup_kb_hints(klass: str, build_error: dict, runtime_info: dict, sanitizer_info: dict) -> dict:
    """Auto-query local Ascend C 8.3.RC1 KB for exact symbol defs (E0) or error cards (E1)."""
    if os.environ.get("SEAM_ABLATION_NO_KB") == "1" or os.environ.get("SEAM_DISABLE_KB_HINTS") == "1":
        return {}
    kb_script = Path(__file__).with_name("query_kb.py")
    if not kb_script.is_file():
        return {}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_local_query_kb", kb_script)
        if not spec or not spec.loader:
            return {}
        qkb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(qkb)
        db_path = Path(os.environ.get("SEAM_ASCENDC_KB", str(qkb.DEFAULT_DB))).expanduser().resolve()
    except Exception:  # noqa: BLE001
        return {}

    hints: dict = {"symbols": [], "cards": []}
    try:
        if klass == "E0_build" and build_error:
            for sym in _extract_build_symbols(build_error):
                res = qkb.query_symbol(db_path, sym, limit=2, max_sig_chars=600)
                for item in (res.get("results") or [])[:2]:
                    hints["symbols"].append(item)
                    if len(hints["symbols"]) >= 3:
                        break
                if len(hints["symbols"]) >= 3:
                    break
        elif klass in ("E1_runtime", "E4_environment"):
            parts = list(runtime_info.get("ascend_codes") or []) + list(runtime_info.get("exception_reasons") or [])
            if sanitizer_info.get("first_error"):
                parts.append(str(sanitizer_info["first_error"])[:120])
            query_str = " ".join(parts).strip()
            if query_str:
                res = qkb.query_error(db_path, query_str, limit=2, max_body_chars=650)
                hints["cards"] = res.get("results") or []
    except Exception:  # noqa: BLE001
        return {}
    return hints if (hints["symbols"] or hints["cards"]) else {}


def run_conditional_sanitizer(
    task: Path,
    uuid: str,
    tool: str,
    device: int | str,
    out_dir: Path,
    timeout: int = 180,
) -> dict:
    script = Path(__file__).with_name("run_sanitizer.py")
    if not script.is_file() or not uuid:
        return {}
    out_json = out_dir / "sanitizer.json"
    out_json.unlink(missing_ok=True)
    cmd = [
        sys.executable, str(script),
        "--task", str(task),
        "--uuid", uuid,
        "--tool", tool,
        "--device", str(device),
        "--timeout", str(timeout),
        "--output", str(out_json),
    ]
    try:
        rc, _out_s, err_s, timed_out = run_with_pg_timeout(
            cmd,
            cwd=task,
            timeout=max(60, int(timeout) + 180),
            capture_output=True,
        )
        if timed_out and not out_json.is_file():
            return {"available": False, "status": "timeout", "error": f"sanitizer wrapper timed out after {timeout + 180}s"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    data = read_json(out_json)
    if not data and rc != 0:
        return {"available": False, "status": "error", "error": (err_s or f"run_sanitizer exited {rc}")[-300:]}
    return data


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

    # Determine tested pool: use tested_uuids when present, else for final eval exclude untested missing_workloads
    tested_pool = set(str(u) for u in (ev.get("tested_uuids") or []) if u)
    if not tested_pool and ev.get("feedback_source") == "final":
        missing = {str(u) for u in (ev.get("missing_workloads") or []) if u}
        tested_pool = set(rows_by_uuid.keys()) - missing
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


def group_failures_by_metadata(task: Path, ev: dict) -> list[dict]:
    """Pure objective GROUP BY (status, dtypes, optional_present, attrs) over failed workloads."""
    failures = ev.get("failures") or []
    if not failures:
        return []
    rows_by_uuid: dict[str, dict] = {}
    cases_csv = task / "task_card" / "cases.csv"
    if cases_csv.is_file():
        with cases_csv.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                uid = str(row.get("uuid") or "")
                if uid:
                    rows_by_uuid[uid] = row

    buckets: dict[tuple[str, str, str, str], list[tuple[int, str]]] = {}
    seen_uids: set[str] = set()
    for item in failures:
        uid = str(item.get("workload") or "")
        if not uid or uid in seen_uids:
            continue
        seen_uids.add(uid)
        status = str(item.get("status") or "UNKNOWN")
        row = rows_by_uuid.get(uid) or {}
        dtypes = str(row.get("dtypes") or "")
        opt = str(row.get("optional_present") or "")
        attrs_s = str(row.get("attrs") or "{}")
        numel = int(row.get("max_numel") or 0)
        key = (status, dtypes, opt, attrs_s)
        buckets.setdefault(key, []).append((numel, uid))

    groups: list[dict] = []
    for (status, dtypes, opt, attrs_s), members in buckets.items():
        members.sort(key=lambda pair: (pair[0], pair[1]))
        groups.append({
            "count": len(members),
            "status": status,
            "dtypes": dtypes,
            "optional_present": opt,
            "attrs": attrs_s,
            "min_numel": members[0][0],
            "max_numel": members[-1][0],
            "smallest_uuid": members[0][1],
        })
    groups.sort(key=lambda g: (-int(g["count"]), int(g["min_numel"]), str(g["smallest_uuid"])))
    return groups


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


def probe_one(task: Path, uuid: str, device: int | str, timeout: int = 120, repeat: int = 1) -> dict:
    if not uuid:
        return {}
    # Isolate diagnostic probes into fast_eval_probe/ so we NEVER overwrite fast_eval/result.json or bisect.json!
    probe_dir_name = "fast_eval_probe"
    probe_res_path = task / probe_dir_name / "result.json"
    probe_res_path.unlink(missing_ok=True)
    cmd = [
        _python_bin(), str(Path(__file__).with_name("fast_iter.py")), "run",
        "--task", str(task), "--workloads", uuid, "--limit", "1",
        "--device", str(device), "--timeout", str(timeout), "--isolate",
        "--eval-dir", probe_dir_name,
    ]
    if int(repeat) > 1:
        cmd += ["--repeat", str(int(repeat))]
    try:
        rc, out_s, err_s, timed_out = run_with_pg_timeout(
            cmd,
            cwd=task,
            timeout=max(60, int(timeout) + 60),
            capture_output=True,
        )
        if timed_out and not probe_res_path.is_file():
            return {"uuid": uuid, "status": "TIMEOUT", "error": f"probe timed out after {timeout + 60}s"}
    except Exception as exc:  # noqa: BLE001
        return {"uuid": uuid, "error": f"{type(exc).__name__}: {exc}"}
    result = read_json(probe_res_path)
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
                "input_summary": record.get("input_summary"),
                "repeatability": record.get("repeatability"),
                "ref_time_s": record.get("ref_time_s"),
                "cand_time_s": record.get("cand_time_s"),
            }
    if rc != 0:
        return {"uuid": uuid, "error": (err_s or out_s or f"probe exited {rc}")[-300:]}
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


def _has_active_runtime_failure(ev: dict) -> bool:
    """Return True only when the active feedback actually contains runtime/timeout/launch/env/ref failures."""
    statuses = ev.get("statuses") or {}
    if any(k in statuses for k in ("RUNTIME_ERROR", "LAUNCH_ERROR", "TIMEOUT")):
        return True
    has_num_or_shape = any(k in statuses for k in ("INCORRECT_NUMERICAL", "INCORRECT_SHAPE"))
    if has_num_or_shape:
        return False
    return ev.get("attribution") in ("environment", "reference")


def _dominant_candidate_numerical_or_shape(ev: dict) -> bool:
    """True when official/local evaluation ran candidate math on most cases (e.g. 45 numerical + 5 runtime)."""
    statuses = ev.get("statuses") or {}
    num_shape = int(statuses.get("INCORRECT_NUMERICAL") or 0) + int(statuses.get("INCORRECT_SHAPE") or 0)
    passed = int(statuses.get("PASSED") or 0)
    rt = int(statuses.get("RUNTIME_ERROR") or 0) + int(statuses.get("LAUNCH_ERROR") or 0) + int(statuses.get("TIMEOUT") or 0)
    return (num_shape + passed) > 0 and num_shape > rt


def classify(ev: dict, build_error: dict, runtime_info: dict) -> tuple[str, str]:
    if ev.get("build_gate") not in (None, 0) or "COMPILE_ERROR" in ev["statuses"] or ev["attribution"] == "build" or (build_error and _has_active_build_failure(ev)):
        return "E0_build", "compile/build failure"
    active_rt = _has_active_runtime_failure(ev)
    if runtime_info.get("stage") == "input_gen" and not _dominant_candidate_numerical_or_shape(ev):
        return "E4_environment", "input generation failure (not candidate math)"
    if (runtime_info.get("stage") == "reference" or ev["attribution"] == "reference") and not _dominant_candidate_numerical_or_shape(ev):
        return "E5_reference", "reference implementation failure"
    if runtime_info.get("is_candidate_kernel") and active_rt:
        return "E1_runtime", f"candidate kernel runtime/timeout ({runtime_info.get('fault_kernel')})"
    if ev["attribution"] == "environment" and active_rt:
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


def detect_stream_cascade(failures: list[dict]) -> dict:
    """Detect 1 root runtime crash poisoning the NPU stream and cascading into many H2D/input_gen failures."""
    rt_statuses = {"RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR"}
    rt_fails = [f for f in failures if isinstance(f, dict) and str(f.get("status") or "") in rt_statuses]
    if len(rt_fails) < 3:
        return {}

    def _msg_low(f: dict) -> str:
        return (str(f.get("message") or "") + "\n" + str(f.get("log") or "")).lower()

    def _is_h2d_latch_victim(f: dict) -> bool:
        m = _msg_low(f)
        if any(tok in m for tok in ("generator.py", "value.to(", ".to(target_dev)", "aclrtmemcpy", "h2d")):
            return True
        if str(f.get("stage") or "") == "input_gen":
            return True
        return False

    # Prefer the first non-H2D runtime failure as the root crash (skipping reference-only ERR01001/unsupported errors)
    root_idx = -1
    for i, f in enumerate(rt_fails):
        m = _msg_low(f)
        if "err01001" in m or "not support" in m or str(f.get("stage") or "") == "reference":
            continue
        if not _is_h2d_latch_victim(f):
            root_idx = i
            break
    if root_idx < 0:
        return {}

    root = rt_fails[root_idx]
    victims = [f for f in rt_fails[root_idx + 1:] if _is_h2d_latch_victim(f)]
    if len(victims) < 2:
        return {}
    codes = sorted(set(ASCEND_ERR_RE.findall(_msg_low(root) + "\n" + "\n".join(_msg_low(v) for v in victims[:5]))))
    return {
        "detected": True,
        "root_uuid": str(root.get("workload") or ""),
        "cascaded_count": len(victims),
        "total_runtime_failures": len(rt_fails),
        "error_codes": codes,
        "sample_victims": [str(v.get("workload") or "") for v in victims[:5] if v.get("workload")],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--uuid", default="")
    parser.add_argument("--no-notes", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--repeat", type=int, default=1, help="explicitly repeat probe N times on identical inputs (opt-in; default 1)")
    parser.add_argument("--sanitize", action="store_true", help="conditionally run mssanitizer on E1_runtime failures (or explicit --sanitizer-tool)")
    parser.add_argument(
        "--sanitizer-tool",
        choices=["auto", "memcheck", "synccheck", "racecheck", "initcheck"],
        default="auto",
        help="sanitizer tool when --sanitize is enabled (auto=E1_runtime only; explicit tool runs on demand)",
    )
    parser.add_argument("--sanitizer-timeout", type=int, default=180)
    parser.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
    args = parser.parse_args()
    task = Path(args.task).resolve()
    ev = evidence(task)
    build_error = parse_build_error(task) if _has_active_build_failure(ev) else {}
    stream_cascade = detect_stream_cascade(ev["failures"])
    failure = first_by_status(ev["failures"], "RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR", "INCORRECT_SHAPE", "INCORRECT_NUMERICAL")
    if not args.uuid and stream_cascade.get("detected") and stream_cascade.get("root_uuid"):
        failure = next((f for f in ev["failures"] if f.get("workload") == stream_cascade["root_uuid"]), failure)
    if args.uuid:
        failure = next((f for f in ev["failures"] if f.get("workload") == args.uuid), failure)
    runtime_info = parse_runtime_error(task, failure) if _has_active_runtime_failure(ev) else _empty_runtime_info()
    klass, reason = classify(ev, build_error, runtime_info)
    flags = process_flags(task, ev)
    attr_diff = pass_vs_fail_diff(task, ev)
    failure_groups = group_failures_by_metadata(task, ev)

    out_dir = Path(args.output).resolve() if args.output else task / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    shape_evidence = {}
    tiny_bisection = {}
    sanitizer_info = {}
    fail_uuid = str(failure.get("workload") or args.uuid or "")
    # Allow isolated probe on ambiguous E4_environment too (unless already known to be input_gen)
    # so 507014/507015/507033/507034 candidate crashes get isolated plog, promoted to E1_runtime,
    # and run tiny bisection + mssanitizer!
    can_probe = (
        args.probe
        and bool(fail_uuid)
        and klass not in ("E0_build", "E5_reference")
        and runtime_info.get("stage") != "input_gen"
    )
    if can_probe:
        probe_repeat = max(1, int(args.repeat))
        if probe_repeat > 1:
            try:
                shape_evidence = probe_one(task, fail_uuid, args.device, timeout=240, repeat=probe_repeat)
            except TypeError:
                shape_evidence = probe_one(task, fail_uuid, args.device)
        else:
            shape_evidence = probe_one(task, fail_uuid, args.device)
        probe_stage = str(shape_evidence.get("stage") or "")
        probe_status = str(shape_evidence.get("status") or "")
        # Only re-parse runtime/plog logs if active failure is runtime OR isolated probe hit a runtime error
        if _has_active_runtime_failure(ev) or probe_status in ("RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR"):
            runtime_info = parse_runtime_error(
                task,
                {**failure, "workload": fail_uuid, "stage": probe_stage or failure.get("stage")},
            )
        if probe_stage in ("input_gen", "reference"):
            if _dominant_candidate_numerical_or_shape(ev):
                shape_evidence["probe_stage_conflict_warning"] = (
                    f"isolated probe hit {probe_stage} on {fail_uuid}, but final feedback already has "
                    f"dominant candidate numerical/shape failures; preserving candidate classification"
                )
            else:
                runtime_info["stage"] = probe_stage
        klass, reason = classify(ev, build_error, runtime_info)
        # If ambiguous E4_environment reproduced in candidate stage during isolated probe -> promote to E1_runtime!
        if klass == "E4_environment" and probe_stage == "candidate" and probe_status in ("RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR"):
            klass = "E1_runtime"
            reason = f"candidate runtime/timeout reproduced in isolated probe ({probe_status})"
        elif probe_status == "PASSED":
            shape_evidence["isolated_probe_passed"] = True
            if failure.get("status") not in (None, "", "PASSED"):
                shape_evidence["isolated_pass_after_full_fail"] = True
            if klass == "E4_environment":
                reason = "device/stream environment failure (isolated probe PASSED on clean single run)"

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

    # Always remove stale sanitizer.json from prior rounds before deciding whether to run sanitizer now
    (out_dir / "sanitizer.json").unlink(missing_ok=True)

    # Layer 3: conditional mssanitizer on E1_runtime (when --sanitizer-tool auto), or explicitly requested tool
    explicit_san_tool = args.sanitizer_tool if args.sanitizer_tool != "auto" else ""
    if args.sanitize and fail_uuid and (klass == "E1_runtime" or bool(explicit_san_tool)):
        if explicit_san_tool:
            san_tool = explicit_san_tool
        else:
            san_tool = choose_sanitizer_tool(runtime_info, failure)
        if san_tool == "initcheck":
            # Prefer smallest NaN-failing UUID if present so initcheck runs quickly on an actual NaN repro
            nan_uuids = {
                str(f.get("workload") or "")
                for f in (ev.get("failures") or [])
                if f.get("workload") and f.get("has_nan")
            }
            if any(isinstance(d, dict) and d.get("cand_has_nan") for d in (shape_evidence.get("error_details") or [])):
                nan_uuids.add(fail_uuid)
            numel_by_uid: dict[str, int] = {}
            cases_csv = task / "task_card" / "cases.csv"
            if cases_csv.is_file():
                with cases_csv.open(newline="", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        uid = str(row.get("uuid") or "")
                        if uid:
                            numel_by_uid[uid] = int(row.get("max_numel") or 0)
            san_uuid = (
                min(nan_uuids, key=lambda u: (numel_by_uid.get(u, 1 << 60), u))
                if nan_uuids else fail_uuid
            )
        else:
            # Prefer tiny UUID if tiny also reproduced the runtime failure (much faster!)
            san_uuid = (
                str(tiny_bisection["tiny_uuid"])
                if tiny_bisection.get("tiny_uuid") and tiny_bisection.get("tiny_status") != "PASSED"
                else fail_uuid
            )
        sanitizer_info = run_conditional_sanitizer(
            task=task,
            uuid=san_uuid,
            tool=san_tool,
            device=args.device,
            out_dir=out_dir,
            timeout=args.sanitizer_timeout,
        )

    ref_flagged = bool(fail_uuid and fail_uuid in set(ev.get("reference_flagged_uuids") or []))
    kb_hints = lookup_kb_hints(klass, build_error, runtime_info, sanitizer_info)
    questions = build_questions(klass, build_error, failure, runtime_info)
    unknowns = build_unknowns(klass, failure, tiny_bisection)
    # Never let a conflicting isolated-probe input_gen/reference stage overwrite dominant candidate classification
    effective_first_stage = (
        (runtime_info.get("stage") or failure.get("stage") or "candidate")
        if shape_evidence.get("probe_stage_conflict_warning")
        else (shape_evidence.get("stage") or runtime_info.get("stage") or failure.get("stage"))
    )
    err_details_all = shape_evidence.get("error_details") or failure.get("error_details") or []
    ref_has_nan = any(isinstance(d, dict) and d.get("ref_has_nan") for d in (err_details_all if isinstance(err_details_all, list) else []))
    cand_has_nan = any(isinstance(d, dict) and d.get("cand_has_nan") for d in (err_details_all if isinstance(err_details_all, list) else []))
    ref_has_inf = any(
        isinstance(d, dict) and isinstance(d.get("ref_stats"), dict) and int(d["ref_stats"].get("inf_count") or 0) > 0
        for d in (err_details_all if isinstance(err_details_all, list) else [])
    )
    if isinstance(shape_evidence, dict) and (ref_has_nan or ref_has_inf):
        shape_evidence["ref_has_nan"] = ref_has_nan
        shape_evidence["ref_has_inf"] = ref_has_inf
        shape_evidence["cand_has_nan"] = cand_has_nan

    alias_info = (shape_evidence.get("aliasing") if isinstance(shape_evidence, dict) else None) or failure.get("aliasing") or {}
    alias_false_pass = bool(isinstance(alias_info, dict) and alias_info.get("false_pass_detected"))

    payload = {
        "class": klass,
        "reason": reason,
        "first_failure": {
            "uuid": fail_uuid or None,
            "status": failure.get("status"),
            "stage": effective_first_stage,
            "shape": failure.get("shape"),
            "max_abs": failure.get("max_absolute_error") or failure.get("max_abs"),
            "max_rel": failure.get("max_relative_error") or failure.get("max_rel"),
            "reference_audit_flagged": ref_flagged,
            "ref_has_nan": ref_has_nan,
            "ref_has_inf": ref_has_inf,
            "cand_has_nan": cand_has_nan,
            "isolated_pass_after_full_fail": bool(shape_evidence.get("isolated_pass_after_full_fail")),
            "aliasing_false_pass": alias_false_pass,
        },
        "build_error": build_error,
        "runtime_info": runtime_info,
        "shape_evidence": shape_evidence,
        "tiny_bisection": tiny_bisection,
        "sanitizer": sanitizer_info,
        "kb_hints": kb_hints,
        "pass_vs_fail_diff": attr_diff,
        "failure_groups": failure_groups,
        "stream_cascade": stream_cascade,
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
        *(
            [
                f"- reference_output_warning: REFERENCE ITSELF PRODUCED NaN on `{fail_uuid}` "
                f"(ref_has_nan={ref_has_nan}, cand_has_nan={cand_has_nan}) — evaluator fails on any NaN even if candidate matches bit-for-bit; inspect task_card/reference.py before modifying candidate math"
            ]
            if ref_has_nan
            else []
        ),
        *(
            [
                f"- batch_vs_isolated_discrepancy: `{fail_uuid}` FAILED in full eval ({failure.get('status')}) "
                f"but PASSED when probed in isolation — check cross-workload state, unchecked aclrtSynchronizeStream/launch return codes, shared uninitialized workspace, or allocator-dependent padding"
            ]
            if shape_evidence.get("isolated_pass_after_full_fail")
            else []
        ),
        *(
            [
                f"- stream_latch_cascade: 1 root crash (`{stream_cascade.get('root_uuid')}`, codes={stream_cascade.get('error_codes')}) "
                f"poisoned the NPU stream and cascaded into {stream_cascade.get('cascaded_count')} subsequent H2D/input_gen failures — "
                f"isolate and fix ONLY `{stream_cascade.get('root_uuid')}` first (do not treat cascaded H2D errors as separate bugs)"
            ]
            if stream_cascade.get("detected")
            else []
        ),
        *(
            [
                f"- aliasing_false_pass: shared-input eval returned PASSED (0.0) on `{fail_uuid}` due to input/output buffer aliasing "
                f"(ref_aliases_input={alias_info.get('ref_aliases_input')}, cand_aliases_input={alias_info.get('cand_aliases_input')}, "
                f"cand_aliases_ref={alias_info.get('cand_aliases_ref')}), but independent-input check FAILED "
                f"(isolated_max_abs={alias_info.get('isolated_max_abs')}, isolated_has_nan={alias_info.get('isolated_has_nan')}) — "
                f"DO NOT rely on shared-input PASS; fix candidate math and verify on independent cloned inputs"
            ]
            if alias_false_pass
            else []
        ),
        f"- first_message: {failure.get('message') or failure.get('log') or ''}",
        f"- fault_kernel: {runtime_info.get('fault_kernel') or ''} (candidate={runtime_info.get('is_candidate_kernel')}, codes={runtime_info.get('ascend_codes')}, hw_units={runtime_info.get('hw_units')})",
        f"- exception_reasons: {', '.join(runtime_info.get('exception_reasons') or []) or 'none'}",
        f"- build_file_line: {build_error.get('file', '')}:{build_error.get('line', '')}",
        f"- build_message: {build_error.get('message', '')}",
        f"- candidate_output: {json.dumps((shape_evidence.get('candidate_outputs') if shape_evidence else None), ensure_ascii=False)}",
        f"- reference_output: {json.dumps((shape_evidence.get('reference_outputs') if shape_evidence else None), ensure_ascii=False)}",
        f"- candidate_error: {shape_evidence.get('candidate_error') if shape_evidence else None}",
        f"- probe_timing_s: ref={shape_evidence.get('ref_time_s') if shape_evidence else None}, cand={shape_evidence.get('cand_time_s') if shape_evidence else None}",
        f"- local_result: {ev['local_status']} tested={ev['local_tested']} passed={ev['local_passed']}",
        f"- process_flags: {', '.join(flags) if flags else 'none'}",
        f"- next_single_check: {payload['next_single_check']}",
        f"- next_discriminating_experiment: {payload['next_discriminating_experiment']}",
    ]
    if runtime_info.get("ascend_code_meanings"):
        card += ["", "#### Ascend Error Code Meanings", ""] + [
            f"- `{code}`: {meaning}" for code, meaning in runtime_info["ascend_code_meanings"].items()
        ]
    if tiny_bisection:
        card += [
            "",
            "#### Tiny vs Large Bisection",
            "",
            f"- tiny_uuid: `{tiny_bisection.get('tiny_uuid')}` -> `{tiny_bisection.get('tiny_status')}` ({tiny_bisection.get('interpretation')})",
        ]
    if sanitizer_info:
        card += [
            "",
            "#### Sanitizer Report (mssanitizer)",
            "",
            f"- available: `{sanitizer_info.get('available')}` | status: `{sanitizer_info.get('status')}` | tool: `{sanitizer_info.get('tool')}` | uuid: `{sanitizer_info.get('uuid')}`",
            f"- error_count: {sanitizer_info.get('error_count', 0)} | mem_spaces: {sanitizer_info.get('mem_spaces')} | file_lines: {sanitizer_info.get('file_lines')}",
            f"- first_error: {sanitizer_info.get('first_error') or sanitizer_info.get('reason') or ''}",
        ]
        if sanitizer_info.get("gm_resolutions"):
            card += ["", "**Resolved GM OOB / NULL Address Map:**", ""]
            for gr in (sanitizer_info.get("gm_resolutions") or [])[:5]:
                card.append(f"- `{gr.get('match_type')}`: {gr.get('hint')}")
        if sanitizer_info.get("host_workspace_hint"):
            card.append(f"- host_workspace_hint: {sanitizer_info['host_workspace_hint']}")
        if sanitizer_info.get("summary_lines"):
            card += ["", "```text", *sanitizer_info["summary_lines"][:10], "```"]
    if attr_diff.get("patterns"):
        card += ["", "#### Pass vs Fail Attribute Diff", ""] + [f"- {p}" for p in attr_diff["patterns"]]
    if failure_groups:
        card += [
            "",
            "#### Failure Groups (GROUP BY status / dtype / optional / attrs)",
            "",
            "| count | status | dtypes | optional_present | attrs | numel_range | smallest_uuid |",
            "|---:|---|---|---|---|---|---|",
        ]
        for grp in failure_groups[:8]:
            attr_short = str(grp.get("attrs") or "{}").replace("|", "/")[:80]
            card.append(
                f"| {grp['count']} | `{grp['status']}` | `{grp['dtypes']}` | "
                f"`{grp['optional_present'] or 'none'}` | `{attr_short}` | "
                f"{grp['min_numel']}..{grp['max_numel']} | `{grp['smallest_uuid']}` |"
            )
    rep = shape_evidence.get("repeatability") if isinstance(shape_evidence, dict) else None
    if isinstance(rep, dict) and (rep.get("reference") or rep.get("candidate")):
        card += ["", "#### Repeatability Probe (2x identical input)", ""]
        for role in ("reference", "candidate"):
            rinfo = rep.get(role)
            if isinstance(rinfo, dict):
                card.append(
                    f"- `{role}`: deterministic={rinfo.get('deterministic')}, "
                    f"diff_count={rinfo.get('diff_count')}/{rinfo.get('total_elements')} "
                    f"({rinfo.get('diff_ratio')}), max_abs_diff={rinfo.get('max_abs_diff')}"
                )
    if err_details:
        spatial_lines = []
        for entry in (err_details if isinstance(err_details, list) else []):
            if not isinstance(entry, dict):
                continue
            out_i = entry.get("output_index", 0)
            pat = entry.get("error_pattern") or {}
            basis = entry.get("mismatch_basis") or "tolerance"
            mr = entry.get("matched_ratio")
            req_r = entry.get("required_matched_ratio")
            cap_n = entry.get("cap_exceeded_count")
            crit_parts = []
            if mr is not None:
                crit_parts.append(f"matched_ratio={mr}" + (f" (req>={req_r})" if req_r is not None else ""))
            if cap_n is not None:
                crit_parts.append(f"cap_exceeded={cap_n}")
            crit_str = (", " + ", ".join(crit_parts)) if crit_parts else ""
            if entry.get("tolerance_mismatch_warning"):
                spatial_lines.append(
                    f"- out[{out_i}] WARNING ({basis}): probe_max_abs={entry.get('probe_max_abs')}{crit_str}, "
                    f"max_coord={entry.get('max_error_coord')} (cand={entry.get('candidate_at_max')}, ref={entry.get('reference_at_max')}), "
                    f"hotspot_count={entry.get('hotspot_count')} — {entry.get('note', '')}"
                )
            elif pat:
                spatial_lines.append(
                    f"- out[{out_i}] pattern ({basis}): mismatch={entry.get('mismatch_count')}/{entry.get('total_elements')} "
                    f"({entry.get('mismatch_ratio')}){crit_str}, probe_max_abs={entry.get('probe_max_abs')}, "
                    f"max_coord={entry.get('max_error_coord')} (cand={entry.get('candidate_at_max')}, ref={entry.get('reference_at_max')}), "
                    f"all_zero={pat.get('cand_all_zero_at_bad')}, all_nan={pat.get('cand_all_nan_at_bad')}, "
                    f"p50_rel={pat.get('p50_rel')}, p99_rel={pat.get('p99_rel')}"
                )
            cs = entry.get("cand_stats")
            rs = entry.get("ref_stats")
            if isinstance(cs, dict) and isinstance(rs, dict):
                spatial_lines.append(
                    f"- out[{out_i}] value_range: cand=[{cs.get('min')}..{cs.get('max')}] "
                    f"(zero={cs.get('zero_ratio')}, nan={cs.get('nan_count')}, inf={cs.get('inf_count')}) | "
                    f"ref=[{rs.get('min')}..{rs.get('max')}] (zero={rs.get('zero_ratio')}, nan={rs.get('nan_count')}, inf={rs.get('inf_count')})"
                )
            top_errs = entry.get("top_errors") or []
            if top_errs:
                top_str = "; ".join(
                    f"{te.get('coord')}: cand={te.get('cand')} vs ref={te.get('ref')} (abs={te.get('abs_err')}, rel={te.get('rel_err')})"
                    for te in top_errs[:5]
                )
                spatial_lines.append(f"- out[{out_i}] top_errors: {top_str}")
            for bd in entry.get("bad_dims") or []:
                tag = " TAIL_ONLY" if bd.get("tail_only") else (" HEAD_ONLY" if bd.get("head_only") else (" ALL" if bd.get("all_bad") else ""))
                spatial_lines.append(
                    f"- out[{out_i}] dim {bd.get('dim')} (size={bd.get('size')}): bad={bd.get('bad_count')}/{bd.get('size')} "
                    f"range=[{bd.get('min_idx')}..{bd.get('max_idx')}]{tag} sample={bd.get('sample_indices')}"
                )
        if spatial_lines:
            card += ["", "#### Spatial Error Distribution (bad_dims & pattern)", ""] + spatial_lines
        card += [
            "",
            "#### Tensor Error Coordinates",
            "",
            "```json",
            json.dumps(err_details, ensure_ascii=False, indent=2)[:2500],
            "```",
        ]
    input_summary = shape_evidence.get("input_summary") or failure.get("input_summary")
    if input_summary:
        in_lines = []
        for s in (input_summary if isinstance(input_summary, list) else []):
            if not isinstance(s, dict):
                continue
            flags_s = []
            if s.get("empty"):
                flags_s.append("EMPTY")
            if s.get("adjacent_equal_count"):
                flags_s.append(f"REPEATED_ADJACENT={s['adjacent_equal_count']} (possible empty group/slice)")
            if s.get("has_negative"):
                flags_s.append("HAS_NEGATIVE")
            if s.get("monotonic_non_decreasing") is False:
                flags_s.append("NON_MONOTONIC")
            flag_str = f" [{' | '.join(flags_s)}]" if flags_s else ""
            vals_preview = s.get("values") or s.get("sample_head")
            in_lines.append(
                f"- `{s.get('name')}` shape={s.get('shape')} dtype={s.get('dtype')} "
                f"min={s.get('min')} max={s.get('max')} zeros={s.get('zero_count')}{flag_str} sample={vals_preview}"
            )
        if in_lines:
            card += ["", "#### Integer / Index Input Traits", ""] + in_lines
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
        card += ["", "#### Runtime / plog Error Lines", "", "```text", *runtime_info["matched_lines"], "```"]
    if kb_hints:
        card += ["", "#### Local CANN 8.3.RC1 KB Hints", ""]
        for sym in kb_hints.get("symbols") or []:
            card += [
                f"- `{sym['kind']} {sym['name']}` (`{sym['header_path']}:{sym['line_no']}`)",
                "```cpp",
                sym["signature"][:600],
                "```",
            ]
        for doc in kb_hints.get("cards") or []:
            card += [
                f"- **{doc['title']} > {doc['section']}** (`{doc['source_path']}:{doc['line_no']}`)",
                doc["body"][:600],
            ]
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
        "sanitizer_status": sanitizer_info.get("status") if sanitizer_info else None,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
