#!/usr/bin/env python3
"""Implementation review: source sync, debug leftovers, local case coverage."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

_BUILTIN_TORCH_OPS_NS = {
    "aten", "prims", "npu", "quantized", "quantized_decomposed",
    "sparse", "nested", "c10d", "profiler", "autograd", "load_library",
}


def check_python_api_policy(task: Path, solution: dict) -> tuple[list[str], list[str]]:
    """Return (critical_syntax_issues, policy_warnings) for solution Python sources before full eval."""
    sources = solution.get("sources") if isinstance(solution, dict) else None
    if not isinstance(sources, list):
        return [], []
    has_py = any(isinstance(s, dict) and isinstance(s.get("path"), str) and s["path"].endswith(".py") for s in sources)
    if not has_py:
        return [], []
    src_root = str(Path(__file__).resolve().parents[1])
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    try:
        from core.operator_constraints import preflight_operator_sources
    except Exception:  # noqa: BLE001
        return [], []
    policy_path = Path(__file__).resolve().parents[2] / "docs" / "operator_constraints.example.json"
    constraints = str(policy_path) if policy_path.is_file() else None
    res = preflight_operator_sources(task, constraints)
    crit: list[str] = []
    out: list[str] = []
    for v in res.get("violations") or []:
        api = str(v.get("api") or "")
        if api == "<parse>":
            crit.append(f"Python syntax error in {v.get('file', '?')}: {v.get('error', 'SyntaxError')}")
            continue
        if api == "<source-path>":
            crit.append(f"unsafe solution source path: {v.get('file', '?')}")
            continue
        if api.startswith("<"):
            continue
        # Tolerate user-defined TORCH_LIBRARY custom op namespaces (e.g. torch.ops.my_op.run)
        if api.startswith("torch.ops."):
            parts = api.split(".")
            ns = parts[2] if len(parts) > 2 else ""
            if ns and ns not in _BUILTIN_TORCH_OPS_NS:
                continue
        loc = f"{v.get('file', '?')}:{v.get('line', '?')}"
        out.append(
            f"unauthorized torch/torch_npu API in {loc}: `{api}` "
            "(move math into Ascend C op_kernel or official ast_scan will reject it)"
        )
    return crit, out


def check_inplace_input_mutation(task: Path, solution: dict) -> list[str]:
    """Detect in-place writes into `run(...)` input parameters in Python sources.

    Mutating a shared input buffer (e.g. `output_buffer[:n] = out` or `out.copy_(res)`)
    can overwrite the evaluator's reference tensor and produce a false-pass aliasing artifact.
    """
    sources = solution.get("sources") if isinstance(solution, dict) else None
    py_entries: list[tuple[str, str]] = []
    if isinstance(sources, list):
        for s in sources:
            if isinstance(s, dict) and isinstance(s.get("path"), str) and s["path"].endswith(".py"):
                py_entries.append((s["path"], str(s.get("content") or "")))
    if not py_entries:
        main_py = task / "main.py"
        if main_py.is_file():
            py_entries.append(("main.py", main_py.read_text(encoding="utf-8", errors="replace")))

    def _root_name(node: ast.AST) -> str | None:
        cur = node
        while isinstance(cur, (ast.Subscript, ast.Attribute)):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    entry_sym = "run"
    if isinstance(solution, dict):
        ep = str((solution.get("spec") or {}).get("entry_point") or solution.get("entry_point") or "")
        if "::" in ep:
            entry_sym = ep.split("::", 1)[1].strip() or "run"

    warnings: list[str] = []
    for rel_path, content in py_entries:
        try:
            tree = ast.parse(content, filename=rel_path)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name not in {entry_sym, "run"}:
                continue
            params = {
                a.arg for a in (list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs))
            }
            if node.args.vararg:
                params.add(node.args.vararg.arg)
            if not params:
                continue
            seen_hits: set[tuple[str, int]] = set()
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Assign, ast.AugAssign)):
                    targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Subscript):
                            rname = _root_name(tgt)
                            if rname in params:
                                key = (rname, getattr(sub, "lineno", 0))
                                if key not in seen_hits:
                                    seen_hits.add(key)
                                    warnings.append(
                                        f"in-place write into input parameter `{rname}` in {rel_path}:{key[1]}: "
                                        "mutating an input buffer can overwrite the evaluator's shared reference tensor "
                                        "and create a false-pass aliasing artifact (allocate and return a fresh output tensor)"
                                    )
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    if attr.endswith("_") and not attr.startswith("__"):
                        rname = _root_name(sub.func.value)
                        if rname in params:
                            key = (rname, getattr(sub, "lineno", 0))
                            if key not in seen_hits:
                                seen_hits.add(key)
                                warnings.append(
                                    f"in-place method `.{attr}()` on input parameter `{rname}` in {rel_path}:{key[1]}: "
                                    "mutating an input buffer can overwrite the evaluator's shared reference tensor "
                                    "and create a false-pass aliasing artifact (allocate and return a fresh output tensor)"
                                )
    return warnings


def sha256_prefix(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_feedback_entries(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return entries


def static_boundary_warnings(task: Path) -> list[str]:
    warnings: list[str] = []
    profile_path = task / "task_card" / "boundary_profile.json"
    profile = {}
    if profile_path.is_file():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            profile = {}

    def _iter_cpp_headers(directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        files = []
        for pat in ("*.cpp", "*.h", "*.hpp"):
            files.extend(directory.glob(pat))
        return sorted(set(files))

    kernel_texts = []
    has_fp32 = "float32" in set(profile.get("dtypes") or [])
    for path in _iter_cpp_headers(task / "op_kernel"):
        text = path.read_text(errors="replace")
        kernel_texts.append((path.name, text))
        # High-risk deadlock pattern: FetchEventID inside loop without ReleaseEventID
        if re.search(r"\b(?:for|while)\s*\([^)]*\)[^{]*\{[^}]*FetchEventID", text, re.S) and "ReleaseEventID" not in text:
            warnings.append(f"potential EventID leak in loop without ReleaseEventID: {path.name}")
        # High-risk deadlock pattern: SyncAll inside GetBlockIdx conditional
        if re.search(r"if\s*\([^)]*GetBlockIdx[^)]*\)[^{]*\{[^}]*SyncAll", text, re.S):
            warnings.append(f"potential cross-core deadlock (SyncAll inside GetBlockIdx branch): {path.name}")
        # High-risk numeric trap: templated Cast(..., CAST_RINT) on float->float rounds to integers!
        if (
            re.search(r"\btemplate\s*<", text)
            and "CAST_RINT" in text
            and "is_same" not in text
            and (has_fp32 or not profile)
        ):
            warnings.append(
                f"templated Cast(..., CAST_RINT) without std::is_same guard in {path.name}: "
                "on float->float, CAST_RINT rounds values to integers instead of copying"
            )

    all_cpp = "\n".join(text for _, text in kernel_texts)
    for path in _iter_cpp_headers(task / "op_host"):
        htext = path.read_text(errors="replace")
        all_cpp += "\n" + htext
        # High-risk silent failure trap: discarding aclrtSynchronizeStream return code
        if re.search(r"^\s*(?:\(void\)\s*)?aclrtSynchronizeStream\s*\(", htext, re.M):
            warnings.append(
                f"unchecked aclrtSynchronizeStream return value in {path.name}: "
                "check aclError == ACL_SUCCESS so async kernel/launch failures are not silently swallowed"
            )

    if profile.get("has_tail") and kernel_texts:
        if "DataCopy(" in all_cpp and "DataCopyPad" not in all_cpp:
            warnings.append("task has non-32B tail cases but kernel uses DataCopy without DataCopyPad")
    if profile.get("int32_risk") and all_cpp:
        if "int64_t" not in all_cpp and "uint64_t" not in all_cpp and "long long" not in all_cpp:
            warnings.append(
                f"task has int32 overflow risk (max_numel={profile.get('max_numel')}) but sources lack int64_t"
            )
    return warnings


def has_recorded_kb_lookup(task: Path) -> bool:
    """Return True if research.md (or notes.md) records at least one concrete KB/API lookup."""
    research = task / "research.md"
    if research.is_file():
        for raw_line in research.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("Record ") or line.startswith("and experiments"):
                continue
            if line.startswith("| Question |") or line.startswith("|---"):
                continue
            if len(line) >= 8:
                return True
    notes = task / "notes.md"
    if notes.is_file():
        txt = notes.read_text(encoding="utf-8", errors="replace")
        if any(tok in txt for tok in ("query_kb.py", "kb_context.md", "raw_examples/", "raw_docs/", "cards/0")):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--benchmark", default=os.environ.get("SEAM_BENCHMARK", "npu_kernelbench"))
    parser.add_argument("--track", default=os.environ.get("SEAM_TRACK", "ascendc"))
    args = parser.parse_args()
    task = Path(args.task).resolve()
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from bench_adapters.base import normalize_benchmark_name
    from tracks import get_track, normalize_track_name

    benchmark = normalize_benchmark_name(args.benchmark)
    track = normalize_track_name(args.track)
    critical, warnings = [], []
    solution_path = task / "solution.json"
    candidate_id = sha256_prefix(solution_path)
    solution: dict = {}

    if benchmark == "npu_kernelbench" and track == "ascendc":
        if not solution_path.is_file():
            critical.append("solution.json missing")
            solution = {}
        else:
            try:
                parsed_sol = json.loads(solution_path.read_text(encoding="utf-8", errors="replace"))
                solution = parsed_sol if isinstance(parsed_sol, dict) else {}
                if not isinstance(parsed_sol, dict):
                    critical.append("solution.json is not a JSON object")
            except (json.JSONDecodeError, OSError) as exc:
                critical.append(f"solution.json invalid JSON: {exc}")
                solution = {}

        # 1. solution sources vs workspace files
        for entry in solution.get("sources") or []:
            path = task / entry.get("path", "")
            content = entry.get("content", "")
            if not path.is_file():
                critical.append(f"source missing: {entry.get('path')}")
            elif path.read_text(errors="replace") != content:
                critical.append(f"source drifted from solution.json: {entry.get('path')}")

        # 2. debug/probe/TODO kernels
        kernel_dir = task / "op_kernel"
        if kernel_dir.is_dir():
            cpp_files = list(kernel_dir.glob("*.cpp"))
            for path in cpp_files:
                text = path.read_text(errors="replace")
                if "probe" in path.name.lower():
                    critical.append(f"probe named as final kernel: {path.name}")
                if "TODO" in text:
                    critical.append(f"TODO left in kernel: {path.name}")
                if "debug build" in text.lower():
                    critical.append(f"debug build submitted as final kernel: {path.name}")
                elif "DEBUG" in text:
                    warnings.append(f"debug marker in kernel: {path.name}")
            if not cpp_files or not any("TODO" not in p.read_text(errors="replace") for p in cpp_files):
                critical.append("op_kernel contains only TODO/empty sources")

        # 3. general static Ascend C boundary/sync checks, Python API policy & input-aliasing guard
        warnings.extend(static_boundary_warnings(task))
        api_crit, api_warn = check_python_api_policy(task, solution)
        critical.extend(api_crit)
        warnings.extend(api_warn)
        warnings.extend(check_inplace_input_mutation(task, solution))
    else:
        track_spec = get_track(track)
        audit = track_spec.static_audit(task, benchmark=benchmark)
        critical.extend(audit.critical)
        warnings.extend(audit.warnings)
        if track == "ascendc":
            warnings.extend(static_boundary_warnings(task))
        warnings.extend(check_inplace_input_mutation(task, solution))

    # 4. local smoke / full result and cumulative required case coverage for current candidate
    if benchmark == "cann_bench" and not candidate_id:
        try:
            from bench_adapters.cann_bench import _candidate_fingerprint
            candidate_id = _candidate_fingerprint(task, track)
        except Exception:  # noqa: BLE001
            pass

    def _collect_ids(mapping: dict) -> list[str]:
        raw = mapping.get("tested_uuids") or mapping.get("tested_case_ids") or []
        return [str(u) for u in raw if u is not None and str(u).strip()]

    local = {}
    result_path = task / "fast_eval" / "result.json"
    if result_path.is_file():
        try:
            parsed_local = json.loads(result_path.read_text(encoding="utf-8", errors="replace"))
            local = parsed_local if isinstance(parsed_local, dict) else {}
        except (json.JSONDecodeError, OSError):
            warnings.append("fast_eval/result.json is malformed JSON")
            local = {}
        local_cid = str(local.get("candidate_id") or "")
        if local and candidate_id and local_cid and local_cid != candidate_id:
            warnings.append("fast_eval/result.json belongs to an older candidate_id (re-run fast check)")
            local = {}
        elif local and local.get("status") != "passed":
            warnings.append("latest local smoke did not pass")

    full_res = {}
    full_path = task / "evaluations" / "result.json"
    if full_path.is_file():
        try:
            parsed_full = json.loads(full_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(parsed_full, dict):
                full_cid = str(parsed_full.get("candidate_id") or "")
                if not (candidate_id and full_cid and full_cid != candidate_id):
                    full_res = parsed_full
        except (json.JSONDecodeError, OSError):
            full_res = {}

    if not result_path.is_file() and not full_res:
        warnings.append("no fast_eval/result.json")

    tested = set(_collect_ids(local)) | set(_collect_ids(full_res))
    for fb_name in ("feedback.jsonl", "final-feedback.jsonl"):
        for entry in load_feedback_entries(task / fb_name):
            if entry.get("kind") not in {"local_smoke", "full"}:
                continue
            entry_cid = str(entry.get("candidate_id") or "")
            if candidate_id and entry_cid and entry_cid != candidate_id:
                continue
            metrics = entry.get("metrics") or {}
            for uid in _collect_ids(metrics):
                tested.add(uid)

    def _is_tested(uid: str) -> bool:
        if uid in tested:
            return True
        # Match numeric case_id against suffixed forms like "exp_1" or "case_1"
        if uid.isdigit():
            for t in tested:
                if t == uid or t.endswith(f"_{uid}") or t.endswith(f"-{uid}"):
                    return True
        return False

    required_path = task / "task_card" / "required_cases.csv"
    missing_required = []
    if required_path.is_file():
        with required_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                uuid = row.get("uuid")
                if uuid and not _is_tested(str(uuid)):
                    missing_required.append({"uuid": uuid, "reason": row.get("reason"), "tier": row.get("tier")})
        if missing_required:
            warnings.append(f"required local cases not tested: {len(missing_required)}")
    else:
        warnings.append("task_card/required_cases.csv missing")

    # 5. KB lookup discipline check (non-blocking warning so agent logs query_kb findings)
    kb_lookup_recorded = has_recorded_kb_lookup(task)
    if not kb_lookup_recorded and os.environ.get("SEAM_ABLATION_NO_KB") != "1":
        warnings.append(
            "no KB/API lookup recorded in research.md or notes.md "
            "(read task_card/kb_context.md and run query_kb.py example/symbol before finalizing)"
        )

    status = "fail" if critical else ("warn" if warnings else "pass")
    report = {
        "status": status,
        "benchmark": benchmark,
        "track": track,
        "candidate_id": candidate_id,
        "critical": critical,
        "warnings": warnings,
        "kb_lookup_recorded": kb_lookup_recorded,
        "local_smoke": local.get("status"),
        "tested_uuids": sorted(tested),
        "missing_required": missing_required,
    }
    output = Path(args.output).resolve() if args.output else task / "review.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if status != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
