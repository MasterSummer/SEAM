#!/usr/bin/env python3
"""Fast local iteration for an already-staged Ascend C workspace.

This reuses the official evaluator's build_tmp tree and generated eval.py, but:
  - rebuilds incrementally with cmake --build;
  - runs only selected workloads;
  - disables reference profiling / reduces iterations;
  - emits a small JSON summary instead of a full trace envelope.

It is diagnostic only. Official kernel_eval.py smoke/full remain authoritative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

TASK_FILES = ("main.py", "solution.json", "definition.json", "workload.jsonl")
DEFAULT_VENV_PYTHON = "/home/yiding/npu-kernelbench/.venv/bin/python"
PYTHON = os.environ.get(
    "FAST_PYTHON",
    DEFAULT_VENV_PYTHON if Path(DEFAULT_VENV_PYTHON).is_file() else sys.executable,
)
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import (  # noqa: E402
    install_sigterm_exit,
    is_auto_device,
    mark_card_cooldown,
    npu_lease,
    run_with_pg_timeout,
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except ValueError:
        return default


def _kb_src_path() -> str:
    root = os.environ.get("KERNELBENCH_ROOT", "").strip() or "/home/yiding/npu-kernelbench"
    return str(Path(root) / "src")

BOOTSTRAP = HERE / "fast_bootstrap.py"
PROBE = HERE / "fast_probe.py"
QUERY_KB = HERE / "query_kb.py"
SANITIZER = HERE / "run_sanitizer.py"

_BUILD_SYM_RE = re.compile(
    r"(?:(?:struct|class|enum)\s+([A-Z][A-Za-z0-9_]{2,})|"
    r"AscendC::([A-Za-z_][A-Za-z0-9_]{2,})|"
    r"call to ['‘`](?:AscendC::)?([A-Za-z_][A-Za-z0-9_]{2,})|"
    r"undeclared identifier ['‘`]([A-Za-z_][A-Za-z0-9_]{2,})|"
    r"no member named ['‘`]([A-Za-z_][A-Za-z0-9_]{2,}))"
)
_ASCEND_CODE_RE = re.compile(r"\b(5070\d{2}|5000\d{2}|1070\d{2}|1000\d{2})\b")


def _load_query_kb():
    if not QUERY_KB.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_seam_fast_query_kb", QUERY_KB)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lookup_build_kb_hints(build_output: str) -> dict:
    """Extract failing C++ symbols from build output and attach live CANN 8.3.RC1 signatures & fixes."""
    if os.environ.get("SEAM_ABLATION_NO_KB") == "1" or os.environ.get("SEAM_DISABLE_KB_HINTS") == "1":
        return {}
    raw_text = build_output or ""
    error_lines = [ln.strip() for ln in raw_text.splitlines() if "error:" in ln.lower()][:8]
    if not error_lines:
        return {}
    syms: list[str] = []
    seen: set[str] = set()
    for ln in error_lines:
        for m in _BUILD_SYM_RE.finditer(ln):
            tok = next((g for g in m.groups() if g), "")
            if tok and tok not in seen and tok not in {"std", "int", "void", "bool", "float"}:
                seen.add(tok)
                syms.append(tok)
                if len(syms) >= 4:
                    break
        if len(syms) >= 4:
            break

    pattern_fixes: list[str] = []
    low = raw_text.lower()
    if "datacopypad" in low and ("no matching function" in low or "no viable" in low or "candidate function" in low):
        pattern_fixes.append(
            "DataCopyPad CANN 8.3 overload rule: GM->UB load takes 4 args "
            "DataCopyPad(dstUb, srcGm, DataCopyExtParams, DataCopyPadExtParams); "
            "UB->GM store takes 3 args ONLY: DataCopyPad(dstGm, srcUb, DataCopyExtParams) — remove the 4th padParams arg on GM-dst stores!"
        )
    if "kfc_register_obj.h" in low or "lib/matmul/matmul_intf.h" in low:
        pattern_fixes.append(
            "Matmul header rule: replace '#include \"lib/matmul/matmul_intf.h\"' with '#include \"lib/matmul_intf.h\"' "
            "(including the internal subdir path breaks relative ../impl/kfc/kfc_register_obj.h resolution)."
        )
    if "multicorematmultiling" in low or ("matmul_tiling" in low and "not a member" in low):
        pattern_fixes.append(
            "Host Matmul tiling header rule: include BOTH '#include \"tiling/platform/platform_ascendc.h\"' and "
            "'#include \"tiling/tiling_api.h\"' in op_host/*.cpp, and run 'query_kb.py symbol MultiCoreMatmulTiling' to verify exact namespace/type."
        )

    hints: dict = {"error_excerpt": error_lines[:4]}
    if pattern_fixes:
        hints["pattern_fixes"] = pattern_fixes
    qmod = _load_query_kb()
    db = Path(os.environ.get("SEAM_ASCENDC_KB", str(qmod.DEFAULT_DB))).expanduser() if qmod else None
    matched_syms = []
    if qmod and db and db.is_file():
        for sym in syms:
            try:
                res = qmod.query_symbol(db, sym, limit=3)
            except Exception:  # noqa: BLE001
                continue
            for r in (res.get("results") or [])[:3]:
                matched_syms.append({
                    "name": r["name"],
                    "kind": r["kind"],
                    "header_path": r["header_path"],
                    "line_no": r["line_no"],
                    "signature": str(r["signature"])[:500],
                })
                if len(matched_syms) >= 5:
                    break
            if len(matched_syms) >= 5:
                break
    if matched_syms:
        hints["symbols"] = matched_syms
    if syms:
        hints["suggested_commands"] = [f"python3 {QUERY_KB} symbol {s}" for s in syms[:3]]
    return hints


def lookup_run_kb_hints(
    failures: list[dict],
    isolated_repro: dict | None,
    plog_root: Path,
    stderr_text: str,
) -> dict:
    """Attach live CANN 8.3.RC1 troubleshooting card hints on runtime/timeout/NaN failures."""
    if os.environ.get("SEAM_ABLATION_NO_KB") == "1" or os.environ.get("SEAM_DISABLE_KB_HINTS") == "1":
        return {}
    if not failures:
        return {}
    blobs = [stderr_text[:4000]]
    statuses: set[str] = set()
    has_nan = False
    for f in failures[:3]:
        st = str(f.get("status") or "")
        statuses.add(st)
        if f.get("has_nan") or f.get("has_inf"):
            has_nan = True
        blobs.append(str(f.get("log") or ""))
    if isolated_repro:
        blobs.append(str(isolated_repro.get("error") or ""))
        iso_plog = isolated_repro.get("plog_dir")
        if iso_plog and Path(iso_plog).is_dir():
            for p in sorted(Path(iso_plog).rglob("*.log"))[:4]:
                try:
                    blobs.append(p.read_text(encoding="utf-8", errors="replace")[-4000:])
                except OSError:
                    pass
    combined = "\n".join(blobs)
    codes = sorted(set(_ASCEND_CODE_RE.findall(combined)))
    q_parts = list(codes)
    if "TIMEOUT" in statuses:
        q_parts.append("507014 timeout deadlock")
    if "RUNTIME_ERROR" in statuses or "LAUNCH_ERROR" in statuses:
        q_parts.append("507015 UB out of bounds")
    if has_nan:
        q_parts.append("NaN Inf padding mask")
    if not q_parts:
        return {}

    q_str = " ".join(q_parts)
    hints: dict = {}
    if codes:
        hints["ascend_codes"] = codes
    qmod = _load_query_kb()
    db = Path(os.environ.get("SEAM_ASCENDC_KB", str(qmod.DEFAULT_DB))).expanduser() if qmod else None
    if qmod:
        try:
            err_res = qmod.query_error(db if db else qmod.DEFAULT_DB, q_str, limit=2)
            cards = [
                {
                    "title": r["title"],
                    "section": r["section"],
                    "source_path": r.get("abs_path") or r["source_path"],
                    "line_no": r["line_no"],
                    "summary": str(r["body"])[:420],
                }
                for r in (err_res.get("results") or [])[:2]
            ]
            if cards:
                hints["cards"] = cards
        except Exception:  # noqa: BLE001
            pass
    cmds = [f"python3 {QUERY_KB} error \"{codes[0] if codes else q_parts[0]}\""]
    if "TIMEOUT" in statuses:
        cmds.append(f"python3 {HERE / 'run_sanitizer.py'} --task <workspace> --uuid {failures[0].get('workload')} --tool synccheck")
    elif "RUNTIME_ERROR" in statuses or "LAUNCH_ERROR" in statuses:
        cmds.append(f"python3 {HERE / 'run_sanitizer.py'} --task <workspace> --uuid {failures[0].get('workload')} --tool memcheck")
    hints["suggested_commands"] = cmds
    return hints


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_staged(task: Path) -> Path:
    fast = task / "fast_build"
    if (fast / "kernel.so").is_file() and (fast / "sources").is_dir():
        return fast
    candidates = sorted(
        (p.parent for p in (task / "evaluations").glob("**/work/*/eval.py")),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        candidates = sorted(
            (p.parent.parent for p in (task / "build_tmp").glob("*/build/CMakeCache.txt")),
            key=lambda p: p.stat().st_mtime,
        )
    if not candidates:
        raise SystemExit(
            "no local build found; run: python fast_iter.py bootstrap --task <workspace>"
        )
    return candidates[-1]


def bootstrap(task: Path, timeout: int = 900, solution: str = "") -> dict:
    work = task / "fast_build"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    # Clear stale plogs and bisect results when bootstrapping a fresh build
    for stale in (task / "fast_eval" / "plog", task / "fast_eval" / "bisect.json"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        elif stale.is_file():
            stale.unlink(missing_ok=True)
    sol_arg = str(Path(solution).expanduser().resolve()) if solution else ""
    t_sec = max(30, int(timeout))
    cmd = [PYTHON, str(BOOTSTRAP), str(task), str(work), sol_arg, str(t_sec)]
    env = os.environ.copy()
    kb_src = _kb_src_path()
    if Path(kb_src).is_dir():
        env["PYTHONPATH"] = kb_src + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    rc, out_s, err_s, timed_out = run_with_pg_timeout(cmd, cwd=task, env=env, timeout=t_sec)
    if timed_out:
        (task / "fast_bootstrap.log").write_text(
            out_s + "\n" + err_s + f"\nbootstrap timed out after {t_sec}s\n", encoding="utf-8"
        )
        raise SystemExit(f"fast bootstrap timed out after {t_sec}s; see fast_bootstrap.log")
    (task / "fast_bootstrap.log").write_text(out_s + "\n" + err_s, encoding="utf-8")
    if rc != 0:
        raise SystemExit("fast bootstrap failed; see fast_bootstrap.log")
    return {"status": "success", "work": str(work), "log": str(task / "fast_bootstrap.log")}


def copy_source(task: Path, staged: Path) -> None:
    for name in TASK_FILES:
        src = task / name
        if src.is_file() and name != "workload.jsonl":
            shutil.copy2(src, staged / name)
    for sub in ("op_host", "op_kernel"):
        src = task / sub
        if src.is_dir():
            dst = staged / "sources" / sub
            dst.mkdir(parents=True, exist_ok=True)
            for path in src.iterdir():
                if path.is_file():
                    shutil.copy2(path, dst / path.name)
    main = task / "main.py"
    if main.is_file():
        (staged / "sources").mkdir(exist_ok=True)
        shutil.copy2(main, staged / "sources" / "main.py")


def sync_eval_dir(
    task: Path,
    staged: Path,
    selected: list[dict],
    device: int,
    eval_dir_name: str = "fast_eval",
) -> Path:
    fast = task / (eval_dir_name or "fast_eval")
    if fast.exists():
        # Preserve plog/ across runs so earlier isolated UUID plogs (e.g. before tiny bisection) are not wiped.
        for child in list(fast.iterdir()):
            if child.name == "plog":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    fast.mkdir(parents=True, exist_ok=True)
    for name in ("eval.py", "solution.json", "definition.json", "kernel.so"):
        src = staged / name
        if not src.is_file():
            src = task / name
        if src.is_file():
            shutil.copy2(src, fast / name)
    if (staged / "sources").is_dir():
        shutil.copytree(staged / "sources", fast / "sources")
    if (task / "task_card" / "validation").is_dir():
        shutil.copytree(task / "task_card" / "validation", fast / "validation")
    with (fast / "workload.jsonl").open("w", encoding="utf-8") as stream:
        for item in selected:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    config = {
        "benchmark_reference": False,
        "warmup_runs": 0,
        "iterations": 1,
        "npu_id": 0,
        "npu_ids": [0],
        "enable_anti_hack": ["ast_scan", "kernel_signature"],
    }
    (fast / "config.json").write_text(json.dumps(config) + "\n", encoding="utf-8")
    return fast


def materialize(task: Path, work: Path) -> None:
    import json as _json
    sol_src = task / "solution.json"
    solution = _json.loads(sol_src.read_text(encoding="utf-8"))
    shutil.copy2(sol_src, work / "solution.json")
    sources = work / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for entry in solution.get("sources") or []:
        path = sources / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(entry.get("content", ""), encoding="utf-8")


def _is_corrupt_cmake_build(output: str) -> bool:
    """Detect broken incremental CMake trees (missing .o.d dependency dirs, stale targets)."""
    low = (output or "").lower()
    if ".o.d" in low and any(m in low for m in ("no such file", "没有那个文件", "dependency file", "打开依赖文件")):
        return True
    if "cmakefiles/" in low and any(m in low for m in ("no such file", "没有那个文件")):
        return True
    if "no rule to make target" in low:
        return True
    return False


def maybe_run_auto_sanitizer(
    task: Path,
    uuid: str,
    device: int,
    kb_hints: dict,
    isolated_repro: dict | None,
    timeout: int = 90,
) -> dict | None:
    """Run a bounded live memcheck when auto-isolate confirms candidate 507015/GM exception."""
    if not uuid or not SANITIZER.is_file() or not isolated_repro:
        return None
    iso_stage = str(isolated_repro.get("stage") or "")
    if iso_stage in {"input_gen", "reference"}:
        return None
    codes = set(kb_hints.get("ascend_codes") or [])
    err_txt = str(isolated_repro.get("error") or "")
    if "507015" not in codes and "507015" not in err_txt and "aicore exception" not in err_txt.lower():
        return None
    out_json = task / "fast_eval" / "sanitizer.json"
    out_json.unlink(missing_ok=True)
    san_timeout = max(30, int(timeout))
    cmd = [
        sys.executable, str(SANITIZER),
        "--task", str(task),
        "--uuid", str(uuid),
        "--tool", "memcheck",
        "--device", str(device),
        "--timeout", str(san_timeout),
        "--output", str(out_json),
    ]
    try:
        # Outer budget includes -g debug rebuild headroom (+180s) and kills entire process group on timeout.
        rc, out_s, _err_s, _to = run_with_pg_timeout(cmd, cwd=task, timeout=san_timeout + 180)
        raw = out_json.read_text(encoding="utf-8") if out_json.is_file() else (out_s or "")
        data = json.loads(raw) if raw.strip() else {}
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict) or not data.get("available"):
        return None
    return {
        "status": data.get("status"),
        "tool": data.get("tool"),
        "uuid": data.get("uuid"),
        "debug_build": data.get("debug_build"),
        "error_count": data.get("error_count", 0),
        "mem_spaces": data.get("mem_spaces") or [],
        "file_lines": data.get("file_lines") or [],
        "first_error": data.get("first_error") or "",
        "gm_resolutions": (data.get("gm_resolutions") or [])[:4],
        "null_inputs": data.get("null_inputs") or [],
        "host_workspace_hint": data.get("host_workspace_hint") or "",
        "summary_lines": (data.get("summary_lines") or [])[:6],
        "report": str(out_json),
    }


def build(task: Path, staged: Path, jobs: int, timeout: int = 600) -> dict:
    # Clear stale plogs/bisect and stale kernel.so so a failed build can NEVER execute an older binary.
    for stale in (staged / "kernel.so", task / "fast_eval" / "plog", task / "fast_eval" / "bisect.json"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        elif stale.is_file():
            stale.unlink(missing_ok=True)
    build_timeout = max(30, int(timeout))
    if staged.name == "fast_build":
        materialize(task, staged)
        build_dir = staged / "build"
        if not (build_dir / "Makefile").is_file():
            started = time.time()
            try:
                bootstrap(task, timeout=build_timeout)
                return {
                    "status": "success",
                    "exit_code": 0,
                    "duration_s": round(time.time() - started, 1),
                    "log": str(task / "fast_bootstrap.log"),
                    "kernel": str(staged / "kernel.so"),
                }
            except SystemExit:
                boot_log = task / "fast_bootstrap.log"
                boot_txt = boot_log.read_text(encoding="utf-8", errors="replace") if boot_log.is_file() else ""
                res_b: dict = {
                    "status": "failed",
                    "exit_code": 1,
                    "duration_s": round(time.time() - started, 1),
                    "log": str(boot_log),
                    "kernel": None,
                }
                kb_hints = lookup_build_kb_hints(boot_txt)
                if kb_hints:
                    res_b["kb_hints"] = kb_hints
                return res_b
        started = time.time()
        rc, out_s, err_s, timed_out = run_with_pg_timeout(
            ["cmake", "--build", "build", "-j", str(jobs)],
            cwd=staged,
            timeout=build_timeout,
        )
        combined_out = (out_s or "") + ("\n" + err_s if err_s else "")
        if timed_out:
            combined_out += f"\ncmake build timed out after {build_timeout}s\n"
        log = staged / "fast-build.log"
        log.write_text(combined_out, encoding="utf-8")
        lib = build_dir / "libkernel.so"
        kernel_out = None
        if rc == 0 and lib.is_file():
            shutil.copy2(lib, staged / "kernel.so")
            kernel_out = str(staged / "kernel.so")
        ok = rc == 0 and kernel_out is not None
        if not ok and _is_corrupt_cmake_build(combined_out):
            # Auto-recover from half-written/corrupted incremental CMake trees (e.g. missing .o.d)
            try:
                bootstrap(task, timeout=build_timeout)
                if (staged / "kernel.so").is_file():
                    return {
                        "status": "success",
                        "exit_code": 0,
                        "duration_s": round(time.time() - started, 1),
                        "log": str(task / "fast_bootstrap.log"),
                        "kernel": str(staged / "kernel.so"),
                        "recovered_clean_bootstrap": True,
                    }
            except SystemExit:
                boot_log = task / "fast_bootstrap.log"
                boot_txt = boot_log.read_text(encoding="utf-8", errors="replace") if boot_log.is_file() else combined_out
                res_fail: dict = {
                    "status": "failed",
                    "exit_code": 1,
                    "duration_s": round(time.time() - started, 1),
                    "log": str(boot_log if boot_log.is_file() else log),
                    "kernel": None,
                    "recovered_clean_bootstrap": False,
                }
                kb_hints = lookup_build_kb_hints(boot_txt)
                if kb_hints:
                    res_fail["kb_hints"] = kb_hints
                return res_fail
        res: dict = {
            "status": "success" if ok else "failed",
            "exit_code": rc,
            "duration_s": round(time.time() - started, 1),
            "log": str(log),
            "kernel": kernel_out,
        }
        if not ok:
            kb_hints = lookup_build_kb_hints(combined_out)
            if kb_hints:
                res["kb_hints"] = kb_hints
        return res
    copy_source(task, staged)
    started = time.time()
    rc, out_s, err_s, timed_out = run_with_pg_timeout(
        ["cmake", "--build", "build", "-j", str(jobs)],
        cwd=staged,
        timeout=build_timeout,
    )
    combined_out = (out_s or "") + ("\n" + err_s if err_s else "")
    if timed_out:
        combined_out += f"\ncmake build timed out after {build_timeout}s\n"
    log = staged / "fast-build.log"
    log.write_text(combined_out, encoding="utf-8")
    lib = staged / "build" / "libkernel.so"
    kernel_out = None
    if rc == 0 and lib.is_file():
        shutil.copy2(lib, staged / "kernel.so")
        kernel_out = str(staged / "kernel.so")
    ok = rc == 0 and kernel_out is not None
    res = {
        "status": "success" if ok else "failed",
        "exit_code": rc,
        "duration_s": round(time.time() - started, 1),
        "log": str(log),
        "kernel": kernel_out,
    }
    if not ok:
        kb_hints = lookup_build_kb_hints(combined_out)
        if kb_hints:
            res["kb_hints"] = kb_hints
    return res


def select_suite(task: Path, all_workloads: list[dict], suite: str, limit: int, workloads: str) -> list[dict]:
    if workloads:
        wanted = [item.strip() for item in workloads.split(",") if item.strip()]
        by_uuid = {str(item.get("uuid")): item for item in all_workloads}
        return [by_uuid[uid] for uid in wanted if uid in by_uuid]
    if suite == "gate":
        req = task / "task_card" / "required_cases.csv"
        by_uuid = {str(item.get("uuid")): item for item in all_workloads}
        ordered: list[dict] = []
        if req.is_file():
            rows = []
            with req.open(newline="", encoding="utf-8") as stream:
                for idx, row in enumerate(csv.DictReader(stream)):
                    tier = int(row.get("tier") or 2)
                    rows.append((tier, idx, str(row.get("reason") or ""), str(row.get("uuid") or "")))
            rows.sort(key=lambda item: (item[0], item[1]))
            ordered_meta: list[tuple[int, str, dict]] = []
            for tier, _, reason, uid in rows:
                if uid in by_uuid:
                    ordered.append(by_uuid[uid])
                    ordered_meta.append((tier, reason, by_uuid[uid]))
        if ordered:
            if limit > 0 and len(ordered) > limit:
                # Always keep Tier 1 (first/tiny) and primary Tier 4 (reason=='largest' or first tier-4) inside bounded gate runs
                if limit >= 2:
                    anchor_idx = next(
                        (i for i, (t, r, _) in enumerate(ordered_meta) if r == "largest"),
                        next((i for i, (t, _, _) in enumerate(ordered_meta) if t >= 4), len(ordered) - 1),
                    )
                    if anchor_idx >= limit:
                        return [ordered[0]] + ordered[1 : limit - 1] + [ordered[anchor_idx]]
                return ordered[:limit]
            return ordered
        return select_suite(task, all_workloads, "matrix", limit, "")
    if suite == "auto":
        replay = task / "replay.json"
        wanted: list[str] = []
        reg_wanted: list[str] = []
        if replay.is_file():
            try:
                rdata = json.loads(replay.read_text(encoding="utf-8"))
                wanted = [str(item) for item in (rdata.get("failed_uuids") or [])]
                if os.environ.get("SEAM_ABLATION_NO_DIAG") != "1":
                    reg_wanted = [str(item) for item in (rdata.get("regression_uuids") or [])]
            except (json.JSONDecodeError, OSError):
                wanted, reg_wanted = [], []
        by_uuid = {str(item.get("uuid")): item for item in all_workloads}
        chosen: list[dict] = []
        chosen_ids: set[str] = set()
        for uid in wanted + reg_wanted:
            if uid in by_uuid and uid not in chosen_ids:
                chosen.append(by_uuid[uid])
                chosen_ids.add(uid)
        if len(chosen) >= max(1, limit):
            return chosen[:max(1, limit)]
        # fill remaining slots with ordered gate cases, then matrix representatives
        remaining = [
            item for item in select_suite(task, all_workloads, "gate", limit, "")
            if str(item.get("uuid")) not in chosen_ids
        ]
        chosen.extend(remaining)
        chosen_ids = {str(x.get("uuid")) for x in chosen}
        if len(chosen) < max(1, limit):
            more = [
                item for item in select_suite(task, all_workloads, "matrix", limit, "")
                if str(item.get("uuid")) not in chosen_ids
            ]
            chosen.extend(more)
        return chosen[:max(1, limit)]
    if suite == "first":
        return all_workloads[:max(1, limit)]
    if suite == "all":
        return all_workloads[:max(1, limit)] if limit > 0 else all_workloads
    card = task / "task_card" / "cases.csv"
    groups: dict[tuple, list[dict]] = {}
    if card.is_file():
        with card.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = (row.get("dtypes", ""), row.get("ranks", ""), row.get("tail", ""),
                       row.get("empty", ""), row.get("non_last", ""))
                groups.setdefault(key, []).append(row)
    candidates = []
    by_uuid = {str(item.get("uuid")): item for item in all_workloads}
    for rows in groups.values():
        if suite == "edge":
            edge_rows = [row for row in rows if row.get("tail") == "1" or row.get("empty") == "1" or row.get("non_last") == "1"]
            rows = edge_rows or rows
        pick = max(rows, key=lambda row: int(row.get("max_numel") or 0))
        item = by_uuid.get(str(pick.get("uuid")))
        if item is not None:
            candidates.append((int(pick.get("max_numel") or 0),
                               int(pick.get("tail") or 0) + int(pick.get("empty") or 0) + int(pick.get("non_last") or 0),
                               item))
    candidates.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    if not candidates:
        return all_workloads[:max(1, limit)]
    return [item for _, _, item in candidates[:max(1, limit)]]


def _parse_probe_output(stdout_text: str, is_fast_build: bool) -> tuple[list[dict], list[dict]]:
    traces = []
    records = []
    for line in stdout_text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if is_fast_build and "evaluation" not in item:
                traces.append({
                    "workload": {"uuid": item.get("workload")},
                    "evaluation": {
                        "status": item.get("status"),
                        "stage": item.get("stage"),
                        "correctness": {
                            "max_absolute_error": item.get("max_abs"),
                            "max_relative_error": item.get("max_rel"),
                            "has_nan": item.get("has_nan"),
                            "has_inf": item.get("has_inf"),
                        },
                        "error_details": item.get("error_details"),
                        "input_summary": item.get("input_summary"),
                        "repeatability": item.get("repeatability"),
                        "aliasing": item.get("aliasing"),
                        "ref_time_s": item.get("ref_time_s"),
                        "cand_time_s": item.get("cand_time_s"),
                        "log": item.get("error") or item.get("candidate_error") or item.get("log") or "",
                    },
                })
            else:
                traces.append(item)
            records.append(item)
    return traces, records


def _safe_dirname(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in (raw or "unknown"))
    return cleaned[:80] or "unknown"


def _run_with_pg_timeout(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: int,
) -> tuple[int, str, str, bool]:
    """Run subprocess in its own process group so timeouts & SIGTERM kill all child NPU processes cleanly."""
    return run_with_pg_timeout(cmd, cwd=cwd, env=env, timeout=timeout, capture_output=True)


def _run_isolated_one(
    fast: Path,
    item: dict,
    device: int,
    base_env: dict[str, str],
    per_case_timeout: int,
) -> tuple[list[dict], list[dict], str, str, int, Path]:
    uid = str(item.get("uuid") or "unknown")
    plog_dir = fast / "plog" / _safe_dirname(uid)
    if plog_dir.exists():
        shutil.rmtree(plog_dir)
    plog_dir.mkdir(parents=True, exist_ok=True)
    case_env = dict(base_env)
    case_env["ASCEND_LAUNCH_BLOCKING"] = "1"
    case_env["ASCEND_PROCESS_LOG_PATH"] = str(plog_dir)
    case_env["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
    case_env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"
    (fast / "workload.jsonl").write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    rc, out_s, err_s, timed_out = _run_with_pg_timeout(
        [PYTHON, str(PROBE), str(fast), str(device)],
        cwd=fast,
        env=case_env,
        timeout=per_case_timeout,
    )
    if timed_out:
        msg = f"isolated probe timed out after {per_case_timeout}s"
        t_one = [{
            "workload": {"uuid": uid},
            "evaluation": {
                "status": "TIMEOUT",
                "stage": "candidate",
                "correctness": {},
                "plog_dir": str(plog_dir),
                "log": msg,
            },
        }]
        r_one = [{
            "workload": uid,
            "status": "TIMEOUT",
            "stage": "candidate",
            "plog_dir": str(plog_dir),
            "error": msg,
        }]
        return t_one, r_one, out_s, err_s, 124, plog_dir

    t_one, r_one = _parse_probe_output(out_s, True)
    if not t_one:
        err_msg = (err_s or out_s or f"probe exited {rc}")[-500:]
        t_one = [{
            "workload": {"uuid": uid},
            "evaluation": {
                "status": "RUNTIME_ERROR",
                "stage": "candidate",
                "correctness": {},
                "log": err_msg,
            },
        }]
        r_one = [{
            "workload": uid,
            "status": "RUNTIME_ERROR",
            "stage": "candidate",
            "error": err_msg,
        }]
    for rec in r_one:
        rec["plog_dir"] = str(plog_dir)
    for tr in t_one:
        (tr.setdefault("evaluation", {}))["plog_dir"] = str(plog_dir)
    return t_one, r_one, out_s, err_s, rc, plog_dir


def run(
    task: Path,
    staged: Path,
    limit: int,
    workloads: str,
    device: int | str,
    timeout: int,
    suite: str = "first",
    isolate: bool = False,
    auto_isolate: bool = True,
    auto_sanitize: bool = True,
    eval_dir_name: str = "fast_eval",
    repeat: int = 1,
) -> dict:
    all_workloads = [
        json.loads(line) for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = select_suite(task, all_workloads, suite, limit, workloads)
    if not selected:
        raise SystemExit("no workloads selected")
    with npu_lease(device, kind="fast", owner=f"fast_iter:{task.name}") as leased_device:
        return _run_on_device(
            task=task,
            staged=staged,
            selected=selected,
            device=leased_device,
            device_was_auto=is_auto_device(device),
            timeout=timeout,
            suite=suite,
            isolate=isolate,
            auto_isolate=auto_isolate,
            auto_sanitize=auto_sanitize,
            eval_dir_name=eval_dir_name,
            repeat=repeat,
        )


def _run_on_device(
    task: Path,
    staged: Path,
    selected: list[dict],
    device: int,
    device_was_auto: bool,
    timeout: int,
    suite: str,
    isolate: bool,
    auto_isolate: bool,
    auto_sanitize: bool,
    eval_dir_name: str = "fast_eval",
    repeat: int = 1,
) -> dict:
    fast = sync_eval_dir(task, staged, selected, device, eval_dir_name=eval_dir_name)
    plog_root = fast / "plog"
    plog_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["PYTHONUNBUFFERED"] = "1"
    if int(repeat) > 1:
        env["SEAM_PROBE_REPEAT"] = str(int(repeat))
    kb_src = _kb_src_path()
    env["PYTHONPATH"] = kb_src + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    started = time.time()
    is_fast_build = staged.name == "fast_build"
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    traces: list[dict] = []
    records: list[dict] = []
    exit_code = 0
    isolated_repro: dict | None = None

    if isolate and is_fast_build:
        per_case_timeout = max(30, int(timeout))
        for item in selected:
            t_one, r_one, out_s, err_s, rc_one, _ = _run_isolated_one(fast, item, device, env, per_case_timeout)
            stdout_chunks.append(out_s)
            stderr_chunks.append(err_s)
            if rc_one != 0:
                exit_code = rc_one
            traces.extend(t_one)
            records.extend(r_one)
        # restore full selected workload.jsonl for inspection
        with (fast / "workload.jsonl").open("w", encoding="utf-8") as stream:
            for item in selected:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        batch_plog = plog_root / "batch"
        if batch_plog.exists():
            shutil.rmtree(batch_plog)
        batch_plog.mkdir(parents=True, exist_ok=True)
        batch_env = dict(env)
        batch_env["ASCEND_PROCESS_LOG_PATH"] = str(batch_plog)
        batch_env["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
        batch_env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"
        if is_fast_build:
            command = [PYTHON, str(PROBE), str(fast), str(device)]
        else:
            command = [PYTHON, "eval.py"]
        exit_code, out_s, err_s, _ = _run_with_pg_timeout(command, cwd=fast, env=batch_env, timeout=timeout)
        stdout_chunks.append(out_s)
        stderr_chunks.append(err_s)
        traces, records = _parse_probe_output(out_s, is_fast_build)

        # Auto-isolate escalation: if batch mode hit RUNTIME_ERROR / TIMEOUT / mid-run crash,
        # automatically replay ONLY the first culprit UUID in isolated blocking mode with its own plog!
        if auto_isolate and is_fast_build:
            tested_now = {str((t.get("workload") or {}).get("uuid")) for t in traces if t.get("workload")}
            missing_now = [item for item in selected if str(item.get("uuid")) not in tested_now]
            culprit_item = None
            for t in traces:
                st = str((t.get("evaluation") or {}).get("status") or "")
                if st in {"RUNTIME_ERROR", "TIMEOUT", "LAUNCH_ERROR"}:
                    uid = str((t.get("workload") or {}).get("uuid") or "")
                    culprit_item = next((w for w in selected if str(w.get("uuid")) == uid), None)
                    if culprit_item is not None:
                        break
            if culprit_item is None and missing_now:
                culprit_item = missing_now[0]
            if culprit_item is not None:
                try:
                    iso_cap = max(30, int(os.environ.get("SEAM_ISO_TIMEOUT", "120")))
                except ValueError:
                    iso_cap = 120
                iso_timeout = max(30, min(int(timeout), iso_cap))
                t_iso, r_iso, out_iso, err_iso, rc_iso, iso_plog = _run_isolated_one(
                    fast, culprit_item, device, env, iso_timeout
                )
                stdout_chunks.append("\n--- [auto-isolate repro] ---\n" + out_iso)
                stderr_chunks.append("\n--- [auto-isolate repro] ---\n" + err_iso)
                # Restore full selected workload.jsonl after single-case repro
                with (fast / "workload.jsonl").open("w", encoding="utf-8") as stream:
                    for item in selected:
                        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                iso_rec = r_iso[0] if r_iso else {}
                isolated_repro = {
                    "uuid": str(culprit_item.get("uuid")),
                    "status": iso_rec.get("status"),
                    "stage": iso_rec.get("stage"),
                    "exit_code": rc_iso,
                    "plog_dir": str(iso_plog),
                    "error": iso_rec.get("error") or iso_rec.get("candidate_error") or "",
                }
                # Backfill isolated trace if culprit crashed before printing in batch mode
                if str(culprit_item.get("uuid")) not in tested_now and t_iso:
                    traces.extend(t_iso)
                    records.extend(r_iso)
                elif t_iso:
                    # Enrich existing trace with clean isolated stage & plog_dir
                    for tr in traces:
                        if str((tr.get("workload") or {}).get("uuid")) == str(culprit_item.get("uuid")):
                            ev_d = tr.setdefault("evaluation", {})
                            if iso_rec.get("stage"):
                                ev_d["stage"] = iso_rec["stage"]
                            ev_d["plog_dir"] = str(iso_plog)
                            break

    (fast / "stdout.log").write_text("\n".join(stdout_chunks), encoding="utf-8")
    (fast / "stderr.log").write_text("\n".join(stderr_chunks), encoding="utf-8")
    statuses: dict[str, int] = {}
    max_abs = 0.0
    max_rel = 0.0
    failures = []
    for trace in traces:
        evaluation = trace.get("evaluation") or {}
        status = str(evaluation.get("status") or "UNKNOWN")
        statuses[status] = statuses.get(status, 0) + 1
        correctness = evaluation.get("correctness") or {}
        try:
            max_abs = max(max_abs, float(correctness.get("max_absolute_error") or 0))
            max_rel = max(max_rel, float(correctness.get("max_relative_error") or 0))
        except (TypeError, ValueError):
            pass
        if status != "PASSED":
            failures.append({
                "workload": (trace.get("workload") or {}).get("uuid"),
                "status": status,
                "stage": evaluation.get("stage"),
                "plog_dir": evaluation.get("plog_dir"),
                "max_abs": correctness.get("max_absolute_error"),
                "max_rel": correctness.get("max_relative_error"),
                "has_nan": correctness.get("has_nan"),
                "has_inf": correctness.get("has_inf"),
                "error_details": evaluation.get("error_details"),
                "input_summary": evaluation.get("input_summary"),
                "repeatability": evaluation.get("repeatability"),
                "aliasing": evaluation.get("aliasing"),
                "ref_time_s": evaluation.get("ref_time_s"),
                "cand_time_s": evaluation.get("cand_time_s"),
                "log": (evaluation.get("log") or "")[:300],
            })
    passed = statuses.get("PASSED", 0)
    tested_uuids = [str(item.get("workload", {}).get("uuid")) for item in traces if item.get("workload")]
    tested_set = set(tested_uuids)
    missing_uuids = [str(item.get("uuid")) for item in selected if str(item.get("uuid")) not in tested_set]
    run_status = "passed" if traces and not missing_uuids and passed == len(traces) and exit_code == 0 else "failed"
    kb_hints = lookup_run_kb_hints(failures, isolated_repro, plog_root, "\n".join(stderr_chunks)) if run_status == "failed" else {}
    try:
        auto_san_cap = max(30, int(os.environ.get("SEAM_AUTO_SAN_TIMEOUT", "90")))
    except ValueError:
        auto_san_cap = 90
    auto_sanitizer = (
        maybe_run_auto_sanitizer(
            task=task,
            uuid=str(isolated_repro.get("uuid") or ""),
            device=device,
            kb_hints=kb_hints,
            isolated_repro=isolated_repro,
            timeout=min(auto_san_cap, max(30, int(timeout))),
        )
        if (run_status == "failed" and auto_sanitize and not isolate and isolated_repro)
        else None
    )
    out_payload: dict = {
        "status": run_status,
        "candidate_id": sha256(task / "solution.json")[:16],
        "device": device,
        "duration_s": round(time.time() - started, 1),
        "suite": suite,
        "tested": len(traces),
        "passed": passed,
        "tested_uuids": tested_uuids,
        "missing_uuids": missing_uuids,
        "statuses": statuses,
        "max_abs": max_abs if max_abs else None,
        "max_rel": max_rel if max_rel else None,
        "failures": failures,
        "records": records,
        "isolated_repro": isolated_repro,
        "plog_dir": str(plog_root),
        "stdout": str(fast / "stdout.log"),
        "stderr": str(fast / "stderr.log"),
        "exit_code": exit_code,
    }
    if kb_hints:
        out_payload["kb_hints"] = kb_hints
    if auto_sanitizer:
        out_payload["auto_sanitizer"] = auto_sanitizer
    if device_was_auto and run_status == "failed":
        err_blob = ("\n".join(stderr_chunks)).lower()
        if any(m in err_blob for m in ("rtstreamsynchronizewithtimeout", "device fault", "suspect remote error")):
            mark_card_cooldown(device, seconds=120, reason="fast_iter_device_fault")
    return out_payload


def workload_size_key(item: dict) -> tuple[int, str]:
    """Deterministic problem-size proxy for sorting workloads from tiny to largest."""
    score = 1
    axes = item.get("axes")
    found = False
    if isinstance(axes, dict):
        for v in axes.values():
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                score *= v
                found = True
    if not found:
        inputs = item.get("inputs")
        total = 0
        if isinstance(inputs, dict):
            for spec in inputs.values():
                if isinstance(spec, dict):
                    shape = spec.get("shape")
                    if isinstance(shape, list) and shape:
                        p = 1
                        for d in shape:
                            if isinstance(d, int) and d > 0:
                                p *= d
                        total += p
        score = total if total > 0 else 0
    return (score, str(item.get("uuid") or ""))


def diff_workload_params(pass_item: dict, fail_item: dict) -> dict:
    """Return exact differing axes/scalar params between a passing and failing workload."""
    diff: dict[str, dict] = {}
    p_axes = pass_item.get("axes") if isinstance(pass_item.get("axes"), dict) else {}
    f_axes = fail_item.get("axes") if isinstance(fail_item.get("axes"), dict) else {}
    for k in sorted(set(p_axes) | set(f_axes)):
        if p_axes.get(k) != f_axes.get(k):
            diff[f"axis.{k}"] = {"pass": p_axes.get(k), "fail": f_axes.get(k)}
    p_in = pass_item.get("inputs") if isinstance(pass_item.get("inputs"), dict) else {}
    f_in = fail_item.get("inputs") if isinstance(fail_item.get("inputs"), dict) else {}
    for k in sorted(set(p_in) | set(f_in)):
        pv = p_in.get(k)
        fv = f_in.get(k)
        if isinstance(pv, dict) and isinstance(fv, dict):
            if pv.get("value") != fv.get("value"):
                diff[f"input.{k}.value"] = {"pass": pv.get("value"), "fail": fv.get("value")}
            if pv.get("shape") != fv.get("shape"):
                diff[f"input.{k}.shape"] = {"pass": pv.get("shape"), "fail": fv.get("shape")}
            if pv.get("dtype") != fv.get("dtype"):
                diff[f"input.{k}.dtype"] = {"pass": pv.get("dtype"), "fail": fv.get("dtype")}
        elif pv != fv:
            diff[f"input.{k}"] = {"pass": pv, "fail": fv}
    return diff


def bisect_workloads(workloads: list[dict], tester) -> dict:
    """Binary-search workloads sorted by size to pinpoint exact PASS -> FAIL boundary.

    ``tester(workload_dict)`` must return a dict with ``{"passed": bool, "status": str, ...}``.
    """
    ordered = sorted(workloads, key=workload_size_key)
    if not ordered:
        return {"status": "empty", "tested_count": 0, "steps": []}

    steps: list[dict] = []
    cache: dict[int, dict] = {}

    def probe(idx: int) -> dict:
        if idx not in cache:
            w = ordered[idx]
            res = tester(w) or {}
            entry = {
                "index": idx,
                "uuid": str(w.get("uuid") or ""),
                "size": workload_size_key(w)[0],
                "passed": bool(res.get("passed")),
                "status": str(res.get("status") or ("PASSED" if res.get("passed") else "FAILED")),
                "error": str(res.get("error") or "")[:240],
            }
            cache[idx] = entry
            steps.append(entry)
        return cache[idx]

    first_res = probe(0)
    if not first_res["passed"]:
        return {
            "status": "smallest_failed",
            "first_fail": first_res,
            "tested_count": len(steps),
            "steps": steps,
        }
    if len(ordered) == 1:
        return {
            "status": "largest_passed",
            "last_pass": first_res,
            "tested_count": len(steps),
            "steps": steps,
        }

    last_idx = len(ordered) - 1
    last_res = probe(last_idx)
    if last_res["passed"]:
        return {
            "status": "largest_passed",
            "last_pass": last_res,
            "tested_count": len(steps),
            "steps": steps,
        }

    lo, hi = 0, last_idx
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if probe(mid)["passed"]:
            lo = mid
        else:
            hi = mid

    return {
        "status": "boundary_found",
        "last_pass": cache[lo],
        "first_fail": cache[hi],
        "param_diff": diff_workload_params(ordered[lo], ordered[hi]),
        "tested_count": len(steps),
        "steps": steps,
    }


def run_bisect(task: Path, staged: Path, device: str, timeout: int) -> dict:
    """Run size-sorted binary search on workspace workloads using isolated single-case probes."""
    workloads = [
        json.loads(line)
        for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_case_t = max(30, int(timeout))
    with npu_lease(device, kind="fast", owner=f"fast_iter:bisect:{task.name}") as actual_device:
        fast = sync_eval_dir(task, staged, workloads[:1], actual_device)
        (fast / "plog").mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(actual_device)
        env["PYTHONUNBUFFERED"] = "1"
        kb_src = _kb_src_path()
        env["PYTHONPATH"] = kb_src + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        def _test_one(w: dict) -> dict:
            traces, records, _out, _err, rc, _plog = _run_isolated_one(fast, w, actual_device, env, per_case_t)
            rec = records[0] if records else {}
            st = str(rec.get("status") or ("PASSED" if rc == 0 and traces else "FAILED"))
            return {
                "passed": (st == "PASSED"),
                "status": st,
                "error": rec.get("error") or rec.get("candidate_error") or "",
            }

        result = bisect_workloads(workloads, _test_one)
        result["device"] = actual_device
        # Restore full workload list in fast_eval for inspection
        if workloads:
            with (fast / "workload.jsonl").open("w", encoding="utf-8") as stream:
                for item in workloads:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    out_path = fast / "bisect.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["artifact"] = str(out_path)
    return result


def main() -> int:
    install_sigterm_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    default_jobs = _env_int("SEAM_BUILD_JOBS", min(8, os.cpu_count() or 1))
    for name in ("build", "run", "bootstrap", "bisect"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--task", required=True)
        cmd.add_argument("--solution", default="")
        cmd.add_argument("--jobs", type=int, default=default_jobs)
        cmd.add_argument("--limit", type=int, default=2)
        cmd.add_argument("--workloads", default="")
        cmd.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
        cmd.add_argument("--timeout", type=int, default=300)
        cmd.add_argument("--feedback", default="")
        cmd.add_argument("--eval-dir", default="fast_eval", help="eval subdir under workspace (default fast_eval)")
        cmd.add_argument("--suite", choices=["auto", "gate", "first", "matrix", "edge", "all"], default="first")
        cmd.add_argument("--isolate", action="store_true", help="run each workload in an isolated blocking subprocess")
        cmd.add_argument("--no-auto-isolate", action="store_true", help="disable automatic single-case isolated repro on runtime/timeout failures")
        cmd.add_argument("--no-auto-sanitize", action="store_true", help="disable automatic live memcheck on 507015 failures")
        cmd.add_argument("--repeat", type=int, default=1, help="repeat candidate & reference N times on identical inputs to measure determinism")
    args = parser.parse_args()
    task = Path(args.task).expanduser().resolve()
    if args.command == "bootstrap":
        print(json.dumps(bootstrap(task, timeout=args.timeout, solution=args.solution), ensure_ascii=False))
        return 0
    staged = find_staged(task)
    if args.command == "build":
        build_res = build(task, staged, args.jobs, timeout=args.timeout)
        print(json.dumps(build_res, ensure_ascii=False))
        return 0 if build_res["status"] == "success" else 1
    if args.command == "bisect":
        bisect_res = run_bisect(task, staged, args.device, args.timeout)
        print(json.dumps(bisect_res, ensure_ascii=False))
        return 0 if bisect_res.get("status") == "largest_passed" else 1
    eval_dir_name = args.eval_dir or "fast_eval"
    result = run(
        task, staged, args.limit, args.workloads, args.device, args.timeout, args.suite,
        isolate=args.isolate, auto_isolate=not args.no_auto_isolate, auto_sanitize=not args.no_auto_sanitize,
        eval_dir_name=eval_dir_name, repeat=args.repeat,
    )
    res_path = task / eval_dir_name / "result.json"
    res_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.feedback:
        envelope = {
            "schema": "kernelbench.feedback.v1",
            "kind": "local_smoke",
            "candidate_id": sha256(task / "solution.json")[:16],
            "status": result["status"],
            "duration_s": result["duration_s"],
            "summary": f"local smoke {result['passed']}/{result['tested']} passed",
            "metrics": {
                "suite": result.get("suite"),
                "tested_workloads": result["tested"],
                "passed_workloads": result["passed"],
                "statuses": result["statuses"],
                "max_abs": result["max_abs"],
                "max_rel": result["max_rel"],
                "tested_uuids": result.get("tested_uuids", []),
                "missing_uuids": result.get("missing_uuids", []),
            },
            "failures": result["failures"],
            "isolated_repro": result.get("isolated_repro"),
            "artifacts": {
                "stdout": result["stdout"],
                "stderr": result["stderr"],
                "plog_dir": result["plog_dir"],
                "result": str(task / "fast_eval" / "result.json"),
            },
            "attribution": "local",
            "failure_category": "local_smoke",
        }
        feedback = Path(args.feedback).expanduser().resolve()
        feedback.parent.mkdir(parents=True, exist_ok=True)
        with feedback.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(envelope, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
