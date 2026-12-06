#!/usr/bin/env python3
"""Run Ascend mssanitizer (memcheck / synccheck / racecheck) on a single failing workload.

Auto-detects mssanitizer in PATH or standard CANN toolkit paths and sources
/usr/local/Ascend/ascend-toolkit/set_env.sh when present (systemd-safe).
Writes a compact structured report to analysis/sanitizer.json (or --output).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import (  # noqa: E402
    install_sigterm_exit,
    kill_process_group,
    npu_lease,
    run_with_pg_timeout,
)

PROBE = HERE / "fast_probe.py"
DEFAULT_VENV_PYTHON = "/home/yiding/npu-kernelbench/.venv/bin/python"
PYTHON = os.environ.get(
    "FAST_PYTHON",
    DEFAULT_VENV_PYTHON if Path(DEFAULT_VENV_PYTHON).is_file() else sys.executable,
)
DEFAULT_SET_ENV = "/usr/local/Ascend/ascend-toolkit/set_env.sh"

FILE_LINE_RE = re.compile(r"(?P<loc>[^\s:(]+\.(?:cpp|cc|cxx|h|hpp):\d+)")
SUMMARY_ERR_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error", re.IGNORECASE)
MEM_SPACE_RE = re.compile(r"\b(GM|UB|L1|L0A|L0B|L0C|BT|FB)\b")
ERROR_HEADER_RE = re.compile(
    r"(?:^=+\s*ERROR\b|illegal\s+(?:read|write)|out\s+of\s+bounds|unaligned|uninitialized|"
    r"race\s+detected|sync(?:check)?\s+error|unmatched\s+(?:set|wait)flag|invalid\s+address|"
    r"memcheck\s+error|deadlock)",
    re.IGNORECASE,
)
GM_EVENT_RE = re.compile(
    r"(?P<kind>illegal\s+(?:read|write)|out\s+of\s+bounds)"
    r"(?:\s+of\s+size\s+(?P<size>\d+))?"
    r".*?at\s+(?P<addr>0x[0-9a-fA-F]+)\s+on\s+(?P<space>GM|UB|L1|L0A|L0B|L0C)"
    r"(?:.*?(?:in|kernel)\s+(?P<kernel>[A-Za-z0-9_.-]+))?",
    re.IGNORECASE | re.DOTALL,
)


def find_mssanitizer() -> tuple[str | None, str | None]:
    """Return (mssanitizer_bin, set_env_script) if available."""
    set_env = os.environ.get("ASCEND_SET_ENV", DEFAULT_SET_ENV)
    set_env_path = set_env if Path(set_env).is_file() else None

    found = shutil.which("mssanitizer")
    if found:
        return found, set_env_path

    candidates: list[Path] = []
    for env_var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        base = os.environ.get(env_var, "")
        if base:
            candidates.append(Path(base) / "bin" / "mssanitizer")
            candidates.append(Path(base) / "tools" / "mssanitizer" / "bin" / "mssanitizer")
    candidates += [
        Path("/usr/local/Ascend/ascend-toolkit/latest/bin/mssanitizer"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/tools/mssanitizer/bin/mssanitizer"),
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path), set_env_path
    return None, set_env_path


def parse_sanitizer_output(text: str, tool: str) -> dict:
    """Extract structured findings (error count, first error, file:line, memory space, excerpt)."""
    lines = text.splitlines()
    error_lines: list[str] = []
    file_lines: list[str] = []
    mem_spaces: list[str] = []
    summary_count: int | None = None

    for idx, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        m_sum = SUMMARY_ERR_RE.search(line)
        if m_sum:
            summary_count = int(m_sum.group(1))
        if ERROR_HEADER_RE.search(line):
            # Capture the error header plus up to 2 immediate detail lines
            for j in range(idx, min(len(lines), idx + 3)):
                snippet = lines[j].strip()[:260]
                if snippet and snippet not in error_lines:
                    error_lines.append(snippet)
        for m_loc in FILE_LINE_RE.finditer(line):
            loc = m_loc.group("loc")
            if loc not in file_lines:
                file_lines.append(loc)
        if ERROR_HEADER_RE.search(line) or "======" in line:
            for m_sp in MEM_SPACE_RE.finditer(line):
                sp = m_sp.group(1)
                if sp not in mem_spaces:
                    mem_spaces.append(sp)

    header_hits = sum(1 for l in lines if ERROR_HEADER_RE.search(l))
    error_count = summary_count if summary_count is not None else header_hits
    first_error = error_lines[0] if error_lines else ""
    low_all = text.lower()
    instrumented_warning = ""
    if error_count == 0 and any(
        hint in low_all
        for hint in ("not instrumented", "no sanitizer", "without sanitizer", "cce-enable-sanitizer")
    ):
        instrumented_warning = "kernel binary may not be compiled with -g --cce-enable-sanitizer; 0 errors is not conclusive"

    return {
        "tool": tool,
        "error_count": error_count,
        "first_error": first_error,
        "file_lines": file_lines[:8],
        "mem_spaces": mem_spaces[:6],
        "summary_lines": error_lines[:15],
        "instrumented_warning": instrumented_warning,
    }


def _check_host_workspace(task: Path | None) -> str:
    if task is None:
        return ""
    host_dir = task / "op_host"
    if not host_dir.is_dir():
        return ""
    host_txt = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(host_dir.glob("*.cpp"))
    )
    if not host_txt.strip():
        return ""
    has_ws = any(tok in host_txt for tok in ("GetWorkspaceSizes", "currentWorkspace", "SetWorkspaceSize"))
    has_sys_ws = any(tok in host_txt for tok in ("GetLibApiWorkSpaceSize", "sysWorkspace", "16 * 1024 * 1024", "16777216"))
    if not has_ws:
        return "op_host does not allocate workspace (GetWorkspaceSizes/currentWorkspace missing -> GM_ADDR workspace may be nullptr 0x0!)"
    if not has_sys_ws:
        return "op_host allocates workspace but may be missing framework sysWorkspaceSize (e.g. 16MB for Cube/Matmul/high-level APIs)"
    return ""


def resolve_gm_addresses(raw_text: str, gm_map: dict, task: Path | None = None) -> dict:
    """Map raw mssanitizer `at 0x... on GM` addresses back to exact input/output tensors or NULL pointers."""
    entries = list(gm_map.get("entries") or []) if isinstance(gm_map, dict) else []
    tensors = [e for e in entries if isinstance(e, dict) and not e.get("is_none") and int(e.get("data_ptr") or 0) > 0]
    null_inputs = [str(e.get("name")) for e in entries if isinstance(e, dict) and e.get("role") == "input" and e.get("is_none")]
    null_outputs = [str(e.get("name")) for e in entries if isinstance(e, dict) and e.get("role") == "output" and e.get("is_none")]
    host_ws_hint = _check_host_workspace(task)

    # Split mssanitizer output into compact event windows so multi-line messages ("of size 184\nat 0x...") match cleanly
    lines = raw_text.splitlines()
    windows: list[str] = []
    for idx, ln in enumerate(lines):
        if ERROR_HEADER_RE.search(ln):
            windows.append(" ".join(lines[idx : min(len(lines), idx + 4)]))
    if not windows:
        windows = [raw_text[:20000]]

    seen_keys: set[tuple] = set()
    resolutions: list[dict] = []
    for win in windows:
        for m in GM_EVENT_RE.finditer(win):
            space = (m.group("space") or "").upper()
            if space != "GM":
                continue
            addr_hex = m.group("addr")
            try:
                addr = int(addr_hex, 16)
            except ValueError:
                continue
            size = int(m.group("size")) if m.group("size") else 0
            kind = " ".join((m.group("kind") or "").lower().split())
            kernel = (m.group("kernel") or "").strip()
            key = (addr, size, kind)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            rec: dict = {
                "address": hex(addr),
                "size": size,
                "kind": kind,
                "kernel": kernel,
            }
            if addr < 0x10000:
                rec["match_type"] = "null_pointer"
                parts = [f"NULL/near-NULL GM access at {hex(addr)} (size={size})"]
                if null_inputs:
                    parts.append(f"None optional inputs={null_inputs}")
                if null_outputs:
                    parts.append(f"None optional outputs={null_outputs}")
                if host_ws_hint:
                    parts.append(host_ws_hint)
                else:
                    parts.append("check nullptr guard on optional GM_ADDR args and op_host currentWorkspace[0] (sysWorkspace + userWorkspace)")
                rec["hint"] = "; ".join(parts)
            else:
                best: dict | None = None
                # 1. Exact overlap / tail overflow inside a tensor
                for t in tensors:
                    start = int(t["data_ptr"])
                    end = int(t["end_ptr"])
                    if start <= addr < end:
                        overflow = max(0, (addr + size) - end)
                        best = {
                            "match_type": "tail_overflow" if overflow > 0 else "inside_tensor",
                            "tensor": f"{t['role']}:{t['name']}",
                            "shape": t.get("shape"),
                            "dtype": t.get("dtype"),
                            "nbytes": t.get("nbytes"),
                            "byte_offset": addr - start,
                            "overflow_bytes": overflow,
                            "hint": (
                                f"{hex(addr)} (size={size}) starts inside {t['role']} `{t['name']}` "
                                f"(shape={t.get('shape')}, dtype={t.get('dtype')}, nbytes={t.get('nbytes')}) "
                                f"at +{addr - start}B"
                                + (f" and overflows end by {overflow}B" if overflow > 0 else "")
                            ),
                        }
                        break
                # 2. Immediately past end of a tensor (classic OOB write!)
                if best is None:
                    past_candidates = []
                    for t in tensors:
                        end = int(t["end_ptr"])
                        delta = addr - end
                        if 0 <= delta <= 64 * 1024 * 1024:
                            past_candidates.append((delta, t))
                    if past_candidates:
                        delta, t = min(past_candidates, key=lambda x: x[0])
                        best = {
                            "match_type": "past_end",
                            "tensor": f"{t['role']}:{t['name']}",
                            "shape": t.get("shape"),
                            "dtype": t.get("dtype"),
                            "nbytes": t.get("nbytes"),
                            "bytes_past_end": delta,
                            "hint": (
                                f"{hex(addr)} (size={size}) is +{delta}B PAST END of {t['role']} `{t['name']}` "
                                f"(shape={t.get('shape')}, dtype={t.get('dtype')}, nbytes={t.get('nbytes')}, end={t.get('end_ptr_hex')})"
                            ),
                        }
                # 3. Immediately before start of a tensor (negative offset / underflow)
                if best is None:
                    pre_candidates = []
                    for t in tensors:
                        start = int(t["data_ptr"])
                        delta = start - addr
                        if 0 < delta <= 64 * 1024 * 1024:
                            pre_candidates.append((delta, t))
                    if pre_candidates:
                        delta, t = min(pre_candidates, key=lambda x: x[0])
                        best = {
                            "match_type": "before_start",
                            "tensor": f"{t['role']}:{t['name']}",
                            "shape": t.get("shape"),
                            "dtype": t.get("dtype"),
                            "nbytes": t.get("nbytes"),
                            "bytes_before_start": delta,
                            "hint": (
                                f"{hex(addr)} (size={size}) is -{delta}B BEFORE START of {t['role']} `{t['name']}` "
                                f"(start={t.get('data_ptr_hex')})"
                            ),
                        }
                if best is not None:
                    rec.update(best)
                else:
                    rec["match_type"] = "unmapped_gm"
                    rec["hint"] = (
                        f"{hex(addr)} (size={size}) did not match input/output tensors (likely workspace or internal temp buffer; "
                        f"check workspace size & offsets)"
                    )
            resolutions.append(rec)
            if len(resolutions) >= 8:
                break
        if len(resolutions) >= 8:
            break

    return {
        "gm_resolutions": resolutions,
        "null_inputs": null_inputs,
        "null_outputs": null_outputs,
        "host_workspace_hint": host_ws_hint,
    }


def patch_cmake_for_debug(cmake_text: str) -> str:
    """Inject -g debug symbols into a copied CMakeLists.txt for mssanitizer file:line resolution."""
    out = cmake_text
    if "add_compile_options(-g)" not in out:
        lines = out.splitlines()
        patched: list[str] = []
        inserted = False
        for ln in lines:
            patched.append(ln)
            if not inserted and ln.strip().lower().startswith("project("):
                patched.append("add_compile_options(-g)")
                inserted = True
        if not inserted:
            patched.insert(0, "add_compile_options(-g)")
        out = "\n".join(patched) + "\n"

    # Always ensure ascendc_compile_options(...) has -g (handles multiline & trailing comments safely)
    def _add_g_ascendc(m: re.Match) -> str:
        body = m.group(1)
        if re.search(r"(?:^|\s)-g(?:\s|$)", body):
            return m.group(0)
        sep = "\n  " if ("\n" in body or "#" in body) else " "
        return f"ascendc_compile_options({body}{sep}-g)"

    out = re.sub(r"ascendc_compile_options\(([^)]*)\)", _add_g_ascendc, out)
    return out


def _hash_sources_dir(sources_dir: Path) -> str:
    h = hashlib.sha256()
    if not sources_dir.is_dir():
        return ""
    for p in sorted(p for p in sources_dir.rglob("*") if p.is_file()):
        h.update(str(p.relative_to(sources_dir)).encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def _try_build_debug_kernel(task: Path, san_dir: Path, timeout: int = 120) -> tuple[bool, str]:
    """Best-effort cached -g rebuild in fast_build_san/ so mssanitizer can emit op_kernel file:line."""
    staged = task / "fast_build"
    cmake_src = staged / "CMakeLists.txt"
    if not cmake_src.is_file() or not (staged / "sources").is_dir():
        return False, "no_cmakelists"

    # Hash the ACTUAL staged sources being compiled (not task/solution.json which may differ on best/ fallback)
    sol_hash = _hash_sources_dir(staged / "sources")
    dbg_dir = task / "fast_build_san"
    stamp = dbg_dir / ".sol_hash"
    cached_so = dbg_dir / "kernel.so"
    if sol_hash and stamp.is_file() and cached_so.is_file() and stamp.read_text(encoding="utf-8").strip() == sol_hash:
        shutil.copy2(cached_so, san_dir / "kernel.so")
        return True, "cached_debug_so"

    try:
        if dbg_dir.exists():
            shutil.rmtree(dbg_dir)
        dbg_dir.mkdir(parents=True)
        for child in staged.iterdir():
            if child.name in ("build", "kernel.so", "fast-build.log"):
                continue
            dst = dbg_dir / child.name
            if child.is_dir():
                shutil.copytree(child, dst)
            else:
                shutil.copy2(child, dst)
        patched_cmake = patch_cmake_for_debug(cmake_src.read_text(encoding="utf-8", errors="replace"))
        (dbg_dir / "CMakeLists.txt").write_text(patched_cmake, encoding="utf-8")

        rc1, _, _, _ = run_with_pg_timeout(
            ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=RelWithDebInfo"],
            cwd=dbg_dir,
            timeout=min(60, timeout),
        )
        if rc1 != 0:
            return False, "cmake_configure_failed"
        rc2, _, _, _ = run_with_pg_timeout(
            ["cmake", "--build", "build", "-j", "4"],
            cwd=dbg_dir,
            timeout=timeout,
        )
        lib = dbg_dir / "build" / "libkernel.so"
        if rc2 == 0 and lib.is_file():
            shutil.copy2(lib, cached_so)
            if sol_hash:
                stamp.write_text(sol_hash + "\n", encoding="utf-8")
            shutil.copy2(cached_so, san_dir / "kernel.so")
            return True, "built_debug_so"
        return False, "cmake_build_failed"
    except Exception as exc:  # noqa: BLE001
        return False, f"debug_build_error:{type(exc).__name__}"


def _stage_sanitizer_dir(task: Path, uuid: str) -> tuple[Path | None, str]:
    staged = task / "fast_build"
    if not ((staged / "kernel.so").is_file() and (staged / "sources").is_dir()):
        return None, "fast_build/kernel.so missing; run fast_iter.py bootstrap first"

    all_workloads = [
        json.loads(line)
        for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chosen = next((w for w in all_workloads if str(w.get("uuid")) == uuid), None)
    if chosen is None:
        return None, f"workload uuid not found: {uuid}"

    san_dir = task / "fast_eval_sanitizer"
    if san_dir.exists():
        shutil.rmtree(san_dir)
    san_dir.mkdir(parents=True)
    for name in ("solution.json", "definition.json", "kernel.so"):
        src = staged / name
        if not src.is_file():
            src = task / name
        if src.is_file():
            shutil.copy2(src, san_dir / name)
    shutil.copytree(staged / "sources", san_dir / "sources")
    if (task / "task_card" / "validation").is_dir():
        shutil.copytree(task / "task_card" / "validation", san_dir / "validation")
    (san_dir / "workload.jsonl").write_text(json.dumps(chosen, ensure_ascii=False) + "\n", encoding="utf-8")
    return san_dir, ""


def run_sanitizer(
    task: Path,
    uuid: str,
    tool: str = "memcheck",
    device: int | str = 0,
    timeout: int = 180,
    kernelbench_root: str = "/home/yiding/npu-kernelbench",
    debug_build: bool = True,
) -> dict:
    ms_bin, set_env = find_mssanitizer()
    if not ms_bin:
        return {
            "available": False,
            "status": "unavailable",
            "tool": tool,
            "uuid": uuid,
            "reason": "mssanitizer not found in PATH or /usr/local/Ascend/ascend-toolkit/latest/bin",
            "error_count": 0,
            "first_error": "",
            "file_lines": [],
            "mem_spaces": [],
            "summary_lines": [],
        }

    san_dir, err = _stage_sanitizer_dir(task, uuid)
    if san_dir is None:
        return {
            "available": True,
            "status": "skipped",
            "tool": tool,
            "uuid": uuid,
            "reason": err,
            "error_count": 0,
            "first_error": "",
            "file_lines": [],
            "mem_spaces": [],
            "summary_lines": [],
        }

    debug_status = "skipped"
    if debug_build:
        _, debug_status = _try_build_debug_kernel(task, san_dir, timeout=min(120, max(45, int(timeout))))

    plog_dir = san_dir / "plog"
    plog_dir.mkdir(parents=True, exist_ok=True)
    gm_map_path = san_dir / "gm_map.json"
    analysis_dir = task / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    raw_log = analysis_dir / f"sanitizer_{tool}.log"
    started = time.time()
    timed_out = False
    rc = 0
    leased_device = 0
    with npu_lease(device, kind="fast", owner=f"sanitizer:{tool}:{task.name}") as actual_device:
        leased_device = actual_device
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(actual_device)
        env["ASCEND_LAUNCH_BLOCKING"] = "1"
        env["ASCEND_PROCESS_LOG_PATH"] = str(plog_dir)
        env["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
        env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        env["SEAM_DUMP_GM_MAP"] = str(gm_map_path)
        kb_src = str(Path(kernelbench_root) / "src")
        if Path(kb_src).is_dir():
            env["PYTHONPATH"] = kb_src + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

        inner_cmd = [ms_bin, f"--tool={tool}", "--", PYTHON, str(PROBE), str(san_dir), str(actual_device)]
        if set_env:
            cmd = [
                "bash",
                "-c",
                f'source "{set_env}" >/dev/null 2>&1 || true; exec "$@"',
                "_",
                *inner_cmd,
            ]
        else:
            cmd = inner_cmd

        with raw_log.open("w", encoding="utf-8") as log_stream:
            proc = subprocess.Popen(
                cmd,
                cwd=str(san_dir),
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=max(30, int(timeout)))
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 124
                kill_process_group(proc, grace_s=10.0)
            except BaseException:
                if proc.poll() is None:
                    kill_process_group(proc, grace_s=5.0)
                raise
    combined = raw_log.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        combined += f"\n[mssanitizer --tool={tool} timed out after {timeout}s]\n"
        raw_log.write_text(combined, encoding="utf-8")
    parsed = parse_sanitizer_output(combined, tool)
    gm_map_data = {}
    if gm_map_path.is_file():
        try:
            gm_map_data = json.loads(gm_map_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            gm_map_data = {}
    gm_resolved = resolve_gm_addresses(combined, gm_map_data, task=task)
    status = "timeout" if timed_out else ("errors_found" if parsed["error_count"] > 0 else ("ok" if rc == 0 else "failed"))

    return {
        "available": True,
        "status": status,
        "tool": tool,
        "uuid": uuid,
        "device": leased_device,
        "debug_build": debug_status,
        "exit_code": rc,
        "duration_s": round(time.time() - started, 1),
        "mssanitizer_bin": ms_bin,
        "set_env": set_env,
        "log": str(raw_log),
        "plog_dir": str(plog_dir),
        "gm_map": str(gm_map_path) if gm_map_path.is_file() else "",
        **parsed,
        **gm_resolved,
    }


def main() -> int:
    install_sigterm_exit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--tool", choices=["memcheck", "synccheck", "racecheck", "initcheck"], default="memcheck")
    parser.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--kernelbench-root", default="/home/yiding/npu-kernelbench")
    parser.add_argument("--no-debug-build", action="store_true", help="skip best-effort -g debug rebuild for file:line")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    task = Path(args.task).expanduser().resolve()
    result = run_sanitizer(
        task=task,
        uuid=args.uuid,
        tool=args.tool,
        device=args.device,
        timeout=args.timeout,
        kernelbench_root=args.kernelbench_root,
        debug_build=not args.no_debug_build,
    )
    out_path = Path(args.output).expanduser().resolve() if args.output else task / "analysis" / "sanitizer.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
