#!/usr/bin/env python3
"""Run Ascend mssanitizer (memcheck / synccheck / racecheck) on a single failing workload.

Auto-detects mssanitizer in PATH or standard CANN toolkit paths and sources
/usr/local/Ascend/ascend-toolkit/set_env.sh when present (systemd-safe).
Writes a compact structured report to analysis/sanitizer.json (or --output).
"""
from __future__ import annotations

import argparse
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
from npu_pool import npu_lease  # noqa: E402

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

    plog_dir = san_dir / "plog"
    plog_dir.mkdir(parents=True, exist_ok=True)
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
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        proc.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
    combined = raw_log.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        combined += f"\n[mssanitizer --tool={tool} timed out after {timeout}s]\n"
        raw_log.write_text(combined, encoding="utf-8")
    parsed = parse_sanitizer_output(combined, tool)
    status = "timeout" if timed_out else ("errors_found" if parsed["error_count"] > 0 else ("ok" if rc == 0 else "failed"))

    return {
        "available": True,
        "status": status,
        "tool": tool,
        "uuid": uuid,
        "device": leased_device,
        "exit_code": rc,
        "duration_s": round(time.time() - started, 1),
        "mssanitizer_bin": ms_bin,
        "set_env": set_env,
        "log": str(raw_log),
        "plog_dir": str(plog_dir),
        **parsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--tool", choices=["memcheck", "synccheck", "racecheck", "initcheck"], default="memcheck")
    parser.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--kernelbench-root", default="/home/yiding/npu-kernelbench")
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
    )
    out_path = Path(args.output).expanduser().resolve() if args.output else task / "analysis" / "sanitizer.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
