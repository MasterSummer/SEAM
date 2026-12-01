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
import json
import os
import shutil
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
BOOTSTRAP = HERE / "fast_bootstrap.py"
PROBE = HERE / "fast_probe.py"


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
    cmd = [PYTHON, str(BOOTSTRAP), str(task), str(work)]
    if solution:
        cmd.append(str(Path(solution).expanduser().resolve()))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(task),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=max(30, int(timeout)),
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        (task / "fast_bootstrap.log").write_text(
            out + "\n" + err + f"\nbootstrap timed out after {timeout}s\n", encoding="utf-8"
        )
        raise SystemExit(f"fast bootstrap timed out after {timeout}s; see fast_bootstrap.log")
    (task / "fast_bootstrap.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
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


def sync_eval_dir(task: Path, staged: Path, selected: list[dict], device: int) -> Path:
    fast = task / "fast_eval"
    if fast.exists():
        shutil.rmtree(fast)
    fast.mkdir(parents=True)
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
    solution = _json.loads((task / "solution.json").read_text())
    sources = work / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for entry in solution.get("sources") or []:
        path = sources / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(entry.get("content", ""))


def build(task: Path, staged: Path, jobs: int) -> dict:
    if staged.name == "fast_build":
        materialize(task, staged)
        build_dir = staged / "build"
        if not (build_dir / "Makefile").is_file():
            bootstrap(task)
            return {
                "status": "success",
                "exit_code": 0,
                "duration_s": 0.0,
                "log": str(task / "fast_bootstrap.log"),
                "kernel": str(staged / "kernel.so"),
            }
        started = time.time()
        proc = subprocess.run(
            ["cmake", "--build", "build", "-j", str(jobs)],
            cwd=staged, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        log = staged / "fast-build.log"
        log.write_text(proc.stdout, encoding="utf-8")
        lib = build_dir / "libkernel.so"
        kernel_out = None
        if proc.returncode == 0 and lib.is_file():
            shutil.copy2(lib, staged / "kernel.so")
            kernel_out = str(staged / "kernel.so")
        return {
            "status": "success" if proc.returncode == 0 and kernel_out else "failed",
            "exit_code": proc.returncode,
            "duration_s": round(time.time() - started, 1),
            "log": str(log),
            "kernel": kernel_out,
        }
    copy_source(task, staged)
    started = time.time()
    proc = subprocess.run(
        ["cmake", "--build", "build", "-j", str(jobs)],
        cwd=staged,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log = staged / "fast-build.log"
    log.write_text(proc.stdout, encoding="utf-8")
    lib = staged / "build" / "libkernel.so"
    kernel_out = None
    if proc.returncode == 0 and lib.is_file():
        shutil.copy2(lib, staged / "kernel.so")
        kernel_out = str(staged / "kernel.so")
    return {
        "status": "success" if proc.returncode == 0 and kernel_out else "failed",
        "exit_code": proc.returncode,
        "duration_s": round(time.time() - started, 1),
        "log": str(log),
        "kernel": kernel_out,
    }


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
                    rows.append((tier, idx, str(row.get("uuid") or "")))
            rows.sort(key=lambda item: (item[0], item[1]))
            for _, _, uid in rows:
                if uid in by_uuid:
                    ordered.append(by_uuid[uid])
        if ordered:
            return ordered[:max(1, limit)] if limit > 0 else ordered
        return select_suite(task, all_workloads, "matrix", limit, "")
    if suite == "auto":
        replay = task / "replay.json"
        wanted = []
        if replay.is_file():
            try:
                wanted = [str(item) for item in (json.loads(replay.read_text()).get("failed_uuids") or [])]
            except json.JSONDecodeError:
                wanted = []
        chosen = [item for item in all_workloads if str(item.get("uuid")) in set(wanted)]
        if len(chosen) >= max(1, limit):
            return chosen[:max(1, limit)]
        # fill remaining slots with ordered gate cases, then matrix representatives
        chosen_ids = {str(x.get("uuid")) for x in chosen}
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
                        "log": item.get("error") or item.get("log") or "",
                    },
                })
            else:
                traces.append(item)
            records.append(item)
    return traces, records


def run(
    task: Path,
    staged: Path,
    limit: int,
    workloads: str,
    device: int,
    timeout: int,
    suite: str = "first",
    isolate: bool = False,
) -> dict:
    all_workloads = [
        json.loads(line) for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = select_suite(task, all_workloads, suite, limit, workloads)
    if not selected:
        raise SystemExit("no workloads selected")
    fast = sync_eval_dir(task, staged, selected, device)
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = "/home/yiding/npu-kernelbench/src" + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    started = time.time()
    is_fast_build = staged.name == "fast_build"
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    traces: list[dict] = []
    records: list[dict] = []
    exit_code = 0

    if isolate and is_fast_build:
        env["ASCEND_LAUNCH_BLOCKING"] = "1"
        per_case_timeout = max(30, int(timeout))
        for item in selected:
            uid = str(item.get("uuid") or "unknown")
            (fast / "workload.jsonl").write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                proc = subprocess.run(
                    [PYTHON, str(PROBE), str(fast), str(device)],
                    cwd=fast,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=per_case_timeout,
                )
                stdout_chunks.append(proc.stdout)
                stderr_chunks.append(proc.stderr)
                if proc.returncode != 0:
                    exit_code = proc.returncode
                t_one, r_one = _parse_probe_output(proc.stdout, True)
                if not t_one:
                    t_one = [{
                        "workload": {"uuid": uid},
                        "evaluation": {
                            "status": "RUNTIME_ERROR",
                            "stage": "candidate",
                            "correctness": {},
                            "log": (proc.stderr or proc.stdout or f"probe exited {proc.returncode}")[-500:],
                        },
                    }]
                    r_one = [{"workload": uid, "status": "RUNTIME_ERROR", "stage": "candidate",
                              "error": (proc.stderr or proc.stdout or f"probe exited {proc.returncode}")[-500:]}]
                traces.extend(t_one)
                records.extend(r_one)
            except subprocess.TimeoutExpired as exc:
                exit_code = 124
                out_s = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                err_s = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
                stdout_chunks.append(out_s)
                stderr_chunks.append(err_s)
                traces.append({
                    "workload": {"uuid": uid},
                    "evaluation": {
                        "status": "TIMEOUT",
                        "stage": "candidate",
                        "correctness": {},
                        "log": f"isolated probe timed out after {per_case_timeout}s",
                    },
                })
                records.append({
                    "workload": uid,
                    "status": "TIMEOUT",
                    "stage": "candidate",
                    "error": f"isolated probe timed out after {per_case_timeout}s",
                })
        # restore full selected workload.jsonl for inspection
        with (fast / "workload.jsonl").open("w", encoding="utf-8") as stream:
            for item in selected:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        if is_fast_build:
            command = [PYTHON, str(PROBE), str(fast), str(device)]
        else:
            command = [PYTHON, "eval.py"]
        try:
            proc = subprocess.run(
                command,
                cwd=fast,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            stdout_chunks.append(proc.stdout)
            stderr_chunks.append(proc.stderr)
            exit_code = proc.returncode
            traces, records = _parse_probe_output(proc.stdout, is_fast_build)
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            out_s = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err_s = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            stdout_chunks.append(out_s)
            stderr_chunks.append(err_s)
            traces, records = _parse_probe_output(out_s, is_fast_build)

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
                "max_abs": correctness.get("max_absolute_error"),
                "max_rel": correctness.get("max_relative_error"),
                "has_nan": correctness.get("has_nan"),
                "has_inf": correctness.get("has_inf"),
                "error_details": evaluation.get("error_details"),
                "log": (evaluation.get("log") or "")[:300],
            })
    passed = statuses.get("PASSED", 0)
    tested_uuids = [str(item.get("workload", {}).get("uuid")) for item in traces if item.get("workload")]
    tested_set = set(tested_uuids)
    missing_uuids = [str(item.get("uuid")) for item in selected if str(item.get("uuid")) not in tested_set]
    return {
        "status": "passed" if traces and not missing_uuids and passed == len(traces) and exit_code == 0 else "failed",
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
        "stdout": str(fast / "stdout.log"),
        "stderr": str(fast / "stderr.log"),
        "exit_code": exit_code,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "run", "bootstrap"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--task", required=True)
        cmd.add_argument("--solution", default="")
        cmd.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
        cmd.add_argument("--limit", type=int, default=2)
        cmd.add_argument("--workloads", default="")
        cmd.add_argument("--device", type=int, default=0)
        cmd.add_argument("--timeout", type=int, default=300)
        cmd.add_argument("--feedback", default="")
        cmd.add_argument("--suite", choices=["auto", "gate", "first", "matrix", "edge", "all"], default="first")
        cmd.add_argument("--isolate", action="store_true", help="run each workload in an isolated blocking subprocess")
    args = parser.parse_args()
    task = Path(args.task).expanduser().resolve()
    if args.command == "bootstrap":
        print(json.dumps(bootstrap(task, timeout=args.timeout, solution=args.solution), ensure_ascii=False))
        return 0
    staged = find_staged(task)
    if args.command == "build":
        build_res = build(task, staged, args.jobs)
        print(json.dumps(build_res, ensure_ascii=False))
        return 0 if build_res["status"] == "success" else 1
    result = run(task, staged, args.limit, args.workloads, args.device, args.timeout, args.suite, isolate=args.isolate)
    (task / "fast_eval" / "result.json").write_text(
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
            "artifacts": {"stdout": result["stdout"], "stderr": result["stderr"], "result": str(task / "fast_eval" / "result.json")},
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
