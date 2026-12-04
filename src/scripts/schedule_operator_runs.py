#!/usr/bin/env python3
"""Multi-card task scheduler that consumes triage.json (resume / retry_clean_card / retry_api / stop).

Usage:
  python3 src/scripts/schedule_operator_runs.py \
    --tasks tasks.json --data-root /path/to/kernel_generator \
    --kernelbench-root /path/to/npu-kernelbench --output-root /path/to/runs \
    --cards 0,1,2,3,4,5,6,7 --initial-budget 10800 --max-total-budget 21600 --max-resumes 2
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_operator_agent.sh"
PROBE = HERE / "device_probe.py"


@dataclass
class TaskState:
    level: str
    name: str
    out_dir: Path
    attempts: int = 0
    total_budget_used: int = 0
    bad_cards: set[int] = field(default_factory=set)
    resume: bool = False
    eval_only: bool = False
    eval_only_retries: int = 0
    next_budget_s: int = 10800
    status: str = "queued"
    last_triage: str = ""


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def decide_followup(
    state: TaskState,
    triage: dict,
    card: int,
    max_resumes: int,
    max_total_budget: int,
    default_extra_budget: int,
    min_repair_budget: int = 1800,
    full_timeout: int = 2400,
) -> tuple[str, TaskState | None]:
    """Pure state transition from triage.json -> ('done'|'requeue'|'stop', updated_state)."""
    decision = str(triage.get("decision") or "stop")
    ev = triage.get("evidence") or {}
    diag_stage = str(ev.get("diagnosis_fault_stage") or "")
    card_healthy = (ev.get("card_probe") or {}).get("healthy")
    state.last_triage = decision

    if decision == "done":
        state.status = "passed"
        return "done", None

    if decision == "stop":
        state.status = "stopped"
        return "stop", None

    # Guard against diagnosis/triage conflicts before scheduling another attempt
    if diag_stage == "reference" and card_healthy is not False:
        state.status = "stopped_reference"
        return "stop", None
    if (
        decision == "retry_clean_card"
        and diag_stage in {"build", "candidate_runtime", "candidate_shape", "candidate_numerical"}
        and card_healthy is not False
    ):
        decision = "resume"

    if state.attempts > max_resumes:
        state.status = "stopped_max_resumes"
        return "stop", None

    remaining_cap = max_total_budget - state.total_budget_used
    reserve = max(0, int(full_timeout))
    usable_budget = remaining_cap - reserve
    min_budget = max(600, int(min_repair_budget))

    if decision == "retry_clean_card":
        state.bad_cards.add(card)
        has_solution = bool(ev.get("solution") or ev.get("has_best"))
        build_ok = ev.get("build_gate") in (None, 0)
        can_eval_only = (
            has_solution
            and build_ok
            and ev.get("full_exit") not in (2, 4)
            and state.eval_only_retries < 1
            and (diag_stage in {"", "environment"} or card_healthy is False)
        )
        if can_eval_only:
            if remaining_cap < reserve and remaining_cap < 600:
                state.status = "stopped_budget_cap"
                return "stop", None
            state.eval_only = True
            state.eval_only_retries += 1
            state.resume = True
            state.next_budget_s = 0
        else:
            if usable_budget < min_budget:
                state.status = "stopped_budget_cap"
                return "stop", None
            state.eval_only = False
            state.resume = True
            req = int(triage.get("extra_budget_s") or default_extra_budget)
            state.next_budget_s = min(usable_budget, max(min_budget, req))
        state.status = "requeued_clean_card"
        return "requeue", state

    if decision in {"resume", "retry_api"}:
        if usable_budget < min_budget:
            state.status = "stopped_budget_cap"
            return "stop", None
        req = int(triage.get("extra_budget_s") or default_extra_budget)
        state.eval_only = False
        state.resume = True
        state.next_budget_s = min(usable_budget, max(min_budget, req))
        state.status = f"requeued_{decision}"
        return "requeue", state

    state.status = "stopped_unknown"
    return "stop", None


def _probe_card(card: int, python_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [python_bin, str(PROBE), "--card", str(card), "--retries", "2"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        return proc.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def load_tasks(path: Path) -> list[tuple[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for item in raw:
        if isinstance(item, dict):
            result.append((str(item["level"]), str(item["name"])))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            result.append((str(item[0]), str(item[1])))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="JSON list of [level, name] or {level, name}")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--kernelbench-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--target-soc", default="Ascend910B3")
    parser.add_argument("--provider", default=os.environ.get("SEAM_PROVIDER", "chuangzhi"))
    parser.add_argument("--model", default=os.environ.get("SEAM_MODEL", "deepseek-v4-flash-0731"))
    parser.add_argument("--base-url", default=os.environ.get("SEAM_BASE_URL", "https://apicz.boyuerichdata.com/v1"))
    parser.add_argument("--api-key-env", default=os.environ.get("SEAM_API_KEY_ENV", "CHUANGZHI_KEY"))
    parser.add_argument("--initial-budget", type=int, default=10800)
    parser.add_argument("--extra-budget", type=int, default=3600)
    parser.add_argument("--min-repair-budget", type=int, default=1800)
    parser.add_argument("--max-total-budget", type=int, default=21600)
    parser.add_argument("--full-timeout", type=int, default=2400)
    parser.add_argument("--max-resumes", type=int, default=2)
    parser.add_argument("--skip-ref-audit", action="store_true",
                        help="skip the pre-flight reference audit (use for custom-input tasks)")
    parser.add_argument("--python", default=os.environ.get("FAST_PYTHON", sys.executable))
    args = parser.parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    kb_root = Path(args.kernelbench_root).expanduser().resolve()
    out_root = Path(args.output_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    status_tsv = out_root / "status.tsv"
    cards = [int(c.strip()) for c in args.cards.split(",") if c.strip()]
    task_list = load_tasks(Path(args.tasks).expanduser().resolve())

    lock = threading.Lock()
    pending: queue.Queue[TaskState] = queue.Queue()
    all_states: list[TaskState] = []
    for level, name in task_list:
        st = TaskState(
            level=level,
            name=name,
            out_dir=out_root / level / name,
            next_budget_s=args.initial_budget,
        )
        all_states.append(st)
        pending.put(st)

    inflight = {"count": len(all_states)}
    done_event = threading.Event()
    if not all_states:
        done_event.set()

    def emit(*cols: object) -> None:
        with lock:
            with status_tsv.open("a", encoding="utf-8") as stream:
                stream.write("\t".join(map(str, cols)) + "\n")

    def worker(card: int) -> None:
        while not done_event.is_set():
            try:
                task_state = pending.get(timeout=1.0)
            except queue.Empty:
                continue

            # If this card was previously marked bad for this task and other cards exist, defer.
            if card in task_state.bad_cards and len(task_state.bad_cards) < len(cards):
                pending.put(task_state)
                time.sleep(2.0)
                continue

            if not _probe_card(card, args.python):
                emit("PROBE_FAIL", card, task_state.level, task_state.name, time.strftime("%F %T"))
                task_state.bad_cards.add(card)
                if len(task_state.bad_cards) < len(cards):
                    pending.put(task_state)
                else:
                    task_state.status = "stopped_no_healthy_card"
                    with lock:
                        inflight["count"] -= 1
                        if inflight["count"] <= 0:
                            done_event.set()
                time.sleep(5.0)
                continue

            task_state.out_dir.mkdir(parents=True, exist_ok=True)
            task_state.attempts += 1
            budget = task_state.next_budget_s
            run_id = f"sched-c{card}-a{task_state.attempts}-{task_state.level}-{task_state.name.lower()}"
            cmd = [
                "bash", str(RUNNER),
                str(data_root / task_state.level / task_state.name),
                str(kb_root),
                "--target-soc", args.target_soc,
                "--device", str(card),
                "--task-budget", str(max(60, budget)),
                "--full-timeout", str(args.full_timeout),
                "--provider", args.provider,
                "--model", args.model,
                "--base-url", args.base_url,
                "--api-key-env", args.api_key_env,
                "--operator-output-dir", str(task_state.out_dir),
                "--run-id", run_id,
            ]
            if args.skip_ref_audit:
                cmd.append("--skip-ref-audit")
            if task_state.eval_only:
                cmd.append("--eval-only")
            elif task_state.resume:
                cmd.append("--resume")

            env = os.environ.copy()
            env.setdefault("NPU_KB_INPUT_CPU", "1")
            emit("START", card, task_state.level, task_state.name, f"attempt={task_state.attempts}",
                 f"resume={int(task_state.resume)}", f"eval_only={int(task_state.eval_only)}",
                 f"budget={budget}", time.strftime("%F %T"))
            started = time.time()
            try:
                log_file = task_state.out_dir / f"launcher-a{task_state.attempts}.log"
                with log_file.open("w", encoding="utf-8") as log:
                    proc = subprocess.run(
                        cmd,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=max(600, budget + args.full_timeout + 1800),
                    )
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = 124
            dur = int(time.time() - started)
            task_state.total_budget_used += dur

            triage = read_json(task_state.out_dir / "workspace" / "triage.json")
            action, next_state = decide_followup(
                task_state,
                triage,
                card=card,
                max_resumes=args.max_resumes,
                max_total_budget=args.max_total_budget,
                default_extra_budget=args.extra_budget,
                min_repair_budget=args.min_repair_budget,
                full_timeout=args.full_timeout,
            )
            emit("END", card, task_state.level, task_state.name, f"attempt={task_state.attempts}",
                 f"exit={code}", f"dur={dur}s", f"triage={task_state.last_triage}",
                 f"action={action}", time.strftime("%F %T"))

            if action == "requeue" and next_state is not None:
                pending.put(next_state)
            else:
                with lock:
                    inflight["count"] -= 1
                    if inflight["count"] <= 0:
                        done_event.set()

    threads = [threading.Thread(target=worker, args=(c,), daemon=True) for c in cards]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = [
        {
            "level": s.level,
            "name": s.name,
            "status": s.status,
            "attempts": s.attempts,
            "total_budget_used": s.total_budget_used,
            "last_triage": s.last_triage,
            "out_dir": str(s.out_dir),
        }
        for s in all_states
    ]
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emit("DONE", time.strftime("%F %T"))
    print(json.dumps({"output_root": str(out_root), "tasks": len(summary)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
