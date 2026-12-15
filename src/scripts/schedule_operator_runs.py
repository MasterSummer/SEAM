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
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import kill_process_group  # noqa: E402
from bench_adapters.base import normalize_benchmark_name, normalize_perf_mode  # noqa: E402
from tracks.base import normalize_track_name  # noqa: E402

RUNNER = HERE / "run_operator_agent.sh"
PROBE = HERE / "device_probe.py"


VALID_ABLATIONS = ("bare", "no_kb", "no_diag", "no_multistage", "no_fast_iter")


def parse_ablation_flags(raw: str, env: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Parse --ablation CSV (and optional SEAM_ABLATION_* env) into (canonical_tag, env overrides)."""
    tokens = [t.strip().lower() for t in (raw or "").split(",") if t.strip() and t.strip().lower() != "full"]
    unknown = [t for t in tokens if t not in VALID_ABLATIONS]
    if unknown:
        raise ValueError(f"Unknown ablation flag(s): {unknown}. Valid: {VALID_ABLATIONS}")
    tset = set(tokens)
    if not tset and env:
        if env.get("SEAM_ABLATION_BARE") == "1":
            tset.add("bare")
        else:
            for k in ("no_kb", "no_diag", "no_multistage", "no_fast_iter"):
                if env.get(f"SEAM_ABLATION_{k.upper()}") == "1":
                    tset.add(k)
    bare = "bare" in tset
    env_map = {
        "SEAM_ABLATION_BARE": "1" if bare else "0",
        "SEAM_ABLATION_NO_KB": "1" if (bare or "no_kb" in tset) else "0",
        "SEAM_ABLATION_NO_DIAG": "1" if (bare or "no_diag" in tset) else "0",
        "SEAM_ABLATION_NO_MULTISTAGE": "1" if (bare or "no_multistage" in tset) else "0",
        "SEAM_ABLATION_NO_FAST_ITER": "1" if (bare or "no_fast_iter" in tset) else "0",
    }
    if bare:
        tag = "bare"
    else:
        ordered = [k for k in ("no_kb", "no_diag", "no_multistage", "no_fast_iter") if k in tset]
        tag = ",".join(ordered) if ordered else "full"
    return tag, env_map


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+", str(val))
        return int(m.group(0)) if m else default


@dataclass
class TaskState:
    level: str
    name: str
    out_dir: Path
    attempts: int = 0
    repair_resumes: int = 0
    infra_retries: int = 0
    input_gen_retries: int = 0
    disable_input_cpu: bool = False
    total_budget_used: int = 0
    bad_cards: set[int] = field(default_factory=set)
    resume: bool = False
    eval_only: bool = False
    eval_only_retries: int = 0
    next_budget_s: int = 10800
    priority: int = 50
    last_pass_rate: float = 0.0
    status: str = "queued"
    last_triage: str = ""


def compute_task_priority(state: TaskState, triage: dict | None = None) -> int:
    """Compute PriorityQueue rank (lower = higher priority).

    Harvests near-miss tasks (e.g. 49/50, 39/48) and quick build fixes BEFORE
    unseen tasks or repeated 0/50 hard tasks.
    """
    triage = triage or {}
    ev = triage.get("evidence") or {}
    decision = str(triage.get("decision") or state.last_triage or "")
    diag_stage = str(ev.get("diagnosis_fault_stage") or "")
    pass_rate = float(ev.get("pass_rate") or state.last_pass_rate or 0.0)
    full_total = int(ev.get("full_total") or 0)
    full_passed = int(ev.get("full_passed") or 0)
    remaining_fail = (full_total - full_passed) if full_total > 0 else -1

    if pass_rate >= 0.8 or (full_passed > 0 and 0 < remaining_fail <= 3):
        return 5
    if pass_rate >= 0.4:
        return 15
    if state.eval_only or diag_stage == "build":
        return 25
    if decision in {"retry_api", "retry_clean_card"} or state.disable_input_cpu:
        return 35
    if pass_rate > 0.0:
        return 40
    if state.attempts == 0:
        return 50
    return 65 + min(15, state.repair_resumes * 5)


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
    max_infra_retries: int = 3,
) -> tuple[str, TaskState | None]:
    """Pure state transition from triage.json -> ('done'|'requeue'|'stop', updated_state)."""
    decision = str(triage.get("decision") or "stop")
    ev = triage.get("evidence") or {}
    diag_stage = str(ev.get("diagnosis_fault_stage") or "")
    card_healthy = (ev.get("card_probe") or {}).get("healthy")
    # `disable_input_cpu` is a single-attempt override, NEVER a permanent latch:
    # reset it here so subsequent attempts return to the canonical NPU_KB_INPUT_CPU=1 stream.
    was_input_cpu_disabled = bool(state.disable_input_cpu)
    state.disable_input_cpu = False
    state.last_triage = decision
    if ev.get("pass_rate") is not None:
        try:
            state.last_pass_rate = max(state.last_pass_rate, float(ev.get("pass_rate") or 0.0))
        except (TypeError, ValueError):
            pass

    if decision == "done":
        state.status = "passed"
        return "done", None

    # Allow ONE infra retry with NPU_KB_INPUT_CPU=0 when stage=input_gen fails on default CPU input gen
    # (works identically in both pinned and pooled --device auto modes).
    if (
        decision in {"stop", "retry_clean_card"}
        and diag_stage == "input_gen"
        and card_healthy is not False
        and state.input_gen_retries < 1
        and not was_input_cpu_disabled
        and state.infra_retries < max_infra_retries
    ):
        has_solution = bool(ev.get("solution") or ev.get("has_best"))
        build_ok = ev.get("build_gate") in (None, 0)
        remaining_cap = max_total_budget - state.total_budget_used
        reserve = max(0, int(full_timeout))
        usable_budget = remaining_cap - reserve
        min_budget = max(600, int(min_repair_budget))
        if has_solution and build_ok and ev.get("full_exit") not in (2, 4):
            if remaining_cap < reserve and remaining_cap < 600:
                state.status = "stopped_budget_cap"
                return "stop", None
            state.eval_only = True
            state.resume = True
            state.next_budget_s = 0
        else:
            if usable_budget < min_budget:
                state.status = "stopped_budget_cap"
                return "stop", None
            state.eval_only = False
            state.resume = True
            req = _safe_int(triage.get("extra_budget_s"), default_extra_budget) or default_extra_budget
            state.next_budget_s = min(usable_budget, max(min_budget, req))
        state.disable_input_cpu = True
        state.input_gen_retries += 1
        state.infra_retries += 1
        if card >= 0:
            state.bad_cards.add(card)
        state.priority = compute_task_priority(state, triage)
        state.status = "requeued_input_gen_npu"
        return "requeue", state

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

    is_infra_retry = decision in {"retry_api", "retry_clean_card"}
    if is_infra_retry:
        if state.infra_retries >= max_infra_retries:
            state.status = "stopped_max_infra_retries"
            return "stop", None
    else:
        effective_repairs = max(state.repair_resumes, max(0, state.attempts - 1 - state.infra_retries))
        if effective_repairs >= max_resumes:
            state.status = "stopped_max_resumes"
            return "stop", None

    remaining_cap = max_total_budget - state.total_budget_used
    reserve = max(0, int(full_timeout))
    usable_budget = remaining_cap - reserve
    min_budget = max(600, int(min_repair_budget))

    if decision == "retry_clean_card":
        if card >= 0:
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
            req = _safe_int(triage.get("extra_budget_s"), default_extra_budget) or default_extra_budget
            state.next_budget_s = min(usable_budget, max(min_budget, req))
        state.infra_retries += 1
        state.priority = compute_task_priority(state, triage)
        state.status = "requeued_clean_card"
        return "requeue", state

    if decision in {"resume", "retry_api"}:
        if usable_budget < min_budget:
            state.status = "stopped_budget_cap"
            return "stop", None
        req = _safe_int(triage.get("extra_budget_s"), default_extra_budget) or default_extra_budget
        state.eval_only = False
        state.resume = True
        state.next_budget_s = min(usable_budget, max(min_budget, req))
        if decision == "retry_api":
            state.infra_retries += 1
        else:
            state.repair_resumes += 1
        state.priority = compute_task_priority(state, triage)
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


def should_resume_existing(out_dir: Path) -> bool:
    """Return True if out_dir/workspace already contains candidate artifacts worth resuming."""
    ws = out_dir / "workspace"
    if not ws.is_dir():
        return False
    if (ws / "solution.json").is_file() or (ws / "best" / "solution.json").is_file():
        return True
    if (ws / "main.py").is_file():
        return True
    kernel_dir = ws / "op_kernel"
    if kernel_dir.is_dir() and any(kernel_dir.glob("*.cpp")):
        return True
    sub_dir = ws / "submission"
    if sub_dir.is_dir() and any(
        p.is_file() for ext in ("*.cpp", "*.py") for p in sub_dir.rglob(ext)
    ):
        return True
    return False


def compute_launcher_timeout(
    budget: int,
    full_timeout: int,
    repair_rounds: int = 1,
    eval_only: bool = False,
    extra_timeout: int = 1800,
    perf_mode: str = "off",
    perf_rounds: int = 0,
) -> int:
    """Compute hard outer timeout for one run_operator_agent.sh invocation.

    Accounts for in-budget repair rounds AND Stage 2 perf optimization gates
    (accuracy + perf eval per round) so the scheduler never kills a legitimate
    full/perf eval mid-flight.
    """
    extra = max(300, int(extra_timeout))
    full_t = max(60, int(full_timeout))
    perf_eval_blocks = 0
    if perf_mode == "eval_only":
        perf_eval_blocks = 1
    elif perf_mode == "optimize":
        eff_perf_rounds = int(perf_rounds) if int(perf_rounds) > 0 else 3
        perf_eval_blocks = 1 + 2 * eff_perf_rounds
    if eval_only:
        return max(600, full_t * (1 + (1 if perf_mode != "off" else 0)) + extra)
    rounds = max(0, int(repair_rounds))
    return max(600, int(budget) + full_t * (1 + rounds + perf_eval_blocks) + extra)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="JSON list of [level, name] or {level, name}")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--kernelbench-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--cards", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=0,
                        help="concurrent agent workers in dynamic NPU pool mode (0 = legacy 1-worker-per-card pinned mode)")
    parser.add_argument("--pooled", action="store_true",
                        help="enable dynamic NPU card leasing (defaults to 2x len(cards) workers when --workers=0)")
    parser.add_argument("--npu-pool-dir", default="", help="shared flock directory for dynamic NPU pool")
    parser.add_argument("--fast-reserve", type=int, default=-1,
                        help="NPU cards reserved for fast_iter/sanitizer vs full eval (-1 = auto)")
    parser.add_argument("--build-jobs", type=int, default=0,
                        help="cmake --build -j jobs per worker (0 = auto: 4 in pooled mode, 8 in pinned mode)")
    parser.add_argument("--target-soc", default="Ascend910B3")
    parser.add_argument("--provider", default=os.environ.get("SEAM_PROVIDER", "chuangzhi"))
    parser.add_argument("--model", default=os.environ.get("SEAM_MODEL", "deepseek-v4-flash-0731"))
    parser.add_argument("--base-url", default=os.environ.get("SEAM_BASE_URL", "https://apicz.boyuerichdata.com/v1"))
    parser.add_argument("--api-key-env", default=os.environ.get("SEAM_API_KEY_ENV", "CHUANGZHI_KEY"))
    parser.add_argument("--initial-budget", type=int, default=0,
                        help="initial task budget in seconds (0 = auto: 10800 [3h])")
    parser.add_argument("--extra-budget", type=int, default=3600)
    parser.add_argument("--min-repair-budget", type=int, default=1800)
    parser.add_argument("--max-total-budget", type=int, default=21600)
    parser.add_argument("--full-timeout", type=int, default=int(os.environ.get("SEAM_FULL_TIMEOUT", "2400")))
    parser.add_argument("--workload-timeout", type=int, default=int(os.environ.get("SEAM_WORKLOAD_TIMEOUT", "900")),
                        help="per-workload timeout passed to npu-kernelbench eval")
    parser.add_argument("--compile-timeout", type=int, default=int(os.environ.get("SEAM_COMPILE_TIMEOUT", "600")),
                        help="compile timeout passed to npu-kernelbench eval")
    parser.add_argument("--ref-audit-timeout", type=int, default=int(os.environ.get("SEAM_REF_AUDIT_TIMEOUT", "180")),
                        help="per-case timeout for pre-flight reference_audit.py")
    parser.add_argument("--ref-audit-limit", type=int, default=int(os.environ.get("SEAM_REF_AUDIT_LIMIT", "4")),
                        help="number of sampled cases for pre-flight reference_audit.py")
    parser.add_argument("--build-gate-timeout", type=int, default=int(os.environ.get("SEAM_BUILD_GATE_TIMEOUT", "600")),
                        help="final build gate bootstrap timeout")
    parser.add_argument("--repair-rounds", type=int, default=int(os.environ.get("SEAM_REPAIR_ROUNDS", "1")),
                        help="in-budget diagnose->repair->full rounds inside each launcher invocation")
    parser.add_argument("--launcher-extra-timeout", type=int, default=int(os.environ.get("SEAM_LAUNCHER_EXTRA_TIMEOUT", "1800")),
                        help="extra outer buffer seconds beyond budget + full_timeout*(1+repair_rounds)")
    parser.add_argument("--max-resumes", type=int, default=2,
                        help="max candidate repair resumes per task (excludes infra retries)")
    parser.add_argument("--max-infra-retries", type=int, default=int(os.environ.get("SEAM_MAX_INFRA_RETRIES", "3")),
                        help="max infrastructure retries (retry_api / retry_clean_card / input_gen) per task")
    parser.add_argument("--stagger-seconds", type=int, default=int(os.environ.get("SEAM_WORKER_STAGGER_S", "15")),
                        help="startup stagger between concurrent workers to avoid API thundering herd")
    parser.add_argument("--skip-ref-audit", action="store_true",
                        help="skip the pre-flight reference audit (use for custom-input tasks)")
    parser.add_argument("--resume-existing", action="store_true",
                        help="auto-pass --resume on attempt 1 when out_dir/workspace already has candidate sources/solution.json; fresh tasks still start clean")
    parser.add_argument("--batch-timeout", type=int, default=int(os.environ.get("SEAM_BATCH_TIMEOUT", "0")),
                        help="optional global batch wall-clock deadline in seconds (0 = unlimited); cleanly terminates all child process groups on expiry")
    parser.add_argument("--ablation", default=os.environ.get("SEAM_ABLATION", ""),
                        help="optional comma-separated ablation flags: bare, no_kb, no_diag, no_multistage, no_fast_iter")
    parser.add_argument("--benchmark", default=os.environ.get("SEAM_BENCHMARK", "npu_kernelbench"),
                        help="benchmark suite: npu_kernelbench (default) or cann_bench")
    parser.add_argument("--track", default=os.environ.get("SEAM_TRACK", "ascendc"),
                        help="implementation track: ascendc (default), tilelang, pypto, or triton")
    parser.add_argument("--perf-mode", default=os.environ.get("SEAM_PERF_MODE", ""),
                        help="performance mode: off, eval_only, or optimize (default: off for npu_kernelbench, eval_only for cann_bench)")
    parser.add_argument("--perf-rounds", type=int, default=int(os.environ.get("SEAM_PERF_ROUNDS", "0") or "0"),
                        help="Stage 2 correctness-locked performance rounds when --perf-mode optimize (0 = runner default)")
    parser.add_argument("--perf-reserve", type=int, default=int(os.environ.get("SEAM_PERF_RESERVE", "0") or "0"),
                        help="budget reserved for Stage 2 perf optimization in seconds (0 = runner default)")
    parser.add_argument("--perf-round-budget", type=int, default=int(os.environ.get("SEAM_PERF_ROUND_BUDGET", "0") or "0"),
                        help="max budget per single Stage 2 perf round in seconds (0 = runner default 1800)")
    parser.add_argument("--perf-target-hap", default=os.environ.get("SEAM_PERF_TARGET_HAP", ""),
                        help="auto-skip remaining Stage 2 rounds once best HAP >= target (empty = runner default 0.90)")
    parser.add_argument("--perf-max-stalls", type=int, default=int(os.environ.get("SEAM_PERF_MAX_STALLS", "-1") or "-1"),
                        help="early-stop Stage 2 after N consecutive non-improving rounds (-1 = runner default 2)")
    parser.add_argument("--python", default=os.environ.get("FAST_PYTHON", sys.executable))
    args = parser.parse_args()
    ablation_tag, ablation_env = parse_ablation_flags(args.ablation, env=dict(os.environ))
    benchmark = normalize_benchmark_name(args.benchmark)
    track = normalize_track_name(args.track)
    perf_mode = normalize_perf_mode(args.perf_mode, benchmark=benchmark)
    initial_budget = args.initial_budget if args.initial_budget > 0 else 10800

    data_root = Path(args.data_root).expanduser().resolve()
    kb_root = Path(args.kernelbench_root).expanduser().resolve()
    out_root = Path(args.output_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    status_tsv = out_root / "status.tsv"
    cards = [int(c.strip()) for c in args.cards.split(",") if c.strip()]
    pooled_mode = bool(args.pooled or args.workers > 0)
    num_workers = args.workers if args.workers > 0 else (max(1, len(cards) * 2) if pooled_mode else len(cards))
    pool_dir = Path(args.npu_pool_dir).expanduser().resolve() if args.npu_pool_dir else (out_root / ".npu_pool")
    build_jobs = args.build_jobs if args.build_jobs > 0 else (4 if pooled_mode else 0)
    task_list = load_tasks(Path(args.tasks).expanduser().resolve())

    # In pooled mode, pre-filter obviously broken cards once at startup (keep all if probe unavailable)
    pool_cards = list(cards)
    if pooled_mode and len(cards) > 1:
        healthy_cards = [c for c in cards if _probe_card(c, args.python)]
        if healthy_cards:
            pool_cards = healthy_cards
    pool_cards_csv = ",".join(str(c) for c in pool_cards)

    lock = threading.Lock()
    cond = threading.Condition(lock)
    seq_counter = {"n": 0}
    pending_items: list[tuple[int, int, TaskState]] = []

    def enqueue(st: TaskState) -> None:
        with cond:
            seq_counter["n"] += 1
            pending_items.append((int(st.priority), seq_counter["n"], st))
            pending_items.sort(key=lambda item: (item[0], item[1]))
            cond.notify_all()

    def pop_eligible(card_id: int | None) -> TaskState | None:
        """Pop highest-priority task eligible for card_id without head-of-line starvation."""
        with cond:
            if not pending_items:
                cond.wait(timeout=1.0)
                return None
            if card_id is None:
                return pending_items.pop(0)[2]
            for idx, (_prio, _seq, st) in enumerate(pending_items):
                if card_id not in st.bad_cards or len(st.bad_cards) >= len(cards):
                    return pending_items.pop(idx)[2]
            # Every queued task currently blacklists this card; wait briefly without busy-spinning.
            cond.wait(timeout=2.0)
            return None

    all_states: list[TaskState] = []
    for level, name in task_list:
        task_out = out_root / level / name
        resume_init = bool(args.resume_existing and should_resume_existing(task_out))
        st = TaskState(
            level=level,
            name=name,
            out_dir=task_out,
            resume=resume_init,
            next_budget_s=initial_budget,
        )
        all_states.append(st)
        enqueue(st)

    inflight = {"count": len(all_states)}
    done_event = threading.Event()
    stop_requested = threading.Event()
    stop_reason: dict[str, str] = {"reason": ""}
    proc_lock = threading.Lock()
    active_procs: set[subprocess.Popen] = set()
    batch_deadline = (time.time() + int(args.batch_timeout)) if int(args.batch_timeout) > 0 else None
    if not all_states:
        done_event.set()

    def _on_signal(signum: int, _frame: object) -> None:
        stop_reason["reason"] = f"signal_{signum}"
        stop_requested.set()
        done_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    def terminate_all_active(grace_s: float = 10.0) -> None:
        with proc_lock:
            procs = list(active_procs)
        for p in procs:
            if p.poll() is None:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    try:
                        p.terminate()
                    except OSError:
                        pass
        end_wait = time.time() + max(0.2, grace_s)
        while time.time() < end_wait:
            if all(p.poll() is not None for p in procs):
                return
            time.sleep(0.1)
        for p in procs:
            if p.poll() is None:
                kill_process_group(p, grace_s=0.0)

    def emit(*cols: object) -> None:
        with lock:
            with status_tsv.open("a", encoding="utf-8") as stream:
                stream.write("\t".join(map(str, cols)) + "\n")

    def worker(slot: int, worker_idx: int) -> None:
        if args.stagger_seconds > 0 and worker_idx > 0:
            done_event.wait(timeout=worker_idx * args.stagger_seconds)
        while not done_event.is_set() and not stop_requested.is_set():
            if batch_deadline is not None and time.time() >= batch_deadline:
                stop_reason["reason"] = "batch_timeout"
                stop_requested.set()
                done_event.set()
                break
            task_state = pop_eligible(None if pooled_mode else slot)
            if task_state is None:
                continue
            if stop_requested.is_set() or (batch_deadline is not None and time.time() >= batch_deadline):
                enqueue(task_state)
                break

            if not pooled_mode:
                card = slot
                if not _probe_card(card, args.python):
                    emit("PROBE_FAIL", card, task_state.level, task_state.name, time.strftime("%F %T"))
                    task_state.bad_cards.add(card)
                    if len(task_state.bad_cards) < len(cards):
                        enqueue(task_state)
                    else:
                        task_state.status = "stopped_no_healthy_card"
                        with cond:
                            inflight["count"] -= 1
                            if inflight["count"] <= 0:
                                done_event.set()
                                cond.notify_all()
                    done_event.wait(timeout=5.0)
                    continue
                device_arg = str(card)
                slot_label = str(card)
                run_tag = f"c{card}"
                followup_card = card
            else:
                device_arg = "auto"
                slot_label = f"w{slot}"
                run_tag = f"w{slot}"
                followup_card = -1

            task_state.out_dir.mkdir(parents=True, exist_ok=True)
            task_state.attempts += 1
            budget = task_state.next_budget_s
            run_id = f"sched-{run_tag}-a{task_state.attempts}-{task_state.level}-{task_state.name.lower()}"
            cmd = [
                "bash", str(RUNNER),
                str(data_root / task_state.level / task_state.name),
                str(kb_root),
                "--target-soc", args.target_soc,
                "--device", device_arg,
                "--task-budget", str(max(60, budget)),
                "--full-timeout", str(args.full_timeout),
                "--workload-timeout", str(args.workload_timeout),
                "--compile-timeout", str(args.compile_timeout),
                "--ref-audit-timeout", str(args.ref_audit_timeout),
                "--ref-audit-limit", str(args.ref_audit_limit),
                "--build-gate-timeout", str(args.build_gate_timeout),
                "--repair-rounds", str(args.repair_rounds),
                "--min-repair-budget", str(args.min_repair_budget),
                "--provider", args.provider,
                "--model", args.model,
                "--base-url", args.base_url,
                "--api-key-env", args.api_key_env,
                "--operator-output-dir", str(task_state.out_dir),
                "--run-id", run_id,
            ]
            if pooled_mode:
                cmd += ["--npu-pool", pool_cards_csv]
            if build_jobs > 0:
                cmd += ["--build-jobs", str(build_jobs)]
            if benchmark != "npu_kernelbench":
                cmd += ["--benchmark", benchmark]
            if track != "ascendc":
                cmd += ["--track", track]
            if perf_mode != ("eval_only" if benchmark == "cann_bench" else "off"):
                cmd += ["--perf-mode", perf_mode]
            if args.perf_rounds > 0:
                cmd += ["--perf-rounds", str(args.perf_rounds)]
            if args.perf_reserve > 0:
                cmd += ["--perf-reserve", str(args.perf_reserve)]
            if args.perf_round_budget > 0:
                cmd += ["--perf-round-budget", str(args.perf_round_budget)]
            if str(args.perf_target_hap).strip():
                cmd += ["--perf-target-hap", str(args.perf_target_hap).strip()]
            if args.perf_max_stalls >= 0:
                cmd += ["--perf-max-stalls", str(args.perf_max_stalls)]
            if args.skip_ref_audit:
                cmd.append("--skip-ref-audit")
            if task_state.eval_only:
                cmd.append("--eval-only")
            elif task_state.resume:
                cmd.append("--resume")

            env = os.environ.copy()
            if ablation_tag != "full":
                env.update(ablation_env)
            input_cpu_override = bool(task_state.disable_input_cpu)
            if input_cpu_override:
                env["NPU_KB_INPUT_CPU"] = "0"
            else:
                env.setdefault("NPU_KB_INPUT_CPU", "1")
            used_input_cpu = env.get("NPU_KB_INPUT_CPU", "1")
            env.setdefault("SEAM_NPU_WAIT_TIMEOUT", str(max(1800, args.full_timeout)))
            if pooled_mode:
                env["SEAM_NPU_POOL"] = pool_cards_csv
                env["SEAM_NPU_POOL_DIR"] = str(pool_dir)
                if args.fast_reserve >= 0:
                    env["SEAM_NPU_FAST_RESERVE"] = str(args.fast_reserve)
            if benchmark == "cann_bench" and len(cards) > 1 and not env.get("SEAM_CANN_BENCH_VENV") and not env.get("SEAM_CANN_BENCH_VENV_BASE"):
                env["SEAM_CANN_BENCH_VENV_BASE"] = str(out_root / ".cann_bench_venvs")
            emit("START", slot_label, task_state.level, task_state.name, f"attempt={task_state.attempts}",
                 f"prio={task_state.priority}", f"resume={int(task_state.resume)}",
                 f"eval_only={int(task_state.eval_only)}", f"input_cpu={used_input_cpu}",
                 f"input_cpu_override={int(input_cpu_override)}", f"ablation={ablation_tag}",
                 f"benchmark={benchmark}", f"track={track}", f"perf_mode={perf_mode}",
                 f"budget={budget}", time.strftime("%F %T"))
            started = time.time()
            launcher_timeout = compute_launcher_timeout(
                budget=budget,
                full_timeout=args.full_timeout,
                repair_rounds=args.repair_rounds,
                eval_only=task_state.eval_only,
                extra_timeout=args.launcher_extra_timeout,
                perf_mode=perf_mode,
                perf_rounds=args.perf_rounds,
            )
            log_file = task_state.out_dir / f"launcher-a{task_state.attempts}.log"
            interrupted = False
            with log_file.open("w", encoding="utf-8") as log:
                with proc_lock:
                    if stop_requested.is_set() or (batch_deadline is not None and time.time() >= batch_deadline):
                        interrupted = True
                        proc = None
                    else:
                        proc = subprocess.Popen(
                            cmd,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        active_procs.add(proc)
                if proc is None:
                    code = 143 if stop_requested.is_set() else 124
                else:
                    try:
                        proc_deadline = started + launcher_timeout
                        if batch_deadline is not None:
                            proc_deadline = min(proc_deadline, batch_deadline)
                        while True:
                            if stop_requested.is_set():
                                interrupted = True
                                kill_process_group(proc, grace_s=10.0)
                                code = 143
                                break
                            rem = proc_deadline - time.time()
                            if rem <= 0:
                                if batch_deadline is not None and time.time() >= batch_deadline:
                                    interrupted = True
                                    stop_reason["reason"] = "batch_timeout"
                                    stop_requested.set()
                                    done_event.set()
                                kill_process_group(proc, grace_s=15.0)
                                code = 124
                                break
                            try:
                                code = int(proc.wait(timeout=min(1.0, rem)))
                                break
                            except subprocess.TimeoutExpired:
                                continue
                    finally:
                        with proc_lock:
                            active_procs.discard(proc)
            dur = int(time.time() - started)
            task_state.total_budget_used += dur

            if interrupted or stop_requested.is_set():
                task_state.status = f"stopped_{stop_reason.get('reason') or 'interrupted'}"
                emit("END", slot_label, task_state.level, task_state.name, f"attempt={task_state.attempts}",
                     f"exit={code}", f"dur={dur}s", f"triage={task_state.last_triage}",
                     f"action={task_state.status}", f"next_prio={task_state.priority}", time.strftime("%F %T"))
                with cond:
                    inflight["count"] -= 1
                    if inflight["count"] <= 0:
                        done_event.set()
                        cond.notify_all()
                break

            triage_path = task_state.out_dir / "workspace" / "triage.json"
            triage: dict = {}
            if triage_path.is_file():
                try:
                    if triage_path.stat().st_mtime >= started - 1.0:
                        triage = read_json(triage_path)
                except OSError:
                    triage = {}
            if not triage and code == 124:
                has_sol = should_resume_existing(task_state.out_dir)
                triage = {
                    "decision": "resume" if has_sol else "stop",
                    "reason": "launcher hard-timed out before triage.json was written",
                    "extra_budget_s": args.extra_budget,
                    "evidence": {"solution": has_sol, "diagnosis_fault_stage": "process"},
                }
            action, next_state = decide_followup(
                task_state,
                triage,
                card=followup_card,
                max_resumes=args.max_resumes,
                max_total_budget=args.max_total_budget,
                default_extra_budget=args.extra_budget,
                min_repair_budget=args.min_repair_budget,
                full_timeout=args.full_timeout,
                max_infra_retries=args.max_infra_retries,
            )
            emit("END", slot_label, task_state.level, task_state.name, f"attempt={task_state.attempts}",
                 f"exit={code}", f"dur={dur}s", f"input_cpu={used_input_cpu}",
                 f"triage={task_state.last_triage}",
                 f"action={action}", f"next_prio={task_state.priority}", time.strftime("%F %T"))

            if action == "requeue" and next_state is not None:
                enqueue(next_state)
            else:
                with cond:
                    inflight["count"] -= 1
                    if inflight["count"] <= 0:
                        done_event.set()
                        cond.notify_all()

    worker_slots = list(range(num_workers)) if pooled_mode else list(cards)
    threads = [threading.Thread(target=worker, args=(s, idx), daemon=True) for idx, s in enumerate(worker_slots)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        if batch_deadline is not None and time.time() >= batch_deadline and not stop_requested.is_set():
            stop_reason["reason"] = "batch_timeout"
            stop_requested.set()
            done_event.set()
        if stop_requested.is_set():
            with cond:
                cond.notify_all()
            terminate_all_active(grace_s=10.0)
            for t in threads:
                t.join(timeout=15.0)
            break
        done_event.wait(timeout=0.5)
    for t in threads:
        t.join(timeout=1.0)

    summary = []
    for s in all_states:
        run_meta = read_json(s.out_dir / "run.json")
        summary.append(
            {
                "level": s.level,
                "name": s.name,
                "benchmark": benchmark,
                "track": track,
                "perf_mode": perf_mode,
                "status": s.status,
                "attempts": s.attempts,
                "repair_resumes": s.repair_resumes,
                "infra_retries": s.infra_retries,
                "input_gen_retries": s.input_gen_retries,
                "last_pass_rate": s.last_pass_rate,
                "total_budget_used": s.total_budget_used,
                "last_triage": s.last_triage,
                "baseline_hap_score": run_meta.get("baseline_hap_score"),
                "best_hap_score": run_meta.get("best_hap_score"),
                "baseline_latency_us": run_meta.get("baseline_latency_us"),
                "best_latency_us": run_meta.get("best_latency_us"),
                "perf_rounds_used": run_meta.get("perf_rounds_used", 0),
                "perf_status": run_meta.get("perf_status", ""),
                "harness_tampered": bool(run_meta.get("harness_tampered", False)),
                "out_dir": str(s.out_dir),
            }
        )
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    emit("DONE", stop_reason.get("reason") or "completed", time.strftime("%F %T"))
    print(json.dumps({
        "output_root": str(out_root),
        "tasks": len(summary),
        "benchmark": benchmark,
        "track": track,
        "perf_mode": perf_mode,
        "ablation": ablation_tag,
        "stop_reason": stop_reason.get("reason") or "completed",
    }, ensure_ascii=False))
    return 124 if stop_reason.get("reason") == "batch_timeout" else (143 if stop_reason.get("reason", "").startswith("signal_") else 0)


if __name__ == "__main__":
    raise SystemExit(main())
