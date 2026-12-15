#!/usr/bin/env bash
# Thin kernel-agent loop: one persistent dsh session, all tools, task-level DDL,
# pre-flight reference audit, diagnostic subagent CLI, and timeout triage subagent.
set -euo pipefail

# Keep build/agent scratch off the shared /tmp filesystem.
RUNTIME_TMP="${SEAM_TMPDIR:-/opt/data/npu_kernelbench_runs/tmp}"
mkdir -p "$RUNTIME_TMP"
export TMPDIR="$RUNTIME_TMP"
export SEAM_AGENT_TMPDIR="$RUNTIME_TMP"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/opt/data/cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/opt/data/cache/pip}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/opt/data/cache/modelscope}"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$MODELSCOPE_CACHE"

usage() {
  cat <<'USAGE'
Usage:
  bash src/scripts/run_operator_agent.sh <TASK_DIR> <KERNELBENCH_ROOT> \
    --target-soc SOC --device N [options]

Options:
  --operator-output-dir DIR
  --run-id ID
  --provider NAME
  --model NAME
  --base-url URL
  --api-key-env NAME
  --task-budget SECONDS      Agent work deadline (default 10800)
  --full-timeout SECONDS     Authoritative post-agent full eval suite timeout (default 2400)
  --workload-timeout SEC     Per-workload timeout for npu-kernelbench eval (default SEAM_WORKLOAD_TIMEOUT or 900)
  --compile-timeout SEC      Compile timeout for npu-kernelbench eval (default SEAM_COMPILE_TIMEOUT or 600)
  --ref-audit-timeout SEC    Per-case timeout for pre-flight reference_audit.py (default SEAM_REF_AUDIT_TIMEOUT or 180)
  --ref-audit-limit N        Number of sampled workloads in pre-flight reference_audit.py (default SEAM_REF_AUDIT_LIMIT or 4)
  --build-gate-timeout SEC   Final build gate bootstrap timeout (default SEAM_BUILD_GATE_TIMEOUT or 600)
  --bash-timeout-ms MS       Default tool-bash timeoutMs in dsh patch (default SEAM_BASH_TIMEOUT_MS or 120000)
  --bash-max-timeout-ms MS   Max tool-bash timeoutMs cap in dsh patch (default max(task-budget, full-timeout)*1000)
  --profile NAME             dsh profile (default headless)
  --ensure-key               Export a key from /root/.local/share/opencode/auth.json
  --resume                   Continue in existing workspace (preserve sources/checkpoints/notes/analysis)
  --eval-only                Skip agent run; only run final build gate, full eval, diagnosis, and triage
  --skip-ref-audit           Skip pre-flight reference_audit.py
  --strict-ref-audit         Early-stop task if pre-flight reference_audit returns all_failed (default: advisory only)
  --no-diagnose-agent        Disable autonomous dsh inside post-run diagnose_agent.py
  --no-triage-agent          Disable autonomous dsh inside post-run triage_agent.py
  --no-sanitize              Disable conditional mssanitizer inside post-run diagnosis
  --repair-rounds N          In-budget diagnose->repair->full closed-loop rounds (default 1)
  --repair-reserve SEC       Optional budget explicitly reserved for post-full repair (default 0; full eval time never deducts from remaining agent budget)
  --min-repair-budget SEC    Minimum remaining budget to start a repair round (default 900)
  --npu-pool CARDS           Comma-separated NPU pool when --device auto (default SEAM_NPU_POOL or 0..7)
  --build-jobs N             Default cmake --build -j parallelism (exported as SEAM_BUILD_JOBS)
  --benchmark NAME           Benchmark suite: npu_kernelbench (default) or cann_bench
  --track NAME               Implementation track: ascendc (default), tilelang, pypto, or triton
  --perf-mode MODE           Perf phase: off, eval_only, or optimize (auto: off for npu_kernelbench, eval_only for cann_bench)
  --perf-rounds N            Stage 2 correctness-locked performance optimization rounds when --perf-mode optimize (default 2)
  --perf-reserve SEC         Budget reserved for Stage 2 performance optimization when --perf-mode optimize (default 1800)
  --perf-round-budget SEC    Max budget per single Stage 2 perf round (default 1800; 0 = uncapped)
  --perf-target-hap FLOAT    Auto-skip remaining Stage 2 rounds once best HAP reaches target (default 0.90; 0 = disabled)
  --perf-max-stalls N        Early-stop Stage 2 after N consecutive non-improving/rolled-back rounds (default 2; 0 = disabled)
  --min-perf-budget SEC      Minimum remaining budget to start a Stage 2 perf round (default 600)
  -h, --help
USAGE
}

TASK_DIR="${1:-}"; KB_ROOT="${2:-}"; shift 2 2>/dev/null || true
[[ -n "$TASK_DIR" && -n "$KB_ROOT" ]] || { usage >&2; exit 2; }

TARGET_SOC=""; DEVICE=""; OUT=""; RUN_ID=""
PROVIDER="${SEAM_PROVIDER:-chuangzhi}"
MODEL="${SEAM_MODEL:-deepseek-v4-flash-0731}"
BASE_URL="${SEAM_BASE_URL:-https://apicz.boyuerichdata.com/v1}"
API_KEY_ENV="${SEAM_API_KEY_ENV:-CHUANGZHI_KEY}"
TASK_BUDGET="${SEAM_TASK_BUDGET:-}"
TASK_BUDGET_SET=0
FULL_TIMEOUT="${SEAM_FULL_TIMEOUT:-2400}"
WORKLOAD_TIMEOUT="${SEAM_WORKLOAD_TIMEOUT:-900}"
COMPILE_TIMEOUT="${SEAM_COMPILE_TIMEOUT:-600}"
REF_AUDIT_TIMEOUT="${SEAM_REF_AUDIT_TIMEOUT:-180}"
REF_AUDIT_LIMIT="${SEAM_REF_AUDIT_LIMIT:-4}"
BUILD_GATE_TIMEOUT="${SEAM_BUILD_GATE_TIMEOUT:-600}"
BASH_TIMEOUT_MS="${SEAM_BASH_TIMEOUT_MS:-120000}"
BASH_MAX_TIMEOUT_MS="${SEAM_BASH_MAX_TIMEOUT_MS:-}"
PROFILE="${SEAM_DSH_PROFILE:-headless}"
ENSURE_KEY=0
RESUME=0
EVAL_ONLY=0
SKIP_REF_AUDIT=0
STRICT_REF_AUDIT="${SEAM_STRICT_REF_AUDIT:-0}"
NO_DIAGNOSE_AGENT=0
NO_TRIAGE_AGENT=0
NO_SANITIZE=0
REPAIR_ROUNDS="${SEAM_REPAIR_ROUNDS:-1}"
REPAIR_RESERVE="${SEAM_REPAIR_RESERVE:-0}"
MIN_REPAIR_BUDGET="${SEAM_MIN_REPAIR_BUDGET:-900}"
NPU_POOL="${SEAM_NPU_POOL:-0,1,2,3,4,5,6,7}"
BUILD_JOBS="${SEAM_BUILD_JOBS:-}"
BENCHMARK="${SEAM_BENCHMARK:-npu_kernelbench}"
TRACK="${SEAM_TRACK:-ascendc}"
PERF_MODE="${SEAM_PERF_MODE:-}"
PERF_ROUNDS="${SEAM_PERF_ROUNDS:-}"
PERF_RESERVE="${SEAM_PERF_RESERVE:-}"
PERF_ROUND_BUDGET="${SEAM_PERF_ROUND_BUDGET:-1800}"
PERF_TARGET_HAP="${SEAM_PERF_TARGET_HAP:-0.90}"
PERF_MAX_STALLS="${SEAM_PERF_MAX_STALLS:-2}"
MIN_PERF_BUDGET="${SEAM_MIN_PERF_BUDGET:-600}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-soc) TARGET_SOC="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --operator-output-dir) OUT="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --provider) PROVIDER="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
    --task-budget) TASK_BUDGET="$2"; TASK_BUDGET_SET=1; shift 2 ;;
    --full-timeout) FULL_TIMEOUT="$2"; shift 2 ;;
    --workload-timeout) WORKLOAD_TIMEOUT="$2"; shift 2 ;;
    --compile-timeout) COMPILE_TIMEOUT="$2"; shift 2 ;;
    --ref-audit-timeout) REF_AUDIT_TIMEOUT="$2"; shift 2 ;;
    --ref-audit-limit) REF_AUDIT_LIMIT="$2"; shift 2 ;;
    --build-gate-timeout) BUILD_GATE_TIMEOUT="$2"; shift 2 ;;
    --bash-timeout-ms) BASH_TIMEOUT_MS="$2"; shift 2 ;;
    --bash-max-timeout-ms) BASH_MAX_TIMEOUT_MS="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --ensure-key) ENSURE_KEY=1; shift ;;
    --resume) RESUME=1; shift ;;
    --eval-only) EVAL_ONLY=1; RESUME=1; shift ;;
    --skip-ref-audit) SKIP_REF_AUDIT=1; shift ;;
    --strict-ref-audit) STRICT_REF_AUDIT=1; shift ;;
    --no-diagnose-agent) NO_DIAGNOSE_AGENT=1; shift ;;
    --no-triage-agent) NO_TRIAGE_AGENT=1; shift ;;
    --no-sanitize) NO_SANITIZE=1; shift ;;
    --repair-rounds) REPAIR_ROUNDS="$2"; shift 2 ;;
    --repair-reserve) REPAIR_RESERVE="$2"; shift 2 ;;
    --min-repair-budget) MIN_REPAIR_BUDGET="$2"; shift 2 ;;
    --npu-pool) NPU_POOL="$2"; shift 2 ;;
    --build-jobs) BUILD_JOBS="$2"; shift 2 ;;
    --benchmark) BENCHMARK="$2"; shift 2 ;;
    --track) TRACK="$2"; shift 2 ;;
    --perf-mode) PERF_MODE="$2"; shift 2 ;;
    --perf-rounds) PERF_ROUNDS="$2"; shift 2 ;;
    --perf-reserve) PERF_RESERVE="$2"; shift 2 ;;
    --perf-round-budget) PERF_ROUND_BUDGET="$2"; shift 2 ;;
    --perf-target-hap) PERF_TARGET_HAP="$2"; shift 2 ;;
    --perf-max-stalls) PERF_MAX_STALLS="$2"; shift 2 ;;
    --min-perf-budget) MIN_PERF_BUDGET="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$BENCHMARK" in
  npu_kernelbench|npu-kernelbench|kernelbench) BENCHMARK="npu_kernelbench" ;;
  cann_bench|cann-bench|cannbench) BENCHMARK="cann_bench" ;;
  *) echo "unknown --benchmark: $BENCHMARK (valid: npu_kernelbench, cann_bench)" >&2; exit 2 ;;
esac
case "$TRACK" in
  ascendc|ascend_c|ascend-c) TRACK="ascendc" ;;
  tilelang|tilelang_ascend|tilelang-ascend) TRACK="tilelang" ;;
  pypto|pto) TRACK="pypto" ;;
  triton|triton_ascend|triton-ascend) TRACK="triton" ;;
  *) echo "unknown --track: $TRACK (valid: ascendc, tilelang, pypto, triton)" >&2; exit 2 ;;
esac
if [[ -z "$PERF_MODE" ]]; then
  if [[ "$BENCHMARK" == "cann_bench" ]]; then
    PERF_MODE="eval_only"
  else
    PERF_MODE="off"
  fi
fi
case "$PERF_MODE" in
  off|eval_only|optimize) ;;
  *) echo "unknown --perf-mode: $PERF_MODE (valid: off, eval_only, optimize)" >&2; exit 2 ;;
esac
if [[ -z "$TASK_BUDGET" ]]; then
  TASK_BUDGET="10800"
fi
if [[ -z "$PERF_ROUNDS" ]]; then
  if [[ "$BENCHMARK" == "cann_bench" && "$PERF_MODE" == "optimize" ]]; then
    PERF_ROUNDS="2"
  else
    PERF_ROUNDS="0"
  fi
fi
if [[ -z "$PERF_RESERVE" ]]; then
  if [[ "$BENCHMARK" == "cann_bench" && "$PERF_MODE" == "optimize" ]]; then
    PERF_RESERVE="1800"
  else
    PERF_RESERVE="0"
  fi
fi
export SEAM_BENCHMARK="$BENCHMARK"
export SEAM_TRACK="$TRACK"
export SEAM_PERF_MODE="$PERF_MODE"

[[ -n "$TARGET_SOC" ]] || { echo "--target-soc is required" >&2; exit 2; }
[[ -n "$DEVICE" ]] || { echo "--device is required" >&2; exit 2; }
export SEAM_NPU_POOL="$NPU_POOL"
export SEAM_WORKLOAD_TIMEOUT="$WORKLOAD_TIMEOUT"
export SEAM_COMPILE_TIMEOUT="$COMPILE_TIMEOUT"
if [[ -n "$BUILD_JOBS" ]]; then
  export SEAM_BUILD_JOBS="$BUILD_JOBS"
fi
TASK_DIR="$(cd "$TASK_DIR" && pwd -P)"
KB_ROOT="$(cd "$KB_ROOT" && pwd -P)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
TASK_NAME="$(basename "$TASK_DIR")"
TASK_LOWER="$(python3 -c 'import sys; print(sys.argv[1].lower())' "$TASK_NAME")"
RUN_ID="${RUN_ID:-${TASK_LOWER}-$(date '+%Y%m%d-%H%M%S')}"
OUT="${OUT:-/opt/data/npu_kernelbench_runs/agent-loop/$RUN_ID}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd -P)"
WORKSPACE="$OUT/workspace"

if [[ "$RESUME" == "1" && -d "$WORKSPACE" ]]; then
  echo "Resuming existing workspace: $WORKSPACE" >> "$OUT/agent.log"
  mkdir -p "$WORKSPACE/candidates" "$WORKSPACE/evaluations" "$WORKSPACE/subagents" \
    "$WORKSPACE/selftest/change_requests" "$WORKSPACE/best" "$WORKSPACE/analysis" "$OUT/tmp"
  touch "$WORKSPACE/notes.md" "$WORKSPACE/experiments.md" "$WORKSPACE/research.md"
else
  rm -rf "$WORKSPACE"
  cp -a "$TASK_DIR" "$WORKSPACE"
  rm -f "$WORKSPACE/solution.json"
  mkdir -p "$WORKSPACE/candidates" "$WORKSPACE/evaluations" "$WORKSPACE/subagents" \
    "$WORKSPACE/selftest/change_requests" "$WORKSPACE/best" "$WORKSPACE/analysis" "$OUT/tmp"
  touch "$WORKSPACE/notes.md" "$WORKSPACE/experiments.md"
  cat > "$WORKSPACE/research.md" <<'EOF'
# Research log

Record broad or multi-file reads here. Small targeted reads can stay in notes
and experiments; they do not need an entry.

| Question | Decision this read changes | Target path/symbol | Result | Still open? |
|---|---|---|---|---|
EOF

  cat > "$WORKSPACE/selftest/README.md" <<'EOF'
# Selftest (diagnostic, on demand)

Write tests only when they reduce uncertainty: new dtype/layout, tail/non-last dim,
runtime error, smoke-passed/full-failed, or before full.

Files:
  plan.md          what risks are covered
  cases.json       structured cases
  run_selftest.py  test runner

run_selftest.py may be a plain Python test: exit 0 on success, non-zero on failure.
If you also write JSON to $SELFTEST_JSON_OUT, selftest_eval can report cases/coverage:
  {"status":"passed|failed",
   "metrics":{"total":8,"passed":7},
   "cases":[{"id":"case-001","status":"PASSED|INCORRECT|RUNTIME_ERROR",...}],
   "coverage":{"dtypes":[...],"ranks":[...],"has_tail":true}}

Run:
  python <seam>/src/scripts/selftest_eval.py --task <workspace> \
    --feedback <workspace>/feedback.jsonl

The first run freezes plan.md + cases.json + run_selftest.py in tests.lock.
To change a frozen test, submit a request, then have a reviewer approve it:
  python <seam>/src/scripts/selftest_guard.py --task <workspace> request \
    --case case-001 --reason "reference semantics wrong" --requested-by agent
  python <seam>/src/scripts/selftest_guard.py --task <workspace> approve <id> \
    --reviewer reviewer --note "..."
Never weaken tolerance, delete a failing case, or change expected to candidate output.
EOF
fi

# Ensure workspace has a lean config.json so full eval does not fall back to
# npu-kernelbench's default warmup_runs=5, iterations=10 (15x ref profiling bloat).
if [[ ! -f "$WORKSPACE/config.json" ]]; then
  cat > "$WORKSPACE/config.json" <<EOF
{
  "benchmark_reference": ${SEAM_BENCHMARK_REFERENCE:-true},
  "warmup_runs": ${SEAM_WARMUP_RUNS:-0},
  "iterations": ${SEAM_EVAL_ITERATIONS:-1},
  "seed": ${SEAM_EVAL_SEED:-200}
}
EOF
fi

if [[ -n "${SEAM_REPLAY_UUIDS:-}" ]]; then
  python3 - "$WORKSPACE/replay.json" "$SEAM_REPLAY_UUIDS" <<'PY'
import json, sys
path, raw = sys.argv[1], sys.argv[2]
items = [item.strip() for item in raw.split(',') if item.strip()]
open(path, 'w').write(json.dumps({"failed_uuids": items}, ensure_ascii=False) + "\n")
PY
fi

# Ablation switches (all 0 by default; zero impact on normal SEAM runs).
# SEAM_ABLATION_BARE=1 enables all 4 component ablations for the Bare Agent baseline.
ABLATION_BARE="${SEAM_ABLATION_BARE:-0}"
ABLATION_NO_KB="${SEAM_ABLATION_NO_KB:-0}"
ABLATION_NO_DIAG="${SEAM_ABLATION_NO_DIAG:-0}"
ABLATION_NO_MULTISTAGE="${SEAM_ABLATION_NO_MULTISTAGE:-0}"
ABLATION_NO_FAST_ITER="${SEAM_ABLATION_NO_FAST_ITER:-0}"
if [[ "$ABLATION_BARE" == "1" ]]; then
  ABLATION_NO_KB="1"
  ABLATION_NO_DIAG="1"
  ABLATION_NO_MULTISTAGE="1"
  ABLATION_NO_FAST_ITER="1"
fi
export SEAM_ABLATION_BARE="$ABLATION_BARE"
export SEAM_ABLATION_NO_KB="$ABLATION_NO_KB"
export SEAM_ABLATION_NO_DIAG="$ABLATION_NO_DIAG"
export SEAM_ABLATION_NO_MULTISTAGE="$ABLATION_NO_MULTISTAGE"
export SEAM_ABLATION_NO_FAST_ITER="$ABLATION_NO_FAST_ITER"
if [[ "$ABLATION_NO_KB" == "1" ]]; then
  export SEAM_DISABLE_KB_HINTS="1"
fi
ABLATION_TAG="full"
if [[ "$ABLATION_BARE" == "1" ]]; then
  ABLATION_TAG="bare"
else
  _ab_parts=()
  [[ "$ABLATION_NO_KB" == "1" ]] && _ab_parts+=("no_kb")
  [[ "$ABLATION_NO_DIAG" == "1" ]] && _ab_parts+=("no_diag")
  [[ "$ABLATION_NO_MULTISTAGE" == "1" ]] && _ab_parts+=("no_multistage")
  [[ "$ABLATION_NO_FAST_ITER" == "1" ]] && _ab_parts+=("no_fast_iter")
  if [[ ${#_ab_parts[@]} -gt 0 ]]; then
    ABLATION_TAG=$(IFS=,; echo "${_ab_parts[*]}")
  fi
fi

# Auto-build local CANN 8.3.RC1 KB index once with file lock (safe for 8 concurrent cards),
# and refresh the default index automatically whenever distilled cards/*.md are updated via git pull.
DEFAULT_KB_DB="$REPO_ROOT/knowledge/ascendc_8.3rc1/index/kb.sqlite"
KB_DB_PATH="${SEAM_ASCENDC_KB:-$DEFAULT_KB_DB}"
if [[ "${SEAM_SKIP_KB_BUILD:-0}" != "1" && "$ABLATION_NO_KB" != "1" && "$TRACK" == "ascendc" ]]; then
  python3 - "$REPO_ROOT/src/scripts/build_ascendc_kb.py" "$KB_DB_PATH" "$REPO_ROOT/knowledge/ascendc_8.3rc1/cards" "$DEFAULT_KB_DB" >> "$OUT/agent.log" 2>&1 <<'PY' || true
import fcntl, subprocess, sys
from pathlib import Path
script, db_path, cards_dir, default_db = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
db_path.parent.mkdir(parents=True, exist_ok=True)
def _stale() -> bool:
    if not db_path.is_file():
        return True
    if db_path.resolve() == default_db.resolve() and cards_dir.is_dir():
        db_mtime = db_path.stat().st_mtime
        return any(c.stat().st_mtime > db_mtime for c in cards_dir.glob("*.md"))
    return False
if _stale():
    with open(db_path.parent / ".build.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if _stale():
            subprocess.run([sys.executable, script, "--output", str(db_path)], check=False)
PY
fi

CARD_EXTRA_ARGS=()
[[ "$ABLATION_NO_KB" == "1" ]] && CARD_EXTRA_ARGS+=(--no-kb)
[[ "$ABLATION_NO_MULTISTAGE" == "1" ]] && CARD_EXTRA_ARGS+=(--no-reference-unfold)
if [[ "$BENCHMARK" == "cann_bench" ]]; then
  python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" task-card \
    --task "$TASK_DIR" --output "$WORKSPACE/task_card" --track "$TRACK" \
    --kb-db "$KB_DB_PATH" ${CARD_EXTRA_ARGS[@]+"${CARD_EXTRA_ARGS[@]}"} >> "$OUT/agent.log" 2>&1
elif [[ ! -d "$WORKSPACE/task_card" || ! -f "$WORKSPACE/task_card/boundary_profile.json" ]]; then
  python3 "$REPO_ROOT/src/scripts/make_task_card.py" \
    --task "$TASK_DIR" --output "$WORKSPACE/task_card" --kb-db "$KB_DB_PATH" ${CARD_EXTRA_ARGS[@]+"${CARD_EXTRA_ARGS[@]}"} >> "$OUT/agent.log" 2>&1
else
  # Always refresh KB/reference.py, and auto-upgrade stale legacy task_card schemas on --resume!
  python3 "$REPO_ROOT/src/scripts/make_task_card.py" \
    --task "$WORKSPACE" --output "$WORKSPACE/task_card" --kb-db "$KB_DB_PATH" --upgrade-if-stale ${CARD_EXTRA_ARGS[@]+"${CARD_EXTRA_ARGS[@]}"} >> "$OUT/agent.log" 2>&1 || true
fi

if [[ "$ENSURE_KEY" == "1" && -z "${!API_KEY_ENV:-}" ]]; then
  export "$API_KEY_ENV=$(python3 -c "import json;print(json.load(open('/root/.local/share/opencode/auth.json'))['deepseek']['key'])")"
fi
if [[ "$EVAL_ONLY" != "1" && -z "${!API_KEY_ENV:-}" ]]; then
  echo "API key env $API_KEY_ENV is empty" >&2
  exit 2
fi

HAP_SCORE=""
LATENCY_US=""
BASELINE_HAP_SCORE=""
BASELINE_LATENCY_US=""
BEST_HAP_SCORE=""
BEST_LATENCY_US=""
BEST_PERF_PASSED=0
BEST_PERF_STATUS=""
PERF_ROUNDS_USED=0
PERF_STATUS=""
HARNESS_TAMPERED=0
HARNESS_GIT_BEFORE=""
if [[ -d "$REPO_ROOT/.git" ]]; then
  HARNESS_GIT_BEFORE=$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)
fi

check_harness_integrity() {
  if [[ ! -d "$REPO_ROOT/.git" ]]; then
    return 0
  fi
  local after
  after=$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)
  if [[ "$after" != "$HARNESS_GIT_BEFORE" ]]; then
    HARNESS_TAMPERED=1
    echo "CRITICAL GOVERNANCE WARNING: HARNESS_TAMPER_DETECTED — files under $REPO_ROOT changed during agent run!" >> "$OUT/agent.log"
    printf '%s\n' "$after" >> "$OUT/agent.log"
  fi
}

snapshot_best_perf() {
  if [[ ! -d "$WORKSPACE/submission" ]]; then
    return 0
  fi
  rm -rf "$WORKSPACE/best_perf/submission" "$WORKSPACE/best_perf/eval_snapshot"
  mkdir -p "$WORKSPACE/best_perf/eval_snapshot"
  cp -a "$WORKSPACE/submission" "$WORKSPACE/best_perf/submission"
  for rel in evaluations/result.json evaluations/perf_result.json evaluations/perf_summary.md replay.json; do
    if [[ -f "$WORKSPACE/$rel" ]]; then
      mkdir -p "$WORKSPACE/best_perf/eval_snapshot/$(dirname "$rel")"
      cp -a "$WORKSPACE/$rel" "$WORKSPACE/best_perf/eval_snapshot/$rel"
    fi
  done
  python3 - "$WORKSPACE/best_perf/perf_meta.json" "$BEST_HAP_SCORE" "$BEST_LATENCY_US" "${BEST_PERF_PASSED:-0}" "${BEST_PERF_STATUS:-}" <<'PY' 2>/dev/null || true
import json, sys
p, h, l, passed, status = sys.argv[1:6]
open(p, "w", encoding="utf-8").write(json.dumps({
    "hap_score": float(h) if h else None,
    "latency_us": float(l) if l else None,
    "perf_passed": int(passed) if passed else 0,
    "perf_status": status,
}, indent=2) + "\n")
PY
}

restore_best_perf() {
  if [[ -d "$WORKSPACE/best_perf/submission" ]]; then
    rm -rf "$WORKSPACE/submission"
    cp -a "$WORKSPACE/best_perf/submission" "$WORKSPACE/submission"
  fi
  for rel in evaluations/result.json evaluations/perf_result.json evaluations/perf_summary.md replay.json; do
    if [[ -f "$WORKSPACE/best_perf/eval_snapshot/$rel" ]]; then
      mkdir -p "$WORKSPACE/$(dirname "$rel")"
      cp -a "$WORKSPACE/best_perf/eval_snapshot/$rel" "$WORKSPACE/$rel"
    fi
  done
}

write_run_json() {
  local triage_dec="${1:-}"
  local ref_status="${2:-}"
  python3 - "$OUT/run.json" "$RUN_ID" "$TASK_NAME" "$ATTEMPTS" "$RC" "$DUR" \
    "$REVIEW_RC" "$BUILD_GATE" "$triage_dec" "$FULL_RC" "$FULL_DUR" \
    "$WORKSPACE" "$ref_status" "$RESUME" "$EVAL_ONLY" "$REPAIR_ROUNDS_USED" "${DSH_API_ERROR:-0}" \
    "$ABLATION_TAG" "$ABLATION_BARE" "$ABLATION_NO_KB" "$ABLATION_NO_DIAG" "$ABLATION_NO_MULTISTAGE" "$ABLATION_NO_FAST_ITER" \
    "$BENCHMARK" "$TRACK" "$PERF_MODE" "$HAP_SCORE" "$LATENCY_US" "$PERF_STATUS" "$HARNESS_TAMPERED" \
    "$PERF_ROUNDS_USED" "$BASELINE_HAP_SCORE" "$BASELINE_LATENCY_US" "$BEST_HAP_SCORE" "$BEST_LATENCY_US" <<'PY'
import json, sys
(
    path, run_id, task, attempts, rc, dur, review_rc, build_gate,
    triage_dec, full_rc, full_dur, workspace, ref_status, resume, eval_only, repair_rounds_used, dsh_api_error,
    ab_tag, ab_bare, ab_no_kb, ab_no_diag, ab_no_ms, ab_no_fi,
    benchmark, track, perf_mode, hap_raw, lat_raw, perf_status, harness_tampered,
    perf_rounds_used, base_hap_raw, base_lat_raw, best_hap_raw, best_lat_raw,
) = sys.argv[1:]
def _opt_float(raw: str):
    raw = raw.strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None
data = {
    "run_id": run_id,
    "task": task,
    "benchmark": benchmark,
    "track": track,
    "perf_mode": perf_mode,
    "agent_attempts": int(attempts),
    "agent_exit": int(rc),
    "agent_duration_s": int(dur),
    "review_exit": int(review_rc),
    "build_gate": int(build_gate),
    "reference_audit": ref_status,
    "triage_decision": triage_dec,
    "full_exit": int(full_rc),
    "full_duration_s": int(full_dur),
    "hap_score": _opt_float(hap_raw),
    "latency_us": _opt_float(lat_raw),
    "baseline_hap_score": _opt_float(base_hap_raw),
    "baseline_latency_us": _opt_float(base_lat_raw),
    "best_hap_score": _opt_float(best_hap_raw),
    "best_latency_us": _opt_float(best_lat_raw),
    "perf_rounds_used": int(perf_rounds_used),
    "perf_status": perf_status,
    "harness_tampered": bool(int(harness_tampered)),
    "repair_rounds_used": int(repair_rounds_used),
    "dsh_api_error": bool(int(dsh_api_error)),
    "resume": bool(int(resume)),
    "eval_only": bool(int(eval_only)),
    "ablation": {
        "tag": ab_tag,
        "bare": bool(int(ab_bare)),
        "no_kb": bool(int(ab_no_kb)),
        "no_diag": bool(int(ab_no_diag)),
        "no_multistage": bool(int(ab_no_ms)),
        "no_fast_iter": bool(int(ab_no_fi)),
    },
    "workspace": workspace,
}
open(path, "w", encoding="utf-8").write(json.dumps(data, ensure_ascii=False) + "\n")
PY
}

# Pre-flight Reference Audit (Idea 3): catch broken/NaN reference before burning budget.
REF_AUDIT_STATUS="skipped"
REF_AUDIT_RC=0
EXISTING_REF_STATUS=""
if [[ -f "$WORKSPACE/task_card/reference_audit.json" ]]; then
  EXISTING_REF_STATUS=$(python3 -c "import json; print(json.load(open('$WORKSPACE/task_card/reference_audit.json')).get('overall_status',''))" 2>/dev/null || echo "")
fi
NEED_REF_AUDIT=0
if [[ "$BENCHMARK" == "npu_kernelbench" && "$SKIP_REF_AUDIT" != "1" && "$EVAL_ONLY" != "1" ]]; then
  if [[ ! -f "$WORKSPACE/task_card/reference_audit.json" ]]; then
    NEED_REF_AUDIT=1
  elif [[ "$STRICT_REF_AUDIT" != "1" && "$EXISTING_REF_STATUS" == "timeout_inconclusive" ]]; then
    NEED_REF_AUDIT=1
  fi
fi
if [[ "$NEED_REF_AUDIT" == "1" ]]; then
  echo "pre-flight reference audit..." >> "$OUT/agent.log"
  set +e
  python3 "$REPO_ROOT/src/scripts/reference_audit.py" \
    --task "$WORKSPACE" --device "$DEVICE" \
    --limit "$REF_AUDIT_LIMIT" --per-case-timeout "$REF_AUDIT_TIMEOUT" \
    --kernelbench-root "$KB_ROOT" >> "$OUT/agent.log" 2>&1
  REF_AUDIT_RC=$?
  set -e
fi
if [[ -f "$WORKSPACE/task_card/reference_audit.json" ]]; then
  REF_AUDIT_STATUS=$(python3 -c "import json; print(json.load(open('$WORKSPACE/task_card/reference_audit.json')).get('overall_status',''))" 2>/dev/null || echo "")
fi

ATTEMPTS=0
RC=0
DUR=0
REVIEW_RC=0
BUILD_GATE=0
FULL_RC=2
FULL_DUR=0
REPAIR_ROUNDS_USED=0
DSH_API_ERROR=0

if [[ "$STRICT_REF_AUDIT" == "1" && ( "$REF_AUDIT_RC" -eq 2 || "$REF_AUDIT_STATUS" == "all_failed" ) ]]; then
  echo "early stop (strict): pre-flight reference audit failed on all sampled cases" >> "$OUT/agent.log"
  FULL_RC=5
  write_run_json "" "$REF_AUDIT_STATUS"
  python3 "$REPO_ROOT/src/scripts/triage_agent.py" \
    --task "$WORKSPACE" --device "$DEVICE" --output "$WORKSPACE/triage.json" >> "$OUT/agent.log" 2>&1 || true
  TRIAGE_DECISION=$(python3 -c "import json; print(json.load(open('$WORKSPACE/triage.json')).get('decision',''))" 2>/dev/null || true)
  write_run_json "$TRIAGE_DECISION" "$REF_AUDIT_STATUS"
  echo "early stop (reference audit all_failed) triage=$TRIAGE_DECISION log=$OUT/agent.log"
  exit 0
elif [[ "$REF_AUDIT_STATUS" == "all_failed" || "$REF_AUDIT_STATUS" == "nan_inf_detected" || "$REF_AUDIT_STATUS" == "timeout_inconclusive" ]]; then
  echo "advisory reference audit status=$REF_AUDIT_STATUS (continuing; see task_card/reference_audit.md)" >> "$OUT/agent.log"
fi

if [[ -z "$BASH_MAX_TIMEOUT_MS" ]]; then
  MAX_SEC=$((TASK_BUDGET > FULL_TIMEOUT ? TASK_BUDGET : FULL_TIMEOUT))
  BASH_MAX_TIMEOUT_MS=$((MAX_SEC * 1000))
  if (( BASH_MAX_TIMEOUT_MS < 600000 )); then BASH_MAX_TIMEOUT_MS=600000; fi
  if (( BASH_MAX_TIMEOUT_MS > 86400000 )); then BASH_MAX_TIMEOUT_MS=86400000; fi
fi
if (( BASH_TIMEOUT_MS > BASH_MAX_TIMEOUT_MS )); then
  BASH_TIMEOUT_MS="$BASH_MAX_TIMEOUT_MS"
fi

PATCH="$OUT/$RUN_ID.patch.yml"
PROMPT="$OUT/$RUN_ID.prompt.txt"
cat > "$PATCH" <<EOF
- id: tool-bash
  disabled: false
- id: bash-sandbox
  config:
    timeoutMs: $BASH_TIMEOUT_MS
    maxTimeoutMs: $BASH_MAX_TIMEOUT_MS
- id: tool-fs
  disabled: false
- id: tool-fs-search
  disabled: false
- id: tool-subagent
  disabled: false
- id: llm-pi-ai
  config:
    providers:
      $PROVIDER:
        displayName: $PROVIDER
        api: openai-completions
        baseURL: $BASE_URL
        apiKeyEnv: $API_KEY_ENV
        models:
          - id: $MODEL
            contextWindow: 262144
- id: agent-default-model
  config:
    provider: $PROVIDER
    model: $MODEL
EOF

NOW=$(date +%s)
# Optional explicit repair reserve (default 0: Phase 1 gets 100% of TASK_BUDGET; full eval
# wall time is never deducted from remaining agent budget).
REPAIR_RESERVE="${REPAIR_RESERVE:-0}"
if (( REPAIR_RESERVE < 0 || REPAIR_RESERVE >= TASK_BUDGET )); then
  REPAIR_RESERVE=0
fi
PERF_RESERVE="${PERF_RESERVE:-0}"
if (( PERF_RESERVE < 0 )); then
  PERF_RESERVE=0
fi
if (( PERF_RESERVE > TASK_BUDGET / 3 )); then
  PERF_RESERVE=$((TASK_BUDGET / 3))
fi
TOTAL_RESERVE=$((REPAIR_RESERVE + PERF_RESERVE))
if (( TOTAL_RESERVE >= TASK_BUDGET )); then
  PERF_RESERVE=0
  TOTAL_RESERVE="$REPAIR_RESERVE"
fi
PHASE1_BUDGET=$((TASK_BUDGET - TOTAL_RESERVE))
DEADLINE=$((NOW + PHASE1_BUDGET))
DEADLINE_HUMAN=$(python3 -c "import datetime; print(datetime.datetime.fromtimestamp($DEADLINE).strftime('%Y-%m-%d %H:%M:%S'))")

_raw_feedback_summary() {
  python3 - "$WORKSPACE/final-feedback.jsonl" <<'PY' 2>/dev/null || true
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(0)
last = {}
for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
    if ln.strip():
        try:
            last = json.loads(ln)
        except json.JSONDecodeError:
            pass
if not last:
    raise SystemExit(0)
fails = [str(f.get("workload")) for f in (last.get("failures") or []) if isinstance(f, dict) and f.get("workload")]
print(f"Latest full summary: {last.get('summary') or last.get('status')}")
if fails:
    print(f"Failing UUIDs ({len(fails)}): {', '.join(fails[:10])}")
PY
}

RESUME_SECTION=""
if [[ "$RESUME" == "1" && "$EVAL_ONLY" != "1" ]]; then
  RESUME_GOAL=$(python3 -c "import json; print(json.load(open('$WORKSPACE/triage.json')).get('resume_goal',''))" 2>/dev/null || true)
  if [[ "$ABLATION_NO_DIAG" == "1" ]]; then
    RESUME_NEXT_ACTION=$(_raw_feedback_summary)
    RESUME_READ_LINE="- Read final-feedback.jsonl, notes.md, and existing op_host/op_kernel/main.py FIRST."
  else
    RESUME_NEXT_ACTION=$(python3 "$REPO_ROOT/src/scripts/replay_full.py" \
      --task "$WORKSPACE" --repo-root "$REPO_ROOT" --device "$DEVICE" --print-next-action 2>/dev/null || true)
    RESUME_READ_LINE="- Read analysis/diagnosis.md, analysis/failure-card.md, replay.json, triage.json, $([[ "$ABLATION_NO_MULTISTAGE" != "1" ]] && echo "task_card/reference.py, ")$([[ "$ABLATION_NO_KB" != "1" ]] && echo "task_card/kb_context.md, ")notes.md, and existing checkpoints/ or best/ FIRST."
  fi
  RESUME_KB_LINE=""
  if [[ "$ABLATION_NO_KB" != "1" ]]; then
    RESUME_KB_LINE="
- Before editing op_host/op_kernel, run at least one query_kb.py (example/symbol/error) relevant to the diagnosed failure and record the query + takeaway in research.md."
  fi
  RESUME_SECTION="
RESUME MODE (continue from existing workspace — DO NOT restart from scratch):
${RESUME_READ_LINE}
- Resume goal from triage: ${RESUME_GOAL:-close remaining failures}${RESUME_KB_LINE}
- Preserve passing cases; fix only the root cause and verify before full.

${RESUME_NEXT_ACTION}
"
fi
# Remove any prior attempt's triage.json so a timeout/crash in this attempt can NEVER
# be mistaken for the previous attempt's decision by schedule_operator_runs.py.
rm -f "$WORKSPACE/triage.json" "$OUT/dsh-last.log"

if [[ "$DEVICE" == "auto" ]]; then
  NPU_LINE="NPU: auto (dynamic NPU pool: $NPU_POOL — fast_iter.py / kernel_eval.py / run_sanitizer.py lease a free card automatically; wrap any ad-hoc torch_npu command with 'python3 $REPO_ROOT/src/scripts/npu_pool.py run -- <cmd>')"
  PREFLIGHT_LINE="0. Preflight first: run 'python3 $REPO_ROOT/src/scripts/npu_pool.py run -- python -c \"import torch,torch_npu; print(torch.npu.is_available(), torch.npu.device_count())\"'.
   If no NPU device is visible, stop and report an environment blocker immediately."
else
  NPU_LINE="NPU: $DEVICE (set ASCEND_RT_VISIBLE_DEVICES=$DEVICE)"
  PREFLIGHT_LINE="0. Preflight first: run 'ls -l /dev/davinci$DEVICE' and a tiny
   'python -c \"import torch,torch_npu; print(torch.npu.is_available(), torch.npu.device_count())\"'.
   If the device is not visible, stop and report an environment blocker immediately."
fi

FAST_ITER_TOOLS_BLOCK=""
if [[ "$ABLATION_NO_FAST_ITER" != "1" ]]; then
  FAST_ITER_TOOLS_BLOCK="
- local fast iteration (default loop; auto-captures CANN plog and auto-isolates first RUNTIME_ERROR/TIMEOUT):
  python $REPO_ROOT/src/scripts/fast_iter.py bootstrap --task $WORKSPACE
  python $REPO_ROOT/src/scripts/fast_iter.py build --task $WORKSPACE
  python $REPO_ROOT/src/scripts/fast_iter.py run --task $WORKSPACE --suite gate --limit 8 --device $DEVICE --feedback $WORKSPACE/feedback.jsonl"
fi

KB_TOOLS_BLOCK=""
if [[ "$ABLATION_NO_KB" != "1" ]]; then
  KB_TOOLS_BLOCK="
- local CANN 8.3.RC1 KB lookup (exact local header signatures, error codes, T0/T1 cards, official CANN docs & ops-nn/ops-math/ops-transformer/ops-cv/cann-samples examples — use instead of scanning /usr/local/Ascend/.../include):
  python $REPO_ROOT/src/scripts/query_kb.py symbol <StructOrAPI>
  python $REPO_ROOT/src/scripts/query_kb.py error <507015|507014|msg>
  python $REPO_ROOT/src/scripts/query_kb.py search \"<keywords>\"
  python $REPO_ROOT/src/scripts/query_kb.py example \"<op_or_api>\""
fi

DIAG_TOOLS_BLOCK=""
OPT_DIAG_BLOCK=""
if [[ "$ABLATION_NO_DIAG" != "1" ]]; then
  DIAG_TOOLS_BLOCK="
- diagnostic subagent CLI (autonomous read-only diagnosis with plog + conditional mssanitizer; run when stuck or on runtime/NaN/numerical failure):
  python $REPO_ROOT/src/scripts/diagnose_agent.py --task $WORKSPACE --device $DEVICE --probe --no-notes --provider $PROVIDER --model $MODEL --base-url $BASE_URL --api-key-env $API_KEY_ENV"
  OPT_DIAG_BLOCK="
- sanitizer: \`python $REPO_ROOT/src/scripts/run_sanitizer.py --task $WORKSPACE --uuid <uuid> --tool memcheck|synccheck|racecheck|initcheck --device $DEVICE\`
- repeatability probe: add \`--repeat 2\` to \`fast_iter.py run --workloads <uuid> --isolate\` to measure reference/candidate determinism on identical inputs."
fi

RULE1_FILES="definition.json, task_card/api_desc.md, task_card/checklist.md, task_card/boundary_profile.json, task_card/reference_audit.md (if present), invalid_rules.md, cases.csv, and required_cases.csv first, then workload.jsonl."
if [[ "$ABLATION_NO_MULTISTAGE" != "1" && "$ABLATION_NO_KB" != "1" ]]; then
  RULE1_FILES="task_card/reference.py (clean unfolded PyTorch reference spec — plus task_card/custom_inputs.py if present), task_card/checklist.md, task_card/boundary_profile.json, task_card/kb_context.md (preloaded CANN 8.3.RC1 cards, manifest & official operator examples), task_card/reference_audit.md (if present),
   invalid_rules.md, api_desc.md, cases.csv, and required_cases.csv first, then workload.jsonl."
elif [[ "$ABLATION_NO_MULTISTAGE" != "1" ]]; then
  RULE1_FILES="task_card/reference.py (clean unfolded PyTorch reference spec — plus task_card/custom_inputs.py if present), task_card/checklist.md, task_card/boundary_profile.json, task_card/reference_audit.md (if present),
   invalid_rules.md, api_desc.md, cases.csv, and required_cases.csv first, then workload.jsonl."
elif [[ "$ABLATION_NO_KB" != "1" ]]; then
  RULE1_FILES="definition.json, task_card/api_desc.md, task_card/checklist.md, task_card/boundary_profile.json, task_card/kb_context.md (preloaded CANN 8.3.RC1 cards, manifest & official operator examples), task_card/reference_audit.md (if present),
   invalid_rules.md, cases.csv, and required_cases.csv first, then workload.jsonl."
fi

RULE3_MULTISTAGE=""
if [[ "$ABLATION_NO_MULTISTAGE" != "1" ]]; then
  RULE3_MULTISTAGE="
   - **Multi-stage L4 strategy (100% legal & avoids SyncAll/mix_aic deadlocks)**: for complex multi-stage fused operators (Attention / ChunkGDN / ChunkKDA / Mamba / FFN), prefer splitting the math into 2–3 clean sequential launches of your OWN Ascend C custom op (via a \`stage\` scalar parameter or multiple registered custom ops) passing intermediate NPU GM buffers allocated with \`torch.empty(...)\` in main.py. Launch boundaries provide free hardware global barriers AND let you diff each intermediate stage directly against task_card/reference.py when debugging!"
fi

RULE3_KB_TRAPS=""
if [[ "$ABLATION_NO_KB" != "1" ]]; then
  RULE3_KB_TRAPS="
   - CANN 8.3.RC1 API traps: DataCopyPad Load (GM->UB) takes 4 args (with padParams) while Store (UB->GM) takes 3 args ONLY (NO padParams); Matmul kernel header is \`#include \"lib/matmul_intf.h\"\` (NEVER \`lib/matmul/matmul_intf.h\`); Host Matmul tiling needs \`#include \"tiling/platform/platform_ascendc.h\"\` + \`#include \"tiling/tiling_api.h\"\`."
fi

if [[ "$ABLATION_NO_FAST_ITER" == "1" ]]; then
  RULE4_BLOCK="4. Iteration loop:
   - Compile and test directly via \`kernel_eval.py full\` (or \`kernel_eval.py smoke --limit 1\` for a quick check).
   - Snapshot passing milestones with \`checkpoint.py --task $WORKSPACE --label <stage>\`.
   - Before final full: run \`review_solution.py\` (fix every critical item) and verify solution.json sources are synced."
elif [[ "$ABLATION_NO_DIAG" == "1" ]]; then
  RULE4_BLOCK="4. Iteration loop:
   - Build and run local tests (\`fast_iter.py build\`, \`fast_iter.py run --suite gate --limit 8\`, \`--workloads <uuid> --isolate\`).
   - Snapshot locally passing milestones with \`checkpoint.py --task $WORKSPACE --label <stage>\`.
   - Work in short iterations: inspect failing workloads, edit, rebuild, and re-test; record notes in \`notes.md\`.
   - Before final full: run \`review_solution.py\` (fix every critical item), verify workspace/blockDim/UB sizes, and pass tiny + largest without RUNTIME_ERROR."
else
  RULE4_BLOCK="4. Iteration loop:
   - Build and run the 4-tier boundary ladder (\`--suite gate\`: tiny -> small edges -> medium -> largest).
     Use \`--suite auto\` after a failed full (prioritizes replay.json), \`--workloads <uuid> --isolate\` for a single failure, and \`fast_iter.py bisect --task $WORKSPACE --device $DEVICE\` when tiny passes but large fails.
   - Snapshot locally passing milestones with \`checkpoint.py --task $WORKSPACE --label <stage>\`.
   - On failure (especially runtime/timeout, NaN, or 2 consecutive failed edits), run \`diagnose_agent.py\` and read
     \`analysis/diagnosis.md\` + \`analysis/failure-card.md\`. Before editing, write \`analysis/unknowns.md\` with known facts,
     unknowns, rejected paths, and one discriminating experiment.
   - Work in short iterations: one failing UUID, one hypothesis, one change, one local test, record in \`notes.md\`.
   - **Scientific debugging discipline**: before editing, record baseline error on the target UUID; if an edit worsens the error or regresses passing cases, **revert immediately** (never stack heuristic offset/magic-number guesses). On multi-stage or opaque numerical errors, diff intermediate stage tensors against \`task_card/reference.py\` or probe with tiny synthetic inputs (zeros/ones/ramp) to isolate the exact diverging stage.
   - If two consecutive iterations yield no new evidence, invoke \`diagnose_agent.py\` or escalate with the unknown list.
   - Before final full: run \`review_solution.py\` (fix every critical item), verify workspace/blockDim/UB sizes, and pass tiny + largest without RUNTIME_ERROR.
   - After a failed full, read \`replay.json\` and fix those UUIDs locally before re-running full."
fi

RULE5_BLOCK=""
if [[ "$ABLATION_NO_KB" != "1" ]]; then
  RULE5_BLOCK="5. Research & KB discipline (REQUIRED triggers — follow cards -> manifest -> query_kb.py -> raw_docs/raw_examples):
   - BEFORE writing or rewriting op_host/op_kernel: read task_card/kb_context.md and run at least ONE \`query_kb.py example \"<op_or_api>\"\` or \`query_kb.py symbol <StructOrAPI>\` lookup; record the query and takeaway in \`research.md\` (\`review_solution.py\` checks this).
   - ON ANY compile error (missing member/overload) or runtime/timeout code (\`507xxx\`): inspect \`kb_hints\` returned by \`fast_iter.py\` and run \`query_kb.py symbol <Name>\` or \`query_kb.py error <Code>\` BEFORE guessing or editing.
   - \`query_kb.py\` and reading \`task_card/kb_context.md\` / \`cards/*.md\` do NOT count toward the anti-wandering limit; only avoid blind scanning of \`/usr/local/Ascend/...\` (if 3+ consecutive unfocused greps occur, move to write/build/test).
   - Use \`diagnose_agent.py\` for failure root-cause diagnosis; use \`subagent\` only for narrow read-only lookups (<=10 lines, parent owns all edits)."
else
  RULE5_BLOCK="5. Research discipline:
   - Keep reads focused and move quickly to writing, compiling, and testing your solution."
fi

if [[ "$BENCHMARK" == "cann_bench" ]]; then
mkdir -p "$WORKSPACE/submission"
TRACK_RULES=$(python3 - "$REPO_ROOT/src/scripts" "$TRACK" "$BENCHMARK" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from tracks import get_track
print(get_track(sys.argv[2]).prompt_rules(sys.argv[3]))
PY
)
CANN_KB_TOOLS=""
if [[ "$ABLATION_NO_KB" != "1" && "$TRACK" == "ascendc" ]]; then
  CANN_KB_TOOLS="$KB_TOOLS_BLOCK"
fi
cat > "$PROMPT" <<EOF
You are a senior Ascend NPU operator engineer working on CANN Bench (track: $TRACK).
Work directly in this workspace. Do NOT call seam_workflow or wait for a separate fixer.
${RESUME_SECTION}
Task: $TASK_NAME
Benchmark: $BENCHMARK
Track: $TRACK
Perf mode: $PERF_MODE
Target SoC: $TARGET_SOC
$NPU_LINE
Workspace: $WORKSPACE
Submission dir (put your buildable CANN Bench operator package here): $WORKSPACE/submission
Official task data: $TASK_DIR
CANN Bench root: $KB_ROOT
Task deadline: $DEADLINE ($DEADLINE_HUMAN, about $((TASK_BUDGET / 60)) minutes from launch)

Core tools (primary loop):
- read / write / edit / glob / grep / bash / subagent
- fast single-case probe (--no-perf, default case 1; pass --case-ids 1-5 for 5-case gate):
  python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode fast --case-ids 1 --device $DEVICE --feedback $WORKSPACE/feedback.jsonl
- fast 5-case boundary gate (--no-perf):
  python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode fast --case-ids 1-5 --device $DEVICE --feedback $WORKSPACE/feedback.jsonl
- full 20-case accuracy evaluation (--no-perf; refuses unchanged source hash so always edit before re-running):
  python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode full --device $DEVICE --timeout $FULL_TIMEOUT --feedback $WORKSPACE/feedback.jsonl
- ultra-fast (~5s) kernel timing & accuracy micro-bench vs golden.py (use during performance tuning!):
  python3 $REPO_ROOT/src/scripts/bench_kernel_fast.py --task $WORKSPACE --bench-root $KB_ROOT --case-ids 1,4,5 --warmup 3 --repeat 10 --device $DEVICE --rebuild
- quick single-case official msprof perf probe (~30s, does NOT overwrite full results):
  python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode perf --case-ids 1 --warmup 1 --repeat 3 --device $DEVICE
- full 20-case performance & HAP evaluation (ONLY after 100% accuracy passes):
  python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode perf --device $DEVICE --timeout $FULL_TIMEOUT --feedback $WORKSPACE/perf-feedback.jsonl${CANN_KB_TOOLS}
- static anti-cheat & implementation review:
  python3 $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE --benchmark cann_bench --track $TRACK

Rules (STRICT):
0. **NEVER modify any file under \`$REPO_ROOT\` (SEAM harness) or \`$KB_ROOT\` (CANN Bench repo)** — edit ONLY inside \`$WORKSPACE/submission/\` and workspace notes! Harness tampering is audited automatically.
1. Read task_card/api_desc.md, task_card/reference.py (if present), task_card/cases.csv, task_card/required_cases.csv, task_card/checklist.md, and task_card/kb_context.md (if present) FIRST. Move quickly to coding/building — avoid spending 50+ bash calls re-reading the same files.
2. Track rules (place your buildable operator package under \`$WORKSPACE/submission/\`, matching the official example layout under \`$KB_ROOT/examples/\`):
${TRACK_RULES}
3. Correctness & engineering discipline:
   - **Direct entrypoint parity**: test directly via \`torch.ops.cann_bench.<op>\` (NOT only the Python wrapper \`cann_bench.<op>\`) so broadcasting/contig/dtype handling works regardless of entrypoint.
   - **Golden rounding parity**: follow \`golden.py\`'s exact fp32 accumulation & bias-addition order; do NOT add TwoSum/Kahan re-association that differs by 1 ULP at cancellation points under MARE.
   - **5 mandatory boundary checks**: NaN/Inf & all-masked rows, broadcast/zero-stride, non-last/negative \`dim\`, large \`num_segments\`, non-32B aligned tails + exact Host/Kernel tiling POD layout + \`V_S\` sync before scalar UB reads.
   - **Fast-before-full gate**: iterate with \`--mode fast --case-ids 1\` -> \`--case-ids 1-5\` BEFORE running \`--mode full\`. NEVER re-run \`--mode full\` on unchanged source code.
   - **Device traps vs compile errors**: if eval reports \`error_stage=device_trap\` (\`507014/507015/507034/507035\`), the wheel compiled fine — fix GM/UB offset, tiling POD layout, or sync instead of re-reading compile logs.
4. Deadline & checkpoint protection (CRITICAL):
   - Record concise progress & current best pass count in \`notes.md\` after each verified milestone; snapshot any high-pass-rate \`submission/\` into \`$WORKSPACE/best_correct/\`.
   - **With <= 10 minutes remaining**: FREEZE architecture (NO full kernel rewrites!); make only narrow targeted fixes.
   - **With <= 5 minutes remaining**: MUST build, verify with \`--mode fast\`, run \`review_solution.py --task $WORKSPACE --benchmark cann_bench --track $TRACK\`, and leave a clean buildable \`submission/\` on disk.
   - Do NOT modify original benchmark task spec files (\`desc.md\`, \`proto.yaml\`, \`golden.py\`, \`cases.*\`).
5. If perf mode is \`optimize\` and full accuracy is 100%, inspect HAP / latency metrics from \`--mode perf\` and iterate carefully without regressing accuracy.

Start now. Work autonomously until the task is solved or the deadline is reached. Do not ask questions.
EOF
else
cat > "$PROMPT" <<EOF
You are a senior Ascend C / KernelBench engineer. Work directly in this workspace.
Do NOT call seam_workflow, do not use the old phase pipeline, and do not wait for a separate fixer.
${RESUME_SECTION}
Task: $TASK_NAME
Level dir: $(dirname "$TASK_DIR")
Target SoC: $TARGET_SOC
$NPU_LINE
Workspace: $WORKSPACE
Official task data: $TASK_DIR
KernelBench root: $KB_ROOT
Task deadline: $DEADLINE ($DEADLINE_HUMAN, about $((TASK_BUDGET / 60)) minutes from launch)

Core tools (primary loop):
- read / write / edit / glob / grep / bash / subagent
- bash timeout control (FREEHAND-style): \`tool-bash\` defaults to $((BASH_TIMEOUT_MS / 1000))s and accepts an explicit \`timeoutMs\` up to ${BASH_MAX_TIMEOUT_MS}ms ($((BASH_MAX_TIMEOUT_MS / 1000))s). For long commands (bootstrap/build, sanitizer, or \`kernel_eval.py full\`), pass an explicit \`timeoutMs\` and wait synchronously instead of backgrounding with \`&\` and polling; keep single-case kernel tests short so deadlocks fail fast.${FAST_ITER_TOOLS_BLOCK}${KB_TOOLS_BLOCK}${DIAG_TOOLS_BLOCK}
- implementation review (before full):
  python $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE
- authoritative full (final judge):
  python $REPO_ROOT/src/scripts/kernel_eval.py full \\
    --task $WORKSPACE --solution $WORKSPACE/solution.json \\
    --device $DEVICE --timeout $FULL_TIMEOUT --output-dir $WORKSPACE/evaluations \\
    --feedback $WORKSPACE/feedback.jsonl --kernelbench-root $KB_ROOT

Optional tools (on demand only):${OPT_DIAG_BLOCK}
- checkpoint: \`python $REPO_ROOT/src/scripts/checkpoint.py --task $WORKSPACE --label <stage>\`
- official smoke (\`kernel_eval.py smoke --limit 1\`), skeleton check (\`validate_task_card.py\`), selftest (\`selftest_eval.py\`).

Rules:
$PREFLIGHT_LINE
1. Read ${RULE1_FILES}
   Before writing code, trace every Optional (None) branch and .float() accumulation point in the reference specification.
   If task_card/reference_audit.md flags UUIDs as reference_nan_inf/reference_error, do NOT distort candidate math to match a broken reference.
2. Write a valid KernelBench solution.json plus main.py / op_host / op_kernel EARLY (scaffold a minimal compilable solution.json within the first 15 minutes so timeout never leaves solution.json missing).
   Use task_card/question/op_host and task_card/question/op_kernel as signatures/registration skeletons only, and
   /opt/data/npu_kernelbench_runs/llm-cat/workspace only as a packaging reference.
3. Correctness-First (CRITICAL — performance is NOT required):
   - All mathematical computation MUST run inside your custom Ascend C op_kernel (no PyTorch math bypass, no CPU fallback, no fake success). Non-compute buffer allocation, dtypes, views/reshapes, and sync APIs are allowed in main.py per $REPO_ROOT/docs/operator_constraints.example.json.
   - Prefer the SIMPLEST provably-correct Ascend C design (fp32 accumulation, simple outer parallelism, explicit null-pointer guards for optional inputs). Avoid unnecessary complex mix_aic / hand-rolled async double buffering unless required to avoid timeout.${RULE3_MULTISTAGE}${RULE3_KB_TRAPS}
${RULE4_BLOCK}
${RULE5_BLOCK}
6. Read full feedback JSON (all failures, stage, build status, coverage). Performance is not required.
7. Budget pacing: 50% buildable candidate; 75% local/smoke pass; 90% run full or preserve best candidate. Do not modify definition.json or workload.jsonl.

Start now. Work autonomously until the task is solved or the deadline is reached. Do not ask questions.
EOF
fi

echo "Runtime: thin agent loop (benchmark=$BENCHMARK track=$TRACK perf_mode=$PERF_MODE resume=$RESUME eval_only=$EVAL_ONLY ablation=$ABLATION_TAG)"
echo "Task: $TASK_NAME"
echo "Workspace: $WORKSPACE"
echo "Output: $OUT"
echo "Model: $PROVIDER/$MODEL"
echo "Reference audit: $REF_AUDIT_STATUS"
echo "Deadline: $DEADLINE_HUMAN"

MAX_TRANSPORT_RETRIES="${SEAM_TRANSPORT_RETRIES:-5}"
TRANSPORT_BACKOFF_S="${SEAM_TRANSPORT_BACKOFF_S:-15}"
TRANSPORT_RETRIES_TOTAL=0

run_dsh_once() {
  local run_timeout="$1"
  local prompt_file="$2"
  set +e
  (
    cd "$WORKSPACE"
    export TMPDIR="$RUNTIME_TMP" SEAM_AGENT_TMPDIR="$RUNTIME_TMP"
    if [[ "$DEVICE" == "auto" ]]; then
      unset ASCEND_RT_VISIBLE_DEVICES || true
      export SEAM_NPU_POOL="$NPU_POOL"
    else
      export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
    fi
    if [[ -n "$BUILD_JOBS" ]]; then
      export SEAM_BUILD_JOBS="$BUILD_JOBS"
    fi
    export SEAM_ASCENDC_KB="$KB_DB_PATH"
    export SEAM_PROVIDER="$PROVIDER" SEAM_MODEL="$MODEL" SEAM_BASE_URL="$BASE_URL" SEAM_API_KEY_ENV="$API_KEY_ENV" SEAM_DSH_PROFILE="$PROFILE"
    # bwrap's fresh /dev hides davinci nodes; this profile is trusted and needs NPU access.
    export DSH_PERMISSION_MODE="${SEAM_DSH_PERMISSION_MODE:-danger-full-access}"
    export NO_PROXY='127.0.0.1,localhost,::1' no_proxy='127.0.0.1,localhost,::1'
    timeout --signal=TERM --kill-after=120s "$run_timeout" \
      dsh --profile "$PROFILE" --patch "$PATCH" "$(cat "$prompt_file")"
  ) >> "$OUT/agent.log" 2>&1
  RC=$?
  set -e
}

run_dsh_with_transport_retry() {
  local init_timeout="$1"
  local init_prompt="$2"
  local phase_deadline="${3:-$DEADLINE}"
  local retries_here=0
  local log_offset tail_slice
  DSH_API_ERROR=0
  log_offset=$(wc -c < "$OUT/agent.log" 2>/dev/null | tr -d ' ' || echo 0)
  run_dsh_once "$init_timeout" "$init_prompt"

  # Capture latest dsh output slice safely without pipefail+SIGPIPE on grep -q
  tail_slice=$(tail -c +$((log_offset + 1)) "$OUT/agent.log" 2>/dev/null | tail -n 80 || true)
  printf '%s\n' "$tail_slice" > "$OUT/dsh-last.log"

  # In-place retry on transient API/transport disconnects (scoped ONLY to the latest dsh log slice!)
  while [[ "$RC" -ne 0 && "$RC" -ne 124 && "$retries_here" -lt "$MAX_TRANSPORT_RETRIES" ]]; do
    if ! grep -Eqi "transport|connection error|stream idle|request timed out|rate_limit|429|connection reset|bad gateway" <<<"$tail_slice"; then
      break
    fi
    DSH_API_ERROR=1
    REMAIN=$(( phase_deadline - $(date +%s) ))
    if (( REMAIN <= 300 )); then
      break
    fi
    retries_here=$((retries_here + 1))
    TRANSPORT_RETRIES_TOTAL=$((TRANSPORT_RETRIES_TOTAL + 1))
    ATTEMPTS=$((ATTEMPTS + 1))
    # Exponential backoff (1x, 2x, 4x, 6x, 8x, capped at 120s; respects SEAM_TRANSPORT_BACKOFF_S=0 in tests)
    local sleep_s=0
    if (( TRANSPORT_BACKOFF_S > 0 )); then
      local mult=1
      case "$retries_here" in
        1) mult=1 ;;
        2) mult=2 ;;
        3) mult=4 ;;
        4) mult=6 ;;
        *) mult=8 ;;
      esac
      sleep_s=$((TRANSPORT_BACKOFF_S * mult))
      if (( sleep_s > 120 )); then sleep_s=120; fi
    fi
    echo "transport retry ${retries_here}/${MAX_TRANSPORT_RETRIES}: previous dsh exited rc=${RC} on transient API/transport error; sleeping ${sleep_s}s (remaining=${REMAIN}s)" >> "$OUT/agent.log"
    if (( sleep_s > 0 )); then sleep "$sleep_s"; fi
    REMAIN=$(( phase_deadline - $(date +%s) ))
    if (( REMAIN <= 300 )); then
      break
    fi
    local tretry_prompt="$OUT/transport-retry-${TRANSPORT_RETRIES_TOTAL}.prompt.txt"
    {
      cat <<TRETRY
IMPORTANT — TRANSPORT RECONNECT (attempt ${retries_here}/${MAX_TRANSPORT_RETRIES}, remaining phase budget: ${REMAIN}s):
The previous dsh session disconnected due to a transient API/transport error.
Continue the SAME task in this workspace — DO NOT restart from scratch.
Read notes.md, experiments.md, research.md, and existing op_host/op_kernel/main.py/solution.json FIRST, then immediately resume building, testing, and verifying.

--- ORIGINAL TASK CONTEXT ---
TRETRY
      cat "$init_prompt"
    } > "$tretry_prompt"
    log_offset=$(wc -c < "$OUT/agent.log" 2>/dev/null | tr -d ' ' || echo 0)
    run_dsh_once "$REMAIN" "$tretry_prompt"
    tail_slice=$(tail -c +$((log_offset + 1)) "$OUT/agent.log" 2>/dev/null | tail -n 80 || true)
    printf '%s\n' "$tail_slice" > "$OUT/dsh-last.log"
  done
  if [[ "$RC" -eq 0 ]]; then
    DSH_API_ERROR=0
  elif [[ "$RC" -ne 124 ]] && grep -Eqi "transport|connection error|stream idle|request timed out|rate_limit|429|connection reset|bad gateway" <<<"$tail_slice"; then
    DSH_API_ERROR=1
  else
    DSH_API_ERROR=0
  fi
}

START=$(date +%s)
PHASE1_ELAPSED=0
SKIP_PHASE1_FOR_PERF=0
if [[ "$RESUME" == "1" && "$EVAL_ONLY" != "1" && "$BENCHMARK" == "cann_bench" && "$PERF_MODE" == "optimize" ]]; then
  if find "$WORKSPACE/submission" -maxdepth 6 \( -name "*.cpp" -o -name "*.py" \) 2>/dev/null | grep -q .; then
    PREV_PASSED=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/final-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(1 if e.get('metrics',{}).get('operator_passed') else 0)" 2>/dev/null || echo 0)
    if [[ "$PREV_PASSED" == "1" ]]; then
      SKIP_PHASE1_FOR_PERF=1
      echo "resume fast-path: workspace already passed 100% accuracy; skipping Phase 1 dsh and proceeding directly to verification + Stage 2 perf optimization" >> "$OUT/agent.log"
    fi
  fi
fi
if [[ "$EVAL_ONLY" != "1" && "$SKIP_PHASE1_FOR_PERF" != "1" ]]; then
  ATTEMPTS=1
  run_dsh_with_transport_retry "$PHASE1_BUDGET" "$PROMPT" "$DEADLINE"

  # Headless dsh exits 0 when the model ends a turn without a tool call. If that
  # happened before any candidate artifact existed, continue in the same workspace once
  # instead of treating a transient empty turn as a completed task.
  HAS_CANDIDATE=0
  if [[ "$BENCHMARK" == "cann_bench" ]]; then
    if find "$WORKSPACE/submission" -maxdepth 6 \( -name "*.cpp" -o -name "*.py" \) 2>/dev/null | grep -q .; then
      HAS_CANDIDATE=1
    fi
  elif [[ -f "$WORKSPACE/solution.json" ]]; then
    HAS_CANDIDATE=1
  fi
  if [[ "$RC" -eq 0 && "$HAS_CANDIDATE" == "0" ]]; then
    REMAIN=$(( DEADLINE - $(date +%s) ))
    if (( REMAIN > 300 )); then
      ATTEMPTS=$((ATTEMPTS + 1))
      {
        if [[ "$BENCHMARK" == "cann_bench" ]]; then
          cat <<'RETRY'
IMPORTANT — CONTINUE EXISTING WORKSPACE (previous session ended before creating any candidate source under submission/):
Read notes.md, task_card/api_desc.md, and existing files; DO NOT restart from scratch.
Create a valid buildable operator package under submission/ immediately, then build and test.

--- ORIGINAL TASK CONTEXT ---
RETRY
        else
          cat <<'RETRY'
IMPORTANT — CONTINUE EXISTING WORKSPACE (previous session ended before writing solution.json):
Read notes.md, experiments.md, research.md and existing files; DO NOT restart from scratch.
Write a valid compilable solution.json immediately, then build and test.

--- ORIGINAL TASK CONTEXT ---
RETRY
        fi
        cat "$PROMPT"
      } > "$OUT/retry.prompt.txt"
      echo "retry: previous session produced no candidate artifact; remaining=${REMAIN}s" >> "$OUT/agent.log"
      run_dsh_with_transport_retry "$REMAIN" "$OUT/retry.prompt.txt" "$DEADLINE"
    fi
  fi
  check_harness_integrity
  PHASE1_ELAPSED=$(( $(date +%s) - START ))
fi
DUR="$PHASE1_ELAPSED"

# Dedicated agent repair budget: reserved REPAIR_RESERVE + any unused Phase 1 time,
# NEVER eroded by how long the post-agent authoritative full eval took!
UNUSED_PHASE1=$(( PHASE1_BUDGET - PHASE1_ELAPSED ))
if (( UNUSED_PHASE1 < 0 )); then UNUSED_PHASE1=0; fi
AGENT_BUDGET_REMAIN=$(( REPAIR_RESERVE + PERF_RESERVE + UNUSED_PHASE1 ))
if (( AGENT_BUDGET_REMAIN > TASK_BUDGET )); then AGENT_BUDGET_REMAIN="$TASK_BUDGET"; fi

run_final_eval_and_diagnose() {
  REVIEW_RC=0
  BUILD_GATE=0
  FULL_RC=2
  FULL_DUR=0
  IS_PASS=0
  HAP_SCORE=""
  LATENCY_US=""

  if [[ "$BENCHMARK" == "cann_bench" ]]; then
    PERF_STATUS="skipped"
    check_harness_integrity
    echo "final authoritative CANN Bench accuracy eval (track=$TRACK, timeout=${FULL_TIMEOUT}s)..." >> "$OUT/agent.log"
    FULL_START=$(date +%s)
    set +e
    python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" eval \
      --task "$WORKSPACE" --bench-root "$KB_ROOT" --track "$TRACK" \
      --mode full --allow-duplicate --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
      --feedback "$WORKSPACE/final-feedback.jsonl" >> "$OUT/agent.log" 2>&1
    FULL_RC=$?
    set -e
    FULL_DUR=$(( $(date +%s) - FULL_START ))

    echo "implementation review (cann_bench / $TRACK)..." >> "$OUT/agent.log"
    python3 "$REPO_ROOT/src/scripts/review_solution.py" \
      --task "$WORKSPACE" --benchmark cann_bench --track "$TRACK" \
      --output "$WORKSPACE/review.json" >> "$OUT/agent.log" 2>&1 || REVIEW_RC=$?

    IS_PASS=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/final-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(1 if e.get('metrics',{}).get('operator_passed') else 0)" 2>/dev/null || echo 0)

    if [[ "$IS_PASS" == "1" && "$PERF_MODE" != "off" ]]; then
      echo "accuracy passed 100%; running CANN Bench perf/HAP eval (perf_mode=$PERF_MODE)..." >> "$OUT/agent.log"
      if [[ -d "$WORKSPACE/submission" && ! -d "$WORKSPACE/best_correct/submission" ]]; then
        mkdir -p "$WORKSPACE/best_correct"
        cp -a "$WORKSPACE/submission" "$WORKSPACE/best_correct/submission"
      fi
      set +e
      python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" eval \
        --task "$WORKSPACE" --bench-root "$KB_ROOT" --track "$TRACK" \
        --mode perf --allow-duplicate --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
        --feedback "$WORKSPACE/perf-feedback.jsonl" >> "$OUT/agent.log" 2>&1
      PERF_RC=$?
      set -e
      local cur_perf_passed=0
      if [[ -f "$WORKSPACE/perf-feedback.jsonl" ]]; then
        PERF_STATUS=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/perf-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(str(e.get('status') or ''))" 2>/dev/null || echo "")
        HAP_SCORE=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/perf-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; v=e.get('metrics',{}).get('hap_score'); print('' if v is None else v)" 2>/dev/null || echo "")
        LATENCY_US=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/perf-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; v=e.get('metrics',{}).get('latency_us'); print('' if v is None else v)" 2>/dev/null || echo "")
        cur_perf_passed=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/perf-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(int(e.get('metrics',{}).get('passed') or 0))" 2>/dev/null || echo 0)
      else
        PERF_STATUS="failed"
      fi
      [[ "$PERF_RC" -ne 0 && "$PERF_STATUS" == "passed" ]] && PERF_STATUS="partial"
      if [[ -z "$BASELINE_HAP_SCORE" && -n "$HAP_SCORE" ]]; then BASELINE_HAP_SCORE="$HAP_SCORE"; fi
      if [[ -z "$BASELINE_LATENCY_US" && -n "$LATENCY_US" ]]; then BASELINE_LATENCY_US="$LATENCY_US"; fi
      if [[ ! -d "$WORKSPACE/best_perf/submission" ]]; then
        BEST_HAP_SCORE="$HAP_SCORE"
        BEST_LATENCY_US="$LATENCY_US"
        BEST_PERF_PASSED="$cur_perf_passed"
        BEST_PERF_STATUS="$PERF_STATUS"
        snapshot_best_perf
      elif [[ -f "$WORKSPACE/best_perf/perf_meta.json" && -z "$BEST_HAP_SCORE" && -z "$BEST_LATENCY_US" ]]; then
        BEST_HAP_SCORE=$(python3 -c "import json; v=json.load(open('$WORKSPACE/best_perf/perf_meta.json')).get('hap_score'); print('' if v is None else v)" 2>/dev/null || echo "")
        BEST_LATENCY_US=$(python3 -c "import json; v=json.load(open('$WORKSPACE/best_perf/perf_meta.json')).get('latency_us'); print('' if v is None else v)" 2>/dev/null || echo "")
        BEST_PERF_PASSED=$(python3 -c "import json; print(int(json.load(open('$WORKSPACE/best_perf/perf_meta.json')).get('perf_passed') or 0))" 2>/dev/null || echo 0)
        BEST_PERF_STATUS=$(python3 -c "import json; print(str(json.load(open('$WORKSPACE/best_perf/perf_meta.json')).get('perf_status') or ''))" 2>/dev/null || echo "")
      fi
    fi

    write_run_json "" "$REF_AUDIT_STATUS"
    return 0
  fi

  # Review workspace solution if present.
  if [[ -f "$WORKSPACE/solution.json" ]]; then
    echo "implementation review..." >> "$OUT/agent.log"
    python3 "$REPO_ROOT/src/scripts/review_solution.py" \
      --task "$WORKSPACE" --output "$WORKSPACE/review.json" >> "$OUT/agent.log" 2>&1 || REVIEW_RC=$?
  fi

  # Choose FINAL_SOLUTION and validate IT in the final build gate so a broken late edit
  # to workspace/solution.json never blocks an already-valid best/solution.json.
  BEST_IS_PERFECT=0
  if [[ -f "$WORKSPACE/best/score.json" && -f "$WORKSPACE/best/solution.json" ]]; then
    BEST_IS_PERFECT=$(python3 -c "import json; d=json.load(open('$WORKSPACE/best/score.json')); print(1 if float(d.get('workload_pass_rate') or 0) >= 1.0 and int(d.get('passed_workloads') or 0) > 0 else 0)" 2>/dev/null || echo 0)
  fi

  FINAL_SOLUTION=""
  if [[ "$BEST_IS_PERFECT" == "1" ]]; then
    FINAL_SOLUTION="$WORKSPACE/best/solution.json"
    echo "final build gate (perfect best/solution.json)..." >> "$OUT/agent.log"
    TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
      --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout "$BUILD_GATE_TIMEOUT" \
      >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
  elif [[ -f "$WORKSPACE/solution.json" ]]; then
    FINAL_SOLUTION="$WORKSPACE/solution.json"
    echo "final build gate (workspace/solution.json)..." >> "$OUT/agent.log"
    TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
      --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout "$BUILD_GATE_TIMEOUT" \
      >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
    if [[ "$BUILD_GATE" -ne 0 && -f "$WORKSPACE/best/solution.json" ]]; then
      echo "workspace/solution.json failed build gate; falling back to best/solution.json..." >> "$OUT/agent.log"
      FINAL_SOLUTION="$WORKSPACE/best/solution.json"
      BUILD_GATE=0
      TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
        --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout "$BUILD_GATE_TIMEOUT" \
        >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
    fi
  elif [[ -f "$WORKSPACE/best/solution.json" ]]; then
    FINAL_SOLUTION="$WORKSPACE/best/solution.json"
    echo "final build gate (best/solution.json)..." >> "$OUT/agent.log"
    TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
      --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout "$BUILD_GATE_TIMEOUT" \
      >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
  fi

  local pre_fb_lines=0
  if [[ -f "$WORKSPACE/final-feedback.jsonl" ]]; then
    pre_fb_lines=$(wc -l < "$WORKSPACE/final-feedback.jsonl" 2>/dev/null | tr -d ' ' || echo 0)
  fi
  local full_ran=0
  if [[ -z "$FINAL_SOLUTION" ]]; then
    echo "final full skipped: solution.json missing" >> "$OUT/agent.log"
    FULL_RC=2
  elif [[ "$BUILD_GATE" -ne 0 ]]; then
    echo "final full blocked: final build gate failed on $FINAL_SOLUTION" >> "$OUT/agent.log"
    FULL_RC=4
  else
    full_ran=1
    echo "final authoritative full eval (suite_timeout=${FULL_TIMEOUT}s, workload_timeout=${WORKLOAD_TIMEOUT}s, solution=$FINAL_SOLUTION)..." >> "$OUT/agent.log"
    FULL_START=$(date +%s)
    set +e
    python3 "$REPO_ROOT/src/scripts/kernel_eval.py" full \
      --task "$WORKSPACE" --solution "$FINAL_SOLUTION" \
      --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
      --workload-timeout "$WORKLOAD_TIMEOUT" \
      --compile-timeout "$COMPILE_TIMEOUT" \
      --output-dir "$WORKSPACE/evaluations" \
      --feedback "$WORKSPACE/final-feedback.jsonl" \
      --kernelbench-root "$KB_ROOT" >> "$OUT/agent.log" 2>&1
    FULL_RC=$?
    set -e
    FULL_DUR=$(( $(date +%s) - FULL_START ))
  fi

  # Write initial run.json BEFORE post-run diagnosis & triage so they can read agent_exit,
  # build_gate, duration_s, and full_exit accurately!
  write_run_json "" "$REF_AUDIT_STATUS"

  local post_fb_lines=0
  if [[ -f "$WORKSPACE/final-feedback.jsonl" ]]; then
    post_fb_lines=$(wc -l < "$WORKSPACE/final-feedback.jsonl" 2>/dev/null | tr -d ' ' || echo 0)
  fi
  if [[ "$full_ran" == "1" && "$post_fb_lines" -gt "$pre_fb_lines" ]]; then
    python3 "$REPO_ROOT/src/scripts/replay_full.py" \
      --task "$WORKSPACE" \
      --device "$DEVICE" \
      --feedback "$WORKSPACE/final-feedback.jsonl" \
      --output "$WORKSPACE/replay.json" >> "$OUT/agent.log" 2>&1 || true
    IS_PASS=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/final-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(1 if e.get('metrics',{}).get('operator_passed') else 0)" 2>/dev/null || echo 0)
  else
    IS_PASS=0
    rm -f "$WORKSPACE/replay.json"
  fi

  # Run Diagnostic Subagent on ANY non-passed outcome (including build-gate failure & timeout),
  # unless disabled by SEAM_ABLATION_NO_DIAG=1.
  if [[ "$IS_PASS" != "1" && "$ABLATION_NO_DIAG" != "1" ]]; then
    DIAG_ARGS=(
      --task "$WORKSPACE"
      --output "$WORKSPACE/analysis"
      --device "$DEVICE"
      --provider "$PROVIDER"
      --model "$MODEL"
      --base-url "$BASE_URL"
      --api-key-env "$API_KEY_ENV"
      --profile "$PROFILE"
    )
    [[ "$BUILD_GATE" -eq 0 && -n "$FINAL_SOLUTION" ]] && DIAG_ARGS+=(--probe)
    [[ "$NO_DIAGNOSE_AGENT" == "1" ]] && DIAG_ARGS+=(--no-dsh)
    [[ "$NO_SANITIZE" == "1" ]] && DIAG_ARGS+=(--no-sanitize)
    python3 "$REPO_ROOT/src/scripts/diagnose_agent.py" "${DIAG_ARGS[@]}" >> "$OUT/agent.log" 2>&1 || true
  elif [[ "$ABLATION_NO_DIAG" == "1" ]]; then
    rm -f "$WORKSPACE/analysis/diagnosis.md" "$WORKSPACE/analysis/diagnosis.json" \
      "$WORKSPACE/analysis/failure-card.md" "$WORKSPACE/analysis/evidence.json"
  fi
}

run_final_eval_and_diagnose

# In-budget closed-loop diagnose -> repair -> re-full:
# When final full failed on a candidate bug (not dirty-card environment / broken reference)
# and enough task budget remains, feed analysis/diagnosis.md + replay.json + kb_context.md
# back into a focused repair session and re-run authoritative full!
while [[ "$EVAL_ONLY" != "1" && "$IS_PASS" != "1" && "$REPAIR_ROUNDS_USED" -lt "$REPAIR_ROUNDS" ]]; do
  REMAIN="$AGENT_BUDGET_REMAIN"
  if (( REMAIN < MIN_REPAIR_BUDGET )); then
    echo "in-budget repair skipped: remaining_agent_budget=${REMAIN}s < min_repair_budget=${MIN_REPAIR_BUDGET}s" >> "$OUT/agent.log"
    break
  fi
  DIAG_STAGE=$(python3 - "$WORKSPACE/analysis/diagnosis.json" "$WORKSPACE/analysis/evidence.json" <<'PY' 2>/dev/null || echo ""
import json, sys
stage = ""
for p in sys.argv[1:]:
    try:
        d = json.load(open(p, encoding="utf-8"))
        stage = str(d.get("fault_stage") or d.get("class") or "")
        if stage:
            break
    except Exception:
        pass
print(stage)
PY
)
  if [[ "$DIAG_STAGE" == "environment" || "$DIAG_STAGE" == "input_gen" || "$DIAG_STAGE" == "reference" || "$DIAG_STAGE" == "E4_environment" || "$DIAG_STAGE" == "E5_reference" ]]; then
    echo "in-budget repair skipped: non-candidate stage=$DIAG_STAGE (deferring to triage)" >> "$OUT/agent.log"
    break
  fi

  REPAIR_ROUNDS_USED=$((REPAIR_ROUNDS_USED + 1))
  ATTEMPTS=$((ATTEMPTS + 1))
  if [[ "$BENCHMARK" == "cann_bench" ]]; then
    python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" task-card \
      --task "$TASK_DIR" --output "$WORKSPACE/task_card" --track "$TRACK" \
      --kb-db "$KB_DB_PATH" ${CARD_EXTRA_ARGS[@]+"${CARD_EXTRA_ARGS[@]}"} >> "$OUT/agent.log" 2>&1 || true
  elif [[ "$ABLATION_NO_KB" != "1" || "$ABLATION_NO_MULTISTAGE" != "1" ]]; then
    python3 "$REPO_ROOT/src/scripts/make_task_card.py" \
      --task "$WORKSPACE" --output "$WORKSPACE/task_card" --kb-db "$KB_DB_PATH" --refresh-kb-only ${CARD_EXTRA_ARGS[@]+"${CARD_EXTRA_ARGS[@]}"} >> "$OUT/agent.log" 2>&1 || true
  fi

  REPAIR_PROMPT="$OUT/repair-${REPAIR_ROUNDS_USED}.prompt.txt"
  if [[ "$BENCHMARK" == "cann_bench" ]]; then
    REPAIR_NEXT_ACTION=$(_raw_feedback_summary)
    cat > "$REPAIR_PROMPT" <<REPAIR_EOF
CLOSED-LOOP REPAIR ROUND ${REPAIR_ROUNDS_USED}/${REPAIR_ROUNDS} (CANN Bench / track: ${TRACK}, remaining budget: ${REMAIN}s)

Authoritative CANN Bench full accuracy evaluation FAILED in this workspace.
DO NOT restart from scratch. Preserve all already-passing cases.

${REPAIR_NEXT_ACTION}

Required steps:
1. Read final-feedback.jsonl, replay.json, task_card/api_desc.md, and task_card/reference.py (if present).
2. Fix the failing cases for track \`${TRACK}\` and re-verify via:
   - fast check: \`python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode fast --device $DEVICE\`
   - full accuracy check: \`python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode full --device $DEVICE\`
3. Run \`python3 $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE --benchmark cann_bench --track $TRACK\` and resolve every critical issue before finishing.

Do not modify original benchmark task spec files. Do not ask questions.
REPAIR_EOF
  elif [[ "$ABLATION_NO_DIAG" == "1" ]]; then
    REPAIR_NEXT_ACTION=$(_raw_feedback_summary)
    cat > "$REPAIR_PROMPT" <<REPAIR_EOF
CLOSED-LOOP REPAIR ROUND ${REPAIR_ROUNDS_USED}/${REPAIR_ROUNDS} (remaining budget: ${REMAIN}s)

Authoritative full evaluation FAILED in this workspace.
DO NOT restart from scratch. Preserve all already-passing cases.

${REPAIR_NEXT_ACTION}

Required steps:
1. Read final-feedback.jsonl and your existing op_host/op_kernel/main.py.
2. Fix the failing cases and re-verify ($([[ "$ABLATION_NO_FAST_ITER" == "1" ]] && echo "via kernel_eval.py full/smoke" || echo "via fast_iter.py build & run")).
3. Sync solution.json with workspace sources, run \`python3 $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE\`, and finish cleanly so the harness immediately runs authoritative full eval again.

Do not modify definition.json or workload.jsonl. Do not ask questions.
REPAIR_EOF
  else
    REPAIR_NEXT_ACTION=$(python3 "$REPO_ROOT/src/scripts/replay_full.py" \
      --task "$WORKSPACE" --repo-root "$REPO_ROOT" --device "$DEVICE" --print-next-action 2>/dev/null || true)
    REPAIR_KB_STEP=""
    if [[ "$ABLATION_NO_KB" != "1" ]]; then
      REPAIR_KB_STEP="
2. Before editing op_host/op_kernel, run at least one targeted KB lookup relevant to the diagnosed bug and log it in research.md:
   - python3 $REPO_ROOT/src/scripts/query_kb.py example \"$TASK_NAME\" --limit 6
   - python3 $REPO_ROOT/src/scripts/query_kb.py symbol <StructOrAPI>
   - python3 $REPO_ROOT/src/scripts/query_kb.py error <CodeOrMsg>"
    fi
    cat > "$REPAIR_PROMPT" <<REPAIR_EOF
CLOSED-LOOP REPAIR ROUND ${REPAIR_ROUNDS_USED}/${REPAIR_ROUNDS} (remaining budget: ${REMAIN}s)

Authoritative full evaluation FAILED and autonomous diagnosis has completed in this workspace.
DO NOT restart from scratch. Preserve all already-passing cases.

${REPAIR_NEXT_ACTION}

Required steps (in order):
1. Read analysis/diagnosis.md, analysis/failure-card.md, replay.json$([[ "$ABLATION_NO_MULTISTAGE" != "1" ]] && echo ", task_card/reference.py")$([[ "$ABLATION_NO_KB" != "1" ]] && echo ", and task_card/kb_context.md") FIRST.${REPAIR_KB_STEP}
3. Make ONE focused hypothesis-driven fix targeting ONLY the diagnosed root cause.
4. Rebuild and verify ($([[ "$ABLATION_NO_FAST_ITER" == "1" ]] && echo "via kernel_eval.py full/smoke" || echo "with \`python3 $REPO_ROOT/src/scripts/fast_iter.py build --task $WORKSPACE\` and execute STEP 1 -> STEP 2 -> STEP 3 above")).
5. Sync solution.json with workspace sources, run \`python3 $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE\`, and finish cleanly so the harness immediately runs authoritative full eval again.

Do not modify definition.json or workload.jsonl. Do not ask questions.
REPAIR_EOF
  fi

  echo "starting in-budget repair round ${REPAIR_ROUNDS_USED}/${REPAIR_ROUNDS} (stage=${DIAG_STAGE:-unknown}, repair_budget=${REMAIN}s, reserve=${REPAIR_RESERVE}s)..." >> "$OUT/agent.log"
  REPAIR_START=$(date +%s)
  REPAIR_DEADLINE=$((REPAIR_START + REMAIN))
  run_dsh_with_transport_retry "$REMAIN" "$REPAIR_PROMPT" "$REPAIR_DEADLINE"
  REPAIR_USED=$(( $(date +%s) - REPAIR_START ))
  AGENT_BUDGET_REMAIN=$(( AGENT_BUDGET_REMAIN - REPAIR_USED ))
  if (( AGENT_BUDGET_REMAIN < 0 )); then AGENT_BUDGET_REMAIN=0; fi
  DUR=$(( DUR + REPAIR_USED ))
  run_final_eval_and_diagnose
done

# Stage 2: Correctness-Locked Performance Evolution Loop (CANN Bench --perf-mode optimize).
# Only enters once full accuracy is 100% passed. Every round is gated on 100% accuracy AND
# monotonic performance improvement; any accuracy regression or slowdown automatically rolls
# back submission/ AND evaluation artifacts to best_perf/ so correctness is NEVER lost!
LAST_STAGE2_NOTE=""
STAGE2_ENTERED=0
PERF_STALLS=0
while [[ "$BENCHMARK" == "cann_bench" && "$PERF_MODE" == "optimize" && "$EVAL_ONLY" != "1" && "$IS_PASS" == "1" && "$PERF_ROUNDS_USED" -lt "$PERF_ROUNDS" ]]; do
  TARGET_REACHED=$(python3 - "$BEST_HAP_SCORE" "$PERF_TARGET_HAP" <<'PY' 2>/dev/null || echo 0
import sys
try:
    bh = float(sys.argv[1]) if sys.argv[1].strip() else None
    th = float(sys.argv[2]) if sys.argv[2].strip() else 0.0
except ValueError:
    bh, th = None, 0.0
print("1" if (th > 0 and bh is not None and bh >= th) else "0")
PY
)
  if [[ "$TARGET_REACHED" == "1" ]]; then
    echo "stage2 perf optimization early-stop: best_hap=${BEST_HAP_SCORE} >= target_hap=${PERF_TARGET_HAP}" >> "$OUT/agent.log"
    break
  fi
  if (( PERF_MAX_STALLS > 0 && PERF_STALLS >= PERF_MAX_STALLS )); then
    echo "stage2 perf optimization early-stop: ${PERF_STALLS} consecutive non-improving rounds (max_stalls=${PERF_MAX_STALLS})" >> "$OUT/agent.log"
    break
  fi
  REMAIN="$AGENT_BUDGET_REMAIN"
  if (( REMAIN < MIN_PERF_BUDGET )); then
    echo "stage2 perf optimization skipped: remaining_budget=${REMAIN}s < min_perf_budget=${MIN_PERF_BUDGET}s" >> "$OUT/agent.log"
    break
  fi
  ROUND_BUDGET="$REMAIN"
  if (( PERF_ROUND_BUDGET > 0 && ROUND_BUDGET > PERF_ROUND_BUDGET )); then
    ROUND_BUDGET="$PERF_ROUND_BUDGET"
  fi
  STAGE2_ENTERED=1
  PERF_ROUNDS_USED=$((PERF_ROUNDS_USED + 1))
  ATTEMPTS=$((ATTEMPTS + 1))
  PERF_SUMMARY_TXT=""
  if [[ -f "$WORKSPACE/evaluations/perf_summary.md" ]]; then
    PERF_SUMMARY_TXT=$(head -n 80 "$WORKSPACE/evaluations/perf_summary.md")
  fi
  STAGE2_ROLLBACK_SECTION=""
  if [[ -n "$LAST_STAGE2_NOTE" ]]; then
    STAGE2_ROLLBACK_SECTION="
WARNING FROM PREVIOUS ROUND:
${LAST_STAGE2_NOTE}
Workspace \`submission/\` has already been restored to \`best_perf/submission/\`. Do NOT repeat the failed/slower edit; choose a different optimization."
  fi
  PERF_PROMPT="$OUT/perf-opt-${PERF_ROUNDS_USED}.prompt.txt"
  cat > "$PERF_PROMPT" <<PERF_EOF
STAGE 2 PERFORMANCE OPTIMIZATION ROUND ${PERF_ROUNDS_USED}/${PERF_ROUNDS} (CANN Bench / track: ${TRACK}, round budget: ${ROUND_BUDGET}s, total remaining: ${REMAIN}s)

Your operator ALREADY passed 100% full accuracy and is safely snapshotted in \`$WORKSPACE/best_perf/submission/\`.
Current best baseline: hap_score=${BEST_HAP_SCORE:-none}, mean_latency_us=${BEST_LATENCY_US:-none}, perf_passed=${BEST_PERF_PASSED:-0}.
${STAGE2_ROLLBACK_SECTION}

${PERF_SUMMARY_TXT}

Your goal: significantly reduce latency (us) and increase speedup / HAP WITHOUT regressing accuracy on ANY of the 20 cases!
Scoring intuition (with t_hw = baseline/3): 0.5x -> 25 pts, 1.0x -> 50 pts, 2.0x -> 80 pts, 3.0x -> 100 pts.
Red flag: if a case with >= 1M elements takes > 1000 us, you almost certainly have a single-core or scalar loop!

Fast timing tools (use these to measure every single optimization hypothesis BEFORE full eval):
1. Ultra-fast (~5s) micro-bench (rebuilds, verifies accuracy vs golden.py, measures golden_us vs cand_us):
   python3 $REPO_ROOT/src/scripts/bench_kernel_fast.py --task $WORKSPACE --bench-root $KB_ROOT --case-ids 1,4,5 --warmup 3 --repeat 10 --device $DEVICE --rebuild
2. Quick single-case official msprof perf probe (~30s):
   python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode perf --case-ids 1 --warmup 1 --repeat 3 --device $DEVICE
3. Full 20-case accuracy verification (--no-perf) before finishing:
   python3 $REPO_ROOT/src/scripts/bench_adapters/cann_bench.py eval --task $WORKSPACE --bench-root $KB_ROOT --track $TRACK --mode full --device $DEVICE --timeout $FULL_TIMEOUT

Ordered Ascend NPU optimization ladder (apply highest-leverage wins first):
1. **Multi-core parallelism**: ensure \`blockDim\` utilizes all available AI Cores / Vector Cores (e.g. 20 AIC / 40 AIV on 910B3) across batch, outer dims, or output tiles.
2. **UB vectorization**: replace ANY scalar element/byte loops (\`GetValue\`/\`SetValue\`) with wide 32B-aligned UB vector instructions (\`DataCopy\`/\`DataCopyPad\` + \`Add\`/\`Mul\`/\`Exp\`/\`Reduce*\`).
3. **Double buffering & large tiles**: maximize tile size within UB capacity and use \`PIPELINE_DEPTH=2\` to overlap MTE2 / Vector / MTE3.
4. **Stage fusion & cast folding**: fuse sequential sub-kernels to eliminate intermediate GM roundtrips; avoid redundant dtype casts.
5. **Cube Matmul**: for GEMM / Conv / Attention QK & PV, use Ascend C Cube \`Matmul\` instead of vector/scalar inner products.

Rules (STRICT):
- NEVER modify any file under \`$REPO_ROOT\` or \`$KB_ROOT\`, and NEVER touch original task spec files.
- Keep edits focused (prefer surgical \`edit\` over blind rewrites); verify both accuracy AND speedup after each change.
- With <= 5 minutes left, stop editing, ensure \`submission/\` builds and passes \`--mode fast --case-ids 1-5\`, and finish cleanly so the harness runs authoritative accuracy + perf gating (automatic rollback to \`best_perf/\` occurs if accuracy regresses or perf worsens).
PERF_EOF

  echo "starting Stage 2 perf optimization round ${PERF_ROUNDS_USED}/${PERF_ROUNDS} (round_budget=${ROUND_BUDGET}s, total_remain=${REMAIN}s, best_hap=${BEST_HAP_SCORE:-none}, best_lat=${BEST_LATENCY_US:-none}, best_perf_passed=${BEST_PERF_PASSED:-0})..." >> "$OUT/agent.log"
  PERF_START=$(date +%s)
  PERF_DEADLINE=$((PERF_START + ROUND_BUDGET))
  run_dsh_with_transport_retry "$ROUND_BUDGET" "$PERF_PROMPT" "$PERF_DEADLINE"
  PERF_USED=$(( $(date +%s) - PERF_START ))
  AGENT_BUDGET_REMAIN=$(( AGENT_BUDGET_REMAIN - PERF_USED ))
  if (( AGENT_BUDGET_REMAIN < 0 )); then AGENT_BUDGET_REMAIN=0; fi
  DUR=$(( DUR + PERF_USED ))
  check_harness_integrity

  # Stage 2 writes candidate gate logs to separate files first; only promoted rounds append to
  # final-feedback.jsonl / perf-feedback.jsonl so rollback NEVER leaves a failing final record!
  STAGE2_ACC_FB="$WORKSPACE/evaluations/stage2-acc-feedback.jsonl"
  STAGE2_PERF_FB="$WORKSPACE/evaluations/stage2-perf-feedback.jsonl"
  echo "stage2 perf round ${PERF_ROUNDS_USED}: authoritative accuracy gate..." >> "$OUT/agent.log"
  set +e
  python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" eval \
    --task "$WORKSPACE" --bench-root "$KB_ROOT" --track "$TRACK" \
    --mode full --allow-duplicate --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
    --feedback "$STAGE2_ACC_FB" >> "$OUT/agent.log" 2>&1
  ACC_GATE_RC=$?
  set -e
  ACC_OK=$(python3 -c "import json; lines=[l for l in open('$STAGE2_ACC_FB').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(1 if e.get('metrics',{}).get('operator_passed') else 0)" 2>/dev/null || echo 0)

  if [[ "$ACC_OK" != "1" ]]; then
    echo "stage2 perf round ${PERF_ROUNDS_USED}: ACCURACY REGRESSED (rc=$ACC_GATE_RC) — rolling back submission/ and eval snapshots to best_perf/" >> "$OUT/agent.log"
    restore_best_perf
    PERF_STALLS=$((PERF_STALLS + 1))
    LAST_STAGE2_NOTE="Round ${PERF_ROUNDS_USED} REGRESSED ACCURACY (rc=${ACC_GATE_RC}) and was automatically rolled back."
    IS_PASS=1
    FULL_RC=0
    RC=0
    HAP_SCORE="$BEST_HAP_SCORE"
    LATENCY_US="$BEST_LATENCY_US"
    PERF_STATUS="$BEST_PERF_STATUS"
    write_run_json "" "$REF_AUDIT_STATUS"
    continue
  fi

  # Accuracy 100% preserved -> run authoritative full perf eval and compare monotonically!
  echo "stage2 perf round ${PERF_ROUNDS_USED}: accuracy 100% preserved; running authoritative perf eval..." >> "$OUT/agent.log"
  set +e
  python3 "$REPO_ROOT/src/scripts/bench_adapters/cann_bench.py" eval \
    --task "$WORKSPACE" --bench-root "$KB_ROOT" --track "$TRACK" \
    --mode perf --allow-duplicate --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
    --feedback "$STAGE2_PERF_FB" >> "$OUT/agent.log" 2>&1
  STAGE2_PERF_RC=$?
  set -e
  NEW_PERF_STATUS=$(python3 -c "import json; lines=[l for l in open('$STAGE2_PERF_FB').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(str(e.get('status') or ''))" 2>/dev/null || echo "")
  [[ "$STAGE2_PERF_RC" -ne 0 && "$NEW_PERF_STATUS" == "passed" ]] && NEW_PERF_STATUS="partial"
  NEW_PERF_PASSED=$(python3 -c "import json; lines=[l for l in open('$STAGE2_PERF_FB').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(int(e.get('metrics',{}).get('passed') or 0))" 2>/dev/null || echo 0)
  NEW_HAP=$(python3 -c "import json; lines=[l for l in open('$STAGE2_PERF_FB').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; v=e.get('metrics',{}).get('hap_score'); print('' if v is None else v)" 2>/dev/null || echo "")
  NEW_LAT=$(python3 -c "import json; lines=[l for l in open('$STAGE2_PERF_FB').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; v=e.get('metrics',{}).get('latency_us'); print('' if v is None else v)" 2>/dev/null || echo "")

  IMPROVED=$(python3 - "$BEST_HAP_SCORE" "$BEST_LATENCY_US" "${BEST_PERF_PASSED:-0}" "${BEST_PERF_STATUS:-}" "$NEW_HAP" "$NEW_LAT" "${NEW_PERF_PASSED:-0}" "${NEW_PERF_STATUS:-}" <<'PY'
import sys
def f(s):
    try:
        return float(s) if s.strip() else None
    except ValueError:
        return None
bh, bl = f(sys.argv[1]), f(sys.argv[2])
bp, bstat = int(sys.argv[3] or 0), sys.argv[4].strip()
nh, nl = f(sys.argv[5]), f(sys.argv[6])
np, nstat = int(sys.argv[7] or 0), sys.argv[8].strip()
# Never promote a broken/partial perf run with fewer passing perf cases!
if np <= 0 or np < bp:
    print("0")
    raise SystemExit(0)
if bstat == "passed" and nstat != "passed":
    print("0")
    raise SystemExit(0)
ok = False
if nh is not None and (bh is None or nh > bh + 0.005):
    ok = True
elif (nh is None or bh is None or abs(nh - bh) <= 0.005) and nl is not None and (bl is None or nl < bl * 0.98):
    ok = True
print("1" if ok else "0")
PY
)
  if [[ "$IMPROVED" == "1" ]]; then
    echo "stage2 perf round ${PERF_ROUNDS_USED}: IMPROVED (hap ${BEST_HAP_SCORE:-none} -> ${NEW_HAP:-none}, lat ${BEST_LATENCY_US:-none} -> ${NEW_LAT:-none}, perf_passed ${BEST_PERF_PASSED:-0} -> ${NEW_PERF_PASSED:-0}) — promoting to best_perf/" >> "$OUT/agent.log"
    BEST_HAP_SCORE="${NEW_HAP:-$BEST_HAP_SCORE}"
    BEST_LATENCY_US="${NEW_LAT:-$BEST_LATENCY_US}"
    BEST_PERF_PASSED="$NEW_PERF_PASSED"
    BEST_PERF_STATUS="$NEW_PERF_STATUS"
    HAP_SCORE="$BEST_HAP_SCORE"
    LATENCY_US="$BEST_LATENCY_US"
    PERF_STATUS="$BEST_PERF_STATUS"
    PERF_STALLS=0
    LAST_STAGE2_NOTE=""
    tail -n 1 "$STAGE2_ACC_FB" >> "$WORKSPACE/final-feedback.jsonl" 2>/dev/null || true
    tail -n 1 "$STAGE2_PERF_FB" >> "$WORKSPACE/perf-feedback.jsonl" 2>/dev/null || true
    snapshot_best_perf
  else
    echo "stage2 perf round ${PERF_ROUNDS_USED}: NO IMPROVEMENT (hap ${NEW_HAP:-none} vs best ${BEST_HAP_SCORE:-none}, lat ${NEW_LAT:-none} vs best ${BEST_LATENCY_US:-none}, perf_passed ${NEW_PERF_PASSED:-0} vs ${BEST_PERF_PASSED:-0}) — rolling back to best_perf/" >> "$OUT/agent.log"
    restore_best_perf
    PERF_STALLS=$((PERF_STALLS + 1))
    LAST_STAGE2_NOTE="Round ${PERF_ROUNDS_USED} did NOT improve perf (hap=${NEW_HAP:-none}, lat=${NEW_LAT:-none}us, perf_passed=${NEW_PERF_PASSED:-0}/${NEW_PERF_STATUS:-unknown} vs best hap=${BEST_HAP_SCORE:-none}, lat=${BEST_LATENCY_US:-none}us, perf_passed=${BEST_PERF_PASSED:-0}/${BEST_PERF_STATUS:-unknown}) and was rolled back."
    HAP_SCORE="$BEST_HAP_SCORE"
    LATENCY_US="$BEST_LATENCY_US"
    PERF_STATUS="$BEST_PERF_STATUS"
  fi
  IS_PASS=1
  FULL_RC=0
  RC=0
  write_run_json "" "$REF_AUDIT_STATUS"
done
if [[ "$STAGE2_ENTERED" == "1" && "$IS_PASS" == "1" ]]; then
  RC=0
fi

# Always run Timeout/Failure Triage Subagent (records 'done' if passed; probes & decides if not).
TRIAGE_ARGS=(
  --task "$WORKSPACE"
  --output "$WORKSPACE/triage.json"
  --device "$DEVICE"
  --provider "$PROVIDER"
  --model "$MODEL"
  --base-url "$BASE_URL"
  --api-key-env "$API_KEY_ENV"
  --profile "$PROFILE"
)
if [[ "$IS_PASS" != "1" ]]; then
  TRIAGE_ARGS+=(--probe)
  [[ "$NO_TRIAGE_AGENT" != "1" ]] && TRIAGE_ARGS+=(--use-agent)
fi
python3 "$REPO_ROOT/src/scripts/triage_agent.py" "${TRIAGE_ARGS[@]}" >> "$OUT/agent.log" 2>&1 || true

TRIAGE_DECISION=""
if [[ -f "$WORKSPACE/triage.json" ]]; then
  TRIAGE_DECISION=$(python3 -c "import json; print(json.load(open('$WORKSPACE/triage.json')).get('decision',''))" 2>/dev/null || true)
fi

# Update run.json with final triage_decision.
write_run_json "$TRIAGE_DECISION" "$REF_AUDIT_STATUS"
echo "agent exit=$RC duration=${DUR}s repair_rounds=$REPAIR_ROUNDS_USED full_exit=$FULL_RC full_duration=${FULL_DUR}s triage=$TRIAGE_DECISION log=$OUT/agent.log"
exit "$RC"
