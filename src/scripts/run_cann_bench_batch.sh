#!/usr/bin/env bash
# Turnkey full-batch CANN Bench launcher with multi-card outer loop
# (schedule_operator_runs.py + triage_agent.py + Stage 2 correctness-locked perf optimization).
#
# Examples:
#   # 1) Full 60-op fresh run (Ascend C + Stage 2 optimize + outer loop on 8 cards):
#   bash src/scripts/run_cann_bench_batch.sh \
#     --bench-root /opt/data/cann-bench \
#     --output-root /opt/data/cann_bench_runs/full_opt_20261216 \
#     --collect-baselines --cards 0,1,2,3,4,5,6,7
#
#   # 2) Pilot test on 4 slow ops (reusing existing passing workspaces via --resume-existing):
#   bash src/scripts/run_cann_bench_batch.sh \
#     --bench-root /opt/data/cann-bench \
#     --output-root /opt/data/cann_bench_runs/existing_run \
#     --ops transpose,softmax,conv_2d,gqa --resume-existing --cards 0,1,2,3
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SCHEDULER="$REPO_ROOT/src/scripts/schedule_operator_runs.py"
BASELINE_COLLECTOR="$REPO_ROOT/src/scripts/collect_cann_bench_golden_baselines.py"

usage() {
  cat <<'USAGE'
Usage:
  bash src/scripts/run_cann_bench_batch.sh --bench-root DIR --output-root DIR [options]

Required:
  --bench-root DIR          Path to cann-bench repo (contains tasks/level1..5 and scripts/run_evaluation.sh)
  --output-root DIR         Batch output directory (writes tasks.json, status.tsv, summary.json, batch_report.md)

Task selection:
  --levels CSV              Filter levels, e.g. level1,level2,level3 (default: all levels L1-L5)
  --ops CSV                 Filter specific ops, e.g. transpose,softmax,level4/gqa (default: all discovered ops)
  --tasks FILE              Use an explicit tasks.json instead of auto-discovering from --bench-root

Track & performance loop:
  --track NAME              ascendc (default), tilelang, pypto, or triton
  --perf-mode MODE          optimize (default), eval_only, or off
  --perf-rounds N           Stage 2 correctness-locked perf rounds (default 3)
  --perf-reserve SEC        Budget reserved for Stage 2 perf inside initial budget (default 1800)
  --perf-round-budget SEC   Max budget per single Stage 2 perf round (default 1800)
  --perf-target-hap FLOAT   Auto-stop Stage 2 once best HAP >= target (default 0.90; 0 = disabled)
  --perf-max-stalls N       Auto-stop Stage 2 after N consecutive non-improving rounds (default 2)

Outer-loop scheduling & budgets:
  --cards CSV               NPU cards to use (default 0,1,2,3,4,5,6,7)
  --pooled                  Enable dynamic NPU card pooling
  --workers N               Worker count in pooled mode (default 0 = 1 worker/card in pinned mode)
  --initial-budget SEC      Initial per-op task budget (default 10800 = 3h)
  --extra-budget SEC        Outer-loop resume extra budget per retry (default 3600 = 1h)
  --max-total-budget SEC    Hard total budget cap per op across outer-loop retries (default 21600 = 6h)
  --max-resumes N           Outer-loop candidate repair resumes via triage_agent (default 2)
  --max-infra-retries N     Outer-loop infra/clean-card/API retries (default 3)
  --repair-rounds N         In-budget diagnose->repair->full rounds per attempt (default 1)
  --full-timeout SEC        Authoritative eval timeout per invocation (default 2400)
  --batch-timeout SEC       Optional global batch wall-clock limit (default 0 = unlimited)
  --resume-existing         Resume existing workspaces (already-passing ops skip Phase 1 -> straight to Stage 2!)

Baselines & runtime:
  --collect-baselines       Before batch, fill missing 910b3.json golden baselines non-destructively
  --baseline-metadata FILE  Metadata path for --collect-baselines (default <bench-root>/tasks/metadata/910b3.json)
  --target-soc SOC          Target SoC (default Ascend910B3)
  --provider NAME           LLM provider (default SEAM_PROVIDER or chuangzhi)
  --model NAME              LLM model (default SEAM_MODEL or deepseek-v4-flash-0731)
  --base-url URL            LLM base URL (default SEAM_BASE_URL)
  --api-key-env NAME        API key env var name (default SEAM_API_KEY_ENV or CHUANGZHI_KEY)
  --python BIN              Python executable (default FAST_PYTHON or python3)
  --dry-run                 Generate tasks.json and print exact command without executing
  -h, --help
USAGE
}

BENCH_ROOT="${SEAM_CANN_BENCH_ROOT:-}"
OUTPUT_ROOT=""
LEVELS=""
OPS_FILTER=""
TASKS_FILE=""
TRACK="${SEAM_TRACK:-ascendc}"
PERF_MODE="${SEAM_PERF_MODE:-optimize}"
PERF_ROUNDS="${SEAM_PERF_ROUNDS:-3}"
PERF_RESERVE="${SEAM_PERF_RESERVE:-1800}"
PERF_ROUND_BUDGET="${SEAM_PERF_ROUND_BUDGET:-1800}"
PERF_TARGET_HAP="${SEAM_PERF_TARGET_HAP:-0.90}"
PERF_MAX_STALLS="${SEAM_PERF_MAX_STALLS:-2}"
CARDS="${SEAM_CARDS:-0,1,2,3,4,5,6,7}"
POOLED=0
WORKERS=0
INITIAL_BUDGET="${SEAM_INITIAL_BUDGET:-10800}"
EXTRA_BUDGET="${SEAM_EXTRA_BUDGET:-3600}"
MAX_TOTAL_BUDGET="${SEAM_MAX_TOTAL_BUDGET:-21600}"
MAX_RESUMES="${SEAM_MAX_RESUMES:-2}"
MAX_INFRA_RETRIES="${SEAM_MAX_INFRA_RETRIES:-3}"
REPAIR_ROUNDS="${SEAM_REPAIR_ROUNDS:-1}"
FULL_TIMEOUT="${SEAM_FULL_TIMEOUT:-2400}"
BATCH_TIMEOUT="${SEAM_BATCH_TIMEOUT:-0}"
RESUME_EXISTING=0
COLLECT_BASELINES=0
BASELINE_METADATA=""
TARGET_SOC="${SEAM_TARGET_SOC:-Ascend910B3}"
PROVIDER="${SEAM_PROVIDER:-}"
MODEL="${SEAM_MODEL:-}"
BASE_URL="${SEAM_BASE_URL:-}"
API_KEY_ENV="${SEAM_API_KEY_ENV:-}"
PYTHON_BIN="${FAST_PYTHON:-python3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench-root) BENCH_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --levels) LEVELS="$2"; shift 2 ;;
    --ops) OPS_FILTER="$2"; shift 2 ;;
    --tasks) TASKS_FILE="$2"; shift 2 ;;
    --track) TRACK="$2"; shift 2 ;;
    --perf-mode) PERF_MODE="$2"; shift 2 ;;
    --perf-rounds) PERF_ROUNDS="$2"; shift 2 ;;
    --perf-reserve) PERF_RESERVE="$2"; shift 2 ;;
    --perf-round-budget) PERF_ROUND_BUDGET="$2"; shift 2 ;;
    --perf-target-hap) PERF_TARGET_HAP="$2"; shift 2 ;;
    --perf-max-stalls) PERF_MAX_STALLS="$2"; shift 2 ;;
    --cards) CARDS="$2"; shift 2 ;;
    --pooled) POOLED=1; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --initial-budget) INITIAL_BUDGET="$2"; shift 2 ;;
    --extra-budget) EXTRA_BUDGET="$2"; shift 2 ;;
    --max-total-budget) MAX_TOTAL_BUDGET="$2"; shift 2 ;;
    --max-resumes) MAX_RESUMES="$2"; shift 2 ;;
    --max-infra-retries) MAX_INFRA_RETRIES="$2"; shift 2 ;;
    --repair-rounds) REPAIR_ROUNDS="$2"; shift 2 ;;
    --full-timeout) FULL_TIMEOUT="$2"; shift 2 ;;
    --batch-timeout) BATCH_TIMEOUT="$2"; shift 2 ;;
    --resume-existing) RESUME_EXISTING=1; shift ;;
    --collect-baselines) COLLECT_BASELINES=1; shift ;;
    --baseline-metadata) BASELINE_METADATA="$2"; shift 2 ;;
    --target-soc) TARGET_SOC="$2"; shift 2 ;;
    --provider) PROVIDER="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$BENCH_ROOT" ]] || { echo "--bench-root is required" >&2; exit 2; }
[[ -n "$OUTPUT_ROOT" ]] || { echo "--output-root is required" >&2; exit 2; }
BENCH_ROOT="$(cd "$BENCH_ROOT" && pwd -P)"
DATA_ROOT="$BENCH_ROOT/tasks"
[[ -d "$DATA_ROOT" ]] || { echo "CANN Bench tasks directory not found: $DATA_ROOT" >&2; exit 2; }
mkdir -p "$OUTPUT_ROOT"
OUTPUT_ROOT="$(cd "$OUTPUT_ROOT" && pwd -P)"

if [[ -z "$TASKS_FILE" ]]; then
  TASKS_FILE="$OUTPUT_ROOT/tasks.json"
  "$PYTHON_BIN" - "$REPO_ROOT/src/scripts" "$BENCH_ROOT" "$TASKS_FILE" "$LEVELS" "$OPS_FILTER" <<'PY'
import json, sys
from pathlib import Path

scripts_dir, bench_root, out_path, levels_csv, ops_csv = sys.argv[1:6]
sys.path.insert(0, scripts_dir)
from bench_adapters.cann_bench import CannBenchAdapter

levels = [x.strip() for x in levels_csv.split(",") if x.strip()] or None
ops_want = {x.strip() for x in ops_csv.split(",") if x.strip()}

adapter = CannBenchAdapter()
discovered = adapter.discover_tasks(Path(bench_root), levels=levels)
selected = []
for lvl, name, _tdir in discovered:
    rel = f"{lvl}/{name}"
    if ops_want and rel not in ops_want and name not in ops_want:
        continue
    selected.append({"level": lvl, "name": name})

if not selected:
    raise SystemExit(f"No CANN Bench tasks matched (levels={levels_csv!r}, ops={ops_csv!r})")

Path(out_path).write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Discovered {len(selected)} CANN Bench tasks -> {out_path}")
PY
fi

if [[ "$COLLECT_BASELINES" == "1" ]]; then
  META_PATH="${BASELINE_METADATA:-$BENCH_ROOT/tasks/metadata/910b3.json}"
  FIRST_CARD="${CARDS%%,*}"
  FIRST_CARD="${FIRST_CARD:-0}"
  BASE_CMD=(
    "$PYTHON_BIN" "$BASELINE_COLLECTOR"
    --bench-root "$BENCH_ROOT"
    --metadata "$META_PATH"
    --device "$FIRST_CARD"
    --warmup 5 --repeat 15
  )
  [[ -n "$LEVELS" ]] && BASE_CMD+=(--levels "$LEVELS")
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry-run] baseline collector: ${BASE_CMD[*]}"
  else
    echo "Collecting missing 910b3 golden baselines -> $META_PATH (card=$FIRST_CARD)..."
    "${BASE_CMD[@]}"
  fi
fi

SCHED_CMD=(
  "$PYTHON_BIN" "$SCHEDULER"
  --tasks "$TASKS_FILE"
  --data-root "$DATA_ROOT"
  --kernelbench-root "$BENCH_ROOT"
  --output-root "$OUTPUT_ROOT"
  --benchmark cann_bench
  --track "$TRACK"
  --perf-mode "$PERF_MODE"
  --perf-rounds "$PERF_ROUNDS"
  --perf-reserve "$PERF_RESERVE"
  --perf-round-budget "$PERF_ROUND_BUDGET"
  --perf-target-hap "$PERF_TARGET_HAP"
  --perf-max-stalls "$PERF_MAX_STALLS"
  --cards "$CARDS"
  --target-soc "$TARGET_SOC"
  --initial-budget "$INITIAL_BUDGET"
  --extra-budget "$EXTRA_BUDGET"
  --max-total-budget "$MAX_TOTAL_BUDGET"
  --max-resumes "$MAX_RESUMES"
  --max-infra-retries "$MAX_INFRA_RETRIES"
  --repair-rounds "$REPAIR_ROUNDS"
  --full-timeout "$FULL_TIMEOUT"
  --skip-ref-audit
  --python "$PYTHON_BIN"
)
[[ "$POOLED" == "1" ]] && SCHED_CMD+=(--pooled)
[[ "$WORKERS" -gt 0 ]] && SCHED_CMD+=(--workers "$WORKERS")
[[ "$BATCH_TIMEOUT" -gt 0 ]] && SCHED_CMD+=(--batch-timeout "$BATCH_TIMEOUT")
[[ "$RESUME_EXISTING" == "1" ]] && SCHED_CMD+=(--resume-existing)
[[ -n "$PROVIDER" ]] && SCHED_CMD+=(--provider "$PROVIDER")
[[ -n "$MODEL" ]] && SCHED_CMD+=(--model "$MODEL")
[[ -n "$BASE_URL" ]] && SCHED_CMD+=(--base-url "$BASE_URL")
[[ -n "$API_KEY_ENV" ]] && SCHED_CMD+=(--api-key-env "$API_KEY_ENV")

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[dry-run] scheduler command:"
  printf ' %q' "${SCHED_CMD[@]}"
  echo
  exit 0
fi

set +e
"${SCHED_CMD[@]}"
SCHED_RC=$?
set -e

# Render concise Markdown batch report from summary.json (even if interrupted/timed out)
if [[ -f "$OUTPUT_ROOT/summary.json" ]]; then
  "$PYTHON_BIN" - "$OUTPUT_ROOT/summary.json" "$OUTPUT_ROOT/batch_report.md" <<'PY'
import json, sys
from collections import defaultdict
from pathlib import Path

summary_path, report_path = Path(sys.argv[1]), Path(sys.argv[2])
rows = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
if not isinstance(rows, list):
    raise SystemExit(0)

by_lvl = defaultdict(list)
for r in rows:
    by_lvl[str(r.get("level") or "unknown")].append(r)

total = len(rows)
passed = sum(1 for r in rows if r.get("status") == "passed")
tampered = sum(1 for r in rows if r.get("harness_tampered"))
base_haps = [float(r["baseline_hap_score"]) for r in rows if isinstance(r.get("baseline_hap_score"), (int, float))]
best_haps = [float(r["best_hap_score"]) for r in rows if isinstance(r.get("best_hap_score"), (int, float))]
perf_improved = sum(
    1 for r in rows
    if isinstance(r.get("baseline_latency_us"), (int, float))
    and isinstance(r.get("best_latency_us"), (int, float))
    and r["baseline_latency_us"] > 0
    and r["best_latency_us"] < r["baseline_latency_us"] * 0.98
)

lines = [
    "# CANN Bench Batch Report",
    "",
    f"- Total operators: `{total}` | Passed: `{passed}/{total}` (`{(100.0 * passed / total):.1f}%`)" if total else "- Total operators: `0`",
    f"- Mean Baseline HAP -> Best HAP: `{sum(base_haps)/len(base_haps):.4f}` -> `{sum(best_haps)/len(best_haps):.4f}`" if (base_haps and best_haps) else "- HAP: `n/a`",
    f"- Operators accelerated in Stage 2 (>2% latency drop): `{perf_improved}` | Harness tampered: `{tampered}`",
    "",
    "## Per-Level Summary",
    "",
    "| Level | Passed | Total | Pass Rate |",
    "|---|---:|---:|---:|",
]
for lvl in sorted(by_lvl):
    grp = by_lvl[lvl]
    p = sum(1 for r in grp if r.get("status") == "passed")
    lines.append(f"| {lvl} | {p} | {len(grp)} | {100.0 * p / len(grp):.1f}% |")

lines.extend([
    "",
    "## Operator Details",
    "",
    "| Level | Operator | Status | Attempts | Base HAP | Best HAP | Base Lat (us) | Best Lat (us) | Gain | Perf Rounds | Triage |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
])

def _fmt(v, fmt="{:.3f}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "-"

for r in sorted(rows, key=lambda x: (str(x.get("level")), str(x.get("name")))):
    bl, el = r.get("baseline_latency_us"), r.get("best_latency_us")
    gain = f"{bl / el:.2f}x" if (isinstance(bl, (int, float)) and isinstance(el, (int, float)) and el > 0) else "-"
    lines.append(
        f"| {r.get('level')} | {r.get('name')} | {r.get('status')} | {r.get('attempts', 0)} "
        f"| {_fmt(r.get('baseline_hap_score'))} | {_fmt(r.get('best_hap_score'))} "
        f"| {_fmt(bl, '{:.2f}')} | {_fmt(el, '{:.2f}')} | {gain} "
        f"| {r.get('perf_rounds_used', 0)} | {r.get('last_triage', '')} |"
    )

report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Batch report written -> {report_path}")
PY
fi

exit "$SCHED_RC"
