#!/usr/bin/env bash
# Read-only reconnaissance script for CANN Bench (hicann/cann-bench) on an Ascend NPU host.
# Collects repo structure, task schemas, run_evaluation.sh interface, installed DSLs (Ascend C /
# TileLang / PyPTO / Triton), msprof availability, and sample task files into a markdown report.
set -euo pipefail

BENCH_ROOT="${1:-}"
OUT_FILE="${2:-}"

if [[ -z "$BENCH_ROOT" || "$BENCH_ROOT" == "-h" || "$BENCH_ROOT" == "--help" ]]; then
  cat <<'USAGE'
Usage:
  bash src/scripts/probe_cann_bench_env.sh <CANN_BENCH_ROOT> [OUTPUT_MD]

Examples:
  bash src/scripts/probe_cann_bench_env.sh /opt/data/cann-bench
  bash src/scripts/probe_cann_bench_env.sh /opt/data/cann-bench /tmp/cann_bench_probe.md
USAGE
  [[ -z "$BENCH_ROOT" ]] && exit 2 || exit 0
fi

if [[ ! -d "$BENCH_ROOT" ]]; then
  echo "ERROR: CANN_BENCH_ROOT does not exist: $BENCH_ROOT" >&2
  exit 2
fi

BENCH_ROOT="$(cd "$BENCH_ROOT" && pwd -P)"

_emit() {
  if [[ -n "$OUT_FILE" ]]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    cat > "$OUT_FILE"
    echo "Wrote probe report to $OUT_FILE"
  else
    cat
  fi
}

{
  echo "# CANN Bench Environment Probe"
  echo ""
  echo "- Timestamp: $(date '+%F %T %Z')"
  echo "- Host: $(hostname 2>/dev/null || echo unknown)"
  echo "- CANN Bench root: \`$BENCH_ROOT\`"
  if [[ -d "$BENCH_ROOT/.git" ]]; then
    echo "- Git HEAD: \`$(git -C "$BENCH_ROOT" log -n 1 --oneline 2>/dev/null || echo unknown)\`"
    echo "- Git remote: \`$(git -C "$BENCH_ROOT" remote -v 2>/dev/null | head -n 2 | tr '\n' ' ')\`"
  fi
  echo ""

  echo "## 1. Top-Level Directory Layout"
  echo '```text'
  ls -la "$BENCH_ROOT"
  echo '```'
  echo ""

  echo "## 2. Task Levels & Counts"
  echo '```text'
  TASKS_DIR="$BENCH_ROOT/tasks"
  [[ -d "$TASKS_DIR" ]] || TASKS_DIR="$BENCH_ROOT"
  for lvl in "$TASKS_DIR"/level*; do
    if [[ -d "$lvl" ]]; then
      count=$(find "$lvl" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
      sample=$(find "$lvl" -mindepth 1 -maxdepth 1 -type d | sort | head -n 5 | xargs -I{} basename {} | paste -sd ',' -)
      echo "$(basename "$lvl"): $count tasks (e.g. $sample)"
    fi
  done
  echo '```'
  echo ""

  echo "## 3. Sample Task Directory Contents (1 L1 + 1 L4/L5)"
  for lvl_name in level1 level4 level5; do
    lvl_dir="$TASKS_DIR/$lvl_name"
    [[ -d "$lvl_dir" ]] || continue
    first_task=$(find "$lvl_dir" -mindepth 1 -maxdepth 1 -type d | sort | head -n 1 || true)
    [[ -n "$first_task" ]] || continue
    echo "### Sample: \`$lvl_name/$(basename "$first_task")\`"
    echo '```text'
    ls -la "$first_task"
    echo '```'
    for f in "$first_task"/*; do
      [[ -f "$f" ]] || continue
      echo "#### File: \`$(basename "$f")\` (first 80 lines)"
      echo '```'
      head -n 80 "$f"
      echo '```'
    done
  done
  echo ""

  echo "## 4. Evaluation Entrypoint & Core Harness Files"
  if [[ -f "$BENCH_ROOT/scripts/run_evaluation.sh" ]]; then
    echo "### \`scripts/run_evaluation.sh --help\`"
    echo '```text'
    bash "$BENCH_ROOT/scripts/run_evaluation.sh" --help 2>&1 | head -n 100 || true
    echo '```'
    echo "### \`scripts/run_evaluation.sh\` (first 120 lines)"
    echo '```bash'
    head -n 120 "$BENCH_ROOT/scripts/run_evaluation.sh"
    echo '```'
  else
    echo "_scripts/run_evaluation.sh not found._"
  fi
  if [[ -d "$BENCH_ROOT/src" ]]; then
    echo "### \`src/\` tree (depth 3)"
    echo '```text'
    find "$BENCH_ROOT/src" -maxdepth 3 | sort
    echo '```'
  fi
  echo ""

  echo "## 5. Hardware, CANN, msprof & DSL Toolchains"
  echo '```text'
  echo "--- NPU devices ---"
  (command -v npu-smi >/dev/null && npu-smi info -l) || echo "npu-smi not found"
  echo "--- CANN toolkit ---"
  echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
  for ver in /usr/local/Ascend/ascend-toolkit/latest/version.cfg /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info; do
    if [[ -f "$ver" ]]; then
      echo "[$ver]"
      head -n 20 "$ver"
    fi
  done
  echo "--- msprof ---"
  command -v msprof || echo "msprof not in PATH"
  echo "--- Python / PyTorch / DSLs ---"
  python3 - <<'PY'
import importlib, sys
print("python:", sys.executable, sys.version.split()[0])
for mod in ("torch", "torch_npu", "tilelang", "pypto", "pto", "triton", "yaml"):
    try:
        m = importlib.import_module(mod)
        print(f"  {mod}: OK ({getattr(m, '__version__', 'no-version')}) -> {getattr(m, '__file__', 'builtin')}")
    except Exception as exc:
        print(f"  {mod}: MISSING ({type(exc).__name__}: {exc})")
PY
  echo '```'
} | _emit
