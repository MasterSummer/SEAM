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
  --full-timeout SECONDS     Authoritative post-agent full eval timeout (default 2400)
  --profile NAME             dsh profile (default headless)
  --ensure-key               Export a key from /root/.local/share/opencode/auth.json
  --resume                   Continue in existing workspace (preserve sources/checkpoints/notes/analysis)
  --eval-only                Skip agent run; only run final build gate, full eval, diagnosis, and triage
  --skip-ref-audit           Skip pre-flight reference_audit.py
  --no-diagnose-agent        Disable autonomous dsh inside post-run diagnose_agent.py
  --no-triage-agent          Disable autonomous dsh inside post-run triage_agent.py
  --no-sanitize              Disable conditional mssanitizer inside post-run diagnosis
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
TASK_BUDGET="${SEAM_TASK_BUDGET:-10800}"
FULL_TIMEOUT="${SEAM_FULL_TIMEOUT:-2400}"
PROFILE="${SEAM_DSH_PROFILE:-headless}"
ENSURE_KEY=0
RESUME=0
EVAL_ONLY=0
SKIP_REF_AUDIT=0
NO_DIAGNOSE_AGENT=0
NO_TRIAGE_AGENT=0
NO_SANITIZE=0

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
    --task-budget) TASK_BUDGET="$2"; shift 2 ;;
    --full-timeout) FULL_TIMEOUT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --ensure-key) ENSURE_KEY=1; shift ;;
    --resume) RESUME=1; shift ;;
    --eval-only) EVAL_ONLY=1; RESUME=1; shift ;;
    --skip-ref-audit) SKIP_REF_AUDIT=1; shift ;;
    --no-diagnose-agent) NO_DIAGNOSE_AGENT=1; shift ;;
    --no-triage-agent) NO_TRIAGE_AGENT=1; shift ;;
    --no-sanitize) NO_SANITIZE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$TARGET_SOC" ]] || { echo "--target-soc is required" >&2; exit 2; }
[[ -n "$DEVICE" ]] || { echo "--device is required" >&2; exit 2; }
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

if [[ -n "${SEAM_REPLAY_UUIDS:-}" ]]; then
  python3 - "$WORKSPACE/replay.json" "$SEAM_REPLAY_UUIDS" <<'PY'
import json, sys
path, raw = sys.argv[1], sys.argv[2]
items = [item.strip() for item in raw.split(',') if item.strip()]
open(path, 'w').write(json.dumps({"failed_uuids": items}, ensure_ascii=False) + "\n")
PY
fi

if [[ ! -d "$WORKSPACE/task_card" || ! -f "$WORKSPACE/task_card/boundary_profile.json" ]]; then
  python3 "$REPO_ROOT/src/scripts/make_task_card.py" \
    --task "$TASK_DIR" --output "$WORKSPACE/task_card" >> "$OUT/agent.log" 2>&1
fi

if [[ "$ENSURE_KEY" == "1" && -z "${!API_KEY_ENV:-}" ]]; then
  export "$API_KEY_ENV=$(python3 -c "import json;print(json.load(open('/root/.local/share/opencode/auth.json'))['deepseek']['key'])")"
fi
if [[ "$EVAL_ONLY" != "1" && -z "${!API_KEY_ENV:-}" ]]; then
  echo "API key env $API_KEY_ENV is empty" >&2
  exit 2
fi

write_run_json() {
  local triage_dec="${1:-}"
  local ref_status="${2:-}"
  python3 - "$OUT/run.json" "$RUN_ID" "$TASK_NAME" "$ATTEMPTS" "$RC" "$DUR" \
    "$REVIEW_RC" "$BUILD_GATE" "$triage_dec" "$FULL_RC" "$FULL_DUR" \
    "$WORKSPACE" "$ref_status" "$RESUME" "$EVAL_ONLY" <<'PY'
import json, sys
(
    path, run_id, task, attempts, rc, dur, review_rc, build_gate,
    triage_dec, full_rc, full_dur, workspace, ref_status, resume, eval_only,
) = sys.argv[1:]
data = {
    "run_id": run_id,
    "task": task,
    "agent_attempts": int(attempts),
    "agent_exit": int(rc),
    "agent_duration_s": int(dur),
    "review_exit": int(review_rc),
    "build_gate": int(build_gate),
    "reference_audit": ref_status,
    "triage_decision": triage_dec,
    "full_exit": int(full_rc),
    "full_duration_s": int(full_dur),
    "resume": bool(int(resume)),
    "eval_only": bool(int(eval_only)),
    "workspace": workspace,
}
open(path, "w", encoding="utf-8").write(json.dumps(data, ensure_ascii=False) + "\n")
PY
}

# Pre-flight Reference Audit (Idea 3): catch broken/NaN reference before burning budget.
REF_AUDIT_STATUS="skipped"
REF_AUDIT_RC=0
if [[ "$SKIP_REF_AUDIT" != "1" && "$EVAL_ONLY" != "1" && ! -f "$WORKSPACE/task_card/reference_audit.json" ]]; then
  echo "pre-flight reference audit..." >> "$OUT/agent.log"
  set +e
  python3 "$REPO_ROOT/src/scripts/reference_audit.py" \
    --task "$WORKSPACE" --device "$DEVICE" --limit 6 --per-case-timeout 60 \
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

if [[ "$REF_AUDIT_RC" -eq 2 || "$REF_AUDIT_STATUS" == "all_failed" ]]; then
  echo "early stop: pre-flight reference audit failed on all sampled cases" >> "$OUT/agent.log"
  FULL_RC=5
  write_run_json "" "$REF_AUDIT_STATUS"
  python3 "$REPO_ROOT/src/scripts/triage_agent.py" \
    --task "$WORKSPACE" --device "$DEVICE" --output "$WORKSPACE/triage.json" >> "$OUT/agent.log" 2>&1 || true
  TRIAGE_DECISION=$(python3 -c "import json; print(json.load(open('$WORKSPACE/triage.json')).get('decision',''))" 2>/dev/null || true)
  write_run_json "$TRIAGE_DECISION" "$REF_AUDIT_STATUS"
  echo "early stop (reference audit all_failed) triage=$TRIAGE_DECISION log=$OUT/agent.log"
  exit 0
fi

PATCH="$OUT/$RUN_ID.patch.yml"
PROMPT="$OUT/$RUN_ID.prompt.txt"
cat > "$PATCH" <<EOF
- id: tool-bash
  disabled: false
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
DEADLINE=$((NOW + TASK_BUDGET))
DEADLINE_HUMAN=$(python3 -c "import datetime; print(datetime.datetime.fromtimestamp($DEADLINE).strftime('%Y-%m-%d %H:%M:%S'))")

RESUME_SECTION=""
if [[ "$RESUME" == "1" && "$EVAL_ONLY" != "1" ]]; then
  RESUME_GOAL=$(python3 -c "import json; print(json.load(open('$WORKSPACE/triage.json')).get('resume_goal',''))" 2>/dev/null || true)
  RESUME_SECTION="
RESUME MODE (continue from existing workspace — DO NOT restart from scratch):
- Read notes.md, experiments.md, triage.json, replay.json, analysis/diagnosis.md, analysis/failure-card.md, and existing checkpoints/ or best/ FIRST.
- Resume goal from triage: ${RESUME_GOAL:-close remaining failures in replay.json}
- Preserve passing cases; fix only the diagnosed root cause and verify on failing + passing cases before full.
"
fi

cat > "$PROMPT" <<EOF
You are a senior Ascend C / KernelBench engineer. Work directly in this workspace.
Do NOT call seam_workflow, do not use the old phase pipeline, and do not wait for a separate fixer.
${RESUME_SECTION}
Task: $TASK_NAME
Level dir: $(dirname "$TASK_DIR")
Target SoC: $TARGET_SOC
NPU: $DEVICE (set ASCEND_RT_VISIBLE_DEVICES=$DEVICE)
Workspace: $WORKSPACE
Official task data: $TASK_DIR
KernelBench root: $KB_ROOT
Task deadline: $DEADLINE ($DEADLINE_HUMAN, about $((TASK_BUDGET / 60)) minutes from launch)

Tools:
- read / write / edit / glob / grep / bash / subagent
- local smoke (primary; no official evaluator needed):
  python $REPO_ROOT/src/scripts/fast_iter.py bootstrap --task $WORKSPACE
  python $REPO_ROOT/src/scripts/fast_iter.py build --task $WORKSPACE
  python $REPO_ROOT/src/scripts/fast_iter.py run --task $WORKSPACE --suite gate --limit 8 --device $DEVICE --feedback $WORKSPACE/feedback.jsonl
  (Captures isolated CANN plog under fast_eval/plog/ and auto-isolates the first RUNTIME_ERROR/TIMEOUT UUID; add '--isolate' to isolate every case.)
- diagnostic subagent CLI (autonomous read-only diagnosis with plog + conditional mssanitizer; run when stuck or on runtime/NaN/numerical failure):
  python $REPO_ROOT/src/scripts/diagnose_agent.py --task $WORKSPACE --device $DEVICE --probe --no-notes --provider $PROVIDER --model $MODEL --base-url $BASE_URL --api-key-env $API_KEY_ENV
- Ascend sanitizer CLI (on-demand memcheck/synccheck/racecheck for a single runtime-crashing UUID):
  python $REPO_ROOT/src/scripts/run_sanitizer.py --task $WORKSPACE --uuid <uuid> --tool memcheck --device $DEVICE --timeout 180
- official smoke (optional; only to stage a build tree or for integration):
  python $REPO_ROOT/src/scripts/kernel_eval.py smoke \\
    --task $WORKSPACE --solution $WORKSPACE/solution.json \\
    --device $DEVICE --limit 1 --output-dir $WORKSPACE/evaluations \\
    --feedback $WORKSPACE/feedback.jsonl --kernelbench-root $KB_ROOT
- authoritative full (final):
  python $REPO_ROOT/src/scripts/kernel_eval.py full \\
    --task $WORKSPACE --solution $WORKSPACE/solution.json \\
    --device $DEVICE --timeout $FULL_TIMEOUT --output-dir $WORKSPACE/evaluations \\
    --feedback $WORKSPACE/feedback.jsonl --kernelbench-root $KB_ROOT
- implementation review (before full):
  python $REPO_ROOT/src/scripts/review_solution.py --task $WORKSPACE
- skeleton compile check (optional):
  python $REPO_ROOT/src/scripts/validate_task_card.py --task $WORKSPACE
- selftest (optional; plain Python test is enough):
  python $REPO_ROOT/src/scripts/selftest_eval.py --task $WORKSPACE --feedback $WORKSPACE/feedback.jsonl

Reference checklists (read on demand when hitting sync/runtime or numerics/tail issues):
- $REPO_ROOT/.skills/ascendc-event-sync/SKILL.md
- $REPO_ROOT/.skills/npu-kernelbench-numerics/SKILL.md

Rules:
0. Preflight first: run 'ls -l /dev/davinci$DEVICE' and a tiny
   'python -c "import torch,torch_npu; print(torch.npu.is_available(), torch.npu.device_count())"'.
   If the device is not visible, stop and report an environment blocker immediately;
   do not spend the budget building a candidate that cannot be evaluated.
1. Read task_card/checklist.md, task_card/boundary_profile.json, task_card/reference_audit.md (if present),
   invalid_rules.md, api_desc.md, cases.csv, required_cases.csv and shape_matrix.csv first.
   If task_card/reference_audit.md flags specific UUIDs as reference_nan_inf/reference_error, do NOT distort
   candidate math to match a broken reference.
   Then read definition.json, workload.jsonl and reference.
2. Write a valid KernelBench solution.json plus main.py / op_host / op_kernel.
   Use task_card/question/op_host and task_card/question/op_kernel as engineering
   skeletons (signatures/registration only), and the native Cat example only as
   a packaging reference: /opt/data/npu_kernelbench_runs/llm-cat/workspace
3. No torch.cat/reference bypass, no CPU fallback, no fake success. Follow docs/operator_constraints.example.json.
4. Validation loop: local smoke is the default, not official smoke.
   - Once solution.json exists, build and run the 4-tier boundary ladder (tiny -> small edges -> medium -> largest):
       fast_iter.py bootstrap --task <workspace>
       fast_iter.py build --task <workspace>
       fast_iter.py run --task <workspace> --suite gate --limit 8 --device <card> --feedback <workspace>/feedback.jsonl
   - Use '--suite auto' after a full failure to prioritize replay.json UUIDs + gate cases,
     '--suite edge' for tail/empty/non-last, and '--workloads <uuid> --isolate' to diagnose a single failure safely.
   - Official smoke is optional. Use at most one '--limit 1' run when fast_iter
     has no staged build tree, or when you need an integration check. Do not use
     official smoke as the repeated iteration loop.
   - After a local milestone passes, snapshot the current solution:
     python $REPO_ROOT/src/scripts/checkpoint.py --task $WORKSPACE --label <stage>.
   - On a failure (especially runtime/timeout, NaN, or 2 consecutive failed edits), run the diagnostic subagent CLI
     (`diagnose_agent.py --task $WORKSPACE --device $DEVICE --probe --no-notes ...`) and read
     `analysis/diagnosis.md` and `analysis/failure-card.md` before changing code.
   - Before editing, write analysis/unknowns.md with known facts, unknown hypotheses,
     rejected paths, and exactly one discriminating experiment. Do not change code to guess.
   - Work in short iterations: one failing UUID, one hypothesis, one change,
     one local fast_iter case, then record the result in notes.
   - If two consecutive iterations produce no new evidence, invoke `diagnose_agent.py` or stop changing code and
     escalate with the unknown list. Do not spend the remaining budget repeating.
   - Before final full, run review_solution.py and fix every critical item:
     source drift, TODO/probe kernel, debug leftovers, missing required cases.
   - Runtime gate: before full, verify workspace/blockDim/UB sizes and run one
     tiny plus one largest case without RUNTIME_ERROR.
   - Official full is authoritative; run it after local gate passes, not after
     local smoke fails. After a failed full, read replay.json and rerun those
     UUIDs with 'fast_iter --workloads ... --isolate' before trying full again.
5. Selftest (on demand, not every edit):
   - Write selftest/plan.md + cases.json + run_selftest.py when a risk is concrete:
     new dtype/layout, tail/non-last dim, runtime error, smoke-passed/full-failed,
     or before the first full.
   - Run it with selftest_eval.py. Selftest is diagnostic; official full remains
     the only authority.
   - The first run freezes the suite in tests.lock. Never delete a failing case,
     loosen tolerance, or rewrite expected to candidate output. If a test is
     genuinely wrong, submit a change request and have a reviewer approve it.
6. Research discipline:
   - Small, targeted reads are fine.
   - Do not do large-scale SDK/repo reading: scanning many headers, searching the
     whole source tree, or building a full API catalog.
   - If a task seems to require broad reading, first write one line in research.md:
     'Question: ... | Scope: ... | Decision this should change: ...', then read
     only the smallest set of files that can answer it.
   - If you notice 3+ consecutive research-only tool calls (read/grep/glob/sed/cat/find),
     treat that as a hint that it may be time to write/build/smoke; use judgment.
   - Prefer reading what the compiler or a failing trace points at.
7. Subagent design:
   - Prefer `diagnose_agent.py` CLI for failure root-cause diagnosis.
   - Use the 'subagent' tool for narrow read-only questions, one at a time:
     API declaration lookup, shape/dtype audit, or independent review.
   - Give the subagent one precise question and the exact paths to inspect.
     Require it to return <=10 lines: answer, evidence paths/symbols, confidence,
     and what decision it changes. No full logs, no source edits.
   - Save each report under subagents/ and cite it in research.md. The parent
     agent owns all source edits; do not let parallel subagents edit the same files.
8. Read the feedback JSON, not just the summary:
   - all failures (not only the first few), statuses, stage, max_abs/max_rel, error_details coordinates;
   - build status/compile errors/warnings;
   - coverage: dtypes, ranks, tail, missing workloads;
   - diff_from_best: new failures/fixed/regressions.
   Performance is not required.
9. Keep notes.md, experiments.md and research.md current. Snapshot promising candidates under candidates/ or checkpoints/.
10. At 50% of the budget you should have a buildable candidate. At 75% you should have a gate pass. At 90% run full or preserve the best candidate. At the deadline, stop exploring and report the best candidate and exact pass counts. Full automatically stores the best full result under best/.
11. Do not modify definition.json or workload.jsonl.

Start now. Work autonomously until the task is solved or the deadline is reached. Do not ask questions.
EOF

echo "Runtime: thin agent loop (resume=$RESUME eval_only=$EVAL_ONLY)"
echo "Task: $TASK_NAME"
echo "Workspace: $WORKSPACE"
echo "Output: $OUT"
echo "Model: $PROVIDER/$MODEL"
echo "Reference audit: $REF_AUDIT_STATUS"
echo "Deadline: $DEADLINE_HUMAN"

START=$(date +%s)
if [[ "$EVAL_ONLY" != "1" ]]; then
  ATTEMPTS=1
  set +e
  (
    cd "$WORKSPACE"
    export TMPDIR="$RUNTIME_TMP" SEAM_AGENT_TMPDIR="$RUNTIME_TMP"
    export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
    export SEAM_PROVIDER="$PROVIDER" SEAM_MODEL="$MODEL" SEAM_BASE_URL="$BASE_URL" SEAM_API_KEY_ENV="$API_KEY_ENV" SEAM_DSH_PROFILE="$PROFILE"
    # bwrap's fresh /dev hides davinci nodes; this profile is trusted and needs NPU access.
    export DSH_PERMISSION_MODE="${SEAM_DSH_PERMISSION_MODE:-danger-full-access}"
    export NO_PROXY='127.0.0.1,localhost,::1' no_proxy='127.0.0.1,localhost,::1'
    timeout --signal=TERM --kill-after=120s "$TASK_BUDGET" \
      dsh --profile "$PROFILE" --patch "$PATCH" "$(cat "$PROMPT")"
  ) >> "$OUT/agent.log" 2>&1
  RC=$?
  set -e

  # Headless dsh exits 0 when the model ends a turn without a tool call. If that
  # happened before solution.json existed, continue in the same workspace once
  # instead of treating a transient empty turn as a completed task.
  if [[ "$RC" -eq 0 && ! -f "$WORKSPACE/solution.json" ]]; then
    REMAIN=$(( DEADLINE - $(date +%s) ))
    if (( REMAIN > 300 )); then
      ATTEMPTS=2
      cat > "$OUT/retry.prompt.txt" <<'RETRY'
The previous session ended before writing solution.json. Continue the same task
in this workspace. Read notes.md, experiments.md, research.md and existing files;
do not restart from scratch. Write solution.json as soon as possible, then build
and smoke. Do not ask questions; work until the deadline.
RETRY
      echo "retry: previous session produced no solution; remaining=${REMAIN}s" >> "$OUT/agent.log"
      set +e
      (
        cd "$WORKSPACE"
        export TMPDIR="$RUNTIME_TMP" SEAM_AGENT_TMPDIR="$RUNTIME_TMP"
        export ASCEND_RT_VISIBLE_DEVICES="$DEVICE"
        export SEAM_PROVIDER="$PROVIDER" SEAM_MODEL="$MODEL" SEAM_BASE_URL="$BASE_URL" SEAM_API_KEY_ENV="$API_KEY_ENV" SEAM_DSH_PROFILE="$PROFILE"
        export DSH_PERMISSION_MODE="${SEAM_DSH_PERMISSION_MODE:-danger-full-access}"
        export NO_PROXY='127.0.0.1,localhost,::1' no_proxy='127.0.0.1,localhost,::1'
        timeout --signal=TERM --kill-after=120s "$REMAIN" \
          dsh --profile "$PROFILE" --patch "$PATCH" "$(cat "$OUT/retry.prompt.txt")"
      ) >> "$OUT/agent.log" 2>&1
      RC=$?
      set -e
    fi
  fi
fi
DUR=$(( $(date +%s) - START ))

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
BUILD_GATE=0
if [[ "$BEST_IS_PERFECT" == "1" ]]; then
  FINAL_SOLUTION="$WORKSPACE/best/solution.json"
  echo "final build gate (perfect best/solution.json)..." >> "$OUT/agent.log"
  TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
    --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout 600 \
    >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
elif [[ -f "$WORKSPACE/solution.json" ]]; then
  FINAL_SOLUTION="$WORKSPACE/solution.json"
  echo "final build gate (workspace/solution.json)..." >> "$OUT/agent.log"
  TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
    --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout 600 \
    >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
  if [[ "$BUILD_GATE" -ne 0 && -f "$WORKSPACE/best/solution.json" ]]; then
    echo "workspace/solution.json failed build gate; falling back to best/solution.json..." >> "$OUT/agent.log"
    FINAL_SOLUTION="$WORKSPACE/best/solution.json"
    BUILD_GATE=0
    TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
      --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout 600 \
      >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
  fi
elif [[ -f "$WORKSPACE/best/solution.json" ]]; then
  FINAL_SOLUTION="$WORKSPACE/best/solution.json"
  echo "final build gate (best/solution.json)..." >> "$OUT/agent.log"
  TMPDIR="$RUNTIME_TMP" python3 "$REPO_ROOT/src/scripts/fast_iter.py" bootstrap \
    --task "$WORKSPACE" --solution "$FINAL_SOLUTION" --timeout 600 \
    >> "$OUT/agent.log" 2>&1 || BUILD_GATE=$?
fi

if [[ -z "$FINAL_SOLUTION" ]]; then
  echo "final full skipped: solution.json missing" >> "$OUT/agent.log"
  FULL_RC=2
elif [[ "$BUILD_GATE" -ne 0 ]]; then
  echo "final full blocked: final build gate failed on $FINAL_SOLUTION" >> "$OUT/agent.log"
  FULL_RC=4
else
  echo "final authoritative full eval (timeout ${FULL_TIMEOUT}s, solution=$FINAL_SOLUTION)..." >> "$OUT/agent.log"
  FULL_START=$(date +%s)
  set +e
  python3 "$REPO_ROOT/src/scripts/kernel_eval.py" full \
    --task "$WORKSPACE" --solution "$FINAL_SOLUTION" \
    --device "$DEVICE" --timeout "$FULL_TIMEOUT" \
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

IS_PASS=0
if [[ -f "$WORKSPACE/final-feedback.jsonl" ]]; then
  python3 "$REPO_ROOT/src/scripts/replay_full.py" \
    --task "$WORKSPACE" \
    --feedback "$WORKSPACE/final-feedback.jsonl" \
    --output "$WORKSPACE/replay.json" >> "$OUT/agent.log" 2>&1 || true
  IS_PASS=$(python3 -c "import json; lines=[l for l in open('$WORKSPACE/final-feedback.jsonl').read().splitlines() if l.strip()]; e=json.loads(lines[-1]) if lines else {}; print(1 if e.get('metrics',{}).get('operator_passed') else 0)" 2>/dev/null || echo 0)
fi

# Run Diagnostic Subagent on ANY non-passed outcome (including build-gate failure & timeout).
if [[ "$IS_PASS" != "1" ]]; then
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
echo "agent exit=$RC duration=${DUR}s full_exit=$FULL_RC full_duration=${FULL_DUR}s triage=$TRIAGE_DECISION log=$OUT/agent.log"
exit "$RC"
