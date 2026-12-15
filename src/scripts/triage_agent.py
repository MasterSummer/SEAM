#!/usr/bin/env python3
"""Timeout / Failure Triage Subagent: decide done, retry_clean_card, resume, retry_api, or stop.

Combines deterministic evidence + real device health probe + optional autonomous dsh
triage subagent (using the same model as the main agent) to make scheduling decisions
for ambiguous timeouts and environment-vs-candidate failures.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import run_with_pg_timeout  # noqa: E402

CONFIG_FALLBACK = Path("/home/yiding/seam/.opencode/opencode.jsonc")
API_MARKERS = ("transport", "connection error", "stream idle", "request timed out", "rate_limit", "429", "connection reset", "bad gateway")
ENV_MARKERS = ("device fault", "rtstreamsynchronizewithtimeout", "suspect remote error", "dcmi module initialize failed", "get device count of npu failed")
ALLOWED_DECISIONS = {"done", "retry_clean_card", "resume", "retry_api", "stop"}
ALLOWED_LLM_DECISIONS = {"retry_clean_card", "resume", "retry_api", "stop"}


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        m = re.search(r"-?\d+", str(val))
        return int(m.group(0)) if m else default


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    items = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                items.append(obj)
        except json.JSONDecodeError:
            pass
    return items


def last_jsonl(path: Path) -> dict:
    items = load_jsonl(path)
    return items[-1] if items else {}


def _resolve_api_key(api_key_env: str) -> str:
    key = os.environ.get(api_key_env, "") or os.environ.get("CHUANGZHI_KEY", "")
    if not key and CONFIG_FALLBACK.is_file():
        text = CONFIG_FALLBACK.read_text(encoding="utf-8", errors="replace")
        idx = text.find('"chuangzhi"')
        if idx >= 0:
            m = re.search(r'"apiKey"\s*:\s*"([^"]+)"', text[idx:])
            if m:
                key = m.group(1)
    return key


def _probe_card(card: int) -> dict:
    probe_script = HERE / "device_probe.py"
    if not probe_script.is_file():
        return {"probed": False, "card": card, "healthy": None, "output": "device_probe.py missing"}
    try:
        proc = subprocess.run(
            [sys.executable, str(probe_script), "--card", str(card), "--retries", "2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=150,
        )
        out = (proc.stdout or "")[-400:].strip()
        if proc.returncode != 0 and ("No module named" in out or "FileNotFoundError" in out):
            return {"probed": False, "card": card, "healthy": None, "output": out}
        return {
            "probed": True,
            "card": card,
            "healthy": proc.returncode == 0,
            "output": out,
        }
    except Exception as exc:  # noqa: BLE001
        return {"probed": False, "card": card, "healthy": None, "output": f"{type(exc).__name__}: {exc}"}


def _recent_source_activity(task: Path, window_s: int = 1800) -> dict:
    now = time.time()
    latest_mtime = 0.0
    latest_file = ""
    candidates: list[Path] = []
    for name in ("solution.json", "main.py", "notes.md", "experiments.md"):
        p = task / name
        if p.is_file():
            candidates.append(p)
    for sub in ("op_host", "op_kernel", "submission"):
        d = task / sub
        if d.is_dir():
            candidates.extend(p for p in d.rglob("*") if p.is_file())
    for p in candidates:
        mt = p.stat().st_mtime
        if mt > latest_mtime:
            latest_mtime = mt
            latest_file = str(p.relative_to(task))
    age_s = int(now - latest_mtime) if latest_mtime > 0 else None
    return {
        "latest_modified_file": latest_file,
        "seconds_since_last_edit": age_s,
        "edited_recently": age_s is not None and age_s <= window_s,
    }


def _feedback_trajectory(task: Path) -> list[dict]:
    entries = load_jsonl(task / "feedback.jsonl")
    traj = []
    for item in entries[-12:]:
        metrics = item.get("metrics") or {}
        traj.append({
            "kind": item.get("kind"),
            "status": item.get("status"),
            "passed": metrics.get("passed_workloads", metrics.get("passed")),
            "tested": metrics.get("tested_workloads", metrics.get("total_workloads", metrics.get("total"))),
        })
    return traj


def collect_evidence(task: Path, device: int | None = None, probe: bool = False) -> dict:
    run = read_json(task.parent / "run.json")
    full_skipped_or_blocked = (
        run.get("full_exit") in (2, 4, 5)
        or run.get("build_gate") not in (None, 0)
    )
    final = {} if full_skipped_or_blocked else last_jsonl(task / "final-feedback.jsonl")
    metrics = final.get("metrics", {}) or {}
    local = read_json(task / "fast_eval" / "result.json")
    best_score = read_json(task / "best" / "score.json")
    ref_audit = read_json(task / "task_card" / "reference_audit.json")
    diag = read_json(task / "analysis" / "diagnosis.json")
    review = read_json(task / "review.json")
    log_path = task.parent / "agent.log"
    log_tail = ""
    if log_path.is_file():
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        log_tail = raw[-8192:].lower()
    dsh_last_path = task.parent / "dsh-last.log"
    dsh_tail = ""
    if dsh_last_path.is_file():
        dsh_tail = dsh_last_path.read_text(encoding="utf-8", errors="replace")[-8192:].lower()

    notes = task / "notes.md"
    checkpoints_dir = task / "checkpoints"
    checkpoints = sorted(p.name for p in checkpoints_dir.iterdir() if p.is_dir()) if checkpoints_dir.is_dir() else []
    sub_dir = task / "submission"
    has_submission = sub_dir.is_dir() and any(
        p.is_file() for ext in ("*.cpp", "*.py") for p in sub_dir.rglob(ext)
    )
    solution_exists = (task / "best" / "solution.json").is_file() or (task / "solution.json").is_file() or has_submission
    card_probe = _probe_card(device) if (probe and device is not None) else {"probed": False, "card": device, "healthy": None}

    return {
        "agent_exit": run.get("agent_exit"),
        "dsh_api_error": bool(run.get("dsh_api_error")),
        "duration_s": run.get("agent_duration_s"),
        "build_gate": run.get("build_gate"),
        "full_exit": run.get("full_exit"),
        "operator_passed": bool(metrics.get("operator_passed")),
        "valid_evaluation": bool(metrics.get("valid_evaluation", bool(metrics.get("total_workloads")))),
        "attribution": final.get("attribution"),
        "solution": solution_exists,
        "has_best": (task / "best" / "solution.json").is_file(),
        "best_pass_rate": best_score.get("workload_pass_rate"),
        "local_tested": int(local.get("tested") or 0),
        "local_passed": int(local.get("passed") or 0),
        "full_passed": int(metrics.get("passed_workloads") or 0),
        "full_total": int(metrics.get("total_workloads") or 0),
        "pass_rate": float(metrics.get("workload_pass_rate") or 0.0),
        "statuses": metrics.get("statuses") or {},
        "origins": metrics.get("failure_origins") or {},
        "checkpoints": checkpoints,
        "notes_bytes": notes.stat().st_size if notes.is_file() else 0,
        "reference_audit_status": ref_audit.get("overall_status"),
        "diagnosis_fault_stage": diag.get("fault_stage"),
        "diagnosis_root_cause": diag.get("root_cause"),
        "review_status": review.get("status"),
        "card_probe": card_probe,
        "recent_activity": _recent_source_activity(task),
        "trajectory": _feedback_trajectory(task),
        "_log_tail": log_tail,
        "_dsh_tail": dsh_tail,
    }


def deterministic_triage(ev: dict) -> dict:
    # 1. Passed -> immediately done!
    if ev.get("operator_passed"):
        return {
            "decision": "done",
            "reason": "operator passed authoritative full evaluation",
            "resume_recommended": False,
            "extra_budget_s": 0,
            "resume_goal": "",
        }

    # 2. Invalid reference on all audited cases (only when pre-flight actually stopped the run or no solution exists)
    if (
        ev.get("reference_audit_status") == "all_failed"
        and not ev.get("solution")
        and ev.get("full_exit") in (None, 5)
    ):
        return {
            "decision": "stop",
            "reason": "pre-flight reference audit failed on all sampled cases (invalid benchmark/reference)",
            "resume_recommended": False,
            "extra_budget_s": 0,
            "resume_goal": "",
        }

    log_tail = str(ev.get("_log_tail") or "")
    dsh_tail = str(ev.get("_dsh_tail") or "")
    agent_exit = ev.get("agent_exit")
    statuses = ev.get("statuses") or {}
    card_healthy = (ev.get("card_probe") or {}).get("healthy")
    diag_stage = str(ev.get("diagnosis_fault_stage") or "")
    attribution = str(ev.get("attribution") or "")
    has_eval_traces = int(ev.get("full_total") or 0) > 0

    # Candidate or reference fault explicitly confirmed -> do NOT misclassify as environment
    candidate_confirmed = (
        diag_stage in {"build", "candidate_runtime", "candidate_shape", "candidate_numerical"}
        or attribution == "build"
        or (attribution == "candidate" and has_eval_traces)
    )
    reference_confirmed = (
        diag_stage == "reference"
        or (attribution == "reference" and not candidate_confirmed)
    )

    if reference_confirmed and card_healthy is not False:
        return {
            "decision": "stop",
            "reason": "reference implementation failure confirmed; switching cards or retrying will not fix reference",
            "resume_recommended": False,
            "extra_budget_s": 0,
            "resume_goal": "",
        }
    if diag_stage == "input_gen" and card_healthy is not False:
        return {
            "decision": "stop",
            "reason": "input_gen failure detected without unhealthy card (scheduler may retry once with NPU_KB_INPUT_CPU=0)",
            "resume_recommended": False,
            "extra_budget_s": 0,
            "resume_goal": "",
        }

    api_source = dsh_tail if dsh_tail else log_tail
    api_hit = bool(ev.get("dsh_api_error")) or (
        agent_exit not in (0, 124, None)
        and any(marker in api_source for marker in API_MARKERS)
    )
    no_solution_timeout = (
        agent_exit == 124
        and not ev.get("solution")
        and card_healthy is not False
        and diag_stage in {"", "process"}
        and attribution != "environment"
    )
    env_hit = (
        card_healthy is False
        or diag_stage == "environment"
        or (diag_stage == "input_gen" and card_healthy is False)
        or (attribution == "environment" and not candidate_confirmed and not reference_confirmed)
        or (
            not no_solution_timeout
            and not candidate_confirmed
            and not reference_confirmed
            and any(marker in log_tail for marker in ENV_MARKERS)
        )
    )

    progress = bool(
        ev.get("solution")
        or ev.get("has_best")
        or ev.get("local_tested", 0) > 0
        or ev.get("full_passed", 0) > 0
        or ev.get("checkpoints")
        or ev.get("notes_bytes", 0) > 200
    )

    runtime_n = int(statuses.get("RUNTIME_ERROR") or 0) + int(statuses.get("TIMEOUT") or 0)
    shape_n = int(statuses.get("INCORRECT_SHAPE") or 0)
    numerical_n = int(statuses.get("INCORRECT_NUMERICAL") or 0)

    if env_hit:
        decision = "retry_clean_card"
        reason = "device/stream/environment failure detected; move same workspace to a clean card"
        extra_budget_s = 3600
    elif api_hit:
        decision = "retry_api"
        reason = "agent exited on API transport/idle/rate-limit error; resume same workspace"
        extra_budget_s = 7200
    elif agent_exit == 124 and progress:
        decision = "resume"
        reason = "timeout with measurable progress; continue in same workspace with extra budget"
        extra_budget_s = 3600 if ev.get("pass_rate", 0.0) >= 0.7 else 7200
    elif agent_exit == 124 and not progress:
        decision = "stop"
        reason = "timeout without solution, local tests, or progress notes; likely spinning"
        extra_budget_s = 0
    elif ev.get("build_gate") not in (None, 0) and progress:
        decision = "resume"
        reason = "final build gate failed on existing workspace; resume to fix compile error or restore checkpoint"
        extra_budget_s = 3600
    elif ev.get("solution") and (ev.get("full_passed", 0) > 0 or ev.get("local_passed", 0) > 0):
        decision = "resume"
        reason = "partial solution with passing cases; resume same workspace to close remaining failures"
        extra_budget_s = 3600 if ev.get("pass_rate", 0.0) >= 0.7 else 7200
    elif ev.get("solution"):
        decision = "resume"
        reason = "solution exists but has not passed yet; resume with diagnosis"
        extra_budget_s = 3600
    else:
        decision = "stop"
        reason = "no solution and no measurable progress"
        extra_budget_s = 0

    if ev.get("diagnosis_root_cause"):
        goal = f"fix diagnosed {diag_stage or 'issue'}: {str(ev['diagnosis_root_cause'])[:180]}"
    elif ev.get("build_gate") not in (None, 0):
        goal = "fix final build gate compilation failure and verify tiny + largest locally"
    elif runtime_n >= max(5, sum(statuses.values()) // 5 if statuses else 5):
        goal = "stabilize runtime: isolate first failing UUID, check sync/int64/UB/workspace before full"
    elif shape_n:
        goal = "fix output shape/layout mismatch on tiny case first"
    elif numerical_n:
        goal = "inspect error coordinates & pass_vs_fail diff to fix remaining numerical cases"
    elif not ev.get("local_tested"):
        goal = "run fast_iter gate (tiny -> boundary -> largest) before full"
    else:
        goal = "close remaining failed UUIDs in replay.json"

    return {
        "decision": decision,
        "reason": reason,
        "resume_recommended": decision in {"resume", "retry_api", "retry_clean_card"},
        "extra_budget_s": extra_budget_s if decision != "stop" else 0,
        "resume_goal": goal if decision != "stop" else "",
    }


def _snapshot_protected(task: Path) -> dict[Path, bytes]:
    snap: dict[Path, bytes] = {}
    for name in ("solution.json", "main.py", "definition.json", "workload.jsonl"):
        p = task / name
        if p.is_file():
            snap[p] = p.read_bytes()
    for sub in ("op_host", "op_kernel", "submission"):
        d = task / sub
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    snap[p] = p.read_bytes()
    return snap


def _enforce_readonly(task: Path, snap: dict[Path, bytes]) -> list[str]:
    reverted: list[str] = []
    for path, content in snap.items():
        if not path.is_file() or path.read_bytes() != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            reverted.append(str(path.relative_to(task)))
    return reverted


def _run_dsh_triage(
    task: Path,
    output_path: Path,
    baseline: dict,
    ev_public: dict,
    device: int | None,
    clean_card: int | None,
    timeout_s: int,
    provider: str,
    model: str,
    base_url: str,
    api_key_env: str,
    api_key: str,
    profile: str,
) -> dict | None:
    dsh_bin = shutil.which("dsh")
    if not dsh_bin or not api_key:
        return None

    agent_out = task / "triage_agent_out.json"
    if agent_out.exists():
        agent_out.unlink()

    bash_max_ms = max(300000, int(timeout_s) * 1000)
    patch_text = (
        "- id: tool-bash\n"
        "  disabled: false\n"
        "- id: bash-sandbox\n"
        "  config:\n"
        "    timeoutMs: 120000\n"
        f"    maxTimeoutMs: {bash_max_ms}\n"
        "- id: tool-fs\n"
        "  disabled: false\n"
        "- id: tool-fs-search\n"
        "  disabled: false\n"
        "- id: tool-subagent\n"
        "  disabled: true\n"
        "- id: llm-pi-ai\n"
        "  config:\n"
        "    providers:\n"
        f"      {provider}:\n"
        f"        displayName: {provider}\n"
        "        api: openai-completions\n"
        f"        baseURL: {base_url}\n"
        f"        apiKeyEnv: {api_key_env}\n"
        "        models:\n"
        f"          - id: {model}\n"
        "            contextWindow: 262144\n"
        "- id: agent-default-model\n"
        "  config:\n"
        f"    provider: {provider}\n"
        f"    model: {model}\n"
    )
    clean_hint = (
        f"Spare clean card available for 1-case reproduction check: --device {clean_card}\n"
        if clean_card is not None
        else "No spare clean card provided; use device_probe.py on the current card if needed.\n"
    )
    prompt = f"""You are a Timeout & Failure Triage Subagent.
Your job is to inspect this finished/timed-out workspace and make an evidence-based scheduling decision:
whether to switch to a clean card (`retry_clean_card`), add budget & resume in the same workspace (`resume`),
retry after API outage (`retry_api`), or stop cutting losses (`stop`).

Workspace: {task}
Current device: {device if device is not None else 'unknown'}
{clean_hint}
Deterministic baseline evidence:
```json
{json.dumps({"baseline": baseline, "evidence": ev_public}, ensure_ascii=False, indent=2)[:5000]}
```

Rules (STRICT):
1. NEVER edit any operator source files (op_host/, op_kernel/, main.py, solution.json, definition.json, workload.jsonl).
2. You MAY inspect `notes.md`, `feedback.jsonl`, `analysis/diagnosis.md`, `analysis/failure-card.md`, `replay.json`, `checkpoints/`, and run `python {HERE / 'device_probe.py'} --card <id> --retries 1` (or 1-UUID isolated `fast_iter.py` on a clean card if provided).
3. Decide carefully:
   - If `diagnosis_fault_stage` is `reference` (and the card is not unhealthy) -> `stop` (NEVER `retry_clean_card`).
   - If the task is spinning with no real progress and no promising trajectory -> `stop`.
   - If device/stream is wedged or clean card passes where original card failed -> `retry_clean_card` (ONLY for device/environment faults, NEVER for `candidate_*` or `reference`).
   - If progress is real (e.g. partial pass / close to closing / clear diagnosed candidate bug) -> `resume` with `extra_budget_s` (3600 or 7200) and a sharp one-sentence `resume_goal`.
   - If exit was caused by API transport/429 outage -> `retry_api`.
4. Write valid JSON to `{agent_out}`:
{{
  "decision": "retry_clean_card|resume|retry_api|stop",
  "reason": "concrete reason citing observed evidence",
  "extra_budget_s": 0,
  "resume_goal": "single concrete goal if resuming, else empty string",
  "checks_performed": ["..."]
}}

Finish quickly (budget {timeout_s}s). Do not ask questions.
"""
    with tempfile.NamedTemporaryFile("w", suffix=".patch.yml", delete=False, encoding="utf-8") as tmp:
        tmp.write(patch_text)
        patch_path = Path(tmp.name)

    env = os.environ.copy()
    env[api_key_env] = api_key
    if device is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["DSH_PERMISSION_MODE"] = os.environ.get("SEAM_DSH_PERMISSION_MODE", "danger-full-access")
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"

    log_path = task / "triage_agent.log"
    try:
        rc, out_s, err_s, timed_out = run_with_pg_timeout(
            [dsh_bin, "--profile", profile, "--patch", str(patch_path), prompt],
            cwd=task,
            env=env,
            timeout=max(30, int(timeout_s)),
            capture_output=True,
        )
        combined = (out_s or "") + ("\n" + err_s if err_s else "")
        if timed_out:
            combined += f"\n[triage_agent timed out after {timeout_s}s]\n"
        log_path.write_text(combined, encoding="utf-8")
    finally:
        patch_path.unlink(missing_ok=True)

    parsed = read_json(agent_out)
    agent_out.unlink(missing_ok=True)
    if parsed and parsed.get("decision") in ALLOWED_LLM_DECISIONS:
        dec = parsed["decision"]
        return {
            "decision": dec,
            "reason": str(parsed.get("reason") or baseline["reason"]),
            "resume_recommended": dec in {"resume", "retry_api", "retry_clean_card"},
            "extra_budget_s": _safe_int(parsed.get("extra_budget_s"), 0) if dec != "stop" else 0,
            "resume_goal": str(parsed.get("resume_goal") or baseline["resume_goal"]) if dec != "stop" else "",
            "checks_performed": list(parsed.get("checks_performed") or []),
            "agent_used": True,
        }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--device", default="", help="NPU device id or 'auto' (pool mode skips single-card probe)")
    parser.add_argument("--clean-card", type=int, default=None, help="optional spare card id for clean-card check")
    parser.add_argument("--probe", action="store_true", help="probe device health with device_probe.py")
    parser.add_argument("--use-agent", action="store_true", help="invoke autonomous dsh triage subagent on ambiguous failures")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--provider", default=os.environ.get("SEAM_PROVIDER", "chuangzhi"))
    parser.add_argument("--model", default=os.environ.get("SEAM_MODEL", "deepseek-v4-flash-0731"))
    parser.add_argument("--base-url", default=os.environ.get("SEAM_BASE_URL", "https://apicz.boyuerichdata.com/v1"))
    parser.add_argument("--api-key-env", default=os.environ.get("SEAM_API_KEY_ENV", "CHUANGZHI_KEY"))
    parser.add_argument("--profile", default=os.environ.get("SEAM_DSH_PROFILE", "headless"))
    args = parser.parse_args()

    parsed_device: int | None = None
    dev_raw = str(args.device or "").strip().lower()
    if dev_raw and dev_raw not in {"auto", "pool", "none"}:
        try:
            parsed_device = int(dev_raw)
        except ValueError:
            parsed_device = None

    task = Path(args.task).expanduser().resolve()
    ev = collect_evidence(task, device=parsed_device, probe=args.probe and parsed_device is not None)
    baseline = deterministic_triage(ev)
    ev_public = {k: v for k, v in ev.items() if not k.startswith("_")}

    output = Path(args.output).expanduser().resolve() if args.output else task / "triage.json"
    chosen = dict(baseline)
    chosen["agent_used"] = False
    reverted: list[str] = []

    # Only invoke autonomous LLM triage subagent when requested AND outcome is non-trivial
    if args.use_agent and baseline["decision"] != "done" and ev.get("reference_audit_status") != "all_failed":
        snap = _snapshot_protected(task)
        api_key = _resolve_api_key(args.api_key_env)
        agent_res = _run_dsh_triage(
            task=task,
            output_path=output,
            baseline=baseline,
            ev_public=ev_public,
            device=parsed_device,
            clean_card=args.clean_card,
            timeout_s=args.timeout,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            api_key=api_key,
            profile=args.profile,
        )
        reverted = _enforce_readonly(task, snap)
        if agent_res is not None:
            chosen = agent_res
            # Post-LLM invariant guards: keep diagnosis_fault_stage and triage decision consistent
            diag_stage = str(ev.get("diagnosis_fault_stage") or "")
            card_healthy = (ev.get("card_probe") or {}).get("healthy")
            if chosen["decision"] == "done" and not ev.get("operator_passed"):
                chosen = dict(baseline)
                chosen["agent_used"] = True
                chosen["reason"] = f"rejected invalid LLM 'done' on non-passing run; fell back to baseline ({baseline['decision']})"
            elif diag_stage == "reference" and card_healthy is not False and chosen["decision"] == "retry_clean_card":
                chosen["decision"] = "stop"
                chosen["resume_recommended"] = False
                chosen["extra_budget_s"] = 0
                chosen["resume_goal"] = ""
                chosen["reason"] = f"guarded reference defect to stop (was retry_clean_card): {chosen['reason']}"
            elif (
                diag_stage in {"build", "candidate_runtime", "candidate_shape", "candidate_numerical"}
                and card_healthy is not False
                and chosen["decision"] == "retry_clean_card"
            ):
                chosen["decision"] = "resume"
                chosen["resume_recommended"] = True
                chosen["extra_budget_s"] = max(3600, _safe_int(chosen.get("extra_budget_s"), 3600))
                chosen["reason"] = f"guarded candidate {diag_stage} to resume (was retry_clean_card): {chosen['reason']}"

    result = {
        **chosen,
        "baseline_decision": baseline["decision"],
        "evidence": ev_public,
    }
    if reverted:
        result["readonly_guard_reverted"] = reverted

    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
