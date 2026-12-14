#!/usr/bin/env python3
"""Diagnostic Subagent CLI: autonomously investigate a failure without editing operator sources.

Callable both mid-iteration by the main agent and automatically after a failed full eval.
Uses the same provider/model/base_url/api_key as the main agent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from npu_pool import is_auto_device, run_with_pg_timeout  # noqa: E402

REPO_ROOT = HERE.parent.parent
CONFIG_FALLBACK = Path("/home/yiding/seam/.opencode/opencode.jsonc")
ALLOWED_STAGES = {
    "build",
    "input_gen",
    "reference",
    "candidate_runtime",
    "candidate_shape",
    "candidate_numerical",
    "environment",
    "process",
}


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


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


def _snapshot_protected(task: Path) -> dict[Path, bytes]:
    """Snapshot protected workspace files so accidental edits by the diagnostic subagent can be reverted."""
    snap: dict[Path, bytes] = {}
    for name in ("solution.json", "main.py", "definition.json", "workload.jsonl"):
        p = task / name
        if p.is_file():
            snap[p] = p.read_bytes()
    for sub in ("op_host", "op_kernel"):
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
    # Also remove any stray files newly created inside op_host/ or op_kernel/ by the diagnostic subagent
    for sub in ("op_host", "op_kernel"):
        d = task / sub
        if d.is_dir():
            for p in list(d.rglob("*")):
                if p.is_file() and p not in snap:
                    try:
                        p.unlink()
                        reverted.append(f"removed:{p.relative_to(task)}")
                    except OSError:
                        pass
    return reverted


def _deterministic_diagnosis(evidence: dict) -> dict:
    klass = str(evidence.get("class") or "E6_process")
    stage_map = {
        "E0_build": "build",
        "E1_runtime": "candidate_runtime",
        "E2_shape": "candidate_shape",
        "E3_numerical": "candidate_numerical",
        "E4_environment": "environment",
        "E5_reference": "reference",
        "E6_process": "process",
    }
    first = evidence.get("first_failure") or {}
    raw_stage = str(first.get("stage") or "")
    # Never let an isolated probe's input_gen/reference stage override confirmed candidate build/shape/numerical classes
    if raw_stage in ("input_gen", "reference") and klass not in ("E0_build", "E2_shape", "E3_numerical"):
        fault_stage = raw_stage
    else:
        fault_stage = stage_map.get(klass, "process")

    confirmed: list[str] = []
    if first.get("uuid"):
        confirmed.append(f"first_failure uuid={first['uuid']} status={first.get('status')} stage={raw_stage or fault_stage}")
    build_err = evidence.get("build_error") or {}
    if build_err.get("file"):
        confirmed.append(f"build error at {build_err['file']}:{build_err.get('line')}: {build_err.get('message', '')[:160]}")
    rt = evidence.get("runtime_info") or {}
    if rt.get("fault_kernel"):
        confirmed.append(
            f"fault_kernel={rt['fault_kernel']} (candidate={rt.get('is_candidate_kernel')}, "
            f"codes={rt.get('ascend_codes')}, hw_units={rt.get('hw_units')})"
        )
    if rt.get("exception_reasons"):
        confirmed.append(f"plog exception_reasons: {', '.join(rt['exception_reasons'])}")
    san = evidence.get("sanitizer") or {}
    if san.get("available") and san.get("error_count"):
        confirmed.append(
            f"mssanitizer ({san.get('tool')}): {san.get('error_count')} error(s), "
            f"spaces={san.get('mem_spaces')}, locs={san.get('file_lines')}, first={san.get('first_error', '')[:120]}"
        )
    tiny_bi = evidence.get("tiny_bisection") or {}
    if tiny_bi.get("tiny_status"):
        confirmed.append(f"tiny bisection ({tiny_bi.get('tiny_uuid')}): {tiny_bi['tiny_status']} ({tiny_bi.get('interpretation')})")
    for pattern in (evidence.get("pass_vs_fail_diff") or {}).get("patterns") or []:
        confirmed.append(f"pass_vs_fail: {pattern}")

    next_exp = str(evidence.get("next_discriminating_experiment") or "")
    next_act = str(evidence.get("next_single_check") or next_exp or "inspect analysis/failure-card.md")
    if san.get("file_lines"):
        next_act = f"inspect mssanitizer location {san['file_lines'][0]}: {san.get('first_error', '')[:160]}"
    return {
        "fault_stage": fault_stage,
        "root_cause": str(san.get("first_error") or evidence.get("reason") or "insufficient evidence"),
        "confirmed_evidence": confirmed[:8],
        "known": list(evidence.get("known") or []),
        "unknown": list(evidence.get("unknown") or []),
        "rejected_hypotheses": list(evidence.get("rejected") or []),
        "next_discriminating_experiment": next_exp,
        "single_next_action": next_act,
        "confidence": "medium" if confirmed else "low",
        "agent_used": False,
    }


def _render_markdown(diag: dict, task_name: str) -> str:
    lines = [
        f"# Diagnostic Report ({task_name})",
        "",
        f"- fault_stage: `{diag.get('fault_stage')}`",
        f"- confidence: `{diag.get('confidence', 'medium')}`",
        f"- agent_used: `{diag.get('agent_used', False)}`",
        f"- root_cause: {diag.get('root_cause', '')}",
        f"- single_next_action: {diag.get('single_next_action', '')}",
        f"- next_discriminating_experiment: {diag.get('next_discriminating_experiment', '')}",
        "",
        "## Confirmed Evidence",
        "",
    ]
    lines += [f"- {item}" for item in (diag.get("confirmed_evidence") or ["(none)"])]
    lines += ["", "## Known / Unknown / Rejected", ""]
    lines += [f"- known: {item}" for item in (diag.get("known") or [])]
    lines += [f"- unknown: {item}" for item in (diag.get("unknown") or [])]
    lines += [f"- rejected: {item}" for item in (diag.get("rejected_hypotheses") or [])]
    lines.append("")
    return "\n".join(lines)


def _write_plan_compat(out_dir: Path, diag: dict) -> None:
    """Also write analysis/plan.json for backward compatibility with existing callers."""
    stage = str(diag.get("fault_stage") or "process")
    priority_map = {
        "build": "build",
        "candidate_shape": "shape",
        "candidate_runtime": "runtime",
        "candidate_numerical": "numerical",
        "environment": "environment",
        "input_gen": "environment",
        "reference": "environment",
    }
    plan = {
        "root_cause_hypotheses": [diag.get("root_cause", "")] if diag.get("root_cause") else [],
        "missing_evidence": list(diag.get("unknown") or [])[:3],
        "next_experiments": [{
            "name": "discriminating experiment",
            "command": "",
            "expected": diag.get("next_discriminating_experiment", ""),
        }] if diag.get("next_discriminating_experiment") else [],
        "priority": priority_map.get(stage, "runtime"),
        "next_single_change": diag.get("single_next_action", ""),
        "known": list(diag.get("known") or []),
        "unknown": list(diag.get("unknown") or []),
        "rejected": list(diag.get("rejected_hypotheses") or []),
        "next_discriminating_experiment": diag.get("next_discriminating_experiment", ""),
        "fault_stage": stage,
        "agent_used": bool(diag.get("agent_used")),
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_dsh_diagnostic(
    task: Path,
    out_dir: Path,
    device: int | str,
    timeout_s: int,
    provider: str,
    model: str,
    base_url: str,
    api_key_env: str,
    api_key: str,
    profile: str,
    fallback_stage: str = "process",
) -> dict | None:
    dsh_bin = shutil.which("dsh")
    if not dsh_bin or not api_key:
        return None

    diag_json = out_dir / "diagnosis.json"
    if diag_json.exists():
        diag_json.unlink()

    cards_dir = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards"
    auto_dev = is_auto_device(device)
    dev_line = (
        f"NPU device: auto (dynamic NPU pool — pass --device auto to fast_iter.py / run_sanitizer.py; "
        f"wrap any ad-hoc torch_npu command with `python {HERE / 'npu_pool.py'} run -- <cmd>`; NEVER set ASCEND_RT_VISIBLE_DEVICES=auto)"
        if auto_dev
        else f"NPU device: {device} (ASCEND_RT_VISIBLE_DEVICES={device})"
    )
    bash_max_ms = max(600000, int(timeout_s) * 1000)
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
    no_kb = os.environ.get("SEAM_ABLATION_NO_KB") == "1"
    kb_artifact_line = (
        ""
        if no_kb
        else f"- {task / 'task_card' / 'kb_context.md'} (if exists — preloaded CANN 8.3.RC1 cards & official operator examples)\n"
    )
    cards_section = (
        ""
        if no_kb
        else (
            "Troubleshooting reference cards (read only the relevant card if needed):\n"
            f"- Runtime/timeout/deadlock: {cards_dir / '04_sync_and_mix_core.md'} and {cards_dir / '06_error_codes_and_sanitizer.md'}\n"
            f"- Numerics/tail/layout/NaN: {cards_dir / '02_datacopy_tail_alignment.md'} and {cards_dir / '07_general_coding_patterns.md'}\n"
            f"- Matmul/HF32/Split-K: {cards_dir / '05_matmul_hf32_fp32_splitk.md'}\n\n"
        )
    )
    kb_rule_lines = (
        ""
        if no_kb
        else (
            "   - local CANN 8.3.RC1 Knowledge Base lookup (exact local header signatures, error codes, T0/T1 cards, official CANN docs & operator examples — use instead of grepping the whole include tree):\n"
            f"     `python {HERE / 'query_kb.py'} symbol <StructOrAPI>`\n"
            f"     `python {HERE / 'query_kb.py'} error <CodeOrMsg>`\n"
            f"     `python {HERE / 'query_kb.py'} search \"<keywords>\"`\n"
            f"     `python {HERE / 'query_kb.py'} example \"<op_or_api>\"`\n"
        )
    )

    prompt = f"""You are a Diagnostic Subagent (read-only on operator sources) for an Ascend C KernelBench task.
Your ONLY job is to diagnose the root cause of the current failure with concrete evidence and write `{diag_json}`.

Workspace: {task}
{dev_line}
Time budget: {timeout_s} seconds (be fast and focused!)

Start by reading these lab-sheet artifacts:
- {out_dir / 'failure-card.md'}
- {out_dir / 'evidence.json'}
- {out_dir / 'sanitizer.json'} (if exists — contains mssanitizer memcheck/synccheck findings)
- {task / 'task_card' / 'reference.py'} (if exists — clean unfolded PyTorch reference spec)
- {task / 'task_card' / 'boundary_profile.json'} (if exists)
{kb_artifact_line}- {task / 'task_card' / 'reference_audit.md'} (if exists)
- {task / 'fast_eval' / 'plog'} (isolated CANN hardware error logs, if present)

{cards_section}Rules (STRICT):
1. NEVER modify op_host/, op_kernel/, main.py, solution.json, definition.json, or workload.jsonl.
2. NEVER run `kernel_eval.py full`.
3. You MAY read source/log/plog files and run fast isolated diagnostic commands via bash:
   - isolated single-case probe (outputs stage, bad_dims, top_errors, matched_ratio/cap, repeatability with `--repeat 2`, and dedicated plog):
     `python {HERE / 'fast_iter.py'} run --task {task} --workloads <uuid> --limit 1 --device {device} --timeout 90 --isolate`
   - on-demand Ascend mssanitizer (memcheck for GM/UB OOB & alignment; synccheck/racecheck for deadlocks/races; initcheck for uninitialized UB/GM reads / NaN):
     `python {HERE / 'run_sanitizer.py'} --task {task} --uuid <uuid> --tool memcheck|synccheck|racecheck|initcheck --device {device} --timeout 180`
{kb_rule_lines}   - tiny vs failing case comparison, or inspecting stderr/plog/source lines.
4. Separate KNOWN facts, UNKNOWN hypotheses, and REJECTED hypotheses. Do not guess without evidence.
5. Write valid JSON to `{diag_json}` matching this exact schema:
{{
  "fault_stage": "build|input_gen|reference|candidate_runtime|candidate_shape|candidate_numerical|environment|process",
  "root_cause": "concise root cause with exact file/line/symbol or stage evidence",
  "confirmed_evidence": ["fact 1", "fact 2"],
  "known": ["..."],
  "unknown": ["..."],
  "rejected_hypotheses": ["..."],
  "next_discriminating_experiment": "one experiment that separates remaining unknowns",
  "single_next_action": "the single concrete fix or verification step for the main agent",
  "confidence": "high|medium|low"
}}

Finish as soon as `{diag_json}` is written. Do not ask questions.
"""
    with tempfile.NamedTemporaryFile("w", suffix=".patch.yml", delete=False, encoding="utf-8") as tmp:
        tmp.write(patch_text)
        patch_path = Path(tmp.name)

    env = os.environ.copy()
    env[api_key_env] = api_key
    if is_auto_device(device):
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    else:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["DSH_PERMISSION_MODE"] = os.environ.get("SEAM_DSH_PERMISSION_MODE", "danger-full-access")
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"

    log_path = out_dir / "diagnose_agent.log"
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
            combined += f"\n[diagnose_agent timed out after {timeout_s}s]\n"
        log_path.write_text(combined, encoding="utf-8")
    finally:
        patch_path.unlink(missing_ok=True)

    parsed = _read_json(diag_json)
    if parsed and parsed.get("root_cause"):
        stage_alias = {
            "E0_build": "build",
            "E1_runtime": "candidate_runtime",
            "E2_shape": "candidate_shape",
            "E3_numerical": "candidate_numerical",
            "E4_environment": "environment",
            "E5_reference": "reference",
            "E6_process": "process",
        }
        st = str(parsed.get("fault_stage") or "")
        st = stage_alias.get(st, st)
        if st not in ALLOWED_STAGES:
            st = fallback_stage if fallback_stage in ALLOWED_STAGES else "process"
        parsed["fault_stage"] = st
        parsed["agent_used"] = True
        return parsed
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--uuid", default="")
    parser.add_argument("--device", default="0", help="NPU device id or 'auto' for dynamic pool")
    parser.add_argument("--probe", action="store_true", help="run isolated probe + tiny bisection in explain_failure")
    parser.add_argument("--no-sanitize", action="store_true", help="disable conditional mssanitizer on E1_runtime failures")
    parser.add_argument("--no-notes", action="store_true", help="do not append failure-card to notes.md")
    parser.add_argument("--no-dsh", action="store_true", help="skip autonomous dsh session and use deterministic report")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--provider", default=os.environ.get("SEAM_PROVIDER", "chuangzhi"))
    parser.add_argument("--model", default=os.environ.get("SEAM_MODEL", "deepseek-v4-flash-0731"))
    parser.add_argument("--base-url", default=os.environ.get("SEAM_BASE_URL", "https://apicz.boyuerichdata.com/v1"))
    parser.add_argument("--api-key-env", default=os.environ.get("SEAM_API_KEY_ENV", "CHUANGZHI_KEY"))
    parser.add_argument("--profile", default=os.environ.get("SEAM_DSH_PROFILE", "headless"))
    args = parser.parse_args()

    task = Path(args.task).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve() if args.output else task / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale lab-sheet artifacts before generating fresh diagnosis
    for stale_name in ("evidence.json", "sanitizer.json", "diagnosis.json"):
        (out_dir / stale_name).unlink(missing_ok=True)

    # 1. Generate deterministic lab sheet first via explain_failure.py
    explain_cmd = [
        sys.executable, str(HERE / "explain_failure.py"),
        "--task", str(task),
        "--output", str(out_dir),
        "--device", str(args.device),
    ]
    if args.uuid:
        explain_cmd += ["--uuid", args.uuid]
    if args.probe:
        explain_cmd.append("--probe")
        if not args.no_sanitize:
            explain_cmd.append("--sanitize")
    if args.no_notes:
        explain_cmd.append("--no-notes")
    explain_timeout = max(180, int(args.timeout) + (420 if args.probe else 60))
    run_with_pg_timeout(explain_cmd, cwd=task, timeout=explain_timeout, capture_output=True)

    evidence = _read_json(out_dir / "evidence.json")
    fallback_diag = _deterministic_diagnosis(evidence)

    # 2. Run autonomous read-only diagnostic subagent (same model as main agent)
    diag = None
    reverted: list[str] = []
    if not args.no_dsh:
        snap = _snapshot_protected(task)
        api_key = _resolve_api_key(args.api_key_env)
        diag = _run_dsh_diagnostic(
            task=task,
            out_dir=out_dir,
            device=args.device,
            timeout_s=args.timeout,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            api_key=api_key,
            profile=args.profile,
            fallback_stage=str(fallback_diag.get("fault_stage") or "process"),
        )
        reverted = _enforce_readonly(task, snap)

    if diag is None:
        diag = fallback_diag
    if reverted:
        diag["readonly_guard_reverted"] = reverted

    (out_dir / "diagnosis.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    task_name = str((evidence.get("evidence") or {}).get("task") or task.parent.name)
    (out_dir / "diagnosis.md").write_text(_render_markdown(diag, task_name), encoding="utf-8")
    _write_plan_compat(out_dir, diag)
    print(json.dumps({
        "fault_stage": diag.get("fault_stage"),
        "root_cause": diag.get("root_cause"),
        "single_next_action": diag.get("single_next_action"),
        "agent_used": diag.get("agent_used", False),
        "diagnosis_json": str(out_dir / "diagnosis.json"),
        "diagnosis_md": str(out_dir / "diagnosis.md"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
