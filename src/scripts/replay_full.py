#!/usr/bin/env python3
"""Build a replay manifest from the latest full feedback.

A full failure is only useful for the next iteration if the failing UUIDs are
turned into local cases.  This script writes that list without modifying any
agent state; `--run` additionally executes fast_iter on the replay set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def all_envelopes(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    entries: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    entries.append(item)
            except json.JSONDecodeError:
                pass
    return entries


def latest_envelope(path: Path) -> dict:
    entries = all_envelopes(path)
    return entries[-1] if entries else {}


def _envelope_failed_uuids(env: dict) -> list[str]:
    out: list[str] = []
    for item in env.get("failures") or []:
        u = item.get("workload")
        if u and str(u) not in out:
            out.append(str(u))
    return out


def compute_regression_uuids(
    envelopes: list[dict],
    current_failed: list[str],
    prior_historical: list[str] | None = None,
    cap: int = 12,
) -> tuple[list[str], list[str]]:
    """Return (regression_uuids, historical_failed_uuids).

    `regression_uuids` are cases that previously failed in an earlier full run and are now
    passing — pinning them into local checks prevents whack-a-mole regressions.
    """
    historical: list[str] = []
    seen_h: set[str] = set()
    for u in prior_historical or []:
        us = str(u)
        if us and us not in seen_h:
            seen_h.add(us)
            historical.append(us)
    for env in envelopes:
        for u in _envelope_failed_uuids(env):
            if u not in seen_h:
                seen_h.add(u)
                historical.append(u)
    for u in current_failed:
        us = str(u)
        if us and us not in seen_h:
            seen_h.add(us)
            historical.append(us)
    cur_set = {str(u) for u in current_failed}
    # Keep most recently seen non-currently-failing UUIDs up to cap
    reg = [u for u in historical if u not in cur_set]
    if len(reg) > cap:
        reg = reg[-cap:]
    return reg, historical


def detect_stagnation(envelopes: list[dict]) -> dict:
    """Detect consecutive zero-progress full runs or oscillating failure sets (whack-a-mole)."""
    full_runs = [e for e in envelopes if isinstance(e.get("metrics"), dict) or e.get("failures") is not None]
    if len(full_runs) < 2:
        return {
            "stagnated": False,
            "consecutive_no_progress": 0,
            "oscillating": False,
            "fixed_since_prev": [],
            "new_failures_since_prev": [],
            "runs_analyzed": len(full_runs),
        }

    def _score(e: dict) -> tuple[float, int]:
        m = e.get("metrics") or {}
        p = int(m.get("passed_workloads") or 0)
        t = int(m.get("total_workloads") or 0)
        rate = float(m.get("workload_pass_rate")) if m.get("workload_pass_rate") is not None else (p / t if t > 0 else 0.0)
        return (rate, p)

    latest = full_runs[-1]
    if (latest.get("metrics") or {}).get("operator_passed"):
        return {
            "stagnated": False,
            "consecutive_no_progress": 0,
            "oscillating": False,
            "fixed_since_prev": [],
            "new_failures_since_prev": [],
            "runs_analyzed": len(full_runs),
        }

    no_prog = 0
    for idx in range(len(full_runs) - 1, 0, -1):
        curr_s = _score(full_runs[idx])
        prev_s = _score(full_runs[idx - 1])
        if curr_s <= prev_s:
            no_prog += 1
        else:
            break

    prev_fail = set(_envelope_failed_uuids(full_runs[-2]))
    curr_fail = set(_envelope_failed_uuids(full_runs[-1]))
    fixed_since_prev = sorted(prev_fail - curr_fail)
    new_failures_since_prev = sorted(curr_fail - prev_fail)
    oscillating = bool(fixed_since_prev and new_failures_since_prev and _score(full_runs[-1]) <= _score(full_runs[-2]))
    stagnated = (no_prog >= 2) or oscillating
    return {
        "stagnated": stagnated,
        "consecutive_no_progress": no_prog,
        "oscillating": oscillating,
        "fixed_since_prev": fixed_since_prev[:8],
        "new_failures_since_prev": new_failures_since_prev[:8],
        "runs_analyzed": len(full_runs),
    }


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def format_next_action_prompt(task: Path, repo_root: Path, device: str = "0") -> str:
    """Turn replay.json + analysis/{evidence,diagnosis}.json into a concrete single-case next action."""
    replay = _read_json(task / "replay.json")
    envelopes = all_envelopes(task / "final-feedback.jsonl")
    final = envelopes[-1] if envelopes else {}
    evidence = _read_json(task / "analysis" / "evidence.json")
    diag = _read_json(task / "analysis" / "diagnosis.json")
    run_meta = _read_json(task.parent / "run.json")

    build_broken = (
        str(diag.get("fault_stage") or "") == "build"
        or str(evidence.get("class") or "") == "E0_build"
        or run_meta.get("build_gate") not in (None, 0)
    )

    metrics = final.get("metrics") or {}
    passed = int(metrics.get("passed_workloads") or 0)
    total = int(metrics.get("total_workloads") or 0)
    failed_uuids = [str(u) for u in (replay.get("failed_uuids") or []) if u]
    if not failed_uuids:
        failed_uuids = _envelope_failed_uuids(final)
    regression_uuids = [str(u) for u in (replay.get("regression_uuids") or []) if u and str(u) not in set(failed_uuids)]
    if not regression_uuids and envelopes:
        regression_uuids, _ = compute_regression_uuids(envelopes, failed_uuids)
    stagnation = replay.get("stagnation") if isinstance(replay.get("stagnation"), dict) else detect_stagnation(envelopes)
    is_stagnated = bool(stagnation.get("stagnated"))

    first_fail = evidence.get("first_failure") or {}
    first_uid = str(first_fail.get("uuid") or "")
    target_uuid = first_uid if (first_uid and (not failed_uuids or first_uid in failed_uuids)) else (failed_uuids[0] if failed_uuids else "")

    fast_iter = repo_root / "src" / "scripts" / "fast_iter.py"
    review_py = repo_root / "src" / "scripts" / "review_solution.py"
    sanitizer_py = repo_root / "src" / "scripts" / "run_sanitizer.py"
    lines: list[str] = ["CONCRETE TARGETED NEXT ACTION (auto-generated from replay.json + diagnosis):"]

    if not build_broken and total > 0:
        rem_n = len(failed_uuids) or max(0, total - passed)
        lines.append(f"- Current score: {passed}/{total} PASSED ({rem_n} failing).")
        if is_stagnated:
            reason_bits = []
            if stagnation.get("oscillating"):
                reason_bits.append(
                    f"oscillating regressions (fixed={stagnation.get('fixed_since_prev')}, "
                    f"new_failures={stagnation.get('new_failures_since_prev')})"
                )
            if int(stagnation.get("consecutive_no_progress") or 0) >= 2:
                reason_bits.append(f"{stagnation['consecutive_no_progress']} consecutive full runs with zero progress")
            lines.append(
                f"- STAGNATION BREAKER ({'; '.join(reason_bits)}): prior local patch attempts made ZERO net progress. "
                f"DO NOT repeat the previous failed hypothesis or stack another heuristic tweak! "
                f"First run ONE fresh discriminating experiment (inspect top_errors / diff intermediate stages against task_card/reference.py / "
                f"probe with a tiny synthetic input / run `{sanitizer_py} --tool initcheck|memcheck|racecheck` or `fast_iter.py run --repeat 2`), "
                f"checkpoint current code, and cleanly redesign the broken branch or sub-stage."
            )
        elif passed > 0 and (passed / total) >= 0.7:
            lines.append(
                f"- HIGH-PASS-RATE GUARDRAIL ({passed}/{total} already pass): DO NOT rewrite architecture or refactor working code; "
                f"make the smallest targeted fix for the failing case(s) only."
            )
    elif not build_broken and replay.get("summary"):
        lines.append(f"- Latest summary: {replay['summary']}")
    if regression_uuids:
        lines.append(f"- Previously fixed high-risk cases (MUST NOT regress): {', '.join(regression_uuids[:6])}")

    if diag.get("fault_stage") or diag.get("root_cause"):
        lines.append(f"- Diagnosed fault_stage: `{diag.get('fault_stage', 'unknown')}` | root_cause: {str(diag.get('root_cause') or '')[:240]}")
    if diag.get("single_next_action"):
        lines.append(f"- Recommended single change: {str(diag['single_next_action'])[:240]}")

    # If the current build is broken, ALWAYS fix compilation first (never run stale UUIDs)!
    if build_broken:
        build_err = evidence.get("build_error") or {}
        if build_err.get("file"):
            lines.append(f"- Compiler error at `{build_err['file']}:{build_err.get('line')}`: {str(build_err.get('message') or '')[:200]}")
        lines.append(
            f"- STEP 1 (fix compilation / build gate FIRST before running any workloads):\n"
            f"  python3 {fast_iter} build --task {task}"
        )
        return "\n".join(lines)

    # Concrete per-case facts (numerical coordinates, sanitizer error, pass-vs-fail diff)
    if target_uuid:
        if len(failed_uuids) == 1:
            lines.append(f"- ONLY remaining failing UUID: `{target_uuid}`")
        else:
            preview = ", ".join(failed_uuids[:6]) + (f" ... (+{len(failed_uuids) - 6} more)" if len(failed_uuids) > 6 else "")
            lines.append(f"- Primary target UUID: `{target_uuid}` (all failed: {preview})")

        # Only attach first_failure / shape_evidence / sanitizer details when they belong to target_uuid!
        same_target = (not first_uid) or (first_uid == target_uuid)
        if same_target:
            f_status = first_fail.get("status")
            f_abs = first_fail.get("max_abs")
            f_rel = first_fail.get("max_rel")
            if f_status or f_abs is not None or f_rel is not None:
                lines.append(f"- Target failure metrics: status={f_status}, max_abs={f_abs}, max_rel={f_rel}")

            shape_ev = evidence.get("shape_evidence") or {}
            if first_fail.get("ref_has_nan") or shape_ev.get("ref_has_nan"):
                lines.append(
                    f"- REFERENCE NaN WARNING on `{target_uuid}`: reference itself produced NaN "
                    f"(ref_has_nan=True, cand_has_nan={first_fail.get('cand_has_nan', shape_ev.get('cand_has_nan'))}). "
                    f"Evaluator fails on any NaN even if candidate matches bit-for-bit; verify task_card/reference.py and focus on non-ref-NaN failures first."
                )
            if first_fail.get("isolated_pass_after_full_fail") or shape_ev.get("isolated_pass_after_full_fail"):
                lines.append(
                    f"- BATCH-VS-ISOLATED DISCREPANCY on `{target_uuid}`: failed in batch full eval ({f_status}) "
                    f"but PASSED in isolated single-workload probe! Check unchecked aclrtSynchronizeStream/launch return codes, "
                    f"cross-stage shared uninitialized workspace (at::empty -> at::zeros or separate workspace), or allocator-dependent undefined padding."
                )
            if first_fail.get("aliasing_false_pass") or (isinstance(shape_ev.get("aliasing"), dict) and shape_ev["aliasing"].get("false_pass_detected")):
                lines.append(
                    f"- FALSE-PASS ALIASING WARNING on `{target_uuid}`: shared-input eval gave a fake PASSED (0.0) "
                    f"because output aliased a mutated input/reference buffer, while independent-input verification FAILED! "
                    f"Allocate a fresh output tensor (or fix candidate math) and verify with independent cloned inputs."
                )
            err_details = shape_ev.get("error_details") or []
            if isinstance(err_details, list) and err_details and isinstance(err_details[0], dict):
                d0 = err_details[0]
                if d0.get("max_error_coord") is not None:
                    extra_bits = []
                    if d0.get("matched_ratio") is not None:
                        extra_bits.append(f"matched_ratio={d0.get('matched_ratio')}")
                    if d0.get("cap_exceeded_count") is not None:
                        extra_bits.append(f"cap_exceeded={d0.get('cap_exceeded_count')}")
                    extra_s = (", " + ", ".join(extra_bits)) if extra_bits else ""
                    lines.append(
                        f"- Exact worst coordinate: {d0.get('max_error_coord')} "
                        f"(cand={d0.get('candidate_at_max')}, ref={d0.get('reference_at_max')}, "
                        f"probe_max_abs={d0.get('probe_max_abs')}{extra_s}, basis={d0.get('mismatch_basis')})"
                    )
                top_errs = d0.get("top_errors") or []
                if len(top_errs) > 1:
                    preview_te = "; ".join(
                        f"{te.get('coord')}: {te.get('cand')} vs {te.get('ref')}"
                        for te in top_errs[:3]
                    )
                    lines.append(f"- Top error samples: {preview_te}")
            rep_info = shape_ev.get("repeatability")
            if isinstance(rep_info, dict):
                r_ref = rep_info.get("reference") or {}
                r_cand = rep_info.get("candidate") or {}
                if r_ref or r_cand:
                    lines.append(
                        f"- Repeatability (2x same input): "
                        f"ref_det={r_ref.get('deterministic')} (diff_ratio={r_ref.get('diff_ratio')}), "
                        f"cand_det={r_cand.get('deterministic')} (diff_ratio={r_cand.get('diff_ratio')})"
                    )

        sc = evidence.get("stream_cascade") or {}
        if sc.get("detected"):
            lines.append(
                f"- STREAM LATCH CASCADE: 1 root crash (`{sc.get('root_uuid')}`, codes={sc.get('error_codes')}) "
                f"poisoned the NPU stream and cascaded into {sc.get('cascaded_count')} subsequent H2D/input_gen failures. "
                f"Fix ONLY `{sc.get('root_uuid')}` first (`fast_iter.py run --workloads {sc.get('root_uuid')} --isolate` + `run_sanitizer.py --tool memcheck`) to unlock all cascaded cases."
            )

        san = evidence.get("sanitizer") or {}
        san_uid = str(san.get("uuid") or "")
        if san.get("error_count") and (not san_uid or san_uid == target_uuid or san_uid in failed_uuids):
            uid_tag = f", uuid={san_uid}" if san_uid else ""
            lines.append(
                f"- Sanitizer ({san.get('tool')}{uid_tag}): {san.get('error_count')} error(s), "
                f"spaces={san.get('mem_spaces')}, file_lines={san.get('file_lines')}, "
                f"first_error={str(san.get('first_error') or '')[:180]}"
            )
            for gr in (san.get("gm_resolutions") or [])[:3]:
                lines.append(f"  - GM map [{gr.get('match_type')}]: {gr.get('hint')}")

        patterns = (evidence.get("pass_vs_fail_diff") or {}).get("patterns") or []
        if patterns:
            lines.append(f"- Pass vs Fail traits: {'; '.join(str(p) for p in patterns[:3])}")
        fgroups = evidence.get("failure_groups") or []
        if len(fgroups) > 1:
            lines.append("- Failure groups (start from the smallest_uuid in each group):")
            for grp in fgroups[:4]:
                lines.append(
                    f"  - {grp.get('count')}x `{grp.get('status')}` dtypes=`{grp.get('dtypes')}` "
                    f"opt=`{grp.get('optional_present') or 'none'}` attrs=`{str(grp.get('attrs') or '{}')[:60]}` "
                    f"-> smallest=`{grp.get('smallest_uuid')}` (numel={grp.get('min_numel')})"
                )

        bisect_info = _read_json(task / "fast_eval" / "bisect.json")
        if bisect_info.get("status") == "boundary_found":
            lp = bisect_info.get("last_pass") or {}
            ff = bisect_info.get("first_fail") or {}
            pdiff = bisect_info.get("param_diff") or {}
            lines.append(
                f"- Critical size boundary (from fast_iter bisect): "
                f"last_pass=`{lp.get('uuid')}` (size={lp.get('size')}) -> "
                f"first_fail=`{ff.get('uuid')}` (size={ff.get('size')}, status={ff.get('status')}); "
                f"diff={json.dumps(pdiff, ensure_ascii=False)[:220]}"
            )
        elif passed > 0 and len(failed_uuids) >= 3:
            lines.append(
                f"- Size-threshold tip: if small cases pass and large cases fail, run: "
                f"python3 {fast_iter} bisect --task {task} --device {device}"
            )

        lines.append(
            f"- STEP 1 (run THIS exact single-case command first — do NOT run full suites until `{target_uuid}` passes):\n"
            f"  python3 {fast_iter} run --task {task} --workloads {target_uuid} --limit 1 --device {device} --isolate"
        )
        if 1 < len(failed_uuids) <= 4:
            verify_uuids = list(failed_uuids) + [u for u in regression_uuids[:3] if u not in set(failed_uuids)]
            all_csv = ",".join(verify_uuids)
            lines.append(
                f"- STEP 2 (after `{target_uuid}` passes, verify all {len(failed_uuids)} failed + previously-fixed regression UUIDs):\n"
                f"  python3 {fast_iter} run --task {task} --workloads {all_csv} --limit {len(verify_uuids)} --device {device} --isolate"
            )
            lines.append(
                f"- STEP 3 (quick regression on passing cases, review, then exit cleanly for full eval):\n"
                f"  python3 {fast_iter} run --task {task} --suite gate --limit 4 --device {device} --feedback {task / 'feedback.jsonl'}\n"
                f"  python3 {review_py} --task {task}"
            )
        elif len(failed_uuids) == 1:
            if regression_uuids:
                reg_csv = ",".join([target_uuid] + regression_uuids[:3])
                lines.append(
                    f"- STEP 2 (after `{target_uuid}` passes, verify target + previously-fixed regression UUIDs, then gate + review):\n"
                    f"  python3 {fast_iter} run --task {task} --workloads {reg_csv} --limit {1 + len(regression_uuids[:3])} --device {device} --isolate\n"
                    f"  python3 {fast_iter} run --task {task} --suite gate --limit 4 --device {device} --feedback {task / 'feedback.jsonl'}\n"
                    f"  python3 {review_py} --task {task}"
                )
            else:
                lines.append(
                    f"- STEP 2 (after `{target_uuid}` passes, run a quick regression on passing gate cases, review, then exit cleanly for full eval):\n"
                    f"  python3 {fast_iter} run --task {task} --suite gate --limit 4 --device {device} --feedback {task / 'feedback.jsonl'}\n"
                    f"  python3 {review_py} --task {task}"
                )
        else:
            lines.append(
                f"- STEP 2 (after `{target_uuid}` passes, verify broader replay + gate cases, review, then exit cleanly for full eval):\n"
                f"  python3 {fast_iter} run --task {task} --suite auto --limit 8 --device {device} --feedback {task / 'feedback.jsonl'}\n"
                f"  python3 {review_py} --task {task}"
            )
    else:
        lines.append(
            f"- STEP 1 (fix build/bootstrap first):\n"
            f"  python3 {fast_iter} build --task {task}"
        )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--feedback", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--print-next-action", action="store_true",
                        help="print concrete single-case next-action block for resume/repair prompts")
    parser.add_argument("--repo-root", default="")
    args = parser.parse_args()

    task = Path(args.task).expanduser().resolve()
    if args.print_next_action:
        repo_root = Path(args.repo_root).expanduser().resolve() if args.repo_root else Path(__file__).resolve().parents[2]
        print(format_next_action_prompt(task, repo_root, device=str(args.device)))
        return 0
    feedback = Path(args.feedback).expanduser().resolve() if args.feedback else task / "final-feedback.jsonl"
    output = Path(args.output).expanduser().resolve() if args.output else task / "replay.json"
    prior_replay = _read_json(output)
    envelopes = all_envelopes(feedback)
    envelope = envelopes[-1] if envelopes else {}
    failures = envelope.get("failures") or []
    uuids = _envelope_failed_uuids(envelope)
    prior_hist = list(prior_replay.get("historical_failed_uuids") or []) + list(prior_replay.get("failed_uuids") or [])
    regression_uuids, historical_failed = compute_regression_uuids(envelopes, uuids, prior_historical=prior_hist)
    stagnation = detect_stagnation(envelopes)
    data = {
        "task": task.name,
        "feedback": str(feedback),
        "status": envelope.get("status"),
        "summary": envelope.get("summary"),
        "failed_uuids": uuids,
        "regression_uuids": regression_uuids,
        "historical_failed_uuids": historical_failed,
        "stagnation": stagnation,
        "failure_statuses": {},
        "command": "",
    }
    for item in failures:
        status = str(item.get("status") or "UNKNOWN")
        data["failure_statuses"][status] = data["failure_statuses"].get(status, 0) + 1
    if uuids:
        fast_iter_abs = Path(__file__).resolve().with_name("fast_iter.py")
        data["command"] = (
            f"python3 {fast_iter_abs} run --task {task} "
            f"--workloads {','.join(uuids)} --device {args.device} "
            f"--feedback {task / 'replay-feedback.jsonl'}"
        )
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False))

    if args.run and uuids:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "fast_iter.py"),
            "run", "--task", str(task), "--workloads", ",".join(uuids),
            "--device", str(args.device), "--feedback", str(task / "replay-feedback.jsonl"),
        ]
        return subprocess.run(cmd, cwd=str(task.parent)).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
