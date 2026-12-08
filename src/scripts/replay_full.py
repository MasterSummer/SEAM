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


def latest_envelope(path: Path) -> dict:
    if not path.is_file():
        return {}
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                latest = json.loads(line)
            except json.JSONDecodeError:
                pass
    return latest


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
    final = latest_envelope(task / "final-feedback.jsonl")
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
        for item in final.get("failures") or []:
            u = item.get("workload")
            if u and str(u) not in failed_uuids:
                failed_uuids.append(str(u))

    first_fail = evidence.get("first_failure") or {}
    first_uid = str(first_fail.get("uuid") or "")
    target_uuid = first_uid if (first_uid and (not failed_uuids or first_uid in failed_uuids)) else (failed_uuids[0] if failed_uuids else "")

    fast_iter = repo_root / "src" / "scripts" / "fast_iter.py"
    review_py = repo_root / "src" / "scripts" / "review_solution.py"
    lines: list[str] = ["CONCRETE TARGETED NEXT ACTION (auto-generated from replay.json + diagnosis):"]

    if not build_broken and total > 0:
        rem_n = len(failed_uuids) or max(0, total - passed)
        lines.append(f"- Current score: {passed}/{total} PASSED ({rem_n} failing).")
        if passed > 0 and (passed / total) >= 0.7:
            lines.append(
                f"- HIGH-PASS-RATE GUARDRAIL ({passed}/{total} already pass): DO NOT rewrite architecture or refactor working code; "
                f"make the smallest targeted fix for the failing case(s) only."
            )
    elif not build_broken and replay.get("summary"):
        lines.append(f"- Latest summary: {replay['summary']}")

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
            all_csv = ",".join(failed_uuids)
            lines.append(
                f"- STEP 2 (after `{target_uuid}` passes, verify all {len(failed_uuids)} failed UUIDs):\n"
                f"  python3 {fast_iter} run --task {task} --workloads {all_csv} --limit {len(failed_uuids)} --device {device} --isolate"
            )
            lines.append(
                f"- STEP 3 (quick regression on passing cases, review, then exit cleanly for full eval):\n"
                f"  python3 {fast_iter} run --task {task} --suite gate --limit 4 --device {device} --feedback {task / 'feedback.jsonl'}\n"
                f"  python3 {review_py} --task {task}"
            )
        elif len(failed_uuids) == 1:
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
    envelope = latest_envelope(feedback)
    failures = envelope.get("failures") or []
    uuids = []
    for item in failures:
        uuid = item.get("workload")
        if uuid and uuid not in uuids:
            uuids.append(str(uuid))
    data = {
        "task": task.name,
        "feedback": str(feedback),
        "status": envelope.get("status"),
        "summary": envelope.get("summary"),
        "failed_uuids": uuids,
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
    output = Path(args.output).expanduser().resolve() if args.output else task / "replay.json"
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
