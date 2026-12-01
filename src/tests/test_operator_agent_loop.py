"""Unit tests for the operator agent loop scripts (bug fixes, reference audit,
enhanced failure explainer, diagnostic & triage subagents, and scheduler)."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "src" / "scripts"


def _load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_mod_{name}", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sample_task(task_dir: Path) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    definition = {
        "name": "SampleOp",
        "description": "Sample test op",
        "inputs": {
            "x": {"description": "input tensor"},
            "axis": {"description": "reduction axis", "type": "scalar"},
        },
        "outputs": {"y": {"description": "output tensor"}},
        "reference": "def run(x, axis=-1):\n    return x.sum(dim=axis)\n",
    }
    (task_dir / "definition.json").write_text(json.dumps(definition), encoding="utf-8")
    workloads = [
        # tiny aligned
        {"uuid": "u-tiny", "inputs": {"x": {"shape": [8], "dtype": "float32"}, "axis": {"type": "scalar", "value": -1}}},
        # empty tensor
        {"uuid": "u-empty", "inputs": {"x": {"shape": [0, 16], "dtype": "float32"}, "axis": {"type": "scalar", "value": -1}}},
        # non-32B tail + float16
        {"uuid": "u-tail", "inputs": {"x": {"shape": [4, 7], "dtype": "float16"}, "axis": {"type": "scalar", "value": -1}}},
        # non-last dim
        {"uuid": "u-nonlast", "inputs": {"x": {"shape": [4, 8, 16], "dtype": "float32"}, "axis": {"type": "scalar", "value": 1}}},
        # medium
        {"uuid": "u-med", "inputs": {"x": {"shape": [128, 64], "dtype": "float32"}, "axis": {"type": "scalar", "value": -1}}},
        # largest (triggers int32_risk and ub_row_risk)
        {"uuid": "u-large", "inputs": {"x": {"shape": [16384, 16384], "dtype": "float32"}, "axis": {"type": "scalar", "value": -1}}},
    ]
    (task_dir / "workload.jsonl").write_text(
        "\n".join(json.dumps(w) for w in workloads) + "\n", encoding="utf-8"
    )


def test_make_task_card_selects_tail_empty_nonlast_and_tiers(tmp_path: Path):
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    mod = _load_script("make_task_card")
    card = task / "task_card"
    mod.make_card(task, card)

    # Verify required_cases.csv actually includes tiny, empty, tail, non_last, medium, largest in tier order
    rows = list(csv.DictReader((card / "required_cases.csv").open(encoding="utf-8")))
    reasons = [r["reason"] for r in rows]
    tiers = [int(r["tier"]) for r in rows]
    assert "tiny" in reasons
    assert "empty" in reasons
    assert "tail" in reasons
    assert "non_last" in reasons
    assert "largest" in reasons
    assert tiers == sorted(tiers)
    assert reasons[0] == "tiny"
    assert reasons[-1] == "largest"

    # Verify boundary_profile.json
    profile = json.loads((card / "boundary_profile.json").read_text(encoding="utf-8"))
    assert profile["has_tail"] is True
    assert profile["has_empty"] is True
    assert profile["has_non_last"] is True
    assert profile["int32_risk"] is True
    assert profile["ub_row_risk"] is True
    assert "float16" in profile["dtypes"] and "float32" in profile["dtypes"]


def test_fast_iter_select_suite_priority_and_gate(tmp_path: Path):
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    fi = _load_script("fast_iter")
    all_w = [json.loads(line) for line in (task / "workload.jsonl").read_text().splitlines() if line.strip()]

    # Explicit --workloads MUST take priority even when suite == 'auto'
    (task / "replay.json").write_text(json.dumps({"failed_uuids": ["u-large"]}), encoding="utf-8")
    selected = fi.select_suite(task, all_w, suite="auto", limit=8, workloads="u-tail")
    assert [w["uuid"] for w in selected] == ["u-tail"]

    # Gate suite follows ascending 4-tier order (tiny first, largest last)
    gate = fi.select_suite(task, all_w, suite="gate", limit=10, workloads="")
    assert gate[0]["uuid"] == "u-tiny"
    assert gate[-1]["uuid"] == "u-large"
    assert "u-tail" in [w["uuid"] for w in gate]
    assert "u-empty" in [w["uuid"] for w in gate]


def test_fast_iter_build_failure_exits_nonzero_and_does_not_copy_stale_so(tmp_path: Path, monkeypatch):
    task = tmp_path / "SampleOp"
    task.mkdir()
    (task / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    staged = task / "fast_build"
    (staged / "build").mkdir(parents=True)
    (staged / "build" / "Makefile").write_text("# dummy\n", encoding="utf-8")
    (staged / "build" / "libkernel.so").write_bytes(b"OLD_STALE_SO")
    (staged / "kernel.so").write_bytes(b"PREVIOUS_SO")

    fi = _load_script("fast_iter")

    class FakeProc:
        returncode = 2
        stdout = "error: undeclared identifier"

    monkeypatch.setattr(fi.subprocess, "run", lambda *a, **kw: FakeProc())
    res = fi.build(task, staged, jobs=2)
    assert res["status"] == "failed"
    assert res["exit_code"] == 2
    assert res["kernel"] is None
    # Stale libkernel.so must NOT overwrite kernel.so on failed build
    assert (staged / "kernel.so").read_bytes() == b"PREVIOUS_SO"


def test_kernel_eval_fault_kernel_attribution_not_environment():
    ke = _load_script("kernel_eval")
    from collections import Counter

    # Candidate fault kernel (e.g. mamba2fwd_0_mix_aic) with 507014 MUST be candidate, not environment
    statuses = Counter({"RUNTIME_ERROR": 2})
    failures = [
        {"workload": "u1", "status": "RUNTIME_ERROR", "message": "507014 aicore timeout"},
        {"workload": "u2", "status": "RUNTIME_ERROR", "message": "507014 aicore timeout"},
    ]
    stderr = "fault kernel_name=mamba2fwd_0_mix_aic 507014 aicore timeout"
    origins, attr, _ = ke.classify_failure_origins(statuses, failures, stderr, passed=0)
    assert attr == "candidate"
    assert origins == {"candidate": 2}
    assert failures[0]["fault_kernel"] == "mamba2fwd_0_mix_aic"

    # aclnnInplaceUniform without candidate fault kernel -> reference
    failures2 = [{"workload": "u1", "status": "RUNTIME_ERROR", "message": "aclnnInplaceUniform failed"}]
    origins2, attr2, _ = ke.classify_failure_origins(Counter({"RUNTIME_ERROR": 1}), failures2, "aclnnInplaceUniform", 0)
    assert attr2 == "reference"


def test_review_solution_accumulates_coverage_and_static_warnings(tmp_path: Path):
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    (task / "op_host").mkdir()
    (task / "op_kernel").mkdir()
    kernel_src = (
        "void kern() {\n"
        "  for (int i = 0; i < 10; ++i) { auto ev = FetchEventID<HardEvent::MTE2_V>(); }\n"
        "  DataCopy(dst, src, len);\n"
        "}\n"
    )
    (task / "op_kernel" / "sample.cpp").write_text(kernel_src, encoding="utf-8")
    sol = {"sources": [{"path": "op_kernel/sample.cpp", "content": kernel_src}]}
    (task / "solution.json").write_text(json.dumps(sol), encoding="utf-8")

    rs = _load_script("review_solution")
    cid = rs.sha256_prefix(task / "solution.json")

    # Simulate multi-batch local smoke runs in feedback.jsonl covering all required cases,
    # while fast_eval/result.json only holds the last 1-case run
    req_uuids = [r["uuid"] for r in csv.DictReader((task / "task_card" / "required_cases.csv").open())]
    (task / "fast_eval").mkdir()
    (task / "fast_eval" / "result.json").write_text(
        json.dumps({"status": "passed", "tested_uuids": [req_uuids[-1]]}), encoding="utf-8"
    )
    (task / "feedback.jsonl").write_text(
        json.dumps({
            "kind": "local_smoke",
            "candidate_id": cid,
            "status": "passed",
            "metrics": {"tested_uuids": req_uuids[:-1]},
        }) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(task)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0
    report = json.loads((task / "review.json").read_text(encoding="utf-8"))
    assert report["missing_required"] == []
    # Static warnings should flag EventID leak, missing DataCopyPad for tail, and missing int64_t
    joined = "\n".join(report["warnings"])
    assert "FetchEventID" in joined or "EventID" in joined
    assert "DataCopyPad" in joined
    assert "int64_t" in joined


def test_explain_failure_pass_vs_fail_diff_and_candidate_kernel(tmp_path: Path):
    out = tmp_path / "run1"
    task = out / "workspace"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    (out / "run.json").write_text(
        json.dumps({"task": "SampleOp", "agent_exit": 124, "agent_duration_s": 10800, "build_gate": 0, "full_exit": 1}),
        encoding="utf-8",
    )
    (task / "notes.md").write_text("some progress notes\n", encoding="utf-8")
    # Put a stale compiler error in fast-build.log to verify it does NOT hijack numerical classification into E0_build
    (task / "fast_build").mkdir(parents=True, exist_ok=True)
    (task / "fast_build" / "fast-build.log").write_text("/tmp/old.cpp:12:3: error: stale error\n", encoding="utf-8")
    (task / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 5/6 passed (complete)",
            "attribution": "candidate",
            "metrics": {
                "operator_passed": False,
                "statuses": {"PASSED": 5, "INCORRECT_NUMERICAL": 1},
                "tested_uuids": ["u-tiny", "u-empty", "u-tail", "u-nonlast", "u-med", "u-large"],
            },
            "failures": [{
                "workload": "u-tail",
                "status": "INCORRECT_NUMERICAL",
                "max_absolute_error": 0.25,
                "max_relative_error": 0.1,
            }],
        }) + "\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "explain_failure.py"), "--task", str(task), "--no-notes"],
        capture_output=True, text=True, check=True,
    )
    ev = json.loads((task / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev["class"] == "E3_numerical"
    assert ev["evidence"]["agent_exit"] == 124
    patterns = "\n".join(ev["pass_vs_fail_diff"]["patterns"])
    assert "float16" in patterns
    assert "non-32B tail" in patterns


def test_triage_agent_done_on_pass_and_timeout_branches(tmp_path: Path):
    # Case 1: operator_passed=True MUST return decision='done' even if agent.log had an earlier 429
    out1 = tmp_path / "run_pass"
    ws1 = out1 / "workspace"
    ws1.mkdir(parents=True)
    (out1 / "run.json").write_text(json.dumps({"agent_exit": 0, "agent_duration_s": 500, "build_gate": 0, "full_exit": 0}))
    (out1 / "agent.log").write_text("transient 429 rate_limit earlier\ncompleted ok\n")
    (ws1 / "solution.json").write_text("{}")
    (ws1 / "final-feedback.jsonl").write_text(
        json.dumps({"metrics": {"operator_passed": True, "passed_workloads": 10, "workload_pass_rate": 1.0}}) + "\n"
    )
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "triage_agent.py"), "--task", str(ws1)], check=True)
    t1 = json.loads((ws1 / "triage.json").read_text())
    assert t1["decision"] == "done"
    assert t1["resume_recommended"] is False

    # Case 2: timeout (124) with progress -> resume with extra_budget_s
    out2 = tmp_path / "run_timeout_prog"
    ws2 = out2 / "workspace"
    ws2.mkdir(parents=True)
    (out2 / "run.json").write_text(json.dumps({"agent_exit": 124, "agent_duration_s": 10800, "build_gate": 0, "full_exit": 1}))
    (ws2 / "solution.json").write_text("{}")
    (ws2 / "final-feedback.jsonl").write_text(
        json.dumps({
            "attribution": "candidate",
            "metrics": {
                "operator_passed": False,
                "passed_workloads": 45,
                "total_workloads": 50,
                "workload_pass_rate": 0.9,
                "statuses": {"PASSED": 45, "INCORRECT_NUMERICAL": 5},
            },
        }) + "\n"
    )
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "triage_agent.py"), "--task", str(ws2)], check=True)
    t2 = json.loads((ws2 / "triage.json").read_text())
    assert t2["decision"] == "resume"
    assert t2["resume_recommended"] is True
    assert t2["extra_budget_s"] == 3600

    # Case 3: timeout (124) with ZERO progress -> stop
    out3 = tmp_path / "run_timeout_spin"
    ws3 = out3 / "workspace"
    ws3.mkdir(parents=True)
    (out3 / "run.json").write_text(json.dumps({"agent_exit": 124, "agent_duration_s": 10800, "build_gate": 0, "full_exit": 2}))
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "triage_agent.py"), "--task", str(ws3)], check=True)
    t3 = json.loads((ws3 / "triage.json").read_text())
    assert t3["decision"] == "stop"
    assert t3["resume_recommended"] is False

    # Case 4: reference_audit all_failed -> stop
    out4 = tmp_path / "run_ref_bad"
    ws4 = out4 / "workspace"
    (ws4 / "task_card").mkdir(parents=True)
    (out4 / "run.json").write_text(json.dumps({"agent_exit": 0, "full_exit": 5}))
    (ws4 / "task_card" / "reference_audit.json").write_text(json.dumps({"overall_status": "all_failed"}))
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "triage_agent.py"), "--task", str(ws4)], check=True)
    t4 = json.loads((ws4 / "triage.json").read_text())
    assert t4["decision"] == "stop"


def test_diagnose_agent_cli_no_dsh_and_readonly_guard(tmp_path: Path):
    out = tmp_path / "run_diag"
    ws = out / "workspace"
    _make_sample_task(ws)
    _load_script("make_task_card").make_card(ws, ws / "task_card")
    (ws / "op_kernel").mkdir()
    (ws / "op_kernel" / "k.cpp").write_text("int x = 1;\n", encoding="utf-8")
    (ws / "solution.json").write_text(json.dumps({"sources": [{"path": "op_kernel/k.cpp", "content": "int x = 1;\n"}]}))
    (ws / "fast_bootstrap.log").write_text("/tmp/op_kernel/k.cpp:1:5: error: expected ';'\n", encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"task": "SampleOp", "agent_exit": 0, "build_gate": 1, "full_exit": 4}))

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "diagnose_agent.py"), "--task", str(ws), "--no-dsh", "--no-notes"],
        capture_output=True, text=True, check=True,
    )
    diag = json.loads((ws / "analysis" / "diagnosis.json").read_text(encoding="utf-8"))
    assert diag["fault_stage"] == "build"
    assert (ws / "analysis" / "diagnosis.md").is_file()
    assert (ws / "analysis" / "plan.json").is_file()

    # Verify read-only guard reverts accidental modifications
    da = _load_script("diagnose_agent")
    snap = da._snapshot_protected(ws)
    (ws / "op_kernel" / "k.cpp").write_text("CORRUPTED\n", encoding="utf-8")
    reverted = da._enforce_readonly(ws, snap)
    assert "op_kernel/k.cpp" in reverted
    assert (ws / "op_kernel" / "k.cpp").read_text(encoding="utf-8") == "int x = 1;\n"


def test_scheduler_followup_transitions(tmp_path: Path):
    sched = _load_script("schedule_operator_runs")
    st = sched.TaskState(level="level3", name="BatchMatmul", out_dir=tmp_path / "bm", attempts=1, total_budget_used=10800)

    # resume within budget & max_resumes
    action, nxt = sched.decide_followup(
        st, {"decision": "resume", "extra_budget_s": 3600}, card=0,
        max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
    )
    assert action == "requeue" and nxt is not None
    assert nxt.resume is True and nxt.eval_only is False and nxt.next_budget_s == 3600

    # retry_clean_card with valid solution -> eval_only on another card, card 0 blacklisted
    st2 = sched.TaskState(level="level1", name="Embedding", out_dir=tmp_path / "emb", attempts=1, total_budget_used=3000)
    action2, nxt2 = sched.decide_followup(
        st2,
        {"decision": "retry_clean_card", "evidence": {"solution": True, "build_gate": 0, "full_exit": 1}},
        card=2, max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
    )
    assert action2 == "requeue" and nxt2 is not None
    assert 2 in nxt2.bad_cards
    assert nxt2.eval_only is True

    # exceeding max_resumes stops
    st3 = sched.TaskState(level="level3", name="X", out_dir=tmp_path / "x", attempts=3, total_budget_used=10800)
    action3, _ = sched.decide_followup(
        st3, {"decision": "resume", "extra_budget_s": 3600}, card=0,
        max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
    )
    assert action3 == "stop"


def test_reference_audit_skips_gracefully_without_npu_kernelbench(tmp_path: Path):
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "reference_audit.py"),
            "--task", str(task), "--device", "0", "--limit", "2",
            "--kernelbench-root", str(tmp_path / "nonexistent_kb"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0
    report = json.loads((task / "task_card" / "reference_audit.json").read_text(encoding="utf-8"))
    assert report["overall_status"] == "skipped"
    assert (task / "task_card" / "reference_audit.md").is_file()


def test_run_operator_agent_shell_syntax():
    proc = subprocess.run(["bash", "-n", str(SCRIPTS_DIR / "run_operator_agent.sh")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_run_operator_agent_resume_preserves_workspace_and_writes_run_json_before_triage(tmp_path: Path):
    """End-to-end smoke of run_operator_agent.sh --eval-only on a workspace with no solution:
    verifies --resume preserves existing notes/files, run.json is populated with triage_decision,
    and triage/diagnosis run even without final-feedback.jsonl."""
    task_dir = tmp_path / "SampleOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out"
    ws = out_dir / "workspace"
    _make_sample_task(ws)
    (ws / "notes.md").write_text("existing progress note that must survive --resume\n", encoding="utf-8")

    env = os.environ.copy()
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-resume-1",
            "--eval-only", "--skip-ref-audit", "--no-diagnose-agent", "--no-triage-agent",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    # Existing notes must NOT have been wiped by rm -rf
    assert "existing progress note that must survive --resume" in (ws / "notes.md").read_text(encoding="utf-8")
    # run.json, triage.json, and diagnosis.json must all exist even when solution.json was missing
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    triage = json.loads((ws / "triage.json").read_text(encoding="utf-8"))
    diag = json.loads((ws / "analysis" / "diagnosis.json").read_text(encoding="utf-8"))
    assert run_meta["resume"] is True
    assert run_meta["eval_only"] is True
    assert run_meta["full_exit"] == 2
    assert run_meta["triage_decision"] == triage["decision"] == "stop"
    assert triage["evidence"]["full_exit"] == 2
    assert diag["fault_stage"] == "process"


def test_run_operator_agent_early_stop_on_reference_audit_all_failed(tmp_path: Path):
    """If task_card/reference_audit.json already marks overall_status=all_failed, runner stops early."""
    task_dir = tmp_path / "BrokenRefOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_ref"
    ws = out_dir / "workspace"
    _make_sample_task(ws)
    _load_script("make_task_card").make_card(ws, ws / "task_card")
    (ws / "task_card" / "reference_audit.json").write_text(
        json.dumps({"overall_status": "all_failed", "audited": 2, "ok_count": 0, "flagged_uuids": ["u-tiny", "u-large"]}),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-ref-stop",
            "--resume",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["reference_audit"] == "all_failed"
    assert run_meta["full_exit"] == 5
    assert run_meta["triage_decision"] == "stop"
    assert run_meta["agent_attempts"] == 0

