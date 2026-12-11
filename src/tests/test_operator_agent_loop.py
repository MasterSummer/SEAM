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

    monkeypatch.setattr(fi, "run_with_pg_timeout", lambda *a, **kw: (2, "error: undeclared identifier", "", False))
    res = fi.build(task, staged, jobs=2)
    assert res["status"] == "failed"
    assert res["exit_code"] == 2
    assert res["kernel"] is None
    # Stale kernel.so must be unlinked so a failed build can never silently execute an older binary
    assert not (staged / "kernel.so").exists()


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
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "auto_kb.sqlite")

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
    # Auto-built KB index must exist at SEAM_ASCENDC_KB
    assert (tmp_path / "auto_kb.sqlite").is_file()


def test_run_operator_agent_early_stop_on_reference_audit_all_failed(tmp_path: Path):
    """With --strict-ref-audit, if reference_audit.json marks overall_status=all_failed, runner stops early."""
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
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "auto_kb_ref.sqlite")

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-ref-stop",
            "--resume",
            "--strict-ref-audit",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["reference_audit"] == "all_failed"
    assert run_meta["full_exit"] == 5
    assert run_meta["triage_decision"] == "stop"
    assert run_meta["agent_attempts"] == 0


def test_fast_probe_summarize_tensor_error_bad_dims_and_pattern():
    torch = pytest.importorskip("torch")
    fp = _load_script("fast_probe")

    # Case 1: tail-only zeroed columns [16..19] across all 4 rows
    ref = torch.ones((4, 20), dtype=torch.float32) * 2.0
    cand = ref.clone()
    cand[:, 16:] = 0.0
    details = fp.summarize_tensor_error([cand], [ref], atol=1e-4, rtol=1e-4)
    assert len(details) == 1
    d0 = details[0]
    assert d0["mismatch_count"] == 16
    assert d0["error_pattern"]["cand_all_zero_at_bad"] is True
    assert d0["error_pattern"]["p50_abs"] == 0.0
    bad_dims = {b["dim"]: b for b in d0["bad_dims"]}
    assert bad_dims[0]["all_bad"] is True
    assert bad_dims[1]["tail_only"] is True
    assert bad_dims[1]["min_idx"] == 16 and bad_dims[1]["max_idx"] == 19

    # Case 2: single row (row 2) all NaN
    cand2 = ref.clone()
    cand2[2, :] = float("nan")
    details2 = fp.summarize_tensor_error([cand2], [ref], atol=1e-4, rtol=1e-4)
    d2 = details2[0]
    assert d2["error_pattern"]["cand_all_nan_at_bad"] is True
    bad_dims2 = {b["dim"]: b for b in d2["bad_dims"]}
    assert bad_dims2[0]["bad_count"] == 1
    assert bad_dims2[0]["sample_indices"] == [2]


def test_fast_iter_auto_isolate_and_plog_env(tmp_path: Path, monkeypatch):
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    (task / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    staged = task / "fast_build"
    (staged / "sources").mkdir(parents=True)
    (staged / "kernel.so").write_bytes(b"FAKE")

    # Pre-create an earlier plog dir for another UUID and ensure sync_eval_dir preserves it
    prev_plog = task / "fast_eval" / "plog" / "u-prev"
    prev_plog.mkdir(parents=True)
    (prev_plog / "plog-old.log").write_text("keep me\n", encoding="utf-8")

    fi = _load_script("fast_iter")
    calls = []

    def fake_pg_run(cmd, cwd=None, env=None, timeout=60):
        calls.append({"cmd": cmd, "env": dict(env or {})})
        if len(calls) == 1:
            # Batch run: u-tiny passes, u-empty hits RUNTIME_ERROR
            out = "\n".join([
                json.dumps({"workload": "u-tiny", "status": "PASSED", "stage": "candidate"}),
                json.dumps({"workload": "u-empty", "status": "RUNTIME_ERROR", "stage": "candidate", "error": "507015"}),
            ]) + "\n"
            return 0, out, "stderr batch", False
        # Auto-isolate single-case repro for u-empty
        out = json.dumps({"workload": "u-empty", "status": "RUNTIME_ERROR", "stage": "candidate", "error": "507015 isolated"}) + "\n"
        return 0, out, "stderr isolated", False

    monkeypatch.setattr(fi, "_run_with_pg_timeout", fake_pg_run)
    res = fi.run(task, staged, limit=2, workloads="", device=3, timeout=60, suite="first", isolate=False, auto_isolate=True)
    assert len(calls) == 2
    # Earlier UUID's plog must survive sync_eval_dir!
    assert (prev_plog / "plog-old.log").is_file()
    # Batch call must set isolated batch plog path & level 3
    assert calls[0]["env"]["ASCEND_GLOBAL_LOG_LEVEL"] == "3"
    assert calls[0]["env"]["ASCEND_PROCESS_LOG_PATH"].endswith("/plog/batch")
    # Auto-isolate call must set blocking mode & dedicated UUID plog path
    assert calls[1]["env"]["ASCEND_LAUNCH_BLOCKING"] == "1"
    assert calls[1]["env"]["ASCEND_PROCESS_LOG_PATH"].endswith("/plog/u-empty")
    assert res["isolated_repro"]["uuid"] == "u-empty"
    assert res["isolated_repro"]["plog_dir"].endswith("/plog/u-empty")

    # Numerical-only failure must NOT trigger auto-isolate
    calls.clear()

    def fake_num_run(cmd, cwd=None, env=None, timeout=60):
        calls.append({"cmd": cmd, "env": dict(env or {})})
        out = json.dumps({"workload": "u-tiny", "status": "INCORRECT_NUMERICAL", "stage": "candidate", "max_abs": 0.1}) + "\n"
        return 0, out, "", False

    monkeypatch.setattr(fi, "_run_with_pg_timeout", fake_num_run)
    res_num = fi.run(task, staged, limit=1, workloads="u-tiny", device=3, timeout=60, suite="first", isolate=False, auto_isolate=True)
    assert len(calls) == 1
    assert res_num["isolated_repro"] is None


def test_run_sanitizer_parser_and_graceful_unavailable(tmp_path: Path, monkeypatch):
    rs = _load_script("run_sanitizer")
    sample_output = (
        "====== ERROR: illegal write of size 16 bytes in UB at 0x100040\n"
        "======     at op_kernel/sample.cpp:142 in sample_kernel\n"
        "======     out of bounds of UB buffer size 16384\n"
        "====== ERROR: unaligned GM access in DataCopy\n"
        "======     at op_kernel/sample.cpp:155\n"
        "====== ERROR SUMMARY: 2 errors\n"
    )
    parsed = rs.parse_sanitizer_output(sample_output, "memcheck")
    assert parsed["error_count"] == 2
    assert "op_kernel/sample.cpp:142" in parsed["file_lines"]
    assert "UB" in parsed["mem_spaces"]
    assert "illegal write" in parsed["first_error"].lower()

    # Graceful unavailable behavior when mssanitizer binary is not present
    monkeypatch.setattr(rs, "find_mssanitizer", lambda: (None, None))
    task = tmp_path / "SampleOp"
    _make_sample_task(task)
    res = rs.run_sanitizer(task, "u-tiny", tool="memcheck", device=0)
    assert res["available"] is False
    assert res["status"] == "unavailable"


def test_explain_failure_plog_parsing_and_sanitizer_tool_selection(tmp_path: Path):
    out = tmp_path / "run_plog"
    task = out / "workspace"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    (out / "run.json").write_text(json.dumps({"task": "SampleOp", "agent_exit": 0, "build_gate": 0, "full_exit": 1}))

    # Create isolated plog for u-large with MTE2 UB out of bounds + 507015
    plog_dir = task / "fast_eval" / "plog" / "u-large"
    plog_dir.mkdir(parents=True)
    (plog_dir / "plog-999.log").write_text(
        "[ERROR] RUNTIME(999): fault kernel_name=sample_op_0_mix_aiv MTE2 UB out of bounds error code 507015\n",
        encoding="utf-8",
    )
    (task / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 5/6 passed (complete)",
            "attribution": "environment",
            "metrics": {"operator_passed": False, "statuses": {"PASSED": 5, "RUNTIME_ERROR": 1}},
            "failures": [{"workload": "u-large", "status": "RUNTIME_ERROR", "message": "507015 aicore exception"}],
        }) + "\n",
        encoding="utf-8",
    )

    ef = _load_script("explain_failure")
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "explain_failure.py"), "--task", str(task), "--no-notes"],
        capture_output=True, text=True, check=True,
    )
    ev = json.loads((task / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    # Candidate fault kernel from plog MUST override 'environment' -> E1_runtime!
    assert ev["class"] == "E1_runtime"
    rt = ev["runtime_info"]
    assert rt["fault_kernel"] == "sample_op_0_mix_aiv"
    assert "MTE2" in rt["hw_units"]
    assert "UB out of bounds" in rt["exception_reasons"]
    assert "507015" in rt["ascend_code_meanings"]
    assert ef.choose_sanitizer_tool(rt, {"status": "RUNTIME_ERROR"}) == "memcheck"
    assert ef.choose_sanitizer_tool({"ascend_codes": ["507014"], "exception_reasons": []}, {"status": "TIMEOUT"}) == "synccheck"


def test_explain_failure_promotes_ambiguous_env_to_candidate_runtime_on_probe(tmp_path: Path, monkeypatch):
    """When full attributed generic 507014 to 'environment', isolated --probe failing in candidate
    stage MUST promote class to E1_runtime so tiny bisection & mssanitizer run."""
    out = tmp_path / "run_promo"
    task = out / "workspace"
    _make_sample_task(task)
    _load_script("make_task_card").make_card(task, task / "task_card")
    (out / "run.json").write_text(json.dumps({"task": "SampleOp", "agent_exit": 0, "build_gate": 0, "full_exit": 1}))
    (task / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 5/6 passed (complete)",
            "attribution": "environment",
            "metrics": {"operator_passed": False, "statuses": {"PASSED": 5, "TIMEOUT": 1}},
            "failures": [{"workload": "u-large", "status": "TIMEOUT", "message": "507014 aicore timeout"}],
        }) + "\n",
        encoding="utf-8",
    )

    ef = _load_script("explain_failure")
    probed_uuids = []
    sanitized = []

    def fake_probe(t, uid, dev, timeout=120):
        probed_uuids.append(uid)
        if uid == "u-large":
            return {"uuid": uid, "status": "TIMEOUT", "stage": "candidate", "candidate_error": "507014"}
        return {"uuid": uid, "status": "PASSED", "stage": "candidate"}

    def fake_san(task, uuid, tool, device, out_dir, timeout=180):
        sanitized.append((uuid, tool))
        return {"available": True, "status": "errors_found", "tool": tool, "uuid": uuid, "error_count": 1,
                "first_error": "unmatched WaitFlag", "file_lines": ["op_kernel/k.cpp:88"], "mem_spaces": [], "summary_lines": []}

    monkeypatch.setattr(ef, "probe_one", fake_probe)
    monkeypatch.setattr(ef, "run_conditional_sanitizer", fake_san)
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(task), "--probe", "--sanitize", "--no-notes"])
    assert ef.main() == 0

    ev = json.loads((task / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev["class"] == "E1_runtime"
    assert probed_uuids == ["u-large", "u-tiny"]
    assert ev["tiny_bisection"]["interpretation"] == "tiny_passed_so_large_shape_or_branch_issue"
    assert sanitized == [("u-large", "synccheck")]
    card_md = (task / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    assert "Sanitizer Report (mssanitizer)" in card_md
    assert "op_kernel/k.cpp:88" in card_md


def test_build_and_query_ascendc_kb_headers_cards_and_extra_docs(tmp_path: Path):
    build_mod = _load_script("build_ascendc_kb")
    query_mod = _load_script("query_kb")

    # Create mock CANN 8.3.RC1 toolkit layout (tools/tikcpp/tikcfw + include/tiling)
    cann_root = tmp_path / "cann"
    hdr_dir = cann_root / "tools" / "tikcpp" / "tikcfw"
    hdr_dir.mkdir(parents=True)
    tiling_dir = cann_root / "include" / "tiling"
    tiling_dir.mkdir(parents=True)
    (cann_root / "version.cfg").write_text("CANN_VERSION=8.3.RC1\n", encoding="utf-8")
    (tiling_dir / "platform_ascendc.h").write_text(
        "class PlatformAscendC {\n"
        "public:\n"
        "    uint32_t GetCoreNumAiv() const;\n"
        "};\n",
        encoding="utf-8",
    )
    (hdr_dir / "kernel_struct_data_copy.h").write_text(
        "#ifndef KERNEL_STRUCT_DATA_COPY_H\n"
        "#define KERNEL_STRUCT_DATA_COPY_H\n"
        "// Byte-granular pad parameters in CANN 8.3.RC1\n"
        "template <typename T>\n"
        "struct DataCopyPadExtParams {\n"
        "    bool isPad = false;\n"
        "    uint8_t leftPadding = 0;\n"
        "    uint8_t rightPadding = 0;\n"
        "    T paddingValue = 0;\n"
        "};\n"
        "enum class HardEvent {\n"
        "    MTE2_V = 0,\n"
        "    V_MTE3 = 1,\n"
        "};\n"
        "#define GET_TILING_DATA(tiling_data, tiling_arg) \\\n"
        "    InitTilingData(tiling_data, tiling_arg)\n"
        "template <typename T>\n"
        "__aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& copyParams, const DataCopyPadExtParams<T>& padParams) {\n"
        "    return;\n"
        "}\n"
        "#endif\n",
        encoding="utf-8",
    )

    # Create mock extra official markdown doc
    extra_dir = tmp_path / "official_docs"
    extra_dir.mkdir()
    (extra_dir / "hf32_guide.md").write_text(
        "# Official Matmul HF32 Guide\n\n"
        "## Disabling HF32 for FP32 Matmul\n\n"
        "Call `SetHF32(false, 0)` on Ascend 910B to avoid 10-bit mantissa truncation on large K.\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "kb.sqlite"
    manifest = build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        cann_include=cann_root,
        extra_docs=[extra_dir],
        include_skills=True,
    )
    assert manifest["cann_version"] == "8.3.RC1"
    assert manifest["header_files"] == 2
    assert manifest["symbol_count"] >= 5
    assert manifest["doc_chunk_count"] >= 10
    assert manifest["extra_doc_files"] == 1
    assert query_mod.query_symbol(db_path, "PlatformAscendC")["results"][0]["kind"] == "class"

    # 1. Exact symbol lookup (with namespace prefix stripping)
    sym_res = query_mod.query_symbol(db_path, "AscendC::DataCopyPadExtParams")
    assert sym_res["db_ready"] is True
    assert sym_res["results"][0]["name"] == "DataCopyPadExtParams"
    assert sym_res["results"][0]["kind"] == "struct"
    assert "rightPadding" in sym_res["results"][0]["signature"]
    assert sym_res["results"][0]["cann_version"] == "8.3.RC1"

    # Macro & enum extracted, include guard skipped
    mac_res = query_mod.query_symbol(db_path, "GET_TILING_DATA")
    assert mac_res["results"][0]["kind"] == "macro"
    guard_res = query_mod.query_symbol(db_path, "KERNEL_STRUCT_DATA_COPY_H")
    assert all(r["name"] != "KERNEL_STRUCT_DATA_COPY_H" for r in guard_res["results"])

    # 2. Error code lookup
    err_res = query_mod.query_error(db_path, "507015 UB out of bounds")
    assert err_res["results"]
    assert "507015" in err_res["results"][0]["error_codes"]

    # 3. Keyword search hits both T0/T1 cards and extra official doc
    sea_res = query_mod.query_search(db_path, "SetHF32 FP32 Matmul 10-bit")
    assert sea_res["docs"]
    assert any("SetHF32" in d["body"] for d in sea_res["docs"])

    # 4. Graceful fallback when kb.sqlite does not exist yet
    fb = query_mod.query_error(tmp_path / "missing.sqlite", "507014")
    assert fb["db_ready"] is False
    assert fb["results"]


def test_explain_failure_auto_attaches_kb_hints_for_build_and_runtime(tmp_path: Path, monkeypatch):
    build_mod = _load_script("build_ascendc_kb")
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "dc.h").write_text(
        "struct DataCopyExtParams {\n"
        "    uint16_t blockCount;\n"
        "    uint32_t blockLen;\n"
        "};\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "kb.sqlite"
    build_mod.build_kb(output_db=db_path, cann_include=inc, include_skills=False)
    monkeypatch.setenv("SEAM_ASCENDC_KB", str(db_path))

    # E0_build auto-attaches exact struct definition for DataCopyExtParams
    out = tmp_path / "run_kb_build"
    ws = out / "workspace"
    _make_sample_task(ws)
    _load_script("make_task_card").make_card(ws, ws / "task_card")
    assert (ws / "task_card" / "kb_hints.md").is_file()
    (ws / "fast_bootstrap.log").write_text(
        "/tmp/op_kernel/sample.cpp:22:9: error: 'struct DataCopyExtParams' has no member named 'blockCnt'\n",
        encoding="utf-8",
    )
    (out / "run.json").write_text(json.dumps({"task": "SampleOp", "agent_exit": 0, "build_gate": 1, "full_exit": 4}))

    env = os.environ.copy()
    env["SEAM_ASCENDC_KB"] = str(db_path)
    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "explain_failure.py"), "--task", str(ws), "--no-notes"],
        env=env, capture_output=True, text=True, check=True,
    )
    ev = json.loads((ws / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev["class"] == "E0_build"
    assert ev["kb_hints"]["symbols"]
    assert ev["kb_hints"]["symbols"][0]["name"] == "DataCopyExtParams"
    assert "blockCount" in (ws / "analysis" / "failure-card.md").read_text(encoding="utf-8")


def test_raw_docs_auto_index_md_rst_and_sync_pruning(tmp_path: Path):
    build_mod = _load_script("build_ascendc_kb")
    query_mod = _load_script("query_kb")
    sync_mod = _load_script("sync_ascendc_docs")

    # 1. Verify strict doc-only pruning removes .cpp/.py/.git and unrelated skills
    repo_copy = tmp_path / "agent-skills"
    (repo_copy / ".git").mkdir(parents=True)
    (repo_copy / ".git" / "config").write_text("x", encoding="utf-8")
    (repo_copy / "skills" / "ascendc-operator-design").mkdir(parents=True)
    (repo_copy / "skills" / "ascendc-operator-design" / "SKILL.md").write_text("# AscendC Design\n", encoding="utf-8")
    (repo_copy / "skills" / "ascendc-operator-design" / "leak.cpp").write_text("void secret(){}", encoding="utf-8")
    (repo_copy / "skills" / "ascendc-operator-design" / "helper.py").write_text("print(1)", encoding="utf-8")
    (repo_copy / "skills" / "mindspeed-unrelated").mkdir(parents=True)
    (repo_copy / "skills" / "mindspeed-unrelated" / "SKILL.md").write_text("# Unrelated\n", encoding="utf-8")

    stats = sync_mod.prune_non_doc_files(repo_copy, ("ascendc", "catlass"))
    assert stats["kept_docs"] == 1
    assert stats["removed_non_docs"] == 2
    assert not (repo_copy / ".git").exists()
    assert not (repo_copy / "skills" / "mindspeed-unrelated").exists()
    assert not (repo_copy / "skills" / "ascendc-operator-design" / "leak.cpp").exists()
    assert (repo_copy / "skills" / "ascendc-operator-design" / "SKILL.md").is_file()

    # 2. Verify raw_docs/ auto-indexing of both .md and Sphinx .rst files with abs_path preserved
    raw_dir = tmp_path / "raw_docs"
    (raw_dir / "ascendc-api-adv" / "docs").mkdir(parents=True)
    (raw_dir / "README.md").write_text("# Dir README (should be skipped)\n", encoding="utf-8")
    md_doc = raw_dir / "ascendc-api-adv" / "docs" / "matmul_api.md"
    md_doc.write_text(
        "# Matmul High-Level API Reference\n\n"
        "## SetHF32Mode Specification\n\n"
        "Use `SetHF32Mode` to toggle 11-bit mantissa HF32 rounding in L0A/L0B.\n",
        encoding="utf-8",
    )
    rst_doc = raw_dir / "official_rst_guide.rst"
    rst_doc.write_text(
        "Ascend C Tiling Guide\n"
        "=====================\n\n"
        "Tail Core Balancing\n"
        "-------------------\n\n"
        "Distribute remainder tiles across formerNum cores for balanced Atlas A2 throughput.\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "kb_raw.sqlite"
    manifest = build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=raw_dir,
        cann_include=None,
    )
    assert manifest["raw_doc_files"] == 2

    res_md = query_mod.query_search(db_path, "SetHF32Mode 11-bit L0A", tier="official_doc")
    assert res_md["docs"]
    assert res_md["docs"][0]["abs_path"] == str(md_doc.resolve())

    res_rst = query_mod.query_search(db_path, "formerNum Atlas A2 Tail Core", tier="official_doc")
    assert res_rst["docs"]
    assert res_rst["docs"][0]["abs_path"] == str(rst_doc.resolve())

    # 3. Verify dry-run CLI succeeds cleanly across --group all / docs / ops
    examples_dir = tmp_path / "raw_examples"
    for grp, expected_count in [("all", 14), ("docs", 8), ("ops", 6)]:
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPTS_DIR / "sync_ascendc_docs.py"),
                "--dry-run", "--group", grp,
                "--raw-dir", str(raw_dir),
                "--examples-dir", str(examples_dir),
            ],
            capture_output=True, text=True, check=True,
        )
        dry = json.loads(proc.stdout)
        assert len(dry["sources"]) == expected_count
        assert all(s["status"] == "dry_run" for s in dry["sources"])


def test_raw_examples_indexing_query_and_code_pruning(tmp_path: Path):
    build_mod = _load_script("build_ascendc_kb")
    query_mod = _load_script("query_kb")
    sync_mod = _load_script("sync_ascendc_docs")

    # 1. Verify code_and_docs pruning keeps source/docs/CMakeLists and strips .git, binaries, and oversized files
    ops_repo = tmp_path / "ops_repo"
    (ops_repo / ".git").mkdir(parents=True)
    (ops_repo / ".git" / "HEAD").write_text("ref: refs/heads/master\n", encoding="utf-8")
    (ops_repo / "grouped_matmul" / "op_kernel").mkdir(parents=True)
    (ops_repo / "grouped_matmul" / "op_kernel" / "grouped_matmul.cpp").write_text(
        "// Ascend C kernel\n__aicore__ void kernel() { DataCopyPad(a, b, p, pad); }\n",
        encoding="utf-8",
    )
    (ops_repo / "grouped_matmul" / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n", encoding="utf-8")
    (ops_repo / "grouped_matmul" / "README.md").write_text("# GroupedMatmul\n", encoding="utf-8")
    (ops_repo / "grouped_matmul" / "artifact.so").write_bytes(b"\x7fELF" + b"\x00" * 64)
    (ops_repo / "grouped_matmul" / "huge.cpp").write_text("x" * 2048, encoding="utf-8")

    pstats = sync_mod.prune_files(ops_repo, mode="code_and_docs", max_file_bytes=1024)
    assert pstats["kept_files"] == 3
    assert pstats["removed_files"] == 2
    assert not (ops_repo / ".git").exists()
    assert not (ops_repo / "grouped_matmul" / "artifact.so").exists()
    assert not (ops_repo / "grouped_matmul" / "huge.cpp").exists()
    assert (ops_repo / "grouped_matmul" / "op_kernel" / "grouped_matmul.cpp").is_file()
    assert (ops_repo / "grouped_matmul" / "CMakeLists.txt").is_file()

    # 2. Build KB with raw_examples/ and verify examples table isolation & querying
    raw_examples = tmp_path / "raw_examples"
    raw_examples.mkdir(parents=True)
    (raw_examples / "README.md").write_text("# Raw examples dir README (should be skipped)\n", encoding="utf-8")
    gm_kernel = raw_examples / "ops-math" / "grouped_matmul" / "op_kernel" / "grouped_matmul.cpp"
    gm_tiling = raw_examples / "ops-math" / "grouped_matmul" / "op_host" / "grouped_matmul_tiling.cpp"
    gm_readme = raw_examples / "ops-math" / "grouped_matmul" / "README.md"
    add_sample = raw_examples / "cann-samples" / "operator" / "ascendc" / "add_custom" / "add_custom.cpp"
    for p in (gm_kernel, gm_tiling, gm_readme, add_sample):
        p.parent.mkdir(parents=True, exist_ok=True)

    gm_kernel.write_text(
        "// Copyright (c) Huawei\n"
        "#include \"kernel_operator.h\"\n"
        "using namespace AscendC;\n"
        "class KernelGroupedMatmul {\n"
        "public:\n"
        "  __aicore__ inline void Process() {\n"
        "    DataCopyPad(ubLocal, gmSrc, copyParams, padParams);\n"
        "    SetFlag<HardEvent::MTE2_V>(0);\n"
        "    WaitFlag<HardEvent::MTE2_V>(0);\n"
        "    Matmul<aType, bType, cType, biasType> mm;\n"
        "  }\n"
        "};\n",
        encoding="utf-8",
    )
    gm_tiling.write_text(
        "#include \"register/op_def_registry.h\"\n"
        "ge::graphStatus TilingGroupedMatmul(gert::TilingContext* context) {\n"
        "  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());\n"
        "  return ge::GRAPH_SUCCESS;\n"
        "}\n",
        encoding="utf-8",
    )
    gm_readme.write_text("# GroupedMatmul Operator\nSupports dynamic grouped GEMM on Atlas A2.\n", encoding="utf-8")
    add_sample.write_text(
        "// Sample add_custom kernel using ZxqwyExampleMarker999\n"
        "__aicore__ inline void AddCompute() { Add(zLocal, xLocal, yLocal, tileLen); }\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "kb_examples.sqlite"
    manifest = build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=tmp_path / "empty_raw_docs",
        raw_examples_dir=raw_examples,
        cann_include=None,
    )
    assert manifest["example_file_count"] == 4

    # Exact op_name lookup returns grouped_matmul files with kernel/tiling/readme roles & abs_path
    res_op = query_mod.query_example(db_path, "grouped_matmul")
    assert res_op["db_ready"] is True
    assert len(res_op["results"]) == 3
    roles = {r["role"] for r in res_op["results"]}
    assert roles == {"kernel", "tiling", "readme"}
    kernel_row = [r for r in res_op["results"] if r["role"] == "kernel"][0]
    assert kernel_row["repo"] == "ops-math"
    assert kernel_row["abs_path"] == str(gm_kernel.resolve())
    assert "DataCopyPad" in kernel_row["api_calls"]
    assert "SetFlag" in kernel_row["api_calls"]

    # Role & repo filtering work cleanly
    res_tiling = query_mod.query_example(db_path, "grouped_matmul", repo="ops-math", role="tiling")
    assert len(res_tiling["results"]) == 1
    assert res_tiling["results"][0]["abs_path"] == str(gm_tiling.resolve())

    # FTS lookup by API call finds the example
    res_api = query_mod.query_example(db_path, "DataCopyPad SetFlag")
    assert any(r["op_name"] == "grouped_matmul" for r in res_api["results"])

    # Examples MUST NOT pollute docs search, while example search finds it
    doc_search = query_mod.query_search(db_path, "ZxqwyExampleMarker999")
    assert doc_search["docs"] == []
    ex_marker = query_mod.query_example(db_path, "ZxqwyExampleMarker999")
    assert any(r["op_name"] == "add_custom" for r in ex_marker["results"])

    # CLI end-to-end check
    cli = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "query_kb.py"), "--db", str(db_path), "example", "GroupedMatmul", "--json"],
        capture_output=True, text=True, check=True,
    )
    cli_data = json.loads(cli.stdout)
    assert cli_data["results"]
    assert cli_data["results"][0]["op_name"] == "grouped_matmul"


def test_fast_probe_numerical_contradiction_max_error_cap_and_int_input_summary():
    import torch

    fp = _load_script("fast_probe")

    # 1. max_error_cap catches error even when atol + rtol*|r| is looser (e.g. large-magnitude BatchMatmul)
    r = torch.full((4, 8), 100.0, dtype=torch.float32)
    c = r.clone()
    c[2, 5] = 100.5  # diff=0.5 < atol(0.01) + rtol(0.01)*100 (1.01), but > max_error_cap(0.1)
    d_cap = fp.summarize_tensor_error([c], [r], atol=1e-2, rtol=1e-2, max_error_cap=0.1, eval_status="INCORRECT_NUMERICAL")[0]
    assert d_cap["mismatch_basis"] == "tolerance"
    assert d_cap["mismatch_count"] == 1
    assert d_cap["max_error_coord"] == [2, 5]

    # 2. When eval_status=INCORRECT_NUMERICAL yet probe tolerance mask is empty (probe_max_abs > 0),
    # MUST NOT emit contradictory mismatch_count=0; MUST emit fallback hotspot coordinates & warning!
    d_fb = fp.summarize_tensor_error([c], [r], atol=1e-2, rtol=1e-2, max_error_cap=None, eval_status="INCORRECT_NUMERICAL")[0]
    assert d_fb["tolerance_mismatch_warning"] is True
    assert d_fb["mismatch_basis"] == "max_error_fallback"
    assert d_fb["mismatch_count"] is None
    assert d_fb["mismatch_ratio"] is None
    assert d_fb["max_error_coord"] == [2, 5]
    assert d_fb["hotspot_count"] == 1
    assert d_fb["bad_dims"] and d_fb["bad_dims"][0]["sample_indices"] == [2]

    # 3. Exact match inside probe despite INCORRECT_NUMERICAL flags contradiction explicitly
    d_eq = fp.summarize_tensor_error([r.clone()], [r], atol=1e-5, rtol=1e-5, eval_status="INCORRECT_NUMERICAL")[0]
    assert d_eq["tolerance_mismatch_warning"] is True
    assert d_eq["mismatch_basis"] == "probe_exact_match_contradiction"
    assert d_eq["mismatch_count"] is None

    # 4. Integer input summary flags repeated adjacent offsets (empty group) cleanly
    offsets = torch.tensor([0, 4, 4, 10], dtype=torch.int64)
    flt = torch.randn(4, 8)
    s_list = fp.summarize_int_inputs([flt, offsets], ["x", "group_list"])
    assert len(s_list) == 1
    assert s_list[0]["name"] == "group_list"
    assert s_list[0]["adjacent_equal_count"] == 1
    assert s_list[0]["monotonic_non_decreasing"] is True
    assert s_list[0]["has_leading_zero"] is True


def test_make_task_card_preloads_kb_context_and_refresh_kb_only(tmp_path: Path):
    build_mod = _load_script("build_ascendc_kb")
    card_mod = _load_script("make_task_card")

    raw_examples = tmp_path / "raw_examples"
    gm_kernel = raw_examples / "ops-math" / "grouped_matmul" / "op_kernel" / "grouped_matmul.cpp"
    gm_kernel.parent.mkdir(parents=True)
    gm_kernel.write_text(
        "__aicore__ inline void Run() { DataCopyPad(a, b, p, pad); Matmul<x,y,z> mm; }\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "kb.sqlite"
    build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=tmp_path / "empty_docs",
        raw_examples_dir=raw_examples,
        cann_include=None,
    )

    task = tmp_path / "GroupedMatmul"
    _make_sample_task(task)
    djson = json.loads((task / "definition.json").read_text(encoding="utf-8"))
    djson["name"] = "GroupedMatmul"
    (task / "definition.json").write_text(json.dumps(djson), encoding="utf-8")
    card_mod.make_card(task, task / "task_card", db_path=db_path)

    ctx_text = (task / "task_card" / "kb_context.md").read_text(encoding="utf-8")
    hints_text = (task / "task_card" / "kb_hints.md").read_text(encoding="utf-8")
    assert str(gm_kernel.resolve()) in ctx_text
    assert "DataCopyPad" in ctx_text
    assert "ops-math" in ctx_text
    assert "kb_context.md" in hints_text

    # --refresh-kb-only updates kb_context.md without touching cases.csv
    cases_marker = (task / "task_card" / "cases.csv").read_text(encoding="utf-8")
    (task / "task_card" / "kb_context.md").unlink()
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "make_task_card.py"),
            "--task", str(task), "--output", str(task / "task_card"),
            "--kb-db", str(db_path), "--refresh-kb-only",
        ],
        capture_output=True, text=True, check=True,
    )
    res = json.loads(proc.stdout)
    assert res["matched_examples"] >= 1
    assert (task / "task_card" / "kb_context.md").is_file()
    assert (task / "task_card" / "cases.csv").read_text(encoding="utf-8") == cases_marker


def test_fast_iter_live_kb_hints_on_build_and_run_failures(tmp_path: Path, monkeypatch):
    build_mod = _load_script("build_ascendc_kb")
    fi = _load_script("fast_iter")

    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "dc.h").write_text(
        "struct DataCopyExtParams {\n"
        "    uint16_t blockCount;\n"
        "    uint32_t blockLen;\n"
        "};\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "kb_live.sqlite"
    build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=tmp_path / "empty_docs",
        raw_examples_dir=tmp_path / "empty_ex",
        cann_include=inc,
    )
    monkeypatch.setenv("SEAM_ASCENDC_KB", str(db_path))

    # 1. Build failure extracts DataCopyExtParams & attaches CANN header struct signature
    build_log = (
        "/tmp/op_kernel/k.cpp:44:12: error: 'struct DataCopyExtParams' has no member named 'blockCnt'\n"
        "/tmp/op_kernel/k.cpp:50:5: error: no matching function for call to 'AscendC::DataCopyPad'\n"
    )
    b_hints = fi.lookup_build_kb_hints(build_log)
    assert b_hints["symbols"]
    assert b_hints["symbols"][0]["name"] == "DataCopyExtParams"
    assert "blockCount" in b_hints["symbols"][0]["signature"]
    assert any("query_kb.py symbol DataCopyExtParams" in c for c in b_hints["suggested_commands"])

    # 2. Run failure extracts 507015 from isolated plog & attaches error card + memcheck command
    plog_dir = tmp_path / "plog" / "u-large"
    plog_dir.mkdir(parents=True)
    (plog_dir / "plog-1.log").write_text("[ERROR] RUNTIME: MTE2 UB out of bounds code 507015\n", encoding="utf-8")
    r_hints = fi.lookup_run_kb_hints(
        failures=[{"workload": "u-large", "status": "RUNTIME_ERROR", "log": "aicore exception"}],
        isolated_repro={"uuid": "u-large", "plog_dir": str(plog_dir), "error": "507015"},
        plog_root=tmp_path / "plog",
        stderr_text="",
    )
    assert "507015" in r_hints["ascend_codes"]
    assert r_hints["cards"]
    assert any("run_sanitizer.py" in c and "memcheck" in c for c in r_hints["suggested_commands"])


def test_run_operator_agent_in_budget_repair_loop_triggers_once_and_records_rounds(tmp_path: Path):
    """Verify run_operator_agent.sh runs closed-loop repair when full fails with remaining budget,
    and passes repair_rounds_used=1 + refreshes task_card/kb_context.md."""
    task_dir = tmp_path / "SampleOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_repair"

    # Fake PATH bin with timeout shim + fake dsh that counts calls
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    call_log = tmp_path / "dsh_calls.log"
    (fake_bin / "timeout").write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do shift; done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    (fake_bin / "timeout").chmod(0o755)
    (fake_bin / "dsh").write_text(
        "#!/usr/bin/env bash\n"
        f"echo \"CALL\" >> \"{call_log}\"\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "dsh").chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "kb_repair.sqlite")

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-repair-1",
            "--task-budget", "3600",
            "--repair-rounds", "1",
            "--min-repair-budget", "60",
            "--skip-ref-audit", "--no-diagnose-agent", "--no-triage-agent", "--no-sanitize",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["repair_rounds_used"] == 1
    assert (out_dir / "repair-1.prompt.txt").is_file()
    repair_prompt = (out_dir / "repair-1.prompt.txt").read_text(encoding="utf-8")
    assert "analysis/diagnosis.md" in repair_prompt
    assert "task_card/kb_context.md" in repair_prompt
    assert (out_dir / "workspace" / "task_card" / "kb_context.md").is_file()
    # Initial call + empty-turn retry (no solution.json) + 1 closed-loop repair call = 3 calls
    calls = call_log.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3


def test_triage_and_scheduler_unified_contract_eval_only_cap_and_budget_reserve(tmp_path: Path):
    ta = _load_script("triage_agent")
    sched = _load_script("schedule_operator_runs")

    # 1. TopKTopP regression: diagnosis_fault_stage='reference' must STOP even if log_tail has ENV_MARKERS
    ev_ref = {
        "operator_passed": False,
        "diagnosis_fault_stage": "reference",
        "attribution": "environment",
        "solution": True,
        "full_passed": 1,
        "full_total": 50,
        "card_probe": {"probed": True, "healthy": True},
        "_log_tail": "rtstreamsynchronizewithtimeout device fault",
    }
    res_ref = ta.deterministic_triage(ev_ref)
    assert res_ref["decision"] == "stop"

    # input_gen on healthy card -> stop (not infinite retry_clean_card)
    ev_ig = {**ev_ref, "diagnosis_fault_stage": "input_gen", "attribution": "environment"}
    assert ta.deterministic_triage(ev_ig)["decision"] == "stop"

    # Scheduler also guards reference defect even if stale/LLM triage emitted retry_clean_card
    st_ref = sched.TaskState(level="level2", name="TopKTopP", out_dir=tmp_path / "topk", attempts=1, total_budget_used=3600)
    act_ref, nxt_ref = sched.decide_followup(
        st_ref,
        {"decision": "retry_clean_card", "evidence": {"solution": True, "build_gate": 0, "full_exit": 1, "diagnosis_fault_stage": "reference"}},
        card=0, max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
    )
    assert act_ref == "stop" and nxt_ref is None
    assert st_ref.status == "stopped_reference"

    # 2. Candidate numerical + retry_clean_card -> coerced to resume with real budget (NEVER eval_only)
    st_cand = sched.TaskState(level="level3", name="BatchMatmul", out_dir=tmp_path / "bmm", attempts=1, total_budget_used=3600)
    act_c, nxt_c = sched.decide_followup(
        st_cand,
        {"decision": "retry_clean_card", "extra_budget_s": 3600,
         "evidence": {"solution": True, "build_gate": 0, "full_exit": 1, "diagnosis_fault_stage": "candidate_numerical"}},
        card=1, max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
        min_repair_budget=1800, full_timeout=2400,
    )
    assert act_c == "requeue" and nxt_c is not None
    assert nxt_c.eval_only is False
    assert nxt_c.next_budget_s == 3600

    # True environment retry_clean_card allows eval_only at most ONCE
    st_env = sched.TaskState(level="level1", name="Adain", out_dir=tmp_path / "adain", attempts=1, total_budget_used=3600)
    env_triage = {"decision": "retry_clean_card", "extra_budget_s": 3600,
                  "evidence": {"solution": True, "build_gate": 0, "full_exit": 1, "diagnosis_fault_stage": "environment"}}
    act_e1, nxt_e1 = sched.decide_followup(
        st_env, env_triage, card=0, max_resumes=3, max_total_budget=21600, default_extra_budget=3600,
    )
    assert act_e1 == "requeue" and nxt_e1 is not None and nxt_e1.eval_only is True and nxt_e1.eval_only_retries == 1
    nxt_e1.attempts += 1
    act_e2, nxt_e2 = sched.decide_followup(
        nxt_e1, env_triage, card=1, max_resumes=3, max_total_budget=21600, default_extra_budget=3600,
    )
    assert act_e2 == "requeue" and nxt_e2 is not None and nxt_e2.eval_only is False and nxt_e2.next_budget_s >= 1800

    # 3. Interpolate regression: remaining_cap=2209s with full_timeout=2400s -> stop_budget_cap!
    st_interp = sched.TaskState(level="level1", name="Interpolate", out_dir=tmp_path / "interp", attempts=2, total_budget_used=19391)
    act_i, nxt_i = sched.decide_followup(
        st_interp,
        {"decision": "resume", "extra_budget_s": 3600, "evidence": {"diagnosis_fault_stage": "candidate_numerical"}},
        card=5, max_resumes=3, max_total_budget=21600, default_extra_budget=3600,
        min_repair_budget=1800, full_timeout=2400,
    )
    assert act_i == "stop" and nxt_i is None
    assert st_interp.status == "stopped_budget_cap"

    # Budget cap reserves full_timeout so next_budget_s + full_timeout <= remaining_cap
    st_cap = sched.TaskState(level="level1", name="Gather", out_dir=tmp_path / "gather", attempts=1, total_budget_used=15000)
    act_g, nxt_g = sched.decide_followup(
        st_cap,
        {"decision": "resume", "extra_budget_s": 7200, "evidence": {"diagnosis_fault_stage": "candidate_numerical"}},
        card=2, max_resumes=2, max_total_budget=21600, default_extra_budget=3600,
        min_repair_budget=1800, full_timeout=2400,
    )
    assert act_g == "requeue" and nxt_g is not None
    assert nxt_g.next_budget_s == 4200
    assert nxt_g.next_budget_s + 2400 <= (21600 - 15000)


def test_baseline_error_stage_classification_for_custom_inputs():
    fp = _load_script("fast_probe")
    ra = _load_script("reference_audit")

    tb_input_gen = (
        "Traceback:\n"
        "  File '.../evaluator/default.py', line 90, in build_baseline\n"
        "  File '.../evaluator/generator.py', line 44, in custom_inputs\n"
        "RuntimeError: aclnnInplaceUniform failed\n"
    )
    tb_ref = (
        "Traceback:\n"
        "  File '.../evaluator/default.py', line 95, in build_baseline\n"
        "  File '.../evaluator/default.py', line 120, in _run_reference\n"
        "RuntimeError: Reference run() failed\n"
    )
    for mod in (fp, ra):
        assert mod.classify_baseline_error_stage("reference", tb_input_gen) == "input_gen"
        assert mod.classify_baseline_error_stage("reference", tb_ref) == "reference"
        assert mod.classify_baseline_error_stage("candidate", tb_input_gen) == "candidate"


def test_fast_iter_corrupt_cmake_recovery_and_live_507015_auto_sanitizer(tmp_path: Path, monkeypatch):
    fi = _load_script("fast_iter")

    # 1. Exact BlockSparseAttnBwd corrupted CMake .o.d error triggers clean bootstrap recovery
    zh_err = "致命错误：打开依赖文件 CMakeFiles/kernel.dir/sources/op_host/blocksparseattnbwd.cpp.o.d：没有那个文件或目录"
    assert fi._is_corrupt_cmake_build(zh_err) is True
    assert fi._is_corrupt_cmake_build("error: 'struct Foo' has no member named 'bar'") is False

    task = tmp_path / "BlockSparse"
    _make_sample_task(task)
    (task / "solution.json").write_text(json.dumps({"sources": [{"path": "op_kernel/k.cpp", "content": "int x;\n"}]}), encoding="utf-8")
    staged = task / "fast_build"
    (staged / "build").mkdir(parents=True)
    (staged / "build" / "Makefile").write_text("all:\n", encoding="utf-8")

    boot_called = []

    def fake_pg_run(cmd, cwd=None, env=None, timeout=None, capture_output=True, grace_s=10.0):
        return (2, zh_err, "", False)

    def fake_bootstrap(t, timeout=900, solution=""):
        boot_called.append(t)
        (staged / "kernel.so").write_bytes(b"recovered-so")
        (task / "fast_bootstrap.log").write_text("ok\n", encoding="utf-8")
        return {"status": "success"}

    monkeypatch.setattr(fi, "run_with_pg_timeout", fake_pg_run)
    monkeypatch.setattr(fi, "bootstrap", fake_bootstrap)
    res = fi.build(task, staged, jobs=4)
    assert res["status"] == "success"
    assert res["recovered_clean_bootstrap"] is True
    assert boot_called == [task]

    # 2. Live 507015 auto-sanitizer skips reference stage and triggers memcheck on candidate 507015
    assert fi.maybe_run_auto_sanitizer(
        task, "u-1", 0, {"ascend_codes": ["507015"]}, {"stage": "reference", "error": "507015"}
    ) is None

    def fake_san_run(cmd, cwd=None, env=None, timeout=None, capture_output=True, grace_s=10.0):
        out_idx = cmd.index("--output") + 1
        Path(cmd[out_idx]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[out_idx]).write_text(json.dumps({
            "available": True,
            "status": "errors_found",
            "tool": "memcheck",
            "uuid": "FFN-003",
            "error_count": 1,
            "mem_spaces": ["GM"],
            "file_lines": ["op_kernel/ffn.cpp:88"],
            "first_error": "illegal write of size 1",
            "summary_lines": ["ERROR: illegal write of size 1 at op_kernel/ffn.cpp:88"],
        }), encoding="utf-8")
        return (0, "", "", False)

    monkeypatch.setattr(fi, "run_with_pg_timeout", fake_san_run)
    san = fi.maybe_run_auto_sanitizer(
        task, "FFN-003", 0, {"ascend_codes": ["507015"]}, {"stage": "candidate", "error": "507015"}, timeout=60
    )
    assert san is not None
    assert san["error_count"] == 1
    assert san["first_error"] == "illegal write of size 1"
    assert "GM" in san["mem_spaces"]


def test_run_operator_agent_transport_retry_in_place(tmp_path: Path):
    """Verify run_operator_agent.sh retries in-place when dsh fails with TRANSPORT: Connection error."""
    task_dir = tmp_path / "LstmOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_transport"

    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    counter_file = tmp_path / "dsh_count.txt"
    (fake_bin / "timeout").write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do shift; done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    (fake_bin / "timeout").chmod(0o755)
    (fake_bin / "dsh").write_text(
        "#!/usr/bin/env bash\n"
        f"N=0; [[ -f \"{counter_file}\" ]] && N=$(cat \"{counter_file}\")\n"
        "N=$((N + 1))\n"
        f"echo \"$N\" > \"{counter_file}\"\n"
        "if [[ \"$N\" -eq 1 ]]; then\n"
        "  echo \"dsh: TRANSPORT: Connection error.\" >&2\n"
        "  exit 1\n"
        "fi\n"
        "echo '{\"sources\": []}' > solution.json\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "dsh").chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "kb_tr.sqlite")
    env["SEAM_TRANSPORT_BACKOFF_S"] = "0"

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-transport-1",
            "--task-budget", "3600",
            "--repair-rounds", "0",
            "--skip-ref-audit", "--no-diagnose-agent", "--no-triage-agent", "--no-sanitize",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert int(counter_file.read_text(encoding="utf-8").strip()) == 2
    assert (out_dir / "transport-retry-1.prompt.txt").is_file()
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["agent_exit"] == 0
    assert run_meta["agent_attempts"] == 2


def test_explain_failure_no_stale_plog_hijack_and_builtin_kernel_filtering(tmp_path: Path, monkeypatch):
    ef = _load_script("explain_failure")
    ke = _load_script("kernel_eval")

    # 1. Flux regression: 59 PASSED + 1 INCORRECT_NUMERICAL with stale plog containing ReduceMax_99 -> MUST stay E3_numerical!
    out = tmp_path / "run_flux"
    ws = out / "workspace"
    _make_sample_task(ws)
    (ws / "op_kernel").mkdir()
    (ws / "op_kernel" / "flux_kernel.cpp").write_text(
        'extern "C" __global__ __aicore__ void flux_proj_kernel(GM_ADDR x) {}\n',
        encoding="utf-8",
    )
    _load_script("make_task_card").make_card(ws, ws / "task_card")
    (out / "run.json").write_text(json.dumps({"task": "Flux", "agent_exit": 0, "build_gate": 0, "full_exit": 1}))
    stale_plog = ws / "fast_eval" / "plog" / "old"
    stale_plog.mkdir(parents=True)
    (stale_plog / "plog-1.log").write_text(
        "[ERROR] RUNTIME: fault kernel_name=ReduceMax_99a1b2 507015\n",
        encoding="utf-8",
    )
    (ws / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 59/60 passed (complete)",
            "attribution": "candidate",
            "metrics": {"operator_passed": False, "statuses": {"PASSED": 59, "INCORRECT_NUMERICAL": 1}},
            "failures": [{"workload": "u-large", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 18.0}],
        }) + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "explain_failure.py"), "--task", str(ws), "--no-notes"],
        capture_output=True, text=True, check=True,
    )
    ev = json.loads((ws / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev["class"] == "E3_numerical"
    assert ev["runtime_info"]["fault_kernel"] == ""

    # 2. Builtin kernel filtering vs declared workspace kernel
    assert ef.is_candidate_fault_kernel(ws, "ReduceMax_99a1b2") is False
    assert ef.is_candidate_fault_kernel(ws, "ClipByValueV2_abc") is False
    assert ef.is_candidate_fault_kernel(ws, "flux_proj_kernel_0_mix_aiv") is True
    assert ke._is_candidate_kernel_name("ReduceMax_99a1b2") is False
    assert ke._is_candidate_kernel_name("ClipByValueV2_abc") is False
    assert ke._is_candidate_kernel_name("flux_proj_kernel_0_mix_aiv") is True

    # 3. FusedInfer regression: 45 INCORRECT_NUMERICAL + 5 RUNTIME_ERROR must NOT be overridden to E4_environment (input_gen)
    # when a single isolated probe hits input_gen
    out2 = tmp_path / "run_fused"
    ws2 = out2 / "workspace"
    _make_sample_task(ws2)
    _load_script("make_task_card").make_card(ws2, ws2 / "task_card")
    (out2 / "run.json").write_text(json.dumps({"task": "FusedInfer", "agent_exit": 0, "build_gate": 0, "full_exit": 1}))
    (ws2 / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 0/50 passed (complete)",
            "attribution": "candidate",
            "metrics": {"operator_passed": False, "statuses": {"INCORRECT_NUMERICAL": 45, "RUNTIME_ERROR": 5}},
            "failures": [{"workload": "u-large", "status": "RUNTIME_ERROR", "message": "err"}],
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ef, "probe_one", lambda t, u, d, timeout=120: {"uuid": u, "status": "RUNTIME_ERROR", "stage": "input_gen"})
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws2), "--probe", "--no-notes"])
    assert ef.main() == 0
    ev2 = json.loads((ws2 / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev2["class"] != "E4_environment"
    assert "probe_stage_conflict_warning" in ev2["shape_evidence"]


def test_npu_pool_exclusive_leases_fast_reserve_cooldown_crash_safe_and_cli(tmp_path: Path):
    import pytest
    import signal

    pool = _load_script("npu_pool")
    pdir = tmp_path / "pool"

    # 1. Explicit numeric device bypasses locking
    with pool.npu_lease("3", pool_dir=pdir, cards=[0, 1]) as dev:
        assert dev == 3

    # 2. Exclusive leases across 2 cards
    with pool.acquire_npu(cards=[0, 1], pool_dir=pdir, kind="fast", fast_reserve=0) as c1:
        with pool.acquire_npu(cards=[0, 1], pool_dir=pdir, kind="fast", fast_reserve=0) as c2:
            assert {c1, c2} == {0, 1}
            with pytest.raises(TimeoutError):
                with pool.acquire_npu(cards=[0, 1], pool_dir=pdir, kind="fast", wait_timeout=0.25, fast_reserve=0):
                    pass

    # 3. Fast vs Full lane isolation: 4 cards with fast_reserve=2 -> max 2 full, fast still acquires reserved cards!
    with pool.acquire_npu(cards=[0, 1, 2, 3], pool_dir=pdir, kind="full", fast_reserve=2) as f1:
        with pool.acquire_npu(cards=[0, 1, 2, 3], pool_dir=pdir, kind="full", fast_reserve=2) as f2:
            assert f1 != f2
            with pytest.raises(TimeoutError):
                with pool.acquire_npu(cards=[0, 1, 2, 3], pool_dir=pdir, kind="full", wait_timeout=0.25, fast_reserve=2):
                    pass
            with pool.acquire_npu(cards=[0, 1, 2, 3], pool_dir=pdir, kind="fast", fast_reserve=2) as fast_c:
                assert fast_c not in {f1, f2}

    # 4. Cooldown causes acquire_npu to skip card 0 and pick card 1
    pdir_cd = tmp_path / "pool_cd"
    pool.mark_card_cooldown(0, seconds=60, reason="test_fault", pool_dir=pdir_cd)
    with pool.acquire_npu(cards=[0, 1], pool_dir=pdir_cd, kind="fast", fast_reserve=0) as picked:
        assert picked == 1

    # 5. OS crash-safety: SIGKILL child holding lock immediately frees the card for parent
    pdir_crash = tmp_path / "pool_crash"
    holder_script = (
        f"import sys, time; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        f"import npu_pool; from pathlib import Path; "
        f"ctx = npu_pool.acquire_npu(cards=[7], pool_dir=Path({str(pdir_crash)!r}), fast_reserve=0); "
        f"c = ctx.__enter__(); print(c, flush=True); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", holder_script], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "7"
        with pytest.raises(TimeoutError):
            with pool.acquire_npu(cards=[7], pool_dir=pdir_crash, wait_timeout=0.2, fast_reserve=0):
                pass
        child.send_signal(signal.SIGKILL)
        child.wait(timeout=5)
        with pool.acquire_npu(cards=[7], pool_dir=pdir_crash, wait_timeout=1.0, fast_reserve=0) as reclaimed:
            assert reclaimed == 7
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)

    # 6. CLI `run` injects ASCEND_RT_VISIBLE_DEVICES and `status` outputs valid JSON
    pdir_cli = tmp_path / "pool_cli"
    proc_run = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "npu_pool.py"),
            "--pool-dir", str(pdir_cli), "--cards", "4,5",
            "run", "--", sys.executable, "-c",
            "import os; print(os.environ['ASCEND_RT_VISIBLE_DEVICES'])",
        ],
        capture_output=True, text=True, check=True,
    )
    assert proc_run.stdout.strip() in {"4", "5"}
    proc_st = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "npu_pool.py"), "--pool-dir", str(pdir_cli), "--cards", "4,5", "status"],
        capture_output=True, text=True, check=True,
    )
    st_data = json.loads(proc_st.stdout)
    assert len(st_data["cards"]) == 2
    assert all(c["state"] == "free" for c in st_data["cards"])


def test_run_operator_agent_device_auto_prompt_and_eval_only(tmp_path: Path):
    task_dir = tmp_path / "PooledOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_auto"

    env = os.environ.copy()
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "kb_auto.sqlite")
    env["SEAM_NPU_POOL_DIR"] = str(tmp_path / "npu_pool")

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "auto",
            "--npu-pool", "2,3", "--build-jobs", "4",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-auto-1",
            "--eval-only", "--skip-ref-audit", "--no-diagnose-agent", "--no-triage-agent",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    prompt_txt = (out_dir / "test-auto-1.prompt.txt").read_text(encoding="utf-8")
    assert "dynamic NPU pool: 2,3" in prompt_txt
    assert "npu_pool.py run" in prompt_txt
    assert (out_dir / "workspace" / "triage.json").is_file()


def test_replay_full_concrete_next_action_for_single_and_few_case_convergence(tmp_path: Path):
    rf = _load_script("replay_full")

    # 1. Flux 59/60 single-case convergence: exact UUID, guardrail, coordinates, and zero-placeholder command
    ws = tmp_path / "Flux"
    (ws / "analysis").mkdir(parents=True)
    (ws / "replay.json").write_text(json.dumps({
        "summary": "full 59/60 passed (complete)",
        "failed_uuids": ["Flux-051"],
    }), encoding="utf-8")
    (ws / "final-feedback.jsonl").write_text(json.dumps({
        "metrics": {"passed_workloads": 59, "total_workloads": 60},
        "failures": [{"workload": "Flux-051", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 18.0}],
    }) + "\n", encoding="utf-8")
    (ws / "analysis" / "evidence.json").write_text(json.dumps({
        "first_failure": {"uuid": "Flux-051", "status": "INCORRECT_NUMERICAL", "max_abs": 18.0, "max_rel": 9.85e-6},
        "shape_evidence": {"error_details": [{
            "max_error_coord": [0, 31],
            "candidate_at_max": 1827410.0,
            "reference_at_max": 1827392.0,
            "probe_max_abs": 18.0,
            "mismatch_basis": "max_error_fallback",
        }]},
        "pass_vs_fail_diff": {"patterns": ["size separation: all failures max_numel>=100000"]},
    }), encoding="utf-8")
    (ws / "analysis" / "diagnosis.json").write_text(json.dumps({
        "fault_stage": "candidate_numerical",
        "root_cause": "fp32 rounding drift at large magnitude",
        "single_next_action": "use higher-precision argument reduction for sin/cos on Flux-051",
    }), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "replay_full.py"),
            "--task", str(ws), "--repo-root", str(REPO_ROOT),
            "--device", "auto", "--print-next-action",
        ],
        capture_output=True, text=True, check=True,
    )
    out = proc.stdout
    assert "59/60 PASSED (1 failing)" in out
    assert "HIGH-PASS-RATE GUARDRAIL" in out
    assert "ONLY remaining failing UUID: `Flux-051`" in out
    assert "[0, 31]" in out
    assert f"--workloads Flux-051 --limit 1 --device auto --isolate" in out

    # 2. ChunkKdaBwd 46/50 (4 failing cases) emits STEP 1 single UUID + STEP 2 all 4 UUIDs + STEP 3 gate regression
    ws2 = tmp_path / "ChunkKdaBwd"
    (ws2 / "analysis").mkdir(parents=True)
    (ws2 / "replay.json").write_text(json.dumps({
        "summary": "full 46/50 passed (complete)",
        "failed_uuids": ["kda-010", "kda-021", "kda-033", "kda-049"],
    }), encoding="utf-8")
    (ws2 / "final-feedback.jsonl").write_text(json.dumps({
        "metrics": {"passed_workloads": 46, "total_workloads": 50},
        "failures": [{"workload": "kda-010", "status": "INCORRECT_NUMERICAL"}],
    }) + "\n", encoding="utf-8")
    txt2 = rf.format_next_action_prompt(ws2, REPO_ROOT, device="auto")
    assert "46/50 PASSED (4 failing)" in txt2
    assert "--workloads kda-010 --limit 1 --device auto --isolate" in txt2
    assert "--workloads kda-010,kda-021,kda-033,kda-049 --limit 4 --device auto --isolate" in txt2
    assert "STEP 3" in txt2


def test_sanitizer_gm_address_resolution_null_ptr_debug_cmake_and_nonzero_filter(tmp_path: Path):
    import torch

    fp = _load_script("fast_probe")
    rs = _load_script("run_sanitizer")
    ef = _load_script("explain_failure")
    ke = _load_script("kernel_eval")

    # 1. collect_gm_entries records exact data_ptr/end_ptr for tensors and marks None optional inputs
    q = torch.zeros((4, 8), dtype=torch.float32)
    out = torch.zeros((2, 16), dtype=torch.float16)
    in_entries = fp.collect_gm_entries([q, None], ["query", "pse_shift"], role="input")
    out_entries = fp.collect_gm_entries([out], ["out"], role="output")
    assert in_entries[0]["data_ptr"] == q.data_ptr()
    assert in_entries[0]["nbytes"] == 4 * 8 * 4
    assert in_entries[1]["is_none"] is True and in_entries[1]["name"] == "pse_shift"
    assert out_entries[0]["end_ptr"] == out.data_ptr() + 2 * 16 * 2

    # 2. Resolve ChunkGdn2-style past_end OOB write AND FFN/FusedInfer-style 0x0 NULL write
    task = tmp_path / "FusedOp"
    (task / "op_host").mkdir(parents=True)
    (task / "op_host" / "fused.cpp").write_text("ge::graphStatus TilingFunc() { return ge::GRAPH_SUCCESS; }\n", encoding="utf-8")

    fake_gm_map = {
        "entries": [
            {"role": "input", "name": "q", "is_none": False, "shape": [2, 64], "dtype": "float16", "nbytes": 256,
             "data_ptr": 0x12c041230000, "data_ptr_hex": "0x12c041230000", "end_ptr": 0x12c041230100, "end_ptr_hex": "0x12c041230100"},
            {"role": "input", "name": "pse_shift", "is_none": True},
            {"role": "output", "name": "out", "is_none": False, "shape": [2, 128], "dtype": "float16", "nbytes": 512,
             "data_ptr": 0x12c04123aba0, "data_ptr_hex": "0x12c04123aba0", "end_ptr": 0x12c04123ada0, "end_ptr_hex": "0x12c04123ada0"},
        ],
    }
    raw_san = (
        "====== WARNING: out of bounds of size 184\n"
        "====== at 0x12c04123ada0 on GM when writing data in chunkgdn2fwd_0\n"
        "====== in block aiv(8) on device 0\n"
        "====== ERROR: illegal write of size 1\n"
        "====== at 0x0 on GM when writing data in FFN_0_mix_aic\n"
    )
    resolved = rs.resolve_gm_addresses(raw_san, fake_gm_map, task=task)
    assert resolved["null_inputs"] == ["pse_shift"]
    assert "does not allocate workspace" in resolved["host_workspace_hint"]
    assert len(resolved["gm_resolutions"]) == 2
    r_oob = resolved["gm_resolutions"][0]
    assert r_oob["match_type"] == "past_end"
    assert r_oob["tensor"] == "output:out"
    assert r_oob["bytes_past_end"] == 0
    assert "+0B PAST END of output `out`" in r_oob["hint"]

    r_null = resolved["gm_resolutions"][1]
    assert r_null["match_type"] == "null_pointer"
    assert "pse_shift" in r_null["hint"]
    assert "workspace" in r_null["hint"]

    # 3. patch_cmake_for_debug injects -g for both host & ascendc_compile_options
    sample_cmake = "cmake_minimum_required(VERSION 3.16)\nproject(kernel)\nascendc_compile_options(kernel -O2)\n"
    patched = rs.patch_cmake_for_debug(sample_cmake)
    assert "add_compile_options(-g)" in patched
    assert "ascendc_compile_options(kernel -O2 -g)" in patched

    # 4. NonZero builtin kernel is filtered out from candidate kernels
    assert ef.is_candidate_fault_kernel(task, "NonZero_abc123") is False
    assert ke._is_candidate_kernel_name("NonZero_abc123") is False


def test_reference_audit_timeout_is_not_all_failed():
    ra = _load_script("reference_audit")

    # 1. All sampled cases timed out (e.g. slow L4 Flux reference) -> timeout_inconclusive, NEVER all_failed
    all_to = ra.classify_audit_cases([
        {"uuid": "u1", "status": "reference_timeout", "error": "timed out after 60s"},
        {"uuid": "u2", "status": "reference_timeout", "error": "timed out after 60s"},
    ])
    assert all_to["overall_status"] == "timeout_inconclusive"
    assert all_to["timeout_count"] == 2
    assert all_to["hard_fail_count"] == 0
    assert all_to["timeout_uuids"] == ["u1", "u2"]
    assert all_to["hard_failed_uuids"] == []

    # 2. Mix of ok + timeout -> partial_timeout
    part_to = ra.classify_audit_cases([
        {"uuid": "u1", "status": "ok"},
        {"uuid": "u2", "status": "reference_timeout", "error": "timed out"},
    ])
    assert part_to["overall_status"] == "partial_timeout"
    assert part_to["ok_count"] == 1
    assert part_to["timeout_count"] == 1

    # 3. Mix of deterministic crash + timeout -> partial_invalid (do NOT early-stop)
    mixed = ra.classify_audit_cases([
        {"uuid": "u1", "status": "reference_error", "error": "RuntimeError"},
        {"uuid": "u2", "status": "reference_timeout", "error": "timed out"},
    ])
    assert mixed["overall_status"] == "partial_invalid"
    assert mixed["hard_fail_count"] == 1
    assert mixed["timeout_count"] == 1

    # 4. NaN/Inf outputs (e.g. -inf in masked attention/indexer) -> nan_inf_detected, NEVER all_failed
    nan_inf = ra.classify_audit_cases([
        {"uuid": "u1", "status": "reference_nan_inf", "error": ""},
        {"uuid": "u2", "status": "reference_nan_inf", "error": ""},
    ])
    assert nan_inf["overall_status"] == "nan_inf_detected"
    assert nan_inf["nan_inf_count"] == 2
    assert nan_inf["hard_fail_count"] == 0

    # 5. Every case deterministically crashed (zero timeouts, zero nan_inf, zero ok) -> all_failed
    real_fail = ra.classify_audit_cases([
        {"uuid": "u1", "status": "input_gen_error", "error": "ValueError"},
        {"uuid": "u2", "status": "reference_error", "error": "RuntimeError"},
    ])
    assert real_fail["overall_status"] == "all_failed"
    assert real_fail["hard_fail_count"] == 2
    assert real_fail["timeout_count"] == 0


def test_kernel_eval_decoupled_timeouts_and_workspace_full_lock(tmp_path: Path, monkeypatch):
    import threading
    import time

    ke = _load_script("kernel_eval")

    # 1. Decoupled timeout resolution: raising suite timeout to 7200 does NOT inflate workload_timeout to 5400
    monkeypatch.delenv("SEAM_WORKLOAD_TIMEOUT", raising=False)
    monkeypatch.delenv("SEAM_COMPILE_TIMEOUT", raising=False)
    monkeypatch.delenv("SEAM_FULL_TIMEOUT", raising=False)
    suite_t, wl_t, comp_t = ke.resolve_eval_timeouts("full", timeout=7200)
    assert (suite_t, wl_t, comp_t) == (7200, 900, 600)

    # Explicit overrides & env overrides work cleanly
    suite_t2, wl_t2, comp_t2 = ke.resolve_eval_timeouts("full", timeout=7200, workload_timeout=1800, compile_timeout=900)
    assert (suite_t2, wl_t2, comp_t2) == (7200, 1800, 900)

    monkeypatch.setenv("SEAM_WORKLOAD_TIMEOUT", "1200")
    monkeypatch.setenv("SEAM_COMPILE_TIMEOUT", "750")
    assert ke.resolve_eval_timeouts("full", timeout=5400) == (5400, 1200, 750)

    # Small suite timeout clamps per-workload timeout so it never exceeds suite timeout
    assert ke.resolve_eval_timeouts("full", timeout=120) == (120, 120, 750)

    # 2. Per-workspace full lock serializes concurrent full evals cleanly
    ws = tmp_path / "ChunkKda"
    ws.mkdir()
    events: list[str] = []
    waits: list[float] = []
    first_entered = threading.Event()

    def holder_one():
        with ke.workspace_full_lock(ws, enabled=True, wait_timeout=5.0, owner="full-1") as w:
            waits.append(w)
            events.append("enter-1")
            first_entered.set()
            time.sleep(0.35)
            events.append("exit-1")

    def holder_two():
        first_entered.wait(timeout=2.0)
        with ke.workspace_full_lock(ws, enabled=True, wait_timeout=5.0, owner="full-2") as w:
            waits.append(w)
            events.append("enter-2")
            events.append("exit-2")

    t1 = threading.Thread(target=holder_one)
    t2 = threading.Thread(target=holder_two)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert events == ["enter-1", "exit-1", "enter-2", "exit-2"]
    assert waits[1] >= 0.2

    # 3. Lock wait timeout raises TimeoutError cleanly, while smoke (enabled=False) does not block
    with ke.workspace_full_lock(ws, enabled=True, wait_timeout=2.0, owner="holder"):
        with ke.workspace_full_lock(ws, enabled=False, wait_timeout=0.1, owner="smoke") as smoke_w:
            assert smoke_w == 0.0
        with pytest.raises(TimeoutError, match="workspace full lock"):
            with ke.workspace_full_lock(ws, enabled=True, wait_timeout=0.15, owner="waiter"):
                pass


def test_scheduler_launcher_timeout_accounts_for_repair_rounds():
    sched = _load_script("schedule_operator_runs")

    # 1 repair round => 2 full evals possible (1st full + post-repair full)
    assert sched.compute_launcher_timeout(budget=5400, full_timeout=3600, repair_rounds=1, eval_only=False, extra_timeout=1800) == 14400
    # 0 repair rounds => 1 full eval
    assert sched.compute_launcher_timeout(budget=5400, full_timeout=3600, repair_rounds=0, eval_only=False, extra_timeout=1800) == 10800
    # eval_only => only full_timeout + extra
    assert sched.compute_launcher_timeout(budget=5400, full_timeout=3600, repair_rounds=2, eval_only=True, extra_timeout=1800) == 5400


def test_fast_iter_build_pattern_fixes_for_datacopypad_and_matmul():
    fi = _load_script("fast_iter")

    # 1. DataCopyPad 4-arg store error -> explicit 4-arg load / 3-arg store hint
    h1 = fi.lookup_build_kb_hints(
        "op_kernel/sdpa.cpp:131:9: error: no matching function for call to 'DataCopyPad'\n"
    )
    assert any("3 args ONLY" in fix and "DataCopyPad" in fix for fix in h1.get("pattern_fixes", []))

    # 2. lib/matmul/matmul_intf.h -> kfc_register_obj.h missing
    h2 = fi.lookup_build_kb_hints(
        "lib/matmul/matmul_intf.h:18:10: fatal error: ../impl/kfc/kfc_register_obj.h: No such file or directory\n"
    )
    assert any("lib/matmul_intf.h" in fix for fix in h2.get("pattern_fixes", []))

    # 3. MultiCoreMatmulTiling missing header
    h3 = fi.lookup_build_kb_hints(
        "op_host/sfa.cpp:206: error: 'MultiCoreMatmulTiling' is not a member of 'matmul_tiling'\n"
    )
    assert any("tiling/tiling_api.h" in fix for fix in h3.get("pattern_fixes", []))


def test_run_operator_agent_two_phase_repair_reserve_and_full_context_transport_retry(tmp_path: Path):
    """Verify:
    1. Advisory reference_audit (default) does NOT hard-stop on all_failed.
    2. Even if Phase 1 hits exit 124 (timeout), reserved REPAIR_RESERVE triggers the in-run repair round!
    3. Transport retry prompt preserves full original task context (Target SoC, fast_iter.py, etc.).
    """
    task_dir = tmp_path / "SlaOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_two_phase"
    ws = out_dir / "workspace"
    _make_sample_task(ws)
    _load_script("make_task_card").make_card(ws, ws / "task_card")
    (ws / "task_card" / "reference_audit.json").write_text(
        json.dumps({"overall_status": "all_failed", "audited": 2, "ok_count": 0, "flagged_uuids": ["u-tiny"]}),
        encoding="utf-8",
    )

    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    counter = tmp_path / "dsh_n.txt"
    (fake_bin / "timeout").write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do shift; done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    (fake_bin / "timeout").chmod(0o755)
    # Call 1: transient TRANSPORT error -> triggers transport retry with full context
    # Call 2: exits 124 (simulating Phase 1 hitting timeout after writing solution.json)
    # Call 3 (repair round!): runs because REPAIR_RESERVE was protected from Phase 1!
    (fake_bin / "dsh").write_text(
        "#!/usr/bin/env bash\n"
        f"N=0; [[ -f \"{counter}\" ]] && N=$(cat \"{counter}\")\n"
        "N=$((N + 1))\n"
        f"echo \"$N\" > \"{counter}\"\n"
        "if [[ \"$N\" -eq 1 ]]; then\n"
        "  echo 'dsh: TRANSPORT: Connection error.' >&2\n"
        "  exit 1\n"
        "elif [[ \"$N\" -eq 2 ]]; then\n"
        "  echo '{\"sources\": []}' > solution.json\n"
        "  exit 124\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "dsh").chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "kb_2p.sqlite")
    env["SEAM_TRANSPORT_BACKOFF_S"] = "0"

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-two-phase",
            "--resume",
            "--task-budget", "3600",
            "--repair-rounds", "1",
            "--repair-reserve", "1200",
            "--min-repair-budget", "900",
            "--no-diagnose-agent", "--no-triage-agent", "--no-sanitize",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    # 3 dsh calls: 1 (transport fail) + 1 (Phase 1 timeout 124) + 1 (post-full repair round!)
    assert int(counter.read_text(encoding="utf-8").strip()) == 3
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["repair_rounds_used"] == 1
    assert run_meta["full_exit"] != 5  # advisory ref audit did NOT early-stop

    # Transport retry prompt preserved full original task context
    tretry_txt = (out_dir / "transport-retry-1.prompt.txt").read_text(encoding="utf-8")
    assert "Target SoC: Ascend910B3" in tretry_txt
    assert "fast_iter.py" in tretry_txt
    assert "ORIGINAL TASK CONTEXT" in tretry_txt

    # dsh patch overrides headless 60s bash-sandbox default with FREEHAND-style timeoutMs / maxTimeoutMs
    patch_txt = (out_dir / "test-two-phase.patch.yml").read_text(encoding="utf-8")
    assert "- id: bash-sandbox" in patch_txt
    assert "timeoutMs: 120000" in patch_txt
    assert "maxTimeoutMs: 3600000" in patch_txt


def test_scheduler_priority_separate_infra_retries_and_input_gen_toggle(tmp_path: Path):
    sched = _load_script("schedule_operator_runs")
    ta = _load_script("triage_agent")

    # 1. API retry does NOT burn max_resumes=1
    st = sched.TaskState(level="level4", name="ChunkKdaBwd", out_dir=tmp_path / "kda", attempts=1, total_budget_used=1200)
    act1, nxt1 = sched.decide_followup(
        st, {"decision": "retry_api", "extra_budget_s": 3600, "evidence": {"diagnosis_fault_stage": "process"}},
        card=0, max_resumes=1, max_total_budget=21600, default_extra_budget=3600, max_infra_retries=3,
    )
    assert act1 == "requeue" and nxt1 is not None
    assert nxt1.infra_retries == 1 and nxt1.repair_resumes == 0

    # Subsequent candidate resume on 49/50 STILL allowed under max_resumes=1 and gets top priority!
    nxt1.attempts += 1
    nxt1.total_budget_used += 3600
    act2, nxt2 = sched.decide_followup(
        nxt1,
        {"decision": "resume", "extra_budget_s": 3600,
         "evidence": {"diagnosis_fault_stage": "candidate_numerical", "pass_rate": 0.98, "full_passed": 49, "full_total": 50}},
        card=1, max_resumes=1, max_total_budget=21600, default_extra_budget=3600, max_infra_retries=3,
    )
    assert act2 == "requeue" and nxt2 is not None
    assert nxt2.repair_resumes == 1
    assert nxt2.priority == 5

    # Priority ordering: 49/50 (5) < FFN 21/53 (15) < build fail (25) < fresh (50) < 0/50 multi-attempt (65+)
    p_near = sched.compute_task_priority(nxt2, {"decision": "resume", "evidence": {"pass_rate": 0.98, "full_passed": 49, "full_total": 50}})
    p_mid = sched.compute_task_priority(sched.TaskState("l4", "FFN", tmp_path), {"decision": "resume", "evidence": {"pass_rate": 0.4}})
    p_build = sched.compute_task_priority(sched.TaskState("l4", "SDPA", tmp_path), {"decision": "resume", "evidence": {"diagnosis_fault_stage": "build"}})
    p_fresh = sched.compute_task_priority(sched.TaskState("l4", "New", tmp_path))
    p_zero = sched.compute_task_priority(sched.TaskState("l4", "Hard", tmp_path, attempts=2, repair_resumes=1), {"decision": "resume", "evidence": {"pass_rate": 0.0}})
    # 0/1 complete failure (MiniMax Prefill) must NOT get priority 5 near-miss boost!
    p_zero_of_one = sched.compute_task_priority(
        sched.TaskState("l4", "MiniMax", tmp_path, attempts=1),
        {"decision": "resume", "evidence": {"pass_rate": 0.0, "full_passed": 0, "full_total": 1}},
    )
    assert p_near < p_mid < p_build < p_fresh < p_zero
    assert p_zero_of_one >= 65

    # 2. stage=input_gen gets ONE retry with disable_input_cpu=True (NPU_KB_INPUT_CPU=0), then stops
    st_ig = sched.TaskState(level="level4", name="Flux", out_dir=tmp_path / "flux", attempts=1, total_budget_used=3000)
    ig_triage = {"decision": "stop", "evidence": {"diagnosis_fault_stage": "input_gen", "solution": True, "build_gate": 0, "full_exit": 1}}
    a_ig1, n_ig1 = sched.decide_followup(
        st_ig, ig_triage, card=0, max_resumes=1, max_total_budget=21600, default_extra_budget=3600,
    )
    assert a_ig1 == "requeue" and n_ig1 is not None
    assert n_ig1.disable_input_cpu is True and n_ig1.input_gen_retries == 1 and n_ig1.eval_only is True
    n_ig1.attempts += 1
    a_ig2, n_ig2 = sched.decide_followup(
        n_ig1, ig_triage, card=1, max_resumes=1, max_total_budget=21600, default_extra_budget=3600,
    )
    assert a_ig2 == "stop" and n_ig2 is None

    # 3. BlockSparseAttnFwd regression: no-solution 124 timeout with incidental ENV_MARKERS in log -> resume (NOT retry_clean_card)
    ev_bs = {
        "operator_passed": False,
        "agent_exit": 124,
        "solution": False,
        "notes_bytes": 500,
        "diagnosis_fault_stage": "process",
        "attribution": "harness",
        "card_probe": {"probed": True, "healthy": True},
        "_log_tail": "reading card: device fault 507015 notes",
    }
    assert ta.deterministic_triage(ev_bs)["decision"] == "resume"


def test_fast_iter_bisect_and_replay_size_boundary(tmp_path: Path, monkeypatch):
    fi = _load_script("fast_iter")
    rf = _load_script("replay_full")

    workloads = [
        {"uuid": "u-64", "axes": {"B": 1, "S": 64, "D": 64}},
        {"uuid": "u-256", "axes": {"B": 1, "S": 256, "D": 64}},
        {"uuid": "u-1024", "axes": {"B": 1, "S": 1024, "D": 64}},
        {"uuid": "u-2048", "axes": {"B": 1, "S": 2048, "D": 64}},
        {"uuid": "u-8192", "axes": {"B": 1, "S": 8192, "D": 64}},
    ]
    # Fails whenever S >= 1024 (Olmo tiny PASS / large FAIL pattern)
    res = fi.bisect_workloads(
        workloads,
        lambda w: {"passed": w["axes"]["S"] < 1024, "status": "PASSED" if w["axes"]["S"] < 1024 else "RUNTIME_ERROR"},
    )
    assert res["status"] == "boundary_found"
    assert res["last_pass"]["uuid"] == "u-256"
    assert res["first_fail"]["uuid"] == "u-1024"
    assert res["param_diff"] == {"axis.S": {"pass": 256, "fail": 1024}}
    assert res["tested_count"] <= 4

    # Surface bisect boundary inside replay_full --print-next-action
    ws = tmp_path / "OlmoOp"
    (ws / "fast_eval").mkdir(parents=True)
    (ws / "analysis").mkdir(parents=True)
    (ws / "fast_eval" / "bisect.json").write_text(json.dumps(res), encoding="utf-8")
    (ws / "replay.json").write_text(json.dumps({"failed_uuids": ["u-1024", "u-2048"]}), encoding="utf-8")
    (ws / "final-feedback.jsonl").write_text(
        json.dumps({"metrics": {"passed_workloads": 2, "total_workloads": 5}, "failures": [{"workload": "u-1024", "status": "RUNTIME_ERROR"}]}) + "\n",
        encoding="utf-8",
    )
    next_act = rf.format_next_action_prompt(ws, REPO_ROOT, device="auto")
    assert "Critical size boundary" in next_act
    assert "u-256" in next_act and "u-1024" in next_act

    # Verify run_bisect syncs eval dir, sets ASCEND_RT_VISIBLE_DEVICES & PYTHONPATH, respects timeout, and restores workload.jsonl
    (ws / "workload.jsonl").write_text("\n".join(json.dumps(w) for w in workloads) + "\n", encoding="utf-8")
    staged = ws / "fast_build"
    staged.mkdir()
    captured: list[dict] = []

    monkeypatch.setattr(fi, "sync_eval_dir", lambda t, s, sel, dev: (ws / "fast_eval"))
    def _fake_iso(fast_dir, item, dev, env, per_case_t):
        captured.append({"dev": dev, "vis": env.get("ASCEND_RT_VISIBLE_DEVICES"), "pyp": env.get("PYTHONPATH", ""), "t": per_case_t})
        ok = item["axes"]["S"] < 1024
        st = "PASSED" if ok else "RUNTIME_ERROR"
        return ([{"workload": item, "evaluation": {"status": st}}], [{"workload": item["uuid"], "status": st}], "", "", 0 if ok else 1, fast_dir / "plog")
    monkeypatch.setattr(fi, "_run_isolated_one", _fake_iso)
    rb = fi.run_bisect(ws, staged, device="3", timeout=420)
    assert rb["status"] == "boundary_found"
    assert captured and all(c["vis"] == "3" and "npu-kernelbench/src" in c["pyp"] and c["t"] == 420 for c in captured)
    restored = [json.loads(ln) for ln in (ws / "fast_eval" / "workload.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(restored) == len(workloads)


def test_pipeline_audit_sigpipe_transport_stale_feedback_and_triage_guards(tmp_path: Path):
    ta = _load_script("triage_agent")
    sched = _load_script("schedule_operator_runs")
    npu = _load_script("npu_pool")

    # 1. SIGPIPE regression: large (>150KB) dsh output containing TRANSPORT error must STILL retry under pipefail
    task_dir = tmp_path / "BigLogOp"
    _make_sample_task(task_dir)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    out_dir = tmp_path / "out_sigpipe"
    ws = out_dir / "workspace"
    _make_sample_task(ws)
    # Seed a STALE final-feedback.jsonl claiming operator_passed=True!
    (ws / "final-feedback.jsonl").write_text(
        json.dumps({"metrics": {"operator_passed": True, "passed_workloads": 50, "total_workloads": 50}}) + "\n",
        encoding="utf-8",
    )

    fake_bin = tmp_path / "fakebin_sp"
    fake_bin.mkdir()
    cnt = tmp_path / "cnt_sp.txt"
    (fake_bin / "timeout").write_text(
        "#!/usr/bin/env bash\nwhile [[ \"$1\" == -* ]]; do shift; done\nshift\nexec \"$@\"\n",
        encoding="utf-8",
    )
    (fake_bin / "timeout").chmod(0o755)
    # Call 1 prints TRANSPORT error THEN >150KB of JSON padding inside the last 80 lines (triggers SIGPIPE in old pipe!)
    # Call 2 exits 0 WITHOUT writing solution.json (so FULL_RC=2 must NOT falsely mark IS_PASS=1 from stale final-feedback!)
    (fake_bin / "dsh").write_text(
        "#!/usr/bin/env bash\n"
        f"N=0; [[ -f \"{cnt}\" ]] && N=$(cat \"{cnt}\")\n"
        "N=$((N + 1))\n"
        f"echo \"$N\" > \"{cnt}\"\n"
        "if [[ \"$N\" -eq 1 ]]; then\n"
        "  echo 'dsh: TRANSPORT: Connection error.' >&2\n"
        "  python3 -c 'for i in range(40): print(\"X\" * 5000)'\n"
        "  exit 1\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    (fake_bin / "dsh").chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ASCENDC_KB"] = str(tmp_path / "kb_sp.sqlite")
    env["SEAM_TRANSPORT_BACKOFF_S"] = "0"

    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task_dir), str(kb_dir),
            "--target-soc", "Ascend910B3", "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--run-id", "test-sigpipe",
            "--resume", "--task-budget", "3600", "--repair-rounds", "0",
            "--skip-ref-audit", "--no-diagnose-agent", "--no-triage-agent", "--no-sanitize",
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert int(cnt.read_text(encoding="utf-8").strip()) >= 2  # transport retry actually fired!
    assert (out_dir / "dsh-last.log").is_file()
    # Stale final-feedback.jsonl MUST NOT cause false triage='done' when FULL_RC=2 (no solution)
    triage_out = json.loads((ws / "triage.json").read_text(encoding="utf-8"))
    assert triage_out["decision"] != "done"

    # 2. Triage pooled input_gen + api_hit guards + safe int parsing
    # Pooled mode (card_healthy=None) + input_gen -> stop (so scheduler activates NPU_KB_INPUT_CPU=0!)
    ev_pool_ig = {
        "operator_passed": False,
        "diagnosis_fault_stage": "input_gen",
        "attribution": "environment",
        "card_probe": {"probed": False, "card": None, "healthy": None},
    }
    assert ta.deterministic_triage(ev_pool_ig)["decision"] == "stop"

    # Scheduler also handles pooled input_gen even if decision came as retry_clean_card
    st_ig = sched.TaskState("level4", "Flux", tmp_path / "flux", attempts=1, total_budget_used=1000)
    a_ig, n_ig = sched.decide_followup(
        st_ig,
        {"decision": "retry_clean_card", "extra_budget_s": "3600s",
         "evidence": {"diagnosis_fault_stage": "input_gen", "solution": False, "card_probe": {"healthy": None}}},
        card=-1, max_resumes=1, max_total_budget=21600, default_extra_budget=3600,
    )
    assert a_ig == "requeue" and n_ig is not None and n_ig.disable_input_cpu is True

    # 124 timeout with 'transport retry' text in log must NOT be misclassified as retry_api
    ev_124 = {
        "operator_passed": False,
        "agent_exit": 124,
        "dsh_api_error": False,
        "solution": False,
        "notes_bytes": 0,
        "_log_tail": "transport retry 1/5: previous dsh exited rc=1",
        "_dsh_tail": "",
    }
    assert ta.deterministic_triage(ev_124)["decision"] == "stop"

    # Resumed partial solution (full_passed=40) dying on API outage -> retry_api (NOT burning repair resume)
    ev_partial_api = {
        "operator_passed": False,
        "agent_exit": 1,
        "dsh_api_error": True,
        "solution": True,
        "full_passed": 40,
        "full_total": 50,
    }
    assert ta.deterministic_triage(ev_partial_api)["decision"] == "retry_api"

    # 3. run_with_pg_timeout kills child group cleanly on timeout
    rc, _o, _e, to = npu.run_with_pg_timeout([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.3, grace_s=0.5)
    assert to is True and rc == 124


def test_pipeline_audit_explain_diagnose_replay_task_card_and_review(tmp_path: Path):
    import torch

    ef = _load_script("explain_failure")
    da = _load_script("diagnose_agent")
    rf = _load_script("replay_full")
    mtc = _load_script("make_task_card")
    fp = _load_script("fast_probe")
    rs = _load_script("run_sanitizer")

    # 1. diagnose_agent never lets probe input_gen override E3_numerical
    d_num = da._deterministic_diagnosis({
        "class": "E3_numerical",
        "reason": "45 INCORRECT_NUMERICAL",
        "first_failure": {"uuid": "u1", "status": "INCORRECT_NUMERICAL", "stage": "input_gen"},
    })
    assert d_num["fault_stage"] == "candidate_numerical"

    # 2. pass_vs_fail_diff excludes untested missing_workloads on incomplete final eval
    ws = tmp_path / "PartialFull"
    _make_sample_task(ws)
    mtc.make_card(ws, ws / "task_card")
    diff = ef.pass_vs_fail_diff(ws, {
        "feedback_source": "final",
        "tested_uuids": [],
        "missing_workloads": ["u-large", "u-empty", "u-nonlast", "u-tail", "u-med"],
        "failures": [{"workload": "u-tiny", "status": "RUNTIME_ERROR"}],
    })
    assert diff["passed_count"] == 0 and diff["failed_count"] == 1

    # 3. replay_full routes to build FIRST when build_gate failed even if stale replay.json has failed_uuids
    out_root = tmp_path / "BuildBroken"
    bws = out_root / "workspace"
    (bws / "analysis").mkdir(parents=True)
    (out_root / "run.json").write_text(json.dumps({"build_gate": 1}), encoding="utf-8")
    (bws / "replay.json").write_text(json.dumps({"failed_uuids": ["old-u1"]}), encoding="utf-8")
    (bws / "analysis" / "diagnosis.json").write_text(json.dumps({"fault_stage": "build", "root_cause": "DataCopyPad 4-arg"}), encoding="utf-8")
    (bws / "analysis" / "evidence.json").write_text(json.dumps({"class": "E0_build", "build_error": {"file": "k.cpp", "line": 42, "message": "err"}}), encoding="utf-8")
    na = rf.format_next_action_prompt(bws, REPO_ROOT, device="auto")
    assert "fast_iter.py build" in na and "old-u1" not in na

    # 4. make_task_card resolves symbolic axes-based L4 workloads
    l4_def = {
        "name": "ChunkKda",
        "inputs": {"q": {"shape": ["B", "S", "H", "D"], "dtype": "float16"}},
        "outputs": {"o": {"shape": ["B", "S", "H", "D"], "dtype": "float16"}},
    }
    l4_wl = {"uuid": "kda-1", "axes": {"B": 2, "S": 128, "H": 4, "D": 65}, "inputs": {}}
    c_info = mtc.classify(l4_wl, definition=l4_def)
    assert c_info["max_numel"] == 2 * 128 * 4 * 65
    assert c_info["tail"] is True  # 65 * 2 bytes = 130 % 32 != 0
    assert c_info["dtypes"] == ["float16"] and c_info["ranks"] == [4]

    # 5. fast_probe catches +inf vs -inf sign mismatch
    c_t = torch.tensor([float("inf"), 1.0])
    r_t = torch.tensor([float("-inf"), 1.0])
    err_sum = fp.summarize_tensor_error([c_t], [r_t], atol=1e-3, rtol=1e-3)[0]
    assert err_sum["mismatch_count"] == 1 and err_sum["max_error_coord"] == [0]

    # 6. patch_cmake_for_debug injects -g into multiline/commented ascendc_compile_options even if host -g exists
    cm = "add_compile_options(-g)\nascendc_compile_options(kernel\n  -O2 # opt\n)\n"
    patched = rs.patch_cmake_for_debug(cm)
    assert "\n  -g)" in patched

    # 7. review_solution handles malformed solution.json + stale candidate_id in fast_eval/result.json
    rws = tmp_path / "RevOp"
    (rws / "op_kernel").mkdir(parents=True)
    (rws / "fast_eval").mkdir(parents=True)
    (rws / "solution.json").write_text("{broken json", encoding="utf-8")
    (rws / "fast_eval" / "result.json").write_text(json.dumps({"status": "passed", "candidate_id": "oldhash", "tested_uuids": ["u1"]}), encoding="utf-8")
    p_rev = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(rws), "--output", str(rws / "review.json")],
        capture_output=True, text=True, check=False,
    )
    assert p_rev.returncode == 1
    rev_data = json.loads((rws / "review.json").read_text(encoding="utf-8"))
    assert any("invalid JSON" in c for c in rev_data["critical"])


def test_make_task_card_unfolds_reference_and_ranks_standalone_kb_samples(tmp_path: Path):
    build_mod = _load_script("build_ascendc_kb")
    card_mod = _load_script("make_task_card")

    raw_examples = tmp_path / "raw_examples"
    # Production repo example (should rank AFTER cann-samples)
    prod_kernel = raw_examples / "ops-math" / "matmul_custom" / "op_kernel" / "matmul_custom.cpp"
    prod_kernel.parent.mkdir(parents=True)
    prod_kernel.write_text(
        "__aicore__ inline void RunProd() { Matmul<a,b,c> mm; }\n",
        encoding="utf-8",
    )
    # Standalone minimal example (should rank FIRST)
    sample_kernel = raw_examples / "cann-samples" / "operator" / "matmul_custom" / "op_kernel" / "matmul_custom.cpp"
    sample_kernel.parent.mkdir(parents=True)
    sample_kernel.write_text(
        "__aicore__ inline void RunSample() { Matmul<a,b,c> mm; }\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "kb_rank.sqlite"
    build_mod.build_kb(
        output_db=db_path,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=tmp_path / "empty_docs",
        raw_examples_dir=raw_examples,
        cann_include=None,
    )

    task = tmp_path / "MatmulCustom"
    _make_sample_task(task)
    djson = json.loads((task / "definition.json").read_text(encoding="utf-8"))
    djson["name"] = "MatmulCustom"
    djson["reference"] = "import torch\n\ndef run(x):\n    return x * 2.0\n"
    djson["custom_inputs"] = "import torch\n\ndef custom_inputs(axes, device):\n    return {'x': torch.ones((4,), device=device)}\n"
    (task / "definition.json").write_text(json.dumps(djson), encoding="utf-8")

    card_mod.make_card(task, task / "task_card", db_path=db_path)

    ref_py = task / "task_card" / "reference.py"
    ci_py = task / "task_card" / "custom_inputs.py"
    assert ref_py.is_file()
    assert ci_py.is_file()
    ref_text = ref_py.read_text(encoding="utf-8")
    assert "def run(x):" in ref_text and "READ-ONLY spec" in ref_text
    assert "def custom_inputs(axes, device):" in ci_py.read_text(encoding="utf-8")

    ctx_text = (task / "task_card" / "kb_context.md").read_text(encoding="utf-8")
    assert "standalone sample" in ctx_text
    assert "production repo — logic ref only" in ctx_text
    assert ctx_text.index("cann-samples") < ctx_text.index("ops-math")

    # Even when ops-math has 10 EXACT `matmul` files (> limit=6), query_example("matmul") and
    # make_task_card MUST still surface cann-samples/matmul_custom FIRST!
    for i in range(10):
        p = raw_examples / "ops-math" / "matmul" / "op_kernel" / f"mm_v{i}.cpp"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"__aicore__ inline void MmV{i}() {{ Matmul<a,b,c> mm; }}\n", encoding="utf-8")
    db_many = tmp_path / "kb_many.sqlite"
    build_mod.build_kb(
        output_db=db_many,
        cards_dir=REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards",
        raw_docs_dir=tmp_path / "empty_docs",
        raw_examples_dir=raw_examples,
        cann_include=None,
    )
    qmod = _load_script("query_kb")
    mm_res = qmod.query_example(db_many, "matmul", limit=6)
    assert mm_res["results"] and mm_res["results"][0]["repo"] == "cann-samples"
    assert any(r["repo"] == "ops-math" and r["op_name"] == "matmul" for r in mm_res["results"])

    # Also verify --refresh-kb-only regenerates reference.py & preloads Matmul card from reference_code
    task2 = tmp_path / "OpaqueBlockOp"
    _make_sample_task(task2)
    d2 = json.loads((task2 / "definition.json").read_text(encoding="utf-8"))
    d2["name"] = "OpaqueBlockOp"
    d2["reference"] = "import torch\ndef run(a, b):\n    return torch.matmul(a, b)\n"
    (task2 / "definition.json").write_text(json.dumps(d2), encoding="utf-8")
    (task2 / "task_card").mkdir(parents=True)
    (task2 / "task_card" / "boundary_profile.json").write_text("{}", encoding="utf-8")
    subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "make_task_card.py"),
            "--task", str(task2), "--output", str(task2 / "task_card"),
            "--kb-db", str(db_many), "--refresh-kb-only",
        ],
        capture_output=True, text=True, check=True,
    )
    assert (task2 / "task_card" / "reference.py").is_file()
    ctx2 = (task2 / "task_card" / "kb_context.md").read_text(encoding="utf-8")
    assert "05_matmul_hf32_fp32_splitk.md" in ctx2
    assert "cann-samples" in ctx2 and ctx2.index("cann-samples") < ctx2.index("ops-math")

    # review_solution warns on torch.matmul in main.py while allowing torch.empty + custom TORCH_LIBRARY namespace,
    # and flags Python SyntaxError in main.py as critical!
    rev_ws = tmp_path / "RevApiCheck"
    (rev_ws / "op_kernel").mkdir(parents=True)
    (rev_ws / "op_kernel" / "k.cpp").write_text("void k() {}\n", encoding="utf-8")
    main_ok = (
        "import torch\n"
        "def run(x):\n"
        "    tmp = torch.empty((4,), dtype=torch.float32, device=x.device)\n"
        "    return torch.ops.my_custom_ns.stage1(x, tmp)\n"
    )
    (rev_ws / "main.py").write_text(main_ok, encoding="utf-8")
    (rev_ws / "solution.json").write_text(
        json.dumps({"sources": [{"path": "main.py", "content": main_ok}, {"path": "op_kernel/k.cpp", "content": "void k() {}\n"}]}),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(rev_ws)], check=True)
    rep_ok = json.loads((rev_ws / "review.json").read_text(encoding="utf-8"))
    assert not any("unauthorized torch/torch_npu API" in w for w in rep_ok["warnings"])

    main_bad = "import torch\ndef run(x):\n    return torch.matmul(x, x)\n"
    (rev_ws / "main.py").write_text(main_bad, encoding="utf-8")
    (rev_ws / "solution.json").write_text(
        json.dumps({"sources": [{"path": "main.py", "content": main_bad}, {"path": "op_kernel/k.cpp", "content": "void k() {}\n"}]}),
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(rev_ws)], check=True)
    rep_bad = json.loads((rev_ws / "review.json").read_text(encoding="utf-8"))
    assert any("torch.matmul" in w for w in rep_bad["warnings"])

    main_syn = "def run(x:\n    return x\n"
    (rev_ws / "main.py").write_text(main_syn, encoding="utf-8")
    (rev_ws / "solution.json").write_text(
        json.dumps({"sources": [{"path": "main.py", "content": main_syn}, {"path": "op_kernel/k.cpp", "content": "void k() {}\n"}]}),
        encoding="utf-8",
    )
    p_syn = subprocess.run([sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(rev_ws)], check=False)
    assert p_syn.returncode == 1
    rep_syn = json.loads((rev_ws / "review.json").read_text(encoding="utf-8"))
    assert any("syntax error" in c.lower() for c in rep_syn["critical"])


def test_scheduler_resume_existing_detects_real_and_symlinked_workspaces(tmp_path: Path):
    sched = _load_script("schedule_operator_runs")

    # 1. Empty / missing workspace -> False (fresh run)
    fresh_out = tmp_path / "out" / "level4" / "FreshOp"
    assert sched.should_resume_existing(fresh_out) is False
    (fresh_out / "workspace").mkdir(parents=True)
    assert sched.should_resume_existing(fresh_out) is False

    # 2. Workspace with solution.json -> True
    res_out = tmp_path / "out" / "level4" / "SlaFwd"
    (res_out / "workspace").mkdir(parents=True)
    (res_out / "workspace" / "solution.json").write_text("{}", encoding="utf-8")
    assert sched.should_resume_existing(res_out) is True

    # 3. Symlinked workspace with best/solution.json -> True
    old_ws = tmp_path / "old_run" / "workspace"
    (old_ws / "best").mkdir(parents=True)
    (old_ws / "best" / "solution.json").write_text("{}", encoding="utf-8")
    sym_out = tmp_path / "out" / "level4" / "MsaSparse"
    sym_out.mkdir(parents=True)
    (sym_out / "workspace").symlink_to(old_ws)
    assert sched.should_resume_existing(sym_out) is True

    # 4. CLI accepts --resume-existing cleanly (empty task list exits 0)
    tasks_json = tmp_path / "empty_tasks.json"
    tasks_json.write_text("[]", encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPTS_DIR / "schedule_operator_runs.py"),
            "--tasks", str(tasks_json),
            "--data-root", str(tmp_path),
            "--kernelbench-root", str(tmp_path),
            "--output-root", str(tmp_path / "out"),
            "--resume-existing",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_general_instruments_branch_coverage_microscope_grouping_initcheck_and_scheduler_cleanup(tmp_path: Path, monkeypatch):
    import shutil
    import signal
    import time
    import torch

    mtc = _load_script("make_task_card")
    fp = _load_script("fast_probe")
    ef = _load_script("explain_failure")
    rf = _load_script("replay_full")

    # 1. make_task_card covers optional_present combos, discrete scalar attrs, and per-dtype largest cases
    t_dir = tmp_path / "MultiBranchOp"
    t_dir.mkdir()
    definition = {
        "name": "MultiBranchOp",
        "inputs": {
            "x": {"type": "tensor", "dtype": "float16"},
            "mask": {"type": "tensor", "dtype": "bool", "optional": True},
            "pse": {"type": "tensor", "dtype": "float16", "optional": True},
            "mode": {"type": "scalar", "dtype": "int"},
        },
        "outputs": {"y": {"type": "tensor", "dtype": "float16"}},
        "reference": "def run(x, mask=None, pse=None, mode=0):\n    return x\n",
    }
    (t_dir / "definition.json").write_text(json.dumps(definition), encoding="utf-8")
    wls = [
        {"uuid": "u-m0-base", "inputs": {"x": {"shape": [2, 16], "dtype": "float16"}, "mode": {"type": "scalar", "value": 0}, "seq_lens": {"type": "scalar", "value": [16]}}},
        {"uuid": "u-m1-mask", "inputs": {"x": {"shape": [2, 32], "dtype": "float16"}, "mask": {"shape": [2, 32], "dtype": "bool"}, "mode": {"type": "scalar", "value": 1}, "seq_lens": {"type": "scalar", "value": [16, 32]}}},
        {"uuid": "u-m2-pse", "inputs": {"x": {"shape": [2, 32], "dtype": "float16"}, "pse": {"shape": [2, 32], "dtype": "float16"}, "mode": {"type": "scalar", "value": 2}}},
        {"uuid": "u-m3-both", "inputs": {"x": {"shape": [4, 32], "dtype": "float16"}, "mask": {"shape": [4, 32], "dtype": "bool"}, "pse": {"shape": [4, 32], "dtype": "float16"}, "mode": {"type": "scalar", "value": 2}}},
        {"uuid": "u-m4-mode4", "inputs": {"x": {"shape": [4, 64], "dtype": "float16"}, "mode": {"type": "scalar", "value": 4}}},
        {"uuid": "u-m5-both2", "inputs": {"x": {"shape": [8, 32], "dtype": "float16"}, "mask": {"shape": [8, 32], "dtype": "bool"}, "pse": {"shape": [8, 32], "dtype": "float16"}, "mode": {"type": "scalar", "value": 3}}},
        {"uuid": "u-fp32-sm", "inputs": {"x": {"shape": [4, 32], "dtype": "float32"}, "mode": {"type": "scalar", "value": 0}}},
        {"uuid": "u-int8-sm", "inputs": {"x": {"shape": [4, 32], "dtype": "int8"}, "mode": {"type": "scalar", "value": 0}}},
        {"uuid": "u-int8-lg", "inputs": {"x": {"shape": [256, 512], "dtype": "int8"}, "mode": {"type": "scalar", "value": 0}}},
        {"uuid": "u-fp16-lg", "inputs": {"x": {"shape": [512, 512], "dtype": "float16"}, "mode": {"type": "scalar", "value": 0}}},
    ]
    # Add a third optional input (scale) so its combo is not coincidentally consumed by dtype:bool
    definition["inputs"]["scale"] = {"type": "tensor", "dtype": "float16", "optional": True}
    (t_dir / "definition.json").write_text(json.dumps(definition), encoding="utf-8")
    wls[5]["inputs"]["scale"] = {"shape": [8, 32], "dtype": "float16"}
    (t_dir / "workload.jsonl").write_text("\n".join(json.dumps(w) for w in wls) + "\n", encoding="utf-8")
    mtc.make_card(t_dir, t_dir / "task_card")

    bp = json.loads((t_dir / "task_card" / "boundary_profile.json").read_text(encoding="utf-8"))
    assert set(bp["optional_inputs"]) >= {"mask", "pse", "scale"}
    assert "mask,pse,scale" in bp["optional_combos"] and "pse" in bp["optional_combos"]
    req_rows = list(csv.DictReader((t_dir / "task_card" / "required_cases.csv").open(encoding="utf-8")))
    req_uuids = {r["uuid"] for r in req_rows}
    req_reasons = {r["reason"] for r in req_rows}
    assert {"u-m0-base", "u-m1-mask", "u-m2-pse", "u-m5-both2", "u-int8-lg", "u-fp16-lg"}.issubset(req_uuids)
    assert any(r.startswith("optional:") for r in req_reasons)
    assert any(r.startswith("attr:mode=") for r in req_reasons)
    assert any(r.startswith("largest:int8") for r in req_reasons)

    # Bounded --suite gate --limit 4 MUST retain both Tier 1 (tiny) and Tier 4 (largest)
    fi_mod = _load_script("fast_iter")
    gate4 = fi_mod.select_suite(t_dir, wls, "gate", 4, "")
    gate4_ids = [str(w["uuid"]) for w in gate4]
    assert len(gate4_ids) == 4
    assert gate4_ids[0] == "u-m0-base" and gate4_ids[-1] == "u-fp16-lg"
    # _parse_probe_output preserves repeatability and ref/cand timing stopwatches
    parsed_tr, _ = fi_mod._parse_probe_output(
        json.dumps({
            "workload": "u1", "status": "INCORRECT_NUMERICAL",
            "repeatability": {"reference": {"deterministic": False}},
            "ref_time_s": 0.12, "cand_time_s": 4.85,
        }),
        is_fast_build=True,
    )
    assert parsed_tr[0]["evaluation"]["repeatability"]["reference"]["deterministic"] is False
    assert parsed_tr[0]["evaluation"]["ref_time_s"] == 0.12
    assert parsed_tr[0]["evaluation"]["cand_time_s"] == 4.85

    # 2. fast_probe raw microscope: matched_ratio, cap_exceeded_count, value_range, top_errors, and repeatability
    ref = torch.ones((4, 8), dtype=torch.float32) * 10.0
    cand = ref.clone()
    cand[1, 3] = 0.0    # abs=10.0
    cand[2, 5] = 20.0   # abs=10.0
    cand[3, 7] = 10.5   # abs=0.5 (within cap=1.0, fails tol)
    det = fp.summarize_tensor_error(
        [cand], [ref], atol=1e-3, rtol=1e-3, max_error_cap=1.0,
        eval_status="INCORRECT_NUMERICAL", required_ratio=0.99, top_k=5,
    )[0]
    assert det["matched_ratio"] == round(1.0 - 3 / 32, 6)
    assert det["required_matched_ratio"] == 0.99
    assert det["cap_exceeded_count"] == 2
    assert det["cand_stats"]["min"] == 0.0 and det["cand_stats"]["max"] == 20.0
    assert det["ref_stats"]["min"] == 10.0 and det["ref_stats"]["max"] == 10.0
    assert len(det["top_errors"]) == 3
    assert det["top_errors"][0]["abs_err"] == 10.0

    rep_same = fp.compare_tensor_runs([ref], [ref.clone()])
    assert rep_same["deterministic"] is True and rep_same["diff_count"] == 0
    rep_diff = fp.compare_tensor_runs([ref], [cand])
    assert rep_diff["deterministic"] is False and rep_diff["diff_count"] == 3 and rep_diff["max_abs_diff"] == 10.0

    # 3. explain_failure GROUP BY metadata + initcheck on E3_numerical NaN + replay_full rendering
    out_ef = tmp_path / "ef_run"
    ws_ef = out_ef / "workspace"
    shutil.copytree(t_dir, ws_ef)
    (out_ef / "run.json").write_text(json.dumps({"task": "MultiBranchOp", "agent_exit": 0, "build_gate": 0, "full_exit": 1}))
    (ws_ef / "final-feedback.jsonl").write_text(
        json.dumps({
            "kind": "full",
            "status": "completed",
            "summary": "full 3/6 passed (complete)",
            "attribution": "candidate",
            "metrics": {"operator_passed": False, "passed_workloads": 3, "total_workloads": 6, "statuses": {"PASSED": 3, "INCORRECT_NUMERICAL": 3}},
            "failures": [
                {"workload": "u-fp32-sm", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 65536.0},
                {"workload": "u-m1-mask", "status": "INCORRECT_NUMERICAL", "has_nan": True, "max_absolute_error": 10.0},
                {"workload": "u-int8-lg", "status": "INCORRECT_NUMERICAL", "has_nan": True, "max_absolute_error": 1e7},
            ],
        }) + "\n",
        encoding="utf-8",
    )
    san_calls: list[tuple[str, str]] = []

    def fake_san(task, uuid, tool, device, out_dir, timeout=180):
        san_calls.append((uuid, tool))
        return {"available": True, "status": "errors_found", "tool": tool, "uuid": uuid, "error_count": 1, "first_error": "uninitialized read"}

    probe_repeats_seen: list[int] = []

    def fake_probe(t, u, d, timeout=120, repeat=1):
        probe_repeats_seen.append(int(repeat))
        return {
            "uuid": u, "status": "INCORRECT_NUMERICAL", "stage": "candidate",
            "error_details": [det],
            "repeatability": {"reference": rep_same, "candidate": rep_same} if repeat >= 2 else None,
            "ref_time_s": 0.25, "cand_time_s": 1.75,
        }

    monkeypatch.setattr(ef, "run_conditional_sanitizer", fake_san)
    monkeypatch.setattr(ef, "probe_one", fake_probe)
    # Default --probe --sanitize on E3_numerical stays lightweight (AI decides whether to opt into repeat/initcheck)
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws_ef), "--probe", "--sanitize", "--no-notes"])
    assert ef.main() == 0
    assert san_calls == [] and probe_repeats_seen == [1]

    # Explicit opt-in --repeat 2 --sanitizer-tool initcheck runs both and targets smallest NaN UUID (u-m1-mask)
    monkeypatch.setattr(
        sys,
        "argv",
        ["explain_failure.py", "--task", str(ws_ef), "--probe", "--repeat", "2", "--sanitize", "--sanitizer-tool", "initcheck", "--no-notes"],
    )
    assert ef.main() == 0
    assert san_calls and san_calls[0][1] == "initcheck" and san_calls[0][0] == "u-m1-mask"
    assert probe_repeats_seen[-1] == 2

    ev_json = json.loads((ws_ef / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert len(ev_json["failure_groups"]) == 3
    fc_md = (ws_ef / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    assert "Failure Groups (GROUP BY" in fc_md
    assert "Repeatability Probe" in fc_md
    assert "top_errors:" in fc_md
    assert "probe_timing_s: ref=0.25, cand=1.75" in fc_md

    (ws_ef / "replay.json").write_text(json.dumps({"failed_uuids": ["u-fp32-sm", "u-m1-mask", "u-int8-lg"]}), encoding="utf-8")
    na_txt = rf.format_next_action_prompt(ws_ef, REPO_ROOT, device="0")
    assert "Failure groups" in na_txt
    assert "Repeatability (2x same input)" in na_txt
    assert "Top error samples" in na_txt
    # replay_full must surface initcheck finding even when san_uid (u-m1-mask) != target_uuid (u-fp32-sm)
    assert "Sanitizer (initcheck, uuid=u-m1-mask)" in na_txt

    # 4. schedule_operator_runs --batch-timeout & SIGTERM cleanly kill child process groups (zero orphans)
    def _is_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    fake_runner = tmp_path / "fake_runner.sh"
    child_pid_file = tmp_path / "grandchild.pid"
    fake_runner.write_text(
        "#!/usr/bin/env bash\n"
        f"sleep 60 &\n"
        f"echo $! > \"{child_pid_file}\"\n"
        "wait\n",
        encoding="utf-8",
    )
    fake_runner.chmod(0o755)
    tasks_file = tmp_path / "sig_tasks.json"
    tasks_file.write_text(json.dumps([["level4", "SlowOp"]]), encoding="utf-8")

    # 4a. --batch-timeout 2
    sched_out_bt = tmp_path / "sched_bt"
    wrapper_bt = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        f"import schedule_operator_runs as s; from pathlib import Path; "
        f"s.RUNNER = Path({str(fake_runner)!r}); "
        f"sys.argv = ['schedule_operator_runs.py', '--tasks', {str(tasks_file)!r}, "
        f"'--data-root', {str(tmp_path)!r}, '--kernelbench-root', {str(tmp_path)!r}, "
        f"'--output-root', {str(sched_out_bt)!r}, '--pooled', '--cards', '0', '--workers', '1', "
        f"'--stagger-seconds', '0', '--batch-timeout', '2']; "
        f"raise SystemExit(s.main())"
    )
    p_bt = subprocess.run([sys.executable, "-c", wrapper_bt], capture_output=True, text=True, timeout=20, check=False)
    assert p_bt.returncode == 124
    assert (sched_out_bt / "summary.json").is_file()
    assert json.loads((sched_out_bt / "summary.json").read_text(encoding="utf-8"))[0]["status"] == "stopped_batch_timeout"
    if child_pid_file.is_file():
        assert not _is_alive(int(child_pid_file.read_text(encoding="utf-8").strip()))

    # 4b. SIGTERM sent directly to scheduler propagates to child session & leaves zero orphan grandchild
    child_pid_file.unlink(missing_ok=True)
    sched_out_sig = tmp_path / "sched_sig"
    wrapper_sig = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        f"import schedule_operator_runs as s; from pathlib import Path; "
        f"s.RUNNER = Path({str(fake_runner)!r}); "
        f"sys.argv = ['schedule_operator_runs.py', '--tasks', {str(tasks_file)!r}, "
        f"'--data-root', {str(tmp_path)!r}, '--kernelbench-root', {str(tmp_path)!r}, "
        f"'--output-root', {str(sched_out_sig)!r}, '--pooled', '--cards', '0', '--workers', '1', "
        f"'--stagger-seconds', '0']; "
        f"raise SystemExit(s.main())"
    )
    p_sig = subprocess.Popen([sys.executable, "-c", wrapper_sig], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 10.0
        while time.time() < deadline and not child_pid_file.is_file():
            time.sleep(0.1)
        assert child_pid_file.is_file(), "fake runner never started grandchild"
        gpid = int(child_pid_file.read_text(encoding="utf-8").strip())
        p_sig.send_signal(signal.SIGTERM)
        rc_sig = p_sig.wait(timeout=15)
        assert rc_sig == 143
        assert (sched_out_sig / "summary.json").is_file()
        assert not _is_alive(gpid), f"orphan grandchild {gpid} survived scheduler SIGTERM!"
    finally:
        if p_sig.poll() is None:
            p_sig.kill()
            p_sig.wait(timeout=5)


def test_resume_schema_upgrade_regression_memory_and_stagnation_breaker(tmp_path: Path):
    """Verify the 3 general loop-closing mechanisms:
    1) make_task_card --upgrade-if-stale upgrades legacy cards without optional_present while preserving custom hooks;
    2) replay_full cumulative regression_uuids + fast_iter --suite auto ordering prevents whack-a-mole regressions;
    3) replay_full detect_stagnation detects zero-progress / oscillating runs and lifts HIGH-PASS-RATE GUARDRAIL.
    """
    card_mod = _load_script("make_task_card")
    rf = _load_script("replay_full")
    fi = _load_script("fast_iter")

    # 1. make_task_card --upgrade-if-stale upgrades legacy task_card and preserves custom hooks
    task = tmp_path / "UpgradeOp"
    _make_sample_task(task)
    # Add an optional input to definition.json + workloads so optional_present is meaningful
    defn = json.loads((task / "definition.json").read_text(encoding="utf-8"))
    defn["inputs"]["bias"] = {"shape": None, "dtype": "float16"}
    (task / "definition.json").write_text(json.dumps(defn), encoding="utf-8")
    out_card = task / "task_card"
    card_mod.make_card(task, out_card)
    # Simulate legacy schema (no optional_present column, no optional_inputs in boundary_profile.json)
    (out_card / "cases.csv").write_text("uuid,dtypes,ranks,max_numel,tail,empty,non_last,attrs,shapes\nu1,float16,2,16,0,0,0,{},x=[4,4]\n", encoding="utf-8")
    bp = json.loads((out_card / "boundary_profile.json").read_text(encoding="utf-8"))
    bp.pop("optional_inputs", None)
    (out_card / "boundary_profile.json").write_text(json.dumps(bp), encoding="utf-8")
    custom_prep = "def prepare(workload, device='npu:0', seed=200):\n    if workload.get('uuid') == 'skip':\n        return None\n    return []\n"
    custom_mod = "CUSTOM_MARKER = 123\n"
    (out_card / "validation" / "prepare_inputs.py").write_text(custom_prep, encoding="utf-8")
    (out_card / "validation" / "module.py").write_text(custom_mod, encoding="utf-8")

    proc_up = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "make_task_card.py"), "--task", str(task), "--output", str(out_card), "--upgrade-if-stale"],
        capture_output=True, text=True, check=True,
    )
    res_up = json.loads(proc_up.stdout)
    assert res_up["upgraded"] is True
    assert "optional_present" in (out_card / "cases.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "optional_inputs" in json.loads((out_card / "boundary_profile.json").read_text(encoding="utf-8"))
    assert (out_card / "validation" / "prepare_inputs.py").read_text(encoding="utf-8") == custom_prep
    assert (out_card / "validation" / "module.py").read_text(encoding="utf-8") == custom_mod

    # Second run is a fast no-op (upgraded=False)
    proc_noop = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "make_task_card.py"), "--task", str(task), "--output", str(out_card), "--upgrade-if-stale"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(proc_noop.stdout)["upgraded"] is False

    # 2. Cumulative regression_uuids + oscillating stagnation breaker (whack-a-mole: FFN-034 -> FFN-004)
    ws = tmp_path / "OscOp"
    ws.mkdir()
    (ws / "workloads.jsonl").write_text(
        "\n".join([
            json.dumps({"uuid": "op-001", "inputs": {"x": {"shape": [4, 4], "dtype": "float16"}}}),
            json.dumps({"uuid": "op-004", "inputs": {"x": {"shape": [96, 752], "dtype": "bfloat16"}}}),
            json.dumps({"uuid": "op-034", "inputs": {"x": {"shape": [32, 64], "dtype": "float16"}}}),
            json.dumps({"uuid": "op-050", "inputs": {"x": {"shape": [256, 256], "dtype": "float16"}}}),
        ]) + "\n",
        encoding="utf-8",
    )
    run1 = {
        "status": "failed",
        "summary": "52/53 passed",
        "metrics": {"passed_workloads": 52, "total_workloads": 53, "workload_pass_rate": 52 / 53, "operator_passed": False},
        "failures": [{"workload": "op-034", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 12.0}],
    }
    (ws / "final-feedback.jsonl").write_text(json.dumps(run1) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "replay_full.py"), "--task", str(ws), "--device", "0"],
        capture_output=True, text=True, check=True,
    )
    r1 = json.loads((ws / "replay.json").read_text(encoding="utf-8"))
    assert r1["failed_uuids"] == ["op-034"]
    assert r1["regression_uuids"] == []
    assert r1["stagnation"]["stagnated"] is False
    na1 = rf.format_next_action_prompt(ws, REPO_ROOT, device="0")
    assert "HIGH-PASS-RATE GUARDRAIL" in na1
    assert "STAGNATION BREAKER" not in na1

    # Run 2 fixes op-034 but breaks op-004 (same 52/53 score -> oscillating!)
    run2 = {
        "status": "failed",
        "summary": "52/53 passed",
        "metrics": {"passed_workloads": 52, "total_workloads": 53, "workload_pass_rate": 52 / 53, "operator_passed": False},
        "failures": [{"workload": "op-004", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 8.6e6}],
    }
    (ws / "final-feedback.jsonl").write_text(json.dumps(run1) + "\n" + json.dumps(run2) + "\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "replay_full.py"), "--task", str(ws), "--device", "0"],
        capture_output=True, text=True, check=True,
    )
    r2 = json.loads((ws / "replay.json").read_text(encoding="utf-8"))
    assert r2["failed_uuids"] == ["op-004"]
    assert r2["regression_uuids"] == ["op-034"]
    assert r2["stagnation"]["oscillating"] is True
    assert r2["stagnation"]["stagnated"] is True
    na2 = rf.format_next_action_prompt(ws, REPO_ROOT, device="0")
    assert "STAGNATION BREAKER" in na2
    assert "HIGH-PASS-RATE GUARDRAIL" not in na2
    assert "op-004,op-034" in na2

    # fast_iter --suite auto puts failed_uuids first, then regression_uuids
    all_wl = [json.loads(line) for line in (ws / "workloads.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    auto_selected = [w["uuid"] for w in fi.select_suite(ws, all_wl, "auto", limit=2, workloads="")]
    assert auto_selected == ["op-004", "op-034"]

    # 3. 3 identical runs (56/79 -> 56/79 -> 56/79) triggers consecutive_no_progress stagnation
    same = {
        "status": "failed",
        "metrics": {"passed_workloads": 56, "total_workloads": 79, "workload_pass_rate": 56 / 79, "operator_passed": False},
        "failures": [{"workload": "op-001", "status": "INCORRECT_NUMERICAL"}],
    }
    stag_same = rf.detect_stagnation([same, same, same])
    assert stag_same["consecutive_no_progress"] == 2
    assert stag_same["oscillating"] is False
    assert stag_same["stagnated"] is True


def test_review_static_pitfall_warnings_and_explain_ref_nan_and_isolated_pass(tmp_path: Path, monkeypatch):
    """Verify general static checks (unchecked aclrtSynchronizeStream, templated float CAST_RINT)
    and objective explain_failure/replay_full attribution (ref_has_nan & isolated_pass_after_full_fail)."""
    rev = _load_script("review_solution")
    ef = _load_script("explain_failure")
    rf = _load_script("replay_full")

    # 1. review_solution static warnings: unchecked aclrtSynchronizeStream + unguarded templated CAST_RINT on fp32
    ws_rev = tmp_path / "RevPitfalls"
    (ws_rev / "task_card").mkdir(parents=True)
    (ws_rev / "op_kernel").mkdir()
    (ws_rev / "op_host").mkdir()
    (ws_rev / "task_card" / "boundary_profile.json").write_text(
        json.dumps({"dtypes": ["float16", "float32"], "has_tail": False, "int32_risk": False}),
        encoding="utf-8",
    )
    (ws_rev / "op_kernel" / "k.h").write_text(
        "template <typename T>\nvoid foo() { AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, cnt); }\n",
        encoding="utf-8",
    )
    (ws_rev / "op_host" / "h.cpp").write_text(
        "void barrier(aclrtStream s) {\n    (void)aclrtSynchronizeStream(s);\n}\n",
        encoding="utf-8",
    )
    w_bad = rev.static_boundary_warnings(ws_rev)
    assert any("CAST_RINT" in w for w in w_bad), w_bad
    assert any("aclrtSynchronizeStream" in w for w in w_bad), w_bad

    # Fix both properly -> warnings disappear
    (ws_rev / "op_kernel" / "k.h").write_text(
        "template <typename T>\nvoid foo() {\n"
        "    if constexpr (std::is_same_v<T, float>) { AscendC::DataCopy(dst, src, cnt); }\n"
        "    else { AscendC::Cast(dst, src, AscendC::RoundMode::CAST_RINT, cnt); }\n"
        "}\n",
        encoding="utf-8",
    )
    (ws_rev / "op_host" / "h.cpp").write_text(
        "void barrier(aclrtStream s) {\n    aclError rc = aclrtSynchronizeStream(s);\n    TORCH_CHECK(rc == ACL_SUCCESS);\n}\n",
        encoding="utf-8",
    )
    w_good = rev.static_boundary_warnings(ws_rev)
    assert not any("CAST_RINT" in w for w in w_good), w_good
    assert not any("aclrtSynchronizeStream" in w for w in w_good), w_good

    # 2. explain_failure + replay_full surface ref_has_nan explicitly
    ws_nan = tmp_path / "RefNanOp"
    (ws_nan / "task_card").mkdir(parents=True)
    (ws_nan / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    (ws_nan / "final-feedback.jsonl").write_text(
        json.dumps({
            "status": "failed",
            "metrics": {"passed_workloads": 49, "total_workloads": 50, "workload_pass_rate": 0.98, "operator_passed": False},
            "failures": [{"workload": "u-nan", "status": "INCORRECT_NUMERICAL", "has_nan": True, "max_absolute_error": 0.0}],
        }) + "\n",
        encoding="utf-8",
    )
    (ws_nan / "replay.json").write_text(json.dumps({"failed_uuids": ["u-nan"]}), encoding="utf-8")
    monkeypatch.setattr(
        ef,
        "probe_one",
        lambda task, uuid, device, timeout=240, repeat=1: {
            "status": "INCORRECT_NUMERICAL",
            "stage": "candidate",
            "error_details": [{"output_index": 0, "cand_has_nan": True, "ref_has_nan": True, "probe_max_abs": 0.0}],
        },
    )
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws_nan), "--device", "0", "--probe"])
    assert ef.main() == 0
    ev_nan = json.loads((ws_nan / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev_nan["first_failure"]["ref_has_nan"] is True
    assert "REFERENCE ITSELF PRODUCED NaN" in (ws_nan / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    na_nan = rf.format_next_action_prompt(ws_nan, REPO_ROOT, device="0")
    assert "REFERENCE NaN WARNING" in na_nan

    # 3. explain_failure + replay_full surface isolated_pass_after_full_fail on E2_numerical
    ws_iso = tmp_path / "IsoPassOp"
    (ws_iso / "task_card").mkdir(parents=True)
    (ws_iso / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    (ws_iso / "final-feedback.jsonl").write_text(
        json.dumps({
            "status": "failed",
            "metrics": {"passed_workloads": 52, "total_workloads": 53, "workload_pass_rate": 52 / 53, "operator_passed": False},
            "failures": [{"workload": "u-004", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 8.6e6, "max_relative_error": 1.0}],
        }) + "\n",
        encoding="utf-8",
    )
    (ws_iso / "replay.json").write_text(json.dumps({"failed_uuids": ["u-004"]}), encoding="utf-8")
    monkeypatch.setattr(
        ef,
        "probe_one",
        lambda task, uuid, device, timeout=240, repeat=1: {
            "status": "PASSED",
            "stage": "passed",
            "ref_time_s": 0.12,
            "cand_time_s": 0.08,
        },
    )
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws_iso), "--device", "0", "--probe"])
    assert ef.main() == 0
    ev_iso = json.loads((ws_iso / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev_iso["first_failure"]["isolated_pass_after_full_fail"] is True
    assert "batch_vs_isolated_discrepancy" in (ws_iso / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    na_iso = rf.format_next_action_prompt(ws_iso, REPO_ROOT, device="0")
    assert "BATCH-VS-ISOLATED DISCREPANCY" in na_iso


def test_scheduler_input_cpu_reset_507035_cascade_and_inplace_buffer_guard(tmp_path: Path, monkeypatch):
    """Verify the 4 general infrastructure fixes from 2026-12-10 L4 root-cause analysis:
    1) schedule_operator_runs disable_input_cpu resets after the single retry attempt (no permanent latch);
    2) 507035 recognized across explain_failure/kernel_eval + H2D stream-latch cascade detected & surfaced;
    3) review_solution detects in-place writes into run(...) input parameters (false-pass aliasing guard);
    4) run_operator_agent.sh writes lean default config.json when missing without clobbering existing ones.
    """
    sched = _load_script("schedule_operator_runs")
    ef = _load_script("explain_failure")
    rf = _load_script("replay_full")
    ke = _load_script("kernel_eval")
    rev = _load_script("review_solution")

    # 1. disable_input_cpu is a single-attempt override, NOT a permanent latch
    st = sched.TaskState(level="level4", name="ScaledDot", out_dir=tmp_path / "sd")
    t_ig = {
        "decision": "stop",
        "evidence": {"diagnosis_fault_stage": "input_gen", "card_probe": {"healthy": True}, "solution": True, "build_gate": 0, "full_exit": 1},
    }
    act1, st1 = sched.decide_followup(st, t_ig, card=1, max_resumes=3, max_total_budget=21600, default_extra_budget=3600)
    assert act1 == "requeue" and st1 is not None
    assert st1.disable_input_cpu is True and st1.input_gen_retries == 1

    # Subsequent numerical failure -> requeues normal repair with disable_input_cpu RESET to False!
    t_num = {
        "decision": "resume",
        "extra_budget_s": 3600,
        "evidence": {"diagnosis_fault_stage": "candidate_numerical", "card_probe": {"healthy": True}, "solution": True, "pass_rate": 0.25},
    }
    act2, st2 = sched.decide_followup(st1, t_num, card=2, max_resumes=3, max_total_budget=21600, default_extra_budget=3600)
    assert act2 == "requeue" and st2 is not None
    assert st2.disable_input_cpu is False, "disable_input_cpu must reset after single override attempt"
    assert st2.input_gen_retries == 1

    # Another input_gen failure still does NOT loop because input_gen_retries == 1
    act3, _ = sched.decide_followup(st2, t_ig, card=2, max_resumes=3, max_total_budget=21600, default_extra_budget=3600)
    assert act3 == "stop"

    # 2. 507035 support + H2D stream-latch cascade detection (1 root crash -> many generator.py H2D failures)
    assert "507035" in ef.ASCEND_CODE_MEANINGS
    assert ef.choose_sanitizer_tool({"ascend_codes": ["507035"], "exception_reasons": []}, {}) == "memcheck"
    from collections import Counter
    origins_ke, attr_ke, _ = ke.classify_failure_origins(
        Counter({"RUNTIME_ERROR": 1}),
        [{"workload": "u-017", "status": "RUNTIME_ERROR", "message": "507035 illegal instruction"}],
        stderr="EZ9999 507035 AIV illegal instruction",
        passed=0,
    )
    assert attr_ke == "environment" and origins_ke.get("environment") == 1

    ws_cas = tmp_path / "CascadeOp"
    (ws_cas / "task_card").mkdir(parents=True)
    (ws_cas / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    failures_cas = [
        {"workload": "u-001", "status": "RUNTIME_ERROR", "stage": "reference", "message": "ERR01001 aclnnFlashAttentionScoreV3 not support sink"},
        {"workload": "u-017", "status": "RUNTIME_ERROR", "stage": "candidate", "message": "507035 Illegal instruction unaligned UUB address"},
        {"workload": "u-018", "status": "RUNTIME_ERROR", "message": "generator.py:402 value.to(target_dev) 507035"},
        {"workload": "u-019", "status": "RUNTIME_ERROR", "message": "generator.py:402 value.to(target_dev) 507035"},
        {"workload": "u-020", "status": "RUNTIME_ERROR", "message": "generator.py:402 value.to(target_dev) 507035"},
    ]
    (ws_cas / "final-feedback.jsonl").write_text(
        json.dumps({
            "status": "failed",
            "metrics": {"passed_workloads": 1, "total_workloads": 6, "workload_pass_rate": 1 / 6, "operator_passed": False},
            "failures": failures_cas,
        }) + "\n",
        encoding="utf-8",
    )
    (ws_cas / "replay.json").write_text(json.dumps({"failed_uuids": ["u-001", "u-017", "u-018", "u-019", "u-020"]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws_cas), "--device", "0"])
    assert ef.main() == 0
    ev_cas = json.loads((ws_cas / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev_cas["stream_cascade"]["detected"] is True
    assert ev_cas["stream_cascade"]["root_uuid"] == "u-017"
    assert ev_cas["stream_cascade"]["cascaded_count"] == 3
    assert "507035" in ev_cas["stream_cascade"]["error_codes"]
    assert ev_cas["first_failure"]["uuid"] == "u-017"
    assert "stream_latch_cascade" in (ws_cas / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    na_cas = rf.format_next_action_prompt(ws_cas, REPO_ROOT, device="0")
    assert "STREAM LATCH CASCADE" in na_cas and "u-017" in na_cas

    # 3. review_solution flags in-place writes into run(...) input parameters (Olmo false-pass guard)
    sol_mut = {
        "sources": [{
            "path": "main.py",
            "content": (
                "def run(x, output_buffer):\n"
                "    out = custom_op(x)\n"
                "    output_buffer[:out.shape[0]] = out\n"
                "    return output_buffer.clone()\n"
            ),
        }]
    }
    w_mut = rev.check_inplace_input_mutation(tmp_path, sol_mut)
    assert any("output_buffer" in w and "false-pass" in w for w in w_mut), w_mut

    sol_copy = {
        "sources": [{
            "path": "main.py",
            "content": "def run(x, out_buf):\n    out_buf.copy_(custom_op(x))\n    return out_buf\n",
        }]
    }
    w_copy = rev.check_inplace_input_mutation(tmp_path, sol_copy)
    assert any(".copy_()" in w and "out_buf" in w for w in w_copy), w_copy

    sol_clean = {
        "sources": [{
            "path": "main.py",
            "content": "def run(x, output_buffer):\n    res = custom_op(x)\n    return res\n",
        }]
    }
    assert rev.check_inplace_input_mutation(tmp_path, sol_clean) == []

    # 4. run_operator_agent.sh default config.json template exists in script
    sh_text = (SCRIPTS_DIR / "run_operator_agent.sh").read_text(encoding="utf-8")
    assert 'if [[ ! -f "$WORKSPACE/config.json" ]]; then' in sh_text
    assert '"warmup_runs": ${SEAM_WARMUP_RUNS:-0}' in sh_text
    assert '"iterations": ${SEAM_EVAL_ITERATIONS:-1}' in sh_text


def test_fast_probe_runtime_aliasing_detection_and_explain_surface(tmp_path: Path, monkeypatch):
    """Verify runtime pointer/slice aliasing detection + isolated independent-input check in fast_probe,
    and end-to-end surfacing through explain_failure and replay_full."""
    import torch

    fp = _load_script("fast_probe")
    ef = _load_script("explain_failure")
    rf = _load_script("replay_full")

    # 1. Pointer + slice aliasing detection (zero HBM cost)
    buf = torch.randn(8, 16)
    fresh = buf.clone()
    assert fp.detect_tensor_aliasing([buf], [buf]) == [{"a_idx": 0, "b_idx": 0}]
    assert fp.detect_tensor_aliasing([buf], [buf[2:5]]) == [{"a_idx": 0, "b_idx": 0}]
    assert fp.detect_tensor_aliasing([buf], [fresh]) == []

    # 2. Isolated alias check catches Olmo ref-NaN and AdvanceStep/KvRC numeric mismatch, while passing honest ops
    ref_nan = [torch.tensor([1.0, float("nan"), 3.0])]
    cand_ok_vals = [torch.tensor([1.0, 2.0, 3.0])]
    iso_nan = fp.evaluate_isolated_alias_check(cand_ok_vals, ref_nan, atol=1e-3, rtol=1e-3)
    assert iso_nan["passed"] is False and iso_nan["has_nan"] is True

    ref_vals = [torch.tensor([10.0, 20.0, 30.0])]
    cand_bad = [torch.tensor([10.0, 50.45, 30.0])]
    iso_bad = fp.evaluate_isolated_alias_check(cand_bad, ref_vals, atol=1e-3, rtol=1e-3)
    assert iso_bad["passed"] is False and iso_bad["max_abs"] > 30.0 and iso_bad["error_details"]

    cand_good = [torch.tensor([10.0, 20.0001, 30.0])]
    iso_good = fp.evaluate_isolated_alias_check(cand_good, ref_vals, atol=1e-3, rtol=1e-3)
    assert iso_good["passed"] is True and iso_good["error_details"] is None

    # 3. explain_failure + replay_full surface aliasing_false_pass cleanly
    ws_al = tmp_path / "AliasOp"
    (ws_al / "task_card").mkdir(parents=True)
    (ws_al / "solution.json").write_text(json.dumps({"sources": []}), encoding="utf-8")
    (ws_al / "final-feedback.jsonl").write_text(
        json.dumps({
            "status": "failed",
            "metrics": {"passed_workloads": 0, "total_workloads": 1, "workload_pass_rate": 0.0, "operator_passed": False},
            "failures": [{"workload": "u-001", "status": "INCORRECT_NUMERICAL", "max_absolute_error": 30.45}],
        }) + "\n",
        encoding="utf-8",
    )
    (ws_al / "replay.json").write_text(json.dumps({"failed_uuids": ["u-001"]}), encoding="utf-8")
    monkeypatch.setattr(
        ef,
        "probe_one",
        lambda task, uuid, device, timeout=240, repeat=1: {
            "status": "INCORRECT_NUMERICAL",
            "stage": "candidate",
            "aliasing": {
                "detected": True,
                "ref_aliases_input": True,
                "cand_aliases_input": True,
                "cand_aliases_ref": True,
                "false_pass_detected": True,
                "isolated_max_abs": 30.45,
                "isolated_has_nan": False,
            },
        },
    )
    monkeypatch.setattr(sys, "argv", ["explain_failure.py", "--task", str(ws_al), "--device", "0", "--probe"])
    assert ef.main() == 0
    ev_al = json.loads((ws_al / "analysis" / "evidence.json").read_text(encoding="utf-8"))
    assert ev_al["first_failure"]["aliasing_false_pass"] is True
    assert "aliasing_false_pass" in (ws_al / "analysis" / "failure-card.md").read_text(encoding="utf-8")
    na_al = rf.format_next_action_prompt(ws_al, REPO_ROOT, device="0")
    assert "FALSE-PASS ALIASING WARNING" in na_al


def test_ablation_switches_parse_card_hints_and_shell_isolation(tmp_path: Path, monkeypatch):
    """Verify strictly orthogonal ablation switches across scheduler, task_card, fast_iter,
    explain_failure, review_solution, and run_operator_agent.sh (zero leakage, zero default impact)."""
    import pytest

    sched = _load_script("schedule_operator_runs")
    card_mod = _load_script("make_task_card")
    fi = _load_script("fast_iter")
    ef = _load_script("explain_failure")

    # 1. Scheduler ablation parser
    tag_full, env_full = sched.parse_ablation_flags("")
    assert tag_full == "full" and all(v == "0" for v in env_full.values())
    tag_bare, env_bare = sched.parse_ablation_flags("bare")
    assert tag_bare == "bare" and all(v == "1" for v in env_bare.values())
    tag_sub, env_sub = sched.parse_ablation_flags("no_diag, no_kb")
    assert tag_sub == "no_kb,no_diag"
    assert env_sub["SEAM_ABLATION_NO_KB"] == "1" and env_sub["SEAM_ABLATION_NO_DIAG"] == "1"
    assert env_sub["SEAM_ABLATION_NO_MULTISTAGE"] == "0" and env_sub["SEAM_ABLATION_NO_FAST_ITER"] == "0"
    with pytest.raises(ValueError):
        sched.parse_ablation_flags("no_such_flag")

    # 2. make_task_card --no-kb and --no-reference-unfold strictly suppress only target artifacts
    task = tmp_path / "AblOp"
    _make_sample_task(task)
    card_nokb = tmp_path / "card_nokb"
    card_mod.make_card(task, card_nokb, no_kb=True, no_reference_unfold=False)
    assert not (card_nokb / "kb_context.md").exists() and not (card_nokb / "kb_hints.md").exists()
    assert (card_nokb / "reference.py").is_file() and (card_nokb / "cases.csv").is_file()

    card_noms = tmp_path / "card_noms"
    card_mod.make_card(task, card_noms, no_kb=False, no_reference_unfold=True)
    assert (card_noms / "kb_context.md").is_file()
    assert not (card_noms / "reference.py").exists() and not (card_noms / "custom_inputs.py").exists()

    # 3. SEAM_ABLATION_NO_KB silences live KB hints; SEAM_ABLATION_NO_DIAG suppresses regression_uuids
    monkeypatch.setenv("SEAM_ABLATION_NO_KB", "1")
    assert fi.lookup_build_kb_hints("error: 'struct DataCopyExtParams' has no member") == {}
    assert fi.lookup_run_kb_hints([{"workload": "u1", "status": "RUNTIME_ERROR"}], {}, tmp_path, "507015") == {}
    assert ef.lookup_kb_hints("E1_runtime", {}, {"ascend_codes": ["507015"]}, {}) == {}
    monkeypatch.delenv("SEAM_ABLATION_NO_KB")

    ws_reg = tmp_path / "RegAbl"
    ws_reg.mkdir()
    all_wl = [
        {"uuid": "u1", "inputs": {"x": {"shape": [4, 4], "dtype": "float16"}}},
        {"uuid": "u2", "inputs": {"x": {"shape": [8, 8], "dtype": "float16"}}},
        {"uuid": "u3", "inputs": {"x": {"shape": [16, 16], "dtype": "float16"}}},
    ]
    (ws_reg / "replay.json").write_text(json.dumps({"failed_uuids": ["u3"], "regression_uuids": ["u2"]}), encoding="utf-8")
    monkeypatch.setenv("SEAM_ABLATION_NO_DIAG", "1")
    sel_nodiag = [w["uuid"] for w in fi.select_suite(ws_reg, all_wl, "auto", limit=2, workloads="")]
    assert sel_nodiag[0] == "u3" and "u2" not in sel_nodiag
    monkeypatch.delenv("SEAM_ABLATION_NO_DIAG")

    # 4. End-to-end run_operator_agent.sh under SEAM_ABLATION_BARE=1 produces zero-leak prompt & records run.json
    out_bare = tmp_path / "out_bare"
    fake_bin = tmp_path / "fakebin_abl"
    fake_bin.mkdir()
    (fake_bin / "timeout").write_text("#!/usr/bin/env bash\nwhile [[ \"$1\" == -* ]]; do shift; done\nshift\nexec \"$@\"\n", encoding="utf-8")
    (fake_bin / "timeout").chmod(0o755)
    (fake_bin / "dsh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (fake_bin / "dsh").chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["CHUANGZHI_KEY"] = "dummy-key"
    env["SEAM_TMPDIR"] = str(tmp_path / "tmp_abl")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms")
    env["SEAM_ABLATION_BARE"] = "1"
    env["SEAM_NO_TRIAGE_DSH"] = "1"
    proc = subprocess.run(
        [
            "bash", str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(task), str(tmp_path),
            "--target-soc", "Ascend910B3",
            "--operator-output-dir", str(out_bare),
            "--run-id", "abl-bare",
            "--device", "0",
            "--task-budget", "60",
            "--skip-ref-audit",
            "--repair-rounds", "0",
            "--no-diagnose-agent",
            "--no-triage-agent",
            "--no-sanitize",
        ],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    prompt_txt = (out_bare / "abl-bare.prompt.txt").read_text(encoding="utf-8")
    for leaked in ("query_kb.py", "kb_context.md", "diagnose_agent.py", "run_sanitizer.py", "Multi-stage L4 strategy", "fast_iter.py run"):
        assert leaked not in prompt_txt, f"ablation=bare leaked `{leaked}` into prompt!"
    assert not (out_bare / "workspace" / "task_card" / "kb_context.md").exists()
    assert not (out_bare / "workspace" / "task_card" / "reference.py").exists()
    assert not (out_bare / "workspace" / "analysis" / "diagnosis.md").exists()
    # Infrastructure fairness invariants (lean config.json) MUST stay intact under ablation!
    cfg = json.loads((out_bare / "workspace" / "config.json").read_text(encoding="utf-8"))
    assert cfg["warmup_runs"] == 0 and cfg["iterations"] == 1
    rj = json.loads((out_bare / "run.json").read_text(encoding="utf-8"))
    assert rj["ablation"]["tag"] == "bare" and rj["ablation"]["no_kb"] is True and rj["ablation"]["no_diag"] is True
























