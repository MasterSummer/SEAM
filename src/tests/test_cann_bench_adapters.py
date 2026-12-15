"""Unit and mock end-to-end tests for CANN Bench adapters and Ascend C / TileLang / PyPTO tracks."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_adapters import (  # noqa: E402
    CannBenchAdapter,
    get_adapter,
    normalize_benchmark_name,
)
from bench_adapters.base import normalize_perf_mode  # noqa: E402
from bench_adapters.cann_bench import parse_cann_bench_report  # noqa: E402
from tracks import get_track, normalize_track_name  # noqa: E402


def _make_mock_cann_bench(tmp_path: Path, *, eval_behavior: str = "pass") -> tuple[Path, Path]:
    bench_root = tmp_path / "cann-bench"
    l1_task = bench_root / "tasks" / "level1" / "exp"
    l4_task = bench_root / "tasks" / "level4" / "sparse_attn"
    l1_task.mkdir(parents=True)
    l4_task.mkdir(parents=True)

    (l1_task / "desc.md").write_text("# Exp\nCompute element-wise exp(x).\n", encoding="utf-8")
    (l1_task / "proto.yaml").write_text(
        "operator:\n"
        "  name: Exp\n"
        "  category: Elementwise\n"
        "  difficulty: L1\n"
        "  schema: exp(Tensor x, float base=-1.0) -> Tensor y\n",
        encoding="utf-8",
    )
    (l1_task / "golden.py").write_text(
        "import torch\n\ndef exp(x, base=-1.0, scale=1.0, shift=0.0):\n    return torch.exp(x)\n",
        encoding="utf-8",
    )
    (l1_task / "cases.yaml").write_text(
        "cases:\n"
        "- operator: Exp\n  case_id: 1\n  input_shape: [[16, 16]]\n  dtype: [float16]\n"
        "- operator: Exp\n  case_id: 2\n  input_shape: [[256, 256]]\n  dtype: [float32]\n"
        "- operator: Exp\n  case_id: 3\n  input_shape: [[1024, 2048]]\n  dtype: [bfloat16]\n",
        encoding="utf-8",
    )

    (l4_task / "desc.md").write_text("# SparseAttn\nFused sparse attention.\n", encoding="utf-8")
    (l4_task / "proto.json").write_text(json.dumps({"name": "SparseAttn", "level": "level4"}), encoding="utf-8")
    (l4_task / "golden.py").write_text("def golden(q):\n    return q\n", encoding="utf-8")
    (l4_task / "cases.csv").write_text(
        "case_id,input_shape,dtype\ns0,\"[[1, 8, 64]]\",\"[\\\"bfloat16\\\"]\"\ns1,\"[[4, 16, 1024]]\",\"[\\\"bfloat16\\\"]\"\n",
        encoding="utf-8",
    )

    scripts_dir = bench_root / "scripts"
    scripts_dir.mkdir(parents=True)
    eval_sh = scripts_dir / "run_evaluation.sh"
    eval_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "--help" ]]; then
  echo "Usage: run_evaluation.sh --source-dir DIR --operator OP --device npu --device-id N --reports-dir DIR [--case-id ID | --case-id-range A-B] [--no-perf]"
  exit 0
fi
HAS_NO_PERF=0
REPORTS_DIR=""
prev=""
for a in "$@"; do
  [[ "$a" == "--no-perf" ]] && HAS_NO_PERF=1
  [[ "$prev" == "--reports-dir" ]] && REPORTS_DIR="$a"
  prev="$a"
done
mkdir -p "${{REPORTS_DIR:-/tmp}}"
ARGS_LOG="${{REPORTS_DIR:-/tmp}}/mock_invoked.args"
printf '%s\\n' "$@" > "$ARGS_LOG"
REPORT_FILE="${{REPORTS_DIR:-/tmp}}/eval_report_mock.json"
python3 - "$REPORT_FILE" "$HAS_NO_PERF" "{eval_behavior}" <<'PY'
import json, sys
out_path, no_perf, behavior = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
if behavior == "pass":
    report = {{
        "total_operators": 1,
        "total_cases": 2,
        "passed_cases": 2,
        "failed_cases": 0,
        "overall_score": 0.92 if not no_perf else 1.0,
        "operators": [
            {{
                "total_cases": 2,
                "passed_cases": 2,
                "failed_cases": 0,
                "pass_rate": 1.0,
                "avg_speedup": 0.0 if no_perf else 1.60,
                "score": 0.92 if not no_perf else 1.0,
                "compilation_score": 1.0,
                "compile_runtime_score": 1.0,
                "compile_runtime_fail_cases": 0,
                "function_score": 1.0,
                "performance_score": 0.0 if no_perf else 0.734,
                "cases": [
                    {{"operator": "Exp", "case_id": "1", "status": "success", "elapsed_us": None if no_perf else 40.0, "error_msg": None}},
                    {{"operator": "Exp", "case_id": "2", "status": "success", "elapsed_us": None if no_perf else 45.0, "error_msg": None}},
                ],
            }}
        ],
    }}
    rc = 0
else:
    report = {{
        "total_operators": 1,
        "total_cases": 2,
        "passed_cases": 1,
        "failed_cases": 1,
        "operators": [
            {{
                "total_cases": 2,
                "passed_cases": 1,
                "failed_cases": 1,
                "compilation_score": 1.0,
                "compile_runtime_score": 1.0,
                "cases": [
                    {{"operator": "Exp", "case_id": "1", "status": "success", "elapsed_us": None}},
                    {{"operator": "Exp", "case_id": "2", "status": "failed", "elapsed_us": None, "error_msg": "ULP mismatch"}},
                ],
            }}
        ],
    }}
    rc = 1
open(out_path, "w", encoding="utf-8").write(json.dumps(report))
print(json.dumps(report))
raise SystemExit(rc)
PY
""",
        encoding="utf-8",
    )
    eval_sh.chmod(eval_sh.stat().st_mode | stat.S_IXUSR)
    return bench_root, l1_task


def test_normalization_and_registry():
    assert normalize_benchmark_name("npu-kernelbench") == "npu_kernelbench"
    assert normalize_benchmark_name("cann-bench") == "cann_bench"
    assert normalize_track_name("ascend-c") == "ascendc"
    assert normalize_track_name("tilelang-ascend") == "tilelang"
    assert normalize_track_name("pto") == "pypto"
    assert normalize_track_name("triton-ascend") == "triton"
    assert normalize_perf_mode("", "npu_kernelbench") == "off"
    assert normalize_perf_mode("", "cann_bench") == "eval_only"
    assert normalize_perf_mode("optimize", "cann_bench") == "optimize"

    assert get_adapter("cann_bench").name == "cann_bench"
    assert get_adapter("npu_kernelbench").name == "npu_kernelbench"
    assert get_track("ascendc").name == "ascendc"
    assert get_track("tilelang").name == "tilelang"
    assert get_track("pypto").name == "pypto"
    assert get_track("triton").name == "triton"

    with pytest.raises(ValueError):
        normalize_benchmark_name("unknown_bench")
    with pytest.raises(ValueError):
        normalize_track_name("cuda")
    with pytest.raises(ValueError):
        normalize_perf_mode("invalid", "cann_bench")


def test_cann_bench_discover_load_and_task_card_for_all_tracks(tmp_path: Path):
    bench_root, l1_task = _make_mock_cann_bench(tmp_path)
    adapter = CannBenchAdapter()

    discovered = adapter.discover_tasks(bench_root)
    assert [(lvl, name) for lvl, name, _ in discovered] == [
        ("level1", "exp"),
        ("level4", "sparse_attn"),
    ]
    assert len(adapter.discover_tasks(bench_root, levels=["level4"])) == 1

    task = adapter.load_task(l1_task)
    assert task.name == "Exp"
    assert task.level == "level1"
    assert len(task.cases) == 3
    assert "torch.exp" in task.reference_code

    for track in ("ascendc", "tilelang", "pypto", "triton"):
        card_dir = tmp_path / f"card_{track}"
        info = adapter.build_task_card(task, card_dir, track=track)
        assert info["track"] == track
        assert info["kb_written"] is True
        assert (card_dir / "api_desc.md").is_file()
        assert (card_dir / "reference.py").is_file()
        assert (card_dir / "cases.csv").is_file()
        assert (card_dir / "required_cases.csv").is_file()
        assert (card_dir / "boundary_profile.json").is_file()
        assert (card_dir / "kb_context.md").is_file()

    # Ablation flags: --no-kb and --no-reference-unfold
    bare_card = tmp_path / "card_bare"
    info_bare = adapter.build_task_card(task, bare_card, track="ascendc", no_kb=True, no_reference_unfold=True)
    assert info_bare["kb_written"] is False
    assert not (bare_card / "kb_context.md").exists()
    assert not (bare_card / "reference.py").exists()


def test_parse_cann_bench_report_variants():
    # 1. Nested operator envelope + perf metrics
    res = parse_cann_bench_report(
        {
            "operators": [
                {
                    "compile_status": "success",
                    "cases": [
                        {"id": "0", "passed": True},
                        {"id": "1", "passed": True},
                    ],
                    "perf": {
                        "mean_us": 18.4,
                        "roofline_us": 15.0,
                        "HAP": 0.815,
                        "bottlenecks": ["vector pipe stall"],
                    },
                }
            ]
        },
        returncode=0,
        track="ascendc",
        mode="perf",
    )
    assert res.operator_passed is True
    assert res.perf.hap_score == pytest.approx(0.815)
    assert res.perf.latency_us == pytest.approx(18.4)
    env = res.to_feedback_envelope("Exp")
    assert env["schema"] == "kernelbench.feedback.v1"
    assert env["metrics"]["operator_passed"] is True
    assert env["metrics"]["hap_score"] == pytest.approx(0.815)

    # 2. True build failure (C++ compile error)
    res_build = parse_cann_bench_report(
        {"compile_ok": False, "error": "kernel.cpp:435: error: no matching function for call to 'imin'"},
        returncode=1,
        track="ascendc",
        mode="fast",
    )
    assert res_build.status == "build_error"
    assert res_build.error_stage == "build"
    assert res_build.operator_passed is False

    # 3. Device trap (wheel built successfully, then 507014/aicore exception at runtime)
    # MUST NOT be misclassified as build_error even when compile_runtime_score == 0.0!
    res_trap = parse_cann_bench_report(
        {
            "operators": [
                {
                    "total_cases": 20,
                    "passed_cases": 0,
                    "failed_cases": 20,
                    "compile_runtime_score": 0.0,
                    "compile_runtime_fail_cases": 20,
                    "cases": [
                        {
                            "case_id": "1",
                            "status": "failed",
                            "error_msg": "rtDeviceSynchronizeWithTimeout execute failed, reason=[aicore exception] 507014",
                        }
                    ],
                }
            ]
        },
        stdout="Wheel package built successfully\n",
        returncode=1,
        track="ascendc",
        mode="full",
    )
    assert res_trap.compile_ok is True
    assert res_trap.status == "device_trap"
    assert res_trap.error_stage == "device_trap"
    assert "507014" in res_trap.error_summary

    # 4. Timeout
    res_to = parse_cann_bench_report({}, returncode=124, track="tilelang", mode="full")
    assert res_to.status == "timeout"
    assert res_to.error_stage == "timeout"


def test_cann_bench_fast_full_and_perf_eval_mock(tmp_path: Path):
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    ws = tmp_path / "ws_exp"
    ws.mkdir()
    for f in l1_task.iterdir():
        (ws / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    adapter = CannBenchAdapter()
    task = adapter.load_task(ws)
    adapter.build_task_card(task, ws / "task_card", track="ascendc")

    fb_fast = ws / "feedback.jsonl"
    # Test non-zero physical card (device="3"): child must receive --device-id 0!
    r_fast = adapter.fast_eval(ws, bench_root=bench_root, track="ascendc", device="3", feedback_path=fb_fast)
    assert r_fast.operator_passed is True
    assert not r_fast.perf.has_data()
    fast_args = (ws / "fast_eval" / "reports_fast" / "mock_invoked.args").read_text(encoding="utf-8")
    assert "--no-perf" in fast_args
    assert "--device-id\n0" in fast_args
    assert "--case-id\n1" in fast_args
    assert "--reports-dir" in fast_args

    # Test explicit multi-case range in fast mode
    r_fast_range = adapter.fast_eval(
        ws, bench_root=bench_root, track="ascendc", case_ids=["1", "2", "3"], device="3", feedback_path=fb_fast
    )
    assert r_fast_range.operator_passed is True
    range_args = (ws / "fast_eval" / "reports_fast" / "mock_invoked.args").read_text(encoding="utf-8")
    assert "--case-id-range\n1-3" in range_args

    # Test full accuracy eval + duplicate-source-hash guard + perf_result.json separation
    fb_full = ws / "final-feedback.jsonl"
    r_full = adapter.full_eval(
        ws, bench_root=bench_root, track="ascendc", device="3", with_perf=False, feedback_path=fb_full, allow_duplicate=False
    )
    assert r_full.operator_passed is True
    assert (ws / "evaluations" / "result.json").is_file()

    # Re-running full with unchanged source and allow_duplicate=False MUST skip cleanly
    r_dup = adapter.full_eval(
        ws, bench_root=bench_root, track="ascendc", device="3", with_perf=False, feedback_path=fb_full, allow_duplicate=False
    )
    assert r_dup.status == "duplicate_skipped"
    assert r_dup.error_stage == "duplicate_skipped"

    # Perf eval writes evaluations/perf_result.json without clobbering evaluations/result.json
    fb_perf = ws / "perf-feedback.jsonl"
    r_perf = adapter.full_eval(ws, bench_root=bench_root, track="ascendc", device="3", with_perf=True, feedback_path=fb_perf)
    assert r_perf.operator_passed is True
    assert r_perf.perf.hap_score == pytest.approx(0.734)
    assert r_perf.perf.latency_us == pytest.approx(42.5)
    assert r_perf.perf.speedup == pytest.approx(1.60)
    assert (ws / "evaluations" / "perf_result.json").is_file()
    perf_args = (ws / "evaluations" / "reports_perf" / "mock_invoked.args").read_text(encoding="utf-8")
    assert "--no-perf" not in perf_args
    assert "--device-id\n0" in perf_args
    replay = json.loads((ws / "replay.json").read_text(encoding="utf-8"))
    assert replay["operator_passed"] is True


def test_track_static_audits_and_review_solution_cli(tmp_path: Path):
    # 1. Ascend C track: clean passes, torch math bypass warns, TODO fails critically
    ws_ac = tmp_path / "ws_ascendc"
    (ws_ac / "op_kernel").mkdir(parents=True)
    (ws_ac / "op_kernel" / "exp_kernel.cpp").write_text("extern \"C\" __global__ void exp_custom() {}\n", encoding="utf-8")
    (ws_ac / "wrapper.py").write_text(
        "import torch\n\ndef run(x):\n    out = torch.empty_like(x)\n    return torch.ops.my_custom.exp(x, out)\n",
        encoding="utf-8",
    )
    audit_ac = get_track("ascendc").static_audit(ws_ac, benchmark="cann_bench")
    assert audit_ac.critical == []
    assert audit_ac.warnings == []

    # Add unauthorized torch.exp bypass
    (ws_ac / "wrapper.py").write_text("import torch\ndef run(x):\n    return torch.exp(x)\n", encoding="utf-8")
    audit_ac_bad = get_track("ascendc").static_audit(ws_ac, benchmark="cann_bench")
    assert any("torch.exp" in w for w in audit_ac_bad.warnings)

    # 2. TileLang track: clean @T.prim_func passes; missing kernel fails; wrapper math warns
    ws_tl = tmp_path / "ws_tilelang"
    ws_tl.mkdir()
    (ws_tl / "exp_tl.py").write_text(
        "import torch\nimport tilelang.language as T\n\n"
        "@T.prim_func\ndef exp_kernel(X, Y):\n    with T.Kernel(1) as bx:\n        pass\n\n"
        "def run(x):\n    y = torch.empty_like(x)\n    return y\n",
        encoding="utf-8",
    )
    proc_tl = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(ws_tl), "--benchmark", "cann_bench", "--track", "tilelang"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tl.returncode == 0
    rep_tl = json.loads((ws_tl / "review.json").read_text(encoding="utf-8"))
    assert rep_tl["benchmark"] == "cann_bench"
    assert rep_tl["track"] == "tilelang"
    assert rep_tl["critical"] == []

    # 3. PyPTO track: missing pypto import fails critically; clean pypto kernel passes
    ws_pto = tmp_path / "ws_pypto"
    ws_pto.mkdir()
    (ws_pto / "exp_pto.py").write_text("import torch\ndef run(x):\n    return torch.exp(x)\n", encoding="utf-8")
    audit_pto_bad = get_track("pypto").static_audit(ws_pto, benchmark="cann_bench")
    assert any("PyPTO" in c for c in audit_pto_bad.critical)
    assert any("torch.exp" in w for w in audit_pto_bad.warnings)

    (ws_pto / "exp_pto.py").write_text(
        "import torch\nimport pypto\n\n@pypto.kernel\ndef exp_pto(x, y):\n    pass\n\n"
        "def run(x):\n    y = torch.empty_like(x)\n    exp_pto(x, y)\n    return y\n",
        encoding="utf-8",
    )
    audit_pto_ok = get_track("pypto").static_audit(ws_pto, benchmark="cann_bench")
    assert audit_pto_ok.critical == []
    assert audit_pto_ok.warnings == []

    # 4. Triton track: missing @triton.jit fails critically; clean kernel passes; wrapper math warns
    ws_tr = tmp_path / "ws_triton"
    ws_tr.mkdir()
    (ws_tr / "exp_tr.py").write_text("import torch\ndef run(x):\n    return torch.exp(x)\n", encoding="utf-8")
    audit_tr_bad = get_track("triton").static_audit(ws_tr, benchmark="cann_bench")
    assert any("Triton" in c for c in audit_tr_bad.critical)
    assert any("torch.exp" in w for w in audit_tr_bad.warnings)

    (ws_tr / "exp_tr.py").write_text(
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef exp_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0)\n\n"
        "def run(x):\n    y = torch.empty_like(x)\n    exp_kernel[(1,)](x, y, x.numel(), BLOCK=256)\n    return y\n",
        encoding="utf-8",
    )
    audit_tr_ok = get_track("triton").static_audit(ws_tr, benchmark="cann_bench")
    assert audit_tr_ok.critical == []
    assert audit_tr_ok.warnings == []


@pytest.mark.parametrize("track", ["ascendc", "tilelang", "pypto", "triton"])
def test_run_operator_agent_cann_bench_eval_only_smoke(tmp_path: Path, track: str):
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    out_dir = tmp_path / f"run_{track}"
    ws = out_dir / "workspace"
    ws.mkdir(parents=True)
    for f in l1_task.iterdir():
        (ws / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    if track == "ascendc":
        (ws / "op_kernel").mkdir()
        (ws / "op_kernel" / "exp.cpp").write_text("extern \"C\" __global__ void exp_op() {}\n", encoding="utf-8")
    elif track == "tilelang":
        (ws / "exp_tl.py").write_text("import tilelang.language as T\n@T.prim_func\ndef k(): pass\n", encoding="utf-8")
    elif track == "pypto":
        (ws / "exp_pto.py").write_text("import pypto\n@pypto.kernel\ndef k(): pass\n", encoding="utf-8")
    else:
        (ws / "exp_tr.py").write_text("import triton\n@triton.jit\ndef k(): pass\n", encoding="utf-8")

    env = os.environ.copy()
    env["SEAM_SKIP_KB_BUILD"] = "1"
    env["SEAM_TMPDIR"] = str(tmp_path / "seam_tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv_cache")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip_cache")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms_cache")
    proc = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(l1_task),
            str(bench_root),
            "--benchmark", "cann_bench",
            "--track", track,
            "--perf-mode", "eval_only",
            "--target-soc", "Ascend910B3",
            "--device", "0",
            "--operator-output-dir", str(out_dir),
            "--eval-only",
            "--no-triage-agent",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["benchmark"] == "cann_bench"
    assert run_meta["track"] == track
    assert run_meta["perf_mode"] == "eval_only"
    assert run_meta["full_exit"] == 0
    assert run_meta["hap_score"] == pytest.approx(0.734)
    assert run_meta["latency_us"] == pytest.approx(42.5)
    assert run_meta["perf_status"] == "passed"
    assert run_meta["harness_tampered"] is False
    assert (ws / "task_card" / "api_desc.md").is_file()
    assert (ws / "review.json").is_file()
    assert (ws / "perf-feedback.jsonl").is_file()
    assert (ws / "evaluations" / "result.json").is_file()
    assert (ws / "evaluations" / "perf_result.json").is_file()


def test_probe_cann_bench_env_script_syntax_and_mock_run(tmp_path: Path):
    probe_sh = SCRIPTS_DIR / "probe_cann_bench_env.sh"
    syn = subprocess.run(["bash", "-n", str(probe_sh)], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, syn.stderr

    bench_root, _ = _make_mock_cann_bench(tmp_path)
    out_md = tmp_path / "probe_report.md"
    proc = subprocess.run(
        ["bash", str(probe_sh), str(bench_root), str(out_md)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    text = out_md.read_text(encoding="utf-8")
    assert "level1: 1 tasks" in text
    assert "level4: 1 tasks" in text
    assert "run_evaluation.sh" in text


def test_no_kb_ablation_blocks_query_kb_and_diagnose_agent_prompt(tmp_path: Path):
    # 1. query_kb.py returns disabled payload without reading kb.sqlite when SEAM_ABLATION_NO_KB=1
    env = os.environ.copy()
    env["SEAM_ABLATION_NO_KB"] = "1"
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "query_kb.py"), "--json", "cards"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload.get("disabled") is True

    # 2. diagnose_agent.py omits query_kb.py and cards/*.md when SEAM_ABLATION_NO_KB=1
    diag_src = (SCRIPTS_DIR / "diagnose_agent.py").read_text(encoding="utf-8")
    assert "SEAM_ABLATION_NO_KB" in diag_src
    # Capture prompt emitted by _run_dsh_diagnose via a fake dsh script
    fake_dsh = tmp_path / "dsh"
    captured = tmp_path / "prompt.txt"
    fake_dsh.write_text(
        f"#!/usr/bin/env bash\nprintf '%s' \"${{@: -1}}\" > {str(captured)!r}\nexit 0\n",
        encoding="utf-8",
    )
    fake_dsh.chmod(fake_dsh.stat().st_mode | stat.S_IXUSR)
    import diagnose_agent as da  # noqa: E402

    ws = tmp_path / "ws"
    out_dir = ws / "analysis"
    out_dir.mkdir(parents=True)
    old_val = os.environ.get("SEAM_ABLATION_NO_KB")
    old_path = os.environ.get("PATH", "")
    old_key = os.environ.get("TEST_DIAG_KEY")
    try:
        os.environ["SEAM_ABLATION_NO_KB"] = "1"
        os.environ["PATH"] = f"{tmp_path}:{old_path}"
        os.environ["TEST_DIAG_KEY"] = "dummy-key"
        da._run_dsh_diagnostic(
            ws,
            out_dir,
            device="0",
            timeout_s=10,
            provider="test",
            model="test-model",
            base_url="http://127.0.0.1:1/v1",
            api_key_env="TEST_DIAG_KEY",
            api_key="dummy-key",
            profile="headless",
        )
    finally:
        if old_val is None:
            os.environ.pop("SEAM_ABLATION_NO_KB", None)
        else:
            os.environ["SEAM_ABLATION_NO_KB"] = old_val
        os.environ["PATH"] = old_path
        if old_key is None:
            os.environ.pop("TEST_DIAG_KEY", None)
        else:
            os.environ["TEST_DIAG_KEY"] = old_key
    prompt_txt = captured.read_text(encoding="utf-8")
    assert "query_kb.py" not in prompt_txt
    assert "kb_context.md" not in prompt_txt
    assert "04_sync_and_mix_core.md" not in prompt_txt


def test_review_solution_merges_full_eval_coverage_and_scheduler_resumes_submission(tmp_path: Path):
    ws = tmp_path / "out" / "workspace"
    (ws / "submission" / "op_kernel").mkdir(parents=True)
    (ws / "submission" / "op_kernel" / "exp.cpp").write_text('extern "C" __global__ void exp_k() {}\n', encoding="utf-8")
    (ws / "task_card").mkdir(parents=True)
    (ws / "task_card" / "required_cases.csv").write_text("uuid,tier,reason\n1,tiny,r1\n2,small,r2\n3,large,r3\n", encoding="utf-8")
    (ws / "fast_eval").mkdir(parents=True)
    (ws / "evaluations").mkdir(parents=True)

    from bench_adapters.cann_bench import _candidate_fingerprint  # noqa: E402
    cid = _candidate_fingerprint(ws, "ascendc")
    # fast_eval only covered case 1, while evaluations/result.json covered cases 1, 2, 3
    (ws / "fast_eval" / "result.json").write_text(
        json.dumps({"status": "passed", "candidate_id": cid, "tested_case_ids": ["1"]}), encoding="utf-8"
    )
    (ws / "evaluations" / "result.json").write_text(
        json.dumps({"status": "passed", "candidate_id": cid, "tested_case_ids": ["1", "2", "3"]}), encoding="utf-8"
    )
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "review_solution.py"), "--task", str(ws), "--benchmark", "cann_bench", "--track", "ascendc"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    rep = json.loads((ws / "review.json").read_text(encoding="utf-8"))
    assert rep["missing_required"] == []
    assert not any("required local cases" in w for w in rep["warnings"])

    import schedule_operator_runs as sched  # noqa: E402
    assert sched.should_resume_existing(tmp_path / "out") is True


def test_cann_bench_fast_perf_mode_baseline_injection_and_summary(tmp_path: Path):
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    meta_dir = bench_root / "tasks" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "910b3.json").write_text(
        json.dumps(
            {
                "_metadata": {"hardware": "910b3"},
                "level1": {
                    "exp": {
                        "1": {"baseline_perf_us": 100.0, "t_hw_us": 33.333},
                        "2": {"baseline_perf_us": 200.0, "t_hw_us": 66.667},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    ws = tmp_path / "ws_perf"
    ws.mkdir()
    for f in l1_task.iterdir():
        (ws / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")

    adapter = CannBenchAdapter()
    task = adapter.load_task(l1_task)
    adapter.build_task_card(task, ws / "task_card", track="ascendc")

    cases_csv = (ws / "task_card" / "cases.csv").read_text(encoding="utf-8")
    assert "baseline_perf_us" in cases_csv
    assert "100.000" in cases_csv
    bp = json.loads((ws / "task_card" / "boundary_profile.json").read_text(encoding="utf-8"))
    assert bp["baseline_hardware"] == "910b3"
    assert bp["baseline_cases_available"] == 2

    # Partial single-case quick perf probe: must pass --case-id 1, --warmup 1, --repeat 3
    # and write under fast_eval/perf_fast_result.json without touching evaluations/result.json
    r_pfast = adapter.full_eval(
        ws,
        bench_root=bench_root,
        track="ascendc",
        device="2",
        with_perf=True,
        case_ids=["1"],
        warmup=1,
        repeat=3,
    )
    assert r_pfast.operator_passed is True
    assert r_pfast.perf.latency_us == pytest.approx(42.5)
    assert (ws / "fast_eval" / "perf_fast_result.json").is_file()
    assert (ws / "fast_eval" / "perf_fast_summary.md").is_file()
    assert not (ws / "evaluations" / "result.json").exists()
    assert not (ws / "evaluations" / "perf_result.json").exists()
    args_txt = (ws / "fast_eval" / "reports_perf_fast" / "mock_invoked.args").read_text(encoding="utf-8")
    assert "--case-id\n1" in args_txt
    assert "--warmup\n1" in args_txt
    assert "--repeat\n3" in args_txt
    assert "--no-perf" not in args_txt
    summary_md = (ws / "fast_eval" / "perf_fast_summary.md").read_text(encoding="utf-8")
    assert "Slowest / Lowest-Speedup Cases First" in summary_md
    assert "100.00" in summary_md


def test_collect_golden_baselines_dry_run_and_optional_cpu_microbench(tmp_path: Path):
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    meta_path = bench_root / "tasks" / "metadata" / "910b3.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    # Pre-populate level1/exp completely; leave level4/sparse_attn missing
    meta_path.write_text(
        json.dumps(
            {
                "_metadata": {"hardware": "910b3"},
                "level1": {
                    "exp": {
                        "1": {"baseline_perf_us": 12.3, "t_hw_us": 4.1},
                        "2": {"baseline_perf_us": 24.6, "t_hw_us": 8.2},
                        "3": {"baseline_perf_us": 48.9, "t_hw_us": 16.3},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    import collect_cann_bench_golden_baselines as cg  # noqa: E402

    dry = cg.merge_golden_baselines(bench_root, meta_path, dry_run=True)
    assert dry["missing_ops"] == 1
    assert dry["ops"][0]["op"] == "level4/sparse_attn"

    try:
        import torch  # noqa: F401, PLC0415
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        import bench_kernel_fast as bkf  # noqa: E402

        bres = bkf.bench_cases(l1_task, case_ids=["1", "2"], warmup=1, repeat=2, cpu_mode=True, golden_only=True)
        assert bres["status"] == "ok"
        assert len(bres["cases"]) == 2
        assert bres["cases"][0]["golden_us"] > 0

        # Non-destructive merge preserves existing level1/exp and populates level4/sparse_attn
        merged = cg.merge_golden_baselines(
            bench_root, meta_path, warmup=1, repeat=2, cpu_mode=True, dry_run=False
        )
        assert merged["collected_cases"] == 2
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        assert saved["level1"]["exp"]["1"]["baseline_perf_us"] == pytest.approx(12.3)
        assert saved["level4"]["sparse_attn"]["s0"]["baseline_perf_us"] > 0
        assert saved["level4"]["sparse_attn"]["s0"]["t_hw_us"] >= 1.0


def test_run_operator_agent_stage2_optimize_promote_and_rollback(tmp_path: Path):
    """End-to-end state-machine test of --perf-mode optimize:
    Phase 1 writes v1 (pass, hap=0.40, lat=80us);
    Stage 2 Round 1 upgrades to v2_fast (pass, hap=0.85, lat=25us) -> promoted to best_perf/;
    Stage 2 Round 2 writes v3_broken (fails accuracy) -> rolled back to v2_fast automatically!
    """
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    # Replace mock run_evaluation.sh with version-aware evaluator reading submission/op_kernel/exp.cpp
    eval_sh = bench_root / "scripts" / "run_evaluation.sh"
    eval_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
HAS_NO_PERF=0
SRC_DIR=""
REPORTS_DIR=""
prev=""
for a in "$@"; do
  [[ "$a" == "--no-perf" ]] && HAS_NO_PERF=1
  [[ "$prev" == "--source-dir" ]] && SRC_DIR="$a"
  [[ "$prev" == "--reports-dir" ]] && REPORTS_DIR="$a"
  prev="$a"
done
mkdir -p "${REPORTS_DIR:-/tmp}"
REPORT_FILE="${REPORTS_DIR:-/tmp}/eval_report_mock.json"
python3 - "$SRC_DIR" "$REPORT_FILE" "$HAS_NO_PERF" <<'PY'
import json, pathlib, sys
src_dir, out_path, no_perf = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
cpp = src_dir / "op_kernel" / "exp.cpp"
txt = cpp.read_text(encoding="utf-8") if cpp.is_file() else ""
if "V3_BROKEN" in txt:
    report = {
        "total_operators": 1, "total_cases": 2, "passed_cases": 1, "failed_cases": 1,
        "operators": [{"total_cases": 2, "passed_cases": 1, "failed_cases": 1, "compile_runtime_score": 1.0,
                       "cases": [{"case_id": "1", "status": "success"}, {"case_id": "2", "status": "failed", "error_msg": "ULP mismatch"}]}]
    }
    rc = 1
elif "V2_FAST" in txt:
    report = {
        "total_operators": 1, "total_cases": 2, "passed_cases": 2, "failed_cases": 0,
        "operators": [{"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "compile_runtime_score": 1.0,
                       "performance_score": 0.0 if no_perf else 0.85, "avg_speedup": 0.0 if no_perf else 2.2,
                       "cases": [{"case_id": "1", "status": "success", "elapsed_us": None if no_perf else 20.0},
                                 {"case_id": "2", "status": "success", "elapsed_us": None if no_perf else 30.0}]}]
    }
    rc = 0
else:
    report = {
        "total_operators": 1, "total_cases": 2, "passed_cases": 2, "failed_cases": 0,
        "operators": [{"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "compile_runtime_score": 1.0,
                       "performance_score": 0.0 if no_perf else 0.40, "avg_speedup": 0.0 if no_perf else 0.7,
                       "cases": [{"case_id": "1", "status": "success", "elapsed_us": None if no_perf else 70.0},
                                 {"case_id": "2", "status": "success", "elapsed_us": None if no_perf else 90.0}]}]
    }
    rc = 0
open(out_path, "w", encoding="utf-8").write(json.dumps(report))
raise SystemExit(rc)
PY
""",
        encoding="utf-8",
    )
    eval_sh.chmod(eval_sh.stat().st_mode | stat.S_IXUSR)

    # Create mock dsh + portable timeout shim (for macOS where GNU timeout isn't in /usr/bin)
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_timeout = fake_bin / "timeout"
    fake_timeout.write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do\n"
        "  [[ \"$1\" == --signal* || \"$1\" == -s || \"$1\" == -k ]] && shift\n"
        "  shift\n"
        "done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    fake_timeout.chmod(fake_timeout.stat().st_mode | stat.S_IXUSR)
    counter_file = tmp_path / "dsh_calls.txt"
    fake_dsh = fake_bin / "dsh"
    fake_dsh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
n=0
[[ -f {str(counter_file)!r} ]] && n=$(cat {str(counter_file)!r})
n=$((n + 1))
echo "$n" > {str(counter_file)!r}
mkdir -p submission/op_kernel
if [[ "$n" -eq 1 ]]; then
  echo 'extern "C" __global__ void exp_op() {{ /* V1_BASE */ }}' > submission/op_kernel/exp.cpp
elif [[ "$n" -eq 2 ]]; then
  echo 'extern "C" __global__ void exp_op() {{ /* V2_FAST */ }}' > submission/op_kernel/exp.cpp
else
  echo 'extern "C" __global__ void exp_op() {{ /* V3_BROKEN */ }}' > submission/op_kernel/exp.cpp
fi
exit 0
""",
        encoding="utf-8",
    )
    fake_dsh.chmod(fake_dsh.stat().st_mode | stat.S_IXUSR)

    out_dir = tmp_path / "run_opt"
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["SEAM_SKIP_KB_BUILD"] = "1"
    env["SEAM_TMPDIR"] = str(tmp_path / "seam_tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv_cache")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip_cache")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms_cache")
    env["TEST_OPT_KEY"] = "dummy-key"

    proc = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(l1_task),
            str(bench_root),
            "--benchmark", "cann_bench",
            "--track", "ascendc",
            "--perf-mode", "optimize",
            "--perf-rounds", "2",
            "--perf-reserve", "30",
            "--min-perf-budget", "5",
            "--task-budget", "120",
            "--target-soc", "Ascend910B3",
            "--device", "0",
            "--api-key-env", "TEST_OPT_KEY",
            "--operator-output-dir", str(out_dir),
            "--no-triage-agent",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["perf_mode"] == "optimize"
    assert run_meta["perf_rounds_used"] == 2
    assert run_meta["baseline_hap_score"] == pytest.approx(0.40)
    assert run_meta["baseline_latency_us"] == pytest.approx(80.0)
    assert run_meta["best_hap_score"] == pytest.approx(0.85)
    assert run_meta["best_latency_us"] == pytest.approx(25.0)
    assert run_meta["hap_score"] == pytest.approx(0.85)
    assert run_meta["latency_us"] == pytest.approx(25.0)
    assert run_meta["full_exit"] == 0
    assert run_meta["harness_tampered"] is False
    # Round 2 broke accuracy, so submission/ MUST have rolled back to V2_FAST!
    final_cpp = (out_dir / "workspace" / "submission" / "op_kernel" / "exp.cpp").read_text(encoding="utf-8")
    assert "V2_FAST" in final_cpp
    assert "V3_BROKEN" not in final_cpp
    assert (out_dir / "workspace" / "best_correct" / "submission" / "op_kernel" / "exp.cpp").is_file()
    assert (out_dir / "workspace" / "best_perf" / "perf_meta.json").is_file()
    assert (out_dir / "perf-opt-1.prompt.txt").is_file()
    assert (out_dir / "perf-opt-2.prompt.txt").is_file()
    # Rollback MUST NOT poison final-feedback.jsonl, evaluations/result.json, or triage.json!
    assert run_meta["triage_decision"] == "done"
    assert run_meta["agent_exit"] == 0
    fb_lines = [
        json.loads(l)
        for l in (out_dir / "workspace" / "final-feedback.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert fb_lines[-1]["metrics"]["operator_passed"] is True
    eval_res = json.loads((out_dir / "workspace" / "evaluations" / "result.json").read_text(encoding="utf-8"))
    assert eval_res["operator_passed"] is True
    perf_res = json.loads((out_dir / "workspace" / "evaluations" / "perf_result.json").read_text(encoding="utf-8"))
    assert perf_res["perf"]["latency_us"] == pytest.approx(25.0)


def test_stage2_blocks_partial_perf_promotion_and_handles_stage2_timeout(tmp_path: Path):
    """Audit regression test:
    - Round 1 passes accuracy but perf crashes on 1/2 cases (only 1 tiny case timed at 5us vs 2 cases at 80us) -> MUST NOT promote!
    - Round 2 times out (dsh exit 124) after breaking accuracy -> MUST rollback AND still exit 0 with triage=done!
    - Round 2 prompt MUST include rollback warning from Round 1 AND best_perf's perf_summary.md!
    """
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    eval_sh = bench_root / "scripts" / "run_evaluation.sh"
    eval_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
HAS_NO_PERF=0
SRC_DIR=""
REPORTS_DIR=""
prev=""
for a in "$@"; do
  [[ "$a" == "--no-perf" ]] && HAS_NO_PERF=1
  [[ "$prev" == "--source-dir" ]] && SRC_DIR="$a"
  [[ "$prev" == "--reports-dir" ]] && REPORTS_DIR="$a"
  prev="$a"
done
mkdir -p "${REPORTS_DIR:-/tmp}"
REPORT_FILE="${REPORTS_DIR:-/tmp}/eval_report_mock.json"
python3 - "$SRC_DIR" "$REPORT_FILE" "$HAS_NO_PERF" <<'PY'
import json, pathlib, sys
src_dir, out_path, no_perf = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
cpp = src_dir / "op_kernel" / "exp.cpp"
txt = cpp.read_text(encoding="utf-8") if cpp.is_file() else ""
if "V2_PARTIAL_PERF" in txt:
    if no_perf:
        report = {
            "total_operators": 1, "total_cases": 2, "passed_cases": 2, "failed_cases": 0,
            "operators": [{"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "compile_runtime_score": 1.0,
                           "cases": [{"case_id": "1", "status": "success"}, {"case_id": "2", "status": "success"}]}]
        }
        rc = 0
    else:
        # Case 2 crashes during perf, leaving only tiny case 1 at 5.0 us!
        report = {
            "total_operators": 1, "total_cases": 2, "passed_cases": 1, "failed_cases": 1,
            "operators": [{"total_cases": 2, "passed_cases": 1, "failed_cases": 1, "compile_runtime_score": 1.0,
                           "performance_score": 0.0, "avg_speedup": 0.0,
                           "cases": [{"case_id": "1", "status": "success", "elapsed_us": 5.0},
                                     {"case_id": "2", "status": "failed", "error_msg": "msprof OOM"}]}]
        }
        rc = 1
elif "V3_TIMEOUT_BROKEN" in txt:
    report = {
        "total_operators": 1, "total_cases": 2, "passed_cases": 0, "failed_cases": 2,
        "operators": [{"total_cases": 2, "passed_cases": 0, "failed_cases": 2, "compile_runtime_score": 0.0,
                       "cases": [{"case_id": "1", "status": "failed"}, {"case_id": "2", "status": "failed"}]}]
    }
    rc = 1
else:
    report = {
        "total_operators": 1, "total_cases": 2, "passed_cases": 2, "failed_cases": 0,
        "operators": [{"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "compile_runtime_score": 1.0,
                       "performance_score": 0.0, "avg_speedup": 0.0,
                       "cases": [{"case_id": "1", "status": "success", "elapsed_us": None if no_perf else 70.0},
                                 {"case_id": "2", "status": "success", "elapsed_us": None if no_perf else 90.0}]}]
    }
    rc = 0
open(out_path, "w", encoding="utf-8").write(json.dumps(report))
raise SystemExit(rc)
PY
""",
        encoding="utf-8",
    )
    eval_sh.chmod(eval_sh.stat().st_mode | stat.S_IXUSR)

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_timeout = fake_bin / "timeout"
    fake_timeout.write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do\n"
        "  [[ \"$1\" == --signal* || \"$1\" == -s || \"$1\" == -k ]] && shift\n"
        "  shift\n"
        "done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    fake_timeout.chmod(fake_timeout.stat().st_mode | stat.S_IXUSR)
    counter_file = tmp_path / "dsh_calls2.txt"
    fake_dsh = fake_bin / "dsh"
    fake_dsh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
n=0
[[ -f {str(counter_file)!r} ]] && n=$(cat {str(counter_file)!r})
n=$((n + 1))
echo "$n" > {str(counter_file)!r}
mkdir -p submission/op_kernel
if [[ "$n" -eq 1 ]]; then
  echo 'extern "C" __global__ void exp_op() {{ /* V1_BASE */ }}' > submission/op_kernel/exp.cpp
  exit 0
elif [[ "$n" -eq 2 ]]; then
  echo 'extern "C" __global__ void exp_op() {{ /* V2_PARTIAL_PERF */ }}' > submission/op_kernel/exp.cpp
  exit 0
else
  echo 'extern "C" __global__ void exp_op() {{ /* V3_TIMEOUT_BROKEN */ }}' > submission/op_kernel/exp.cpp
  exit 124
fi
""",
        encoding="utf-8",
    )
    fake_dsh.chmod(fake_dsh.stat().st_mode | stat.S_IXUSR)

    out_dir = tmp_path / "run_guard"
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["SEAM_SKIP_KB_BUILD"] = "1"
    env["SEAM_TMPDIR"] = str(tmp_path / "seam_tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv_cache")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip_cache")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms_cache")
    env["TEST_OPT_KEY"] = "dummy-key"

    proc = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(l1_task),
            str(bench_root),
            "--benchmark", "cann_bench",
            "--track", "ascendc",
            "--perf-mode", "optimize",
            "--perf-rounds", "2",
            "--perf-reserve", "30",
            "--min-perf-budget", "5",
            "--task-budget", "120",
            "--target-soc", "Ascend910B3",
            "--device", "0",
            "--api-key-env", "TEST_OPT_KEY",
            "--operator-output-dir", str(out_dir),
            "--no-triage-agent",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Even though Stage 2 Round 2 exited 124, Phase 1 passed and best_perf was restored cleanly -> exit 0!
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["agent_exit"] == 0
    assert run_meta["triage_decision"] == "done"
    # Partial perf (5us on 1/2 cases) MUST NOT have been promoted over V1_BASE (80us on 2/2 cases)
    assert run_meta["best_latency_us"] == pytest.approx(80.0)
    final_cpp = (out_dir / "workspace" / "submission" / "op_kernel" / "exp.cpp").read_text(encoding="utf-8")
    assert "V1_BASE" in final_cpp
    # Round 2 prompt MUST include rollback warning and restored best_perf summary (80.0 us / 90.00, NOT 5.00!)
    p2 = (out_dir / "perf-opt-2.prompt.txt").read_text(encoding="utf-8")
    assert "WARNING FROM PREVIOUS ROUND" in p2
    assert "80.0 us" in p2
    assert "90.00" in p2
    assert "5.00" not in p2


def test_bench_kernel_fast_official_inputs_signature_and_scheduler_timeout(tmp_path: Path):
    import schedule_operator_runs as sched  # noqa: E402

    t_off = sched.compute_launcher_timeout(budget=3600, full_timeout=1800, repair_rounds=1, perf_mode="off")
    t_eval = sched.compute_launcher_timeout(budget=3600, full_timeout=1800, repair_rounds=1, perf_mode="eval_only")
    t_opt = sched.compute_launcher_timeout(budget=3600, full_timeout=1800, repair_rounds=1, perf_mode="optimize", perf_rounds=3)
    assert t_eval == t_off + 1800
    assert t_opt == t_off + 7 * 1800

    try:
        import torch  # noqa: F401, PLC0415
    except ImportError:
        return

    import bench_kernel_fast as bkf  # noqa: E402

    bench_root = tmp_path / "cb"
    inputs_py = bench_root / "scripts" / "baseline" / "inputs.py"
    inputs_py.parent.mkdir(parents=True, exist_ok=True)
    marker = tmp_path / "inputs_called.json"
    inputs_py.write_text(
        f"""import json, torch
def build_inputs(input_shape, dtype, value_range, case_id: int, op_key: str = ""):
    open({str(marker)!r}, "w").write(json.dumps({{"case_id": case_id, "op_key": op_key}}))
    return [torch.ones(input_shape[0], dtype=torch.float32)]
def to_device(inputs, device):
    return [x.to(device) if hasattr(x, "to") else x for x in inputs]
""",
        encoding="utf-8",
    )
    tensors, _attrs = bkf._build_inputs_for_case(
        {"input_shape": [[4, 4]], "dtype": ["float32"], "value_range": [-1, 1]},
        bench_root=bench_root,
        device="cpu",
        case_id_int=7,
        op_key="level3/roi_align",
    )
    assert len(tensors) == 1 and tuple(tensors[0].shape) == (4, 4)
    called = json.loads(marker.read_text(encoding="utf-8"))
    assert called == {"case_id": 7, "op_key": "level3/roi_align"}


def test_stage2_early_stop_round_cap_and_resume_fast_path(tmp_path: Path):
    """Verify:
    1) --resume on an already-passing CANN Bench workspace skips Phase 1 dsh and jumps straight to Stage 2.
    2) --perf-round-budget caps the per-round budget shown in the Stage 2 prompt.
    3) --perf-target-hap early-stops remaining Stage 2 rounds once target HAP is reached.
    """
    bench_root, l1_task = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    eval_sh = bench_root / "scripts" / "run_evaluation.sh"
    eval_sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
HAS_NO_PERF=0
SRC_DIR=""
REPORTS_DIR=""
prev=""
for a in "$@"; do
  [[ "$a" == "--no-perf" ]] && HAS_NO_PERF=1
  [[ "$prev" == "--source-dir" ]] && SRC_DIR="$a"
  [[ "$prev" == "--reports-dir" ]] && REPORTS_DIR="$a"
  prev="$a"
done
mkdir -p "${REPORTS_DIR:-/tmp}"
REPORT_FILE="${REPORTS_DIR:-/tmp}/eval_report_mock.json"
python3 - "$SRC_DIR" "$REPORT_FILE" "$HAS_NO_PERF" <<'PY'
import json, pathlib, sys
src_dir, out_path, no_perf = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
cpp = src_dir / "op_kernel" / "exp.cpp"
txt = cpp.read_text(encoding="utf-8") if cpp.is_file() else ""
if "V2_TARGET" in txt:
    hap, lat = (0.0 if no_perf else 0.92), (None if no_perf else 15.0)
else:
    hap, lat = (0.0 if no_perf else 0.45), (None if no_perf else 60.0)
report = {
    "total_operators": 1, "total_cases": 2, "passed_cases": 2, "failed_cases": 0,
    "operators": [{"total_cases": 2, "passed_cases": 2, "failed_cases": 0, "compile_runtime_score": 1.0,
                   "performance_score": hap, "avg_speedup": 2.5 if "V2_TARGET" in txt else 0.8,
                   "cases": [{"case_id": "1", "status": "success", "elapsed_us": lat},
                             {"case_id": "2", "status": "success", "elapsed_us": lat}]}]
}
open(out_path, "w", encoding="utf-8").write(json.dumps(report))
PY
""",
        encoding="utf-8",
    )
    eval_sh.chmod(eval_sh.stat().st_mode | stat.S_IXUSR)

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_timeout = fake_bin / "timeout"
    fake_timeout.write_text(
        "#!/usr/bin/env bash\n"
        "while [[ \"$1\" == -* ]]; do\n"
        "  [[ \"$1\" == --signal* || \"$1\" == -s || \"$1\" == -k ]] && shift\n"
        "  shift\n"
        "done\n"
        "shift\n"
        "exec \"$@\"\n",
        encoding="utf-8",
    )
    fake_timeout.chmod(fake_timeout.stat().st_mode | stat.S_IXUSR)
    counter_file = tmp_path / "dsh_resume_calls.txt"
    fake_dsh = fake_bin / "dsh"
    fake_dsh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
n=0
[[ -f {str(counter_file)!r} ]] && n=$(cat {str(counter_file)!r})
n=$((n + 1))
echo "$n" > {str(counter_file)!r}
mkdir -p submission/op_kernel
echo 'extern "C" __global__ void exp_op() {{ /* V2_TARGET */ }}' > submission/op_kernel/exp.cpp
exit 0
""",
        encoding="utf-8",
    )
    fake_dsh.chmod(fake_dsh.stat().st_mode | stat.S_IXUSR)

    # Pre-seed an already-passing workspace (simulating resuming a 56/60 passing op)
    out_dir = tmp_path / "run_resume_opt"
    ws = out_dir / "workspace"
    import shutil

    shutil.copytree(l1_task, ws)
    (ws / "submission" / "op_kernel").mkdir(parents=True, exist_ok=True)
    (ws / "submission" / "op_kernel" / "exp.cpp").write_text(
        'extern "C" __global__ void exp_op() { /* V1_ALREADY_PASS */ }\n', encoding="utf-8"
    )
    (ws / "final-feedback.jsonl").write_text(
        json.dumps({"status": "passed", "metrics": {"operator_passed": True, "passed": 2, "total": 2}}) + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["SEAM_SKIP_KB_BUILD"] = "1"
    env["SEAM_TMPDIR"] = str(tmp_path / "seam_tmp")
    env["UV_CACHE_DIR"] = str(tmp_path / "uv_cache")
    env["PIP_CACHE_DIR"] = str(tmp_path / "pip_cache")
    env["MODELSCOPE_CACHE"] = str(tmp_path / "ms_cache")
    env["TEST_OPT_KEY"] = "dummy-key"

    proc = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_operator_agent.sh"),
            str(l1_task),
            str(bench_root),
            "--benchmark", "cann_bench",
            "--track", "ascendc",
            "--resume",
            "--perf-mode", "optimize",
            "--perf-rounds", "3",
            "--perf-reserve", "30",
            "--perf-round-budget", "45",
            "--perf-target-hap", "0.90",
            "--min-perf-budget", "5",
            "--task-budget", "300",
            "--target-soc", "Ascend910B3",
            "--device", "0",
            "--api-key-env", "TEST_OPT_KEY",
            "--operator-output-dir", str(out_dir),
            "--no-triage-agent",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    # Phase 1 was skipped, Round 1 hit hap=0.92 >= 0.90, so Rounds 2 & 3 were early-stopped -> dsh called ONLY ONCE!
    assert int(counter_file.read_text(encoding="utf-8").strip()) == 1
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["perf_rounds_used"] == 1
    assert run_meta["baseline_hap_score"] == pytest.approx(0.45)
    assert run_meta["best_hap_score"] == pytest.approx(0.92)
    assert run_meta["triage_decision"] == "done"
    p1 = (out_dir / "perf-opt-1.prompt.txt").read_text(encoding="utf-8")
    assert "round budget: 45s" in p1
    assert not (out_dir / "perf-opt-2.prompt.txt").exists()


def test_run_cann_bench_batch_dry_run_discovers_and_filters(tmp_path: Path):
    bench_root, _ = _make_mock_cann_bench(tmp_path, eval_behavior="pass")
    out_all = tmp_path / "batch_all"
    proc = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_cann_bench_batch.sh"),
            "--bench-root", str(bench_root),
            "--output-root", str(out_all),
            "--collect-baselines",
            "--cards", "0,1",
            "--perf-rounds", "3",
            "--perf-round-budget", "1800",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    tasks = json.loads((out_all / "tasks.json").read_text(encoding="utf-8"))
    assert {(t["level"], t["name"]) for t in tasks} == {("level1", "exp"), ("level4", "sparse_attn")}
    assert "--benchmark cann_bench" in proc.stdout
    assert "--perf-mode optimize" in proc.stdout
    assert "--max-resumes 2" in proc.stdout
    assert "collect_cann_bench_golden_baselines.py" in proc.stdout

    # Filter by --ops
    out_one = tmp_path / "batch_one"
    proc2 = subprocess.run(
        [
            "bash",
            str(SCRIPTS_DIR / "run_cann_bench_batch.sh"),
            "--bench-root", str(bench_root),
            "--output-root", str(out_one),
            "--ops", "sparse_attn",
            "--resume-existing",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stdout + "\n" + proc2.stderr
    tasks2 = json.loads((out_one / "tasks.json").read_text(encoding="utf-8"))
    assert tasks2 == [{"level": "level4", "name": "sparse_attn"}]
    assert "--resume-existing" in proc2.stdout
