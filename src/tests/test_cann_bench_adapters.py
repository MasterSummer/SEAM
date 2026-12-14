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
        "name: Exp\nlevel: level1\ndtypes: [float16, float32]\n",
        encoding="utf-8",
    )
    (l1_task / "golden.py").write_text(
        "import torch\n\ndef golden(x):\n    return torch.exp(x)\n",
        encoding="utf-8",
    )
    (l1_task / "cases.yaml").write_text(
        "- case_id: c0\n  shape: [16, 16]\n  dtype: float16\n"
        "- case_id: c1\n  shape: [256, 256]\n  dtype: float32\n"
        "- case_id: c2\n  shape: [1024, 2048]\n  dtype: float16\n",
        encoding="utf-8",
    )

    (l4_task / "desc.md").write_text("# SparseAttn\nFused sparse attention.\n", encoding="utf-8")
    (l4_task / "proto.json").write_text(json.dumps({"name": "SparseAttn", "level": "level4"}), encoding="utf-8")
    (l4_task / "golden.py").write_text("def golden(q, k, v):\n    return q\n", encoding="utf-8")
    (l4_task / "cases.csv").write_text(
        "case_id,shape,dtype\ns0,\"[1, 8, 64]\",bfloat16\ns1,\"[4, 16, 1024]\",bfloat16\n",
        encoding="utf-8",
    )

    scripts_dir = bench_root / "scripts"
    scripts_dir.mkdir(parents=True)
    eval_sh = scripts_dir / "run_evaluation.sh"
    eval_sh.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "--help" ]]; then
  echo "Usage: run_evaluation.sh --source-dir DIR --operator OP [--case-id ID] [--no-perf]"
  exit 0
fi
HAS_NO_PERF=0
ARGS_LOG="${{SEAM_CANN_BENCH_REPORT_OUT:-/tmp/mock_report.json}}.args"
printf '%s\\n' "$@" > "$ARGS_LOG"
for a in "$@"; do
  [[ "$a" == "--no-perf" ]] && HAS_NO_PERF=1
done
python3 - "${{SEAM_CANN_BENCH_REPORT_OUT:-}}" "$HAS_NO_PERF" "{eval_behavior}" <<'PY'
import json, sys
out_path, no_perf, behavior = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
if behavior == "pass":
    report = {{
        "compile_ok": True,
        "status": "passed",
        "cases": [
            {{"case_id": "c0", "status": "PASSED", "max_ulp": 0.5}},
            {{"case_id": "c1", "status": "PASSED", "max_ulp": 1.0}},
        ],
    }}
    if not no_perf:
        report["performance"] = {{
            "latency_us": 42.5,
            "reference_us": 68.0,
            "roofline_us": 31.2,
            "hap_score": 0.734,
            "speedup": 1.60,
            "bottleneck_hints": ["MTE2 memory bound on large shapes"],
        }}
    rc = 0
else:
    report = {{
        "compile_ok": True,
        "status": "failed",
        "cases": [
            {{"case_id": "c0", "status": "PASSED", "max_ulp": 0.5}},
            {{"case_id": "c1", "status": "FAILED", "max_abs_err": 0.25, "max_ulp": 128}},
        ],
    }}
    rc = 1
if out_path:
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

    # 2. Build failure
    res_build = parse_cann_bench_report(
        {"compile_ok": False, "error": "undeclared identifier DataCopyPad"},
        returncode=1,
        track="ascendc",
        mode="fast",
    )
    assert res_build.status == "build_error"
    assert res_build.error_stage == "build"
    assert res_build.operator_passed is False

    # 3. Timeout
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
    r_fast = adapter.fast_eval(ws, bench_root=bench_root, track="ascendc", device="0", feedback_path=fb_fast)
    assert r_fast.operator_passed is True
    assert not r_fast.perf.has_data()
    fast_args = (ws / "fast_eval" / "cann_bench_fast_report.json.args").read_text(encoding="utf-8")
    assert "--no-perf" in fast_args
    assert "--case-id" in fast_args

    fb_perf = ws / "perf-feedback.jsonl"
    r_perf = adapter.full_eval(ws, bench_root=bench_root, track="ascendc", device="0", with_perf=True, feedback_path=fb_perf)
    assert r_perf.operator_passed is True
    assert r_perf.perf.hap_score == pytest.approx(0.734)
    assert r_perf.perf.latency_us == pytest.approx(42.5)
    perf_args = (ws / "evaluations" / "cann_bench_perf_report.json.args").read_text(encoding="utf-8")
    assert "--no-perf" not in perf_args
    replay = json.loads((ws / "replay.json").read_text(encoding="utf-8"))
    assert replay["operator_passed"] is True
    assert replay["perf"]["hap_score"] == pytest.approx(0.734)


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
    assert (ws / "task_card" / "api_desc.md").is_file()
    assert (ws / "review.json").is_file()
    assert (ws / "perf-feedback.jsonl").is_file()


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
