import json
from pathlib import Path

from core.operator_constraints import preflight_operator_sources


def test_operator_constraints_reject_forbidden_api(tmp_path: Path) -> None:
    _write_solution(tmp_path, "import torch\ndef run(x):\n    return torch.erf(x)\n")
    result = preflight_operator_sources(
        tmp_path,
        json.dumps({"api_policy": {"forbidden_api": ["torch.erf"]}}),
    )
    assert result["passed"] is False
    assert result["violations"][0]["api"] == "torch.erf"


def test_operator_constraints_allow_generated_custom_op(tmp_path: Path) -> None:
    _write_solution(
        tmp_path,
        "import torch\ndef run(x):\n"
        "    return torch.ops.cpp_extension_acs.gelu_(x)\n",
    )
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is True


def test_operator_constraints_allow_non_gelu_generated_custom_op(tmp_path: Path) -> None:
    _write_solution(
        tmp_path,
        "import torch\ndef run(x, y):\n"
        "    return torch.ops.cpp_extension_acs.add_custom(x, y)\n",
    )
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is True


def test_operator_constraints_reject_unlisted_torch_api(tmp_path: Path) -> None:
    _write_solution(tmp_path, "import torch\ndef run(x):\n    return torch.sigmoid(x)\n")
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is False
    assert result["violations"][0]["api"] == "torch.sigmoid"


def test_operator_preflight_does_not_scan_reference_source(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "import torch\ndef run(x):\n    return torch.erf(x)\n", encoding="utf-8"
    )
    _write_solution(
        tmp_path,
        "import torch\ndef run(x):\n"
        "    return torch.ops.cpp_extension_acs.gelu_(x)\n",
    )
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is True
    assert result["files_scanned"] == 1


def test_operator_constraints_resolve_torch_aliases(tmp_path: Path) -> None:
    _write_solution(
        tmp_path,
        "import torch as th\ndef run(x):\n    return th.sigmoid(x)\n",
    )
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is False
    assert result["violations"][0]["api"] == "torch.sigmoid"


def test_operator_constraints_reject_getattr_bypass(tmp_path: Path) -> None:
    _write_solution(
        tmp_path,
        "import torch\ndef run(x):\n    return getattr(torch, 'sigmoid')(x)\n",
    )
    result = preflight_operator_sources(tmp_path)
    assert result["passed"] is False
    assert result["violations"][0]["api"] == "torch.sigmoid"


def _write_solution(task_dir: Path, source: str) -> None:
    solution = {
        "sources": [{"path": "adapter.py", "content": source}],
    }
    (task_dir / "solution.json").write_text(
        json.dumps(solution), encoding="utf-8"
    )


def test_operator_constraints_scan_configured_solution_path(tmp_path: Path) -> None:
    _write_solution(tmp_path, "def run(value):\n    return value\n")
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    _write_solution(candidate_dir, "import torch\ndef run(value):\n    return torch.sigmoid(value)\n")

    result = preflight_operator_sources(tmp_path, solution=candidate_dir / "solution.json")

    assert result["passed"] is False
    assert result["violations"][0]["api"] == "torch.sigmoid"


def test_operator_constraints_allow_non_compute_and_reject_math_apis(tmp_path: Path) -> None:
    example_policy_path = Path(__file__).resolve().parents[2] / "docs" / "operator_constraints.example.json"
    example_policy_text = example_policy_path.read_text(encoding="utf-8")

    non_compute_src = (
        "import torch\n"
        "def run(x):\n"
        "    if not torch.is_tensor(x):\n"
        "        raise ValueError('expected tensor')\n"
        "    _ = torch.finfo(torch.float32)\n"
        "    _ = torch.iinfo(torch.int32)\n"
        "    buf = torch.empty((2, 4), dtype=torch.bfloat16, device=x.device)\n"
        "    z = torch.zeros((2, 4), dtype=torch.int64, device=x.device)\n"
        "    m = torch.ones((2, 4), dtype=torch.bool, device=x.device)\n"
        "    u = torch.full((2,), 1, dtype=torch.uint8, device=x.device)\n"
        "    idx = torch.arange(4, dtype=torch.int32, device=x.device)\n"
        "    v = torch.reshape(torch.transpose(buf, 0, 1), (8,))\n"
        "    parts = torch.split(v, 4)\n"
        "    torch.npu.synchronize()\n"
        "    return torch.ops.cpp_extension_acs.my_stage1(parts[0], z, m, u, idx)\n"
    )
    _write_solution(tmp_path, non_compute_src)

    # Must pass under both DEFAULT_POLICY and docs/operator_constraints.example.json
    assert preflight_operator_sources(tmp_path)["passed"] is True
    assert preflight_operator_sources(tmp_path, example_policy_text)["passed"] is True

    # Math/compute APIs must still be strictly rejected under both policies
    for bad_call, expected_api in [
        ("torch.matmul(x, x)", "torch.matmul"),
        ("torch.softmax(x, dim=-1)", "torch.softmax"),
        ("torch.cat([x, x], dim=0)", "torch.cat"),
        ("torch.sum(x)", "torch.sum"),
        ("torch_npu.npu_matmul(x, x)", "torch_npu.npu_matmul"),
    ]:
        _write_solution(tmp_path, f"import torch\nimport torch_npu\ndef run(x):\n    return {bad_call}\n")
        res_default = preflight_operator_sources(tmp_path)
        res_example = preflight_operator_sources(tmp_path, example_policy_text)
        assert res_default["passed"] is False, bad_call
        assert res_example["passed"] is False, bad_call
        assert res_default["violations"][0]["api"] == expected_api
        assert res_example["violations"][0]["api"] == expected_api

    # Non-dotted entries in allowed_torch_npu_api must NOT prefix-match arbitrary suffixes,
    # while dotted prefixes like torch_npu.npu. still match.
    _write_solution(
        tmp_path,
        "import torch_npu\ndef run(x):\n    torch_npu.npu.current_stream()\n    return x\n",
    )
    assert preflight_operator_sources(tmp_path)["passed"] is True

    _write_solution(
        tmp_path,
        "import torch_npu\ndef run(x):\n    return torch_npu.synchronize_evil(x)\n",
    )
    res_evil = preflight_operator_sources(tmp_path)
    assert res_evil["passed"] is False
    assert res_evil["violations"][0]["api"] == "torch_npu.synchronize_evil"


