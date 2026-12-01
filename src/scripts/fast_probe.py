#!/usr/bin/env python3
"""Run selected workloads against a locally built kernel.so (diagnostic only)."""
from __future__ import annotations

import json
import sys
import traceback
import importlib.util
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from npu_kernelbench.cli.config import BenchmarkConfig
from npu_kernelbench.data.definition import Definition
from npu_kernelbench.data.solution import Solution
from npu_kernelbench.data.workload import ToleranceSpec, Workload
from npu_kernelbench.evaluator.default import DefaultEvaluator, _run_reference
from npu_kernelbench.evaluator.evaluator import BaselineHandle


def status_value(value: object) -> str:
    return str(getattr(value, "value", value))


def _npu_sync() -> None:
    if hasattr(torch, "npu") and hasattr(torch.npu, "synchronize"):
        torch.npu.synchronize()


def _normalize_outputs(value: object, output_keys: list[str]) -> list:
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, dict):
        return [value[k] for k in output_keys if k in value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def summarize_tensor_error(
    cand_tensors: list,
    ref_tensors: list,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> list[dict]:
    details: list[dict] = []
    for idx, (c_raw, r_raw) in enumerate(zip(cand_tensors, ref_tensors)):
        if not (torch.is_tensor(c_raw) and torch.is_tensor(r_raw)):
            continue
        item: dict = {
            "output_index": idx,
            "candidate_shape": list(c_raw.shape),
            "reference_shape": list(r_raw.shape),
            "candidate_dtype": str(c_raw.dtype).replace("torch.", ""),
            "reference_dtype": str(r_raw.dtype).replace("torch.", ""),
        }
        if list(c_raw.shape) != list(r_raw.shape):
            item["shape_mismatch"] = True
            details.append(item)
            continue
        total = int(r_raw.numel())
        item["total_elements"] = total
        if total == 0:
            item["mismatch_count"] = 0
            details.append(item)
            continue
        try:
            c = c_raw.detach().cpu().to(torch.float64)
            r = r_raw.detach().cpu().to(torch.float64)
            c_nan = torch.isnan(c)
            r_nan = torch.isnan(r)
            c_inf = torch.isinf(c)
            r_inf = torch.isinf(r)
            item["cand_has_nan"] = bool(c_nan.any().item())
            item["cand_has_inf"] = bool(c_inf.any().item())
            item["ref_has_nan"] = bool(r_nan.any().item())
            item["ref_has_inf"] = bool(r_inf.any().item())

            abs_diff = (c - r).abs()
            tol = atol + rtol * r.abs()
            mismatch = (abs_diff > tol) | (c_nan != r_nan) | (c_inf != r_inf)
            bad_count = int(mismatch.sum().item())
            item["mismatch_count"] = bad_count
            item["mismatch_ratio"] = round(bad_count / total, 6)
            if bad_count > 0:
                flat_mismatch = mismatch.reshape(-1)
                first_flat = int(torch.nonzero(flat_mismatch, as_tuple=False)[0].item())
                first_coord = _unravel_index(first_flat, list(r.shape))
                item["first_mismatch_coord"] = first_coord
                item["candidate_at_first"] = _safe_scalar(c.reshape(-1)[first_flat].item())
                item["reference_at_first"] = _safe_scalar(r.reshape(-1)[first_flat].item())

                # Locate max error (prioritize NaN/Inf mismatch if any, else max finite abs_diff)
                nan_inf_bad = (c_nan != r_nan) | (c_inf != r_inf)
                if bool(nan_inf_bad.any().item()):
                    max_flat = int(torch.nonzero(nan_inf_bad.reshape(-1), as_tuple=False)[0].item())
                else:
                    finite_diff = torch.where(torch.isfinite(abs_diff), abs_diff, torch.full_like(abs_diff, -1.0))
                    max_flat = int(torch.argmax(finite_diff.reshape(-1)).item())
                max_coord = _unravel_index(max_flat, list(r.shape))
                item["max_error_coord"] = max_coord
                item["candidate_at_max"] = _safe_scalar(c.reshape(-1)[max_flat].item())
                item["reference_at_max"] = _safe_scalar(r.reshape(-1)[max_flat].item())
        except Exception as exc:  # noqa: BLE001
            item["diff_error"] = f"{type(exc).__name__}: {exc}"[:200]
        details.append(item)
    return details


def _unravel_index(flat_idx: int, shape: list[int]) -> list[int]:
    if not shape:
        return []
    coords = []
    rem = flat_idx
    for dim in reversed(shape):
        coords.append(rem % dim if dim > 0 else 0)
        rem //= dim if dim > 0 else 1
    coords.reverse()
    return coords


def _safe_scalar(val: float) -> object:
    if val != val:
        return "NaN"
    if val == float("inf"):
        return "Inf"
    if val == float("-inf"):
        return "-Inf"
    return round(val, 8)


def main() -> int:
    task = Path(sys.argv[1]).resolve()
    solution = Solution.model_validate(json.loads((task / "solution.json").read_text()))
    definition = Definition.model_validate(json.loads((task / "definition.json").read_text()))
    workloads = [
        Workload.model_validate(json.loads(line))
        for line in (task / "workload.jsonl").read_text().splitlines()
        if line.strip()
    ]

    # Task-card validation hook: per-case tolerance overrides.
    checks_path = task / "validation" / "checks.json"
    checks = {}
    if checks_path.is_file():
        for item in json.loads(checks_path.read_text()).get("cases", []):
            if item.get("uuid"):
                checks[item["uuid"]] = item.get("tolerance") or {}
    # A task-specific reference module may replace definition.reference.
    module_path = task / "validation" / "module.py"
    if module_path.is_file():
        definition = definition.model_copy(update={"reference": module_path.read_text()})

    prepare = None
    prepare_path = task / "validation" / "prepare_inputs.py"
    if prepare_path.is_file():
        prep_spec = importlib.util.spec_from_file_location("fast_prepare_inputs", prepare_path)
        prep_module = importlib.util.module_from_spec(prep_spec)
        assert prep_spec.loader is not None
        prep_spec.loader.exec_module(prep_module)
        prepare = getattr(prep_module, "prepare", None)

    torch.ops.load_library(str(task / "kernel.so"))

    entry = task / "sources" / solution.get_entry_path()
    spec = importlib.util.spec_from_file_location("fast_candidate", entry)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    fn = getattr(module, solution.get_entry_symbol())
    output_keys = list(definition.outputs.keys())

    config = BenchmarkConfig(
        benchmark_reference=False,
        warmup_runs=0,
        iterations=1,
        npu_id=0,
        npu_ids=[0],
        enable_anti_hack=[],
        solution_source_dir=str(task / "sources"),
    )
    evaluator = DefaultEvaluator()
    for workload in workloads:
        if workload.uuid in checks:
            workload = workload.model_copy(update={"tolerance": ToleranceSpec(**checks[workload.uuid])})
        stage = "input_gen"
        try:
            inputs = None
            if callable(prepare):
                inputs = prepare(workload, "npu:0", config.seed)
                _npu_sync()
            if inputs is not None:
                if not isinstance(inputs, (list, tuple)):
                    inputs = [inputs]
                stage = "reference"
                outputs = _run_reference(definition.reference, list(inputs), output_keys)
                _npu_sync()
                baseline = BaselineHandle(
                    definition_name=definition.name, device="npu:0",
                    workload_uuid=workload.uuid, inputs=list(inputs), outputs=outputs,
                )
            else:
                # Separate input generation and reference execution where possible
                _gen_inputs = None
                try:
                    from npu_kernelbench.evaluator.generator import gen_inputs as _gen_inputs  # type: ignore[attr-defined]
                except ImportError:
                    try:
                        from npu_kernelbench.evaluator.generator import generate_inputs as _gen_inputs  # type: ignore[attr-defined]
                    except ImportError:
                        _gen_inputs = None
                if callable(_gen_inputs):
                    try:
                        stage = "input_gen"
                        gen = _gen_inputs(definition, workload, "npu:0", config.seed)
                        _npu_sync()
                    except TypeError:
                        stage = "reference"
                        baseline = evaluator.build_baseline(definition, workload, "npu:0", config)
                        _npu_sync()
                    else:
                        stage = "reference"
                        outputs = _run_reference(definition.reference, list(gen), output_keys)
                        _npu_sync()
                        baseline = BaselineHandle(
                            definition_name=definition.name, device="npu:0",
                            workload_uuid=workload.uuid, inputs=list(gen), outputs=outputs,
                        )
                else:
                    stage = "reference"
                    baseline = evaluator.build_baseline(definition, workload, "npu:0", config)
                    _npu_sync()

            ref_tensors = [
                baseline.outputs[k] for k in output_keys
                if isinstance(baseline.outputs, dict) and k in baseline.outputs and torch.is_tensor(baseline.outputs[k])
            ] if isinstance(baseline.outputs, dict) else []
            reference_outputs = [
                {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
                for t in ref_tensors
            ]

            stage = "candidate"
            captured: dict = {"tensors": None, "outputs": None, "error": None}

            def _wrapped_fn(*args, **kwargs):
                try:
                    val = fn(*args, **kwargs)
                    _npu_sync()
                except Exception as exc:  # noqa: BLE001
                    captured["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    raise
                norm = _normalize_outputs(val, output_keys)
                captured["tensors"] = [t for t in norm if torch.is_tensor(t)]
                captured["outputs"] = [
                    {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
                    for t in captured["tensors"]
                ]
                return val

            trace = evaluator.evaluate(definition, workload, _wrapped_fn, baseline, config)
            _npu_sync()
            evaluation = trace.evaluation
            correctness = evaluation.correctness
            status_str = status_value(evaluation.status)
            error_details = None
            if status_str != "PASSED" and captured["tensors"] is not None and ref_tensors:
                tol = getattr(workload, "tolerance", None)
                atol = float(getattr(tol, "max_atol", None) or 1e-5)
                rtol = float(getattr(tol, "max_rtol", None) or 1e-5)
                error_details = summarize_tensor_error(captured["tensors"], ref_tensors, atol=atol, rtol=rtol)

            print(json.dumps({
                "workload": workload.uuid,
                "status": status_str,
                "stage": stage,
                "max_abs": getattr(correctness, "max_absolute_error", None),
                "max_rel": getattr(correctness, "max_relative_error", None),
                "has_nan": getattr(correctness, "has_nan", None),
                "has_inf": getattr(correctness, "has_inf", None),
                "candidate_outputs": captured["outputs"],
                "reference_outputs": reference_outputs,
                "candidate_error": captured["error"],
                "error_details": error_details,
                "log": (evaluation.log or "")[:500],
            }, ensure_ascii=False), flush=True)
        except Exception as exc:  # noqa: BLE001
            tb_text = traceback.format_exc()
            if stage == "reference" and ("gen_inputs" in tb_text or "aclnnInplaceUniform" in tb_text):
                stage = "input_gen"
            print(json.dumps({
                "workload": workload.uuid,
                "status": "RUNTIME_ERROR",
                "stage": stage,
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "traceback": tb_text[-1000:],
            }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
