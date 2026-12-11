#!/usr/bin/env python3
"""Run selected workloads against a locally built kernel.so (diagnostic only)."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import importlib.util
from pathlib import Path

import torch
try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None  # type: ignore[assignment]

try:
    from npu_kernelbench.cli.config import BenchmarkConfig
    from npu_kernelbench.data.definition import Definition
    from npu_kernelbench.data.solution import Solution
    from npu_kernelbench.data.workload import ToleranceSpec, Workload
    from npu_kernelbench.evaluator.default import DefaultEvaluator, _run_reference
    from npu_kernelbench.evaluator.evaluator import BaselineHandle
except ImportError:
    BenchmarkConfig = Definition = Solution = ToleranceSpec = Workload = None  # type: ignore[assignment]
    DefaultEvaluator = _run_reference = BaselineHandle = None  # type: ignore[assignment]

try:
    from npu_kernelbench.evaluator.generator import gen_inputs as _official_gen_inputs
except ImportError:
    _official_gen_inputs = None  # type: ignore[assignment]

try:
    from npu_kernelbench.data.workload import (
        resolve_max_error_cap as _official_resolve_cap,
        resolve_tolerance as _official_resolve_tol,
    )
except ImportError:
    try:
        from npu_kernelbench.evaluator.correctness import (
            resolve_max_error_cap as _official_resolve_cap,
            resolve_tolerance as _official_resolve_tol,
        )
    except ImportError:
        _official_resolve_cap = _official_resolve_tol = None  # type: ignore[assignment]


INPUT_GEN_TB_MARKERS = (
    "gen_inputs",
    "generate_inputs",
    "custom_inputs",
    "aclnnInplaceUniform",
    "DsaRandomUniform",
    "evaluator/generator.py",
)


def detect_tensor_aliasing(group_a, group_b) -> list[dict]:
    """Return index pairs where a tensor in `group_b` shares/overlaps device memory with `group_a`.

    Detects both exact pointer identity (`ptr(a) == ptr(b)`) and sliced views (e.g. `buf[:n]`).
    Zero HBM cost: compares integer `data_ptr()` byte ranges only.
    """
    ranges_a: list[tuple[int, str, int, int]] = []
    for i, obj in enumerate(group_a or []):
        if torch.is_tensor(obj):
            try:
                start = int(obj.data_ptr())
                nbytes = int(obj.numel()) * int(obj.element_size())
                ranges_a.append((i, str(obj.device), start, start + max(1, nbytes)))
            except Exception:  # noqa: BLE001
                continue
    if not ranges_a:
        return []
    hits: list[dict] = []
    for j, obj in enumerate(group_b or []):
        if not torch.is_tensor(obj):
            continue
        try:
            b_dev = str(obj.device)
            b_start = int(obj.data_ptr())
            b_end = b_start + max(1, int(obj.numel()) * int(obj.element_size()))
        except Exception:  # noqa: BLE001
            continue
        for i, a_dev, a_start, a_end in ranges_a:
            if a_dev == b_dev and a_start < b_end and b_start < a_end:
                hits.append({"a_idx": i, "b_idx": j})
    return hits


def evaluate_isolated_alias_check(
    cand_tensors_cpu: list[torch.Tensor],
    ref_tensors_cpu: list[torch.Tensor],
    atol: float = 1e-5,
    rtol: float = 1e-5,
    max_error_cap: float | None = None,
    required_ratio: float | None = None,
    official_check_fn=None,
) -> dict:
    """Compare isolated-input candidate outputs against pre-candidate reference outputs."""
    if callable(official_check_fn):
        res = official_check_fn()
        if isinstance(res, dict) and "passed" in res:
            return res
    if len(cand_tensors_cpu) != len(ref_tensors_cpu):
        return {
            "passed": False,
            "max_abs": None,
            "max_rel": None,
            "has_nan": False,
            "has_inf": False,
            "error_details": [{"note": f"output count mismatch: cand={len(cand_tensors_cpu)} vs ref={len(ref_tensors_cpu)}"}],
        }
    details = summarize_tensor_error(
        cand_tensors_cpu,
        ref_tensors_cpu,
        atol=atol,
        rtol=rtol,
        max_error_cap=max_error_cap,
        eval_status="INCORRECT_NUMERICAL",
        required_ratio=required_ratio,
    )
    any_nan = any(bool(d.get("cand_has_nan") or d.get("ref_has_nan")) for d in details)
    any_inf = any(
        bool(
            (isinstance(d.get("cand_stats"), dict) and int(d["cand_stats"].get("inf_count") or 0) > 0)
            or (isinstance(d.get("ref_stats"), dict) and int(d["ref_stats"].get("inf_count") or 0) > 0)
        )
        for d in details
    )
    max_abs = max((float(d.get("probe_max_abs") or 0.0) for d in details), default=0.0)
    max_rel = max(
        (float((d.get("error_pattern") or {}).get("max_rel") or 0.0) for d in details),
        default=0.0,
    )
    passed = not any_nan and not any_inf
    for d in details:
        if d.get("shape_mismatch"):
            passed = False
        if d.get("cap_exceeded_count") and int(d["cap_exceeded_count"]) > 0:
            passed = False
        mr = d.get("matched_ratio")
        req_r = d.get("required_matched_ratio")
        if mr is not None and req_r is not None:
            if float(mr) < float(req_r):
                passed = False
        elif d.get("mismatch_count") and int(d["mismatch_count"]) > 0:
            passed = False
    return {
        "passed": passed,
        "max_abs": _safe_scalar(max_abs),
        "max_rel": _safe_scalar(max_rel),
        "has_nan": any_nan,
        "has_inf": any_inf,
        "error_details": None if passed else details,
    }


def classify_baseline_error_stage(stage: str, tb_text: str) -> str:
    if stage != "reference":
        return stage
    if "_run_reference" not in tb_text and any(m in tb_text for m in INPUT_GEN_TB_MARKERS):
        return "input_gen"
    return stage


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


def _tol_float(tol_obj: object, *names: str, default: float | None = None) -> float | None:
    for nm in names:
        val = getattr(tol_obj, nm, None) if tol_obj is not None else None
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return default


def collect_gm_entries(
    values: list,
    names: list[str] | None = None,
    role: str = "input",
) -> list[dict]:
    """Capture tensor GM pointer ranges and None optional args for sanitizer address resolution."""
    entries: list[dict] = []
    label_list = names or []
    for idx, val in enumerate(values):
        name = label_list[idx] if idx < len(label_list) else f"{role}_{idx}"
        if val is None:
            entries.append({"role": role, "name": name, "is_none": True})
            continue
        if not torch.is_tensor(val):
            entries.append({"role": role, "name": name, "is_none": False, "scalar_type": type(val).__name__})
            continue
        try:
            ptr = int(val.data_ptr())
            nbytes = int(val.numel()) * int(val.element_size())
            storage_ptr = ptr
            storage_nbytes = nbytes
            try:
                st = val.untyped_storage()
                storage_ptr = int(st.data_ptr())
                storage_nbytes = int(st.nbytes())
            except Exception:  # noqa: BLE001
                pass
            entries.append({
                "role": role,
                "name": name,
                "is_none": False,
                "shape": list(val.shape),
                "dtype": str(val.dtype).replace("torch.", ""),
                "device": str(val.device),
                "numel": int(val.numel()),
                "elem_size": int(val.element_size()),
                "nbytes": nbytes,
                "data_ptr": ptr,
                "data_ptr_hex": hex(ptr),
                "end_ptr": ptr + nbytes,
                "end_ptr_hex": hex(ptr + nbytes),
                "storage_ptr": storage_ptr,
                "storage_nbytes": storage_nbytes,
            })
        except Exception as exc:  # noqa: BLE001
            entries.append({"role": role, "name": name, "error": f"{type(exc).__name__}: {exc}"[:120]})
    return entries


def _write_gm_map(path_str: str, payload: dict) -> None:
    if not path_str:
        return
    try:
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def summarize_int_inputs(inputs: list, input_names: list[str] | None = None) -> list[dict]:
    """Summarize integer/index/offset input tensors to expose empty groups, duplicates, or bounds."""
    summaries: list[dict] = []
    names = input_names or []
    for idx, val in enumerate(inputs):
        if not torch.is_tensor(val) or val.is_floating_point() or val.is_complex() or val.dtype == torch.bool:
            continue
        name = names[idx] if idx < len(names) else f"input_{idx}"
        numel = int(val.numel())
        info: dict = {
            "name": name,
            "shape": list(val.shape),
            "dtype": str(val.dtype).replace("torch.", ""),
            "numel": numel,
        }
        if numel == 0:
            info["empty"] = True
            summaries.append(info)
            continue
        if numel > 1_000_000:
            info["note"] = "skipped_large_int_tensor"
            summaries.append(info)
            continue
        try:
            t = val.detach().cpu().to(torch.int64).reshape(-1)
            info["min"] = int(t.min().item())
            info["max"] = int(t.max().item())
            info["has_negative"] = bool((t < 0).any().item())
            info["zero_count"] = int((t == 0).sum().item())
            if val.ndim == 1 and numel >= 2:
                diffs = t[1:] - t[:-1]
                info["monotonic_non_decreasing"] = bool((diffs >= 0).all().item())
                info["adjacent_equal_count"] = int((diffs == 0).sum().item())
                info["has_leading_zero"] = bool(int(t[0].item()) == 0)
            if numel <= 16:
                info["values"] = [int(x) for x in t.tolist()]
            else:
                info["sample_head"] = [int(x) for x in t[:8].tolist()]
                info["sample_tail"] = [int(x) for x in t[-4:].tolist()]
        except Exception as exc:  # noqa: BLE001
            info["summary_error"] = f"{type(exc).__name__}: {exc}"[:160]
        summaries.append(info)
    return summaries


def _compute_bad_dims(mask: torch.Tensor) -> list[dict]:
    bad_dims: list[dict] = []
    ndim = mask.ndim
    for d in range(ndim):
        size = int(mask.shape[d])
        if size <= 0:
            continue
        if ndim == 1:
            dim_mask = mask
        else:
            reduce_dims = tuple(i for i in range(ndim) if i != d)
            dim_mask = mask.any(dim=reduce_dims)
        bad_idx_t = torch.nonzero(dim_mask, as_tuple=False).reshape(-1)
        b_cnt = int(bad_idx_t.numel())
        if b_cnt == 0:
            continue
        min_i = int(bad_idx_t[0].item())
        max_i = int(bad_idx_t[-1].item())
        contiguous = (max_i - min_i + 1) == b_cnt
        sample_idx = [int(x) for x in bad_idx_t[:8].tolist()]
        if b_cnt > 8 and max_i not in sample_idx:
            sample_idx.append(max_i)
        bad_dims.append({
            "dim": d,
            "size": size,
            "bad_count": b_cnt,
            "min_idx": min_i,
            "max_idx": max_i,
            "all_bad": b_cnt == size,
            "tail_only": b_cnt < size and contiguous and max_i == size - 1 and min_i > 0,
            "head_only": b_cnt < size and contiguous and min_i == 0 and max_i == b_cnt - 1,
            "sample_indices": sample_idx,
        })
    return bad_dims


def _tensor_basic_stats(t: torch.Tensor) -> dict:
    total = int(t.numel())
    if total == 0:
        return {"min": None, "max": None, "zero_ratio": 0.0, "nan_count": 0, "inf_count": 0}
    flat = t.reshape(-1)
    nan_m = torch.isnan(flat)
    inf_m = torch.isinf(flat)
    fin_m = torch.isfinite(flat)
    zero_cnt = int((flat == 0).sum().item())
    stats: dict = {
        "min": _safe_scalar(float(flat[fin_m].min().item())) if bool(fin_m.any().item()) else None,
        "max": _safe_scalar(float(flat[fin_m].max().item())) if bool(fin_m.any().item()) else None,
        "zero_ratio": round(zero_cnt / total, 6),
        "nan_count": int(nan_m.sum().item()),
        "inf_count": int(inf_m.sum().item()),
    }
    return stats


def compare_tensor_runs(run1: list, run2: list) -> dict:
    """Compare two consecutive runs on identical inputs to detect non-determinism."""
    total_elems = 0
    total_diff = 0
    max_abs = 0.0
    has_nan_diff = False
    for a_raw, b_raw in zip(run1, run2):
        if not (torch.is_tensor(a_raw) and torch.is_tensor(b_raw)):
            continue
        if list(a_raw.shape) != list(b_raw.shape):
            return {
                "deterministic": False,
                "shape_mismatch": True,
                "total_elements": total_elems,
                "diff_count": None,
                "diff_ratio": None,
                "max_abs_diff": None,
            }
        n = int(a_raw.numel())
        total_elems += n
        if n == 0:
            continue
        a = a_raw.detach().cpu().to(torch.float64)
        b = b_raw.detach().cpu().to(torch.float64)
        a_nan, b_nan = torch.isnan(a), torch.isnan(b)
        a_inf, b_inf = torch.isinf(a), torch.isinf(b)
        inf_sign = a_inf & b_inf & (torch.sign(a) != torch.sign(b))
        special_diff = (a_nan != b_nan) | (a_inf != b_inf) | inf_sign
        if bool(special_diff.any().item()):
            has_nan_diff = True
        fin_both = torch.isfinite(a) & torch.isfinite(b)
        ad = torch.where(fin_both, (a - b).abs(), torch.zeros_like(a))
        diff_mask = special_diff | (fin_both & (ad > 0))
        d_cnt = int(diff_mask.sum().item())
        total_diff += d_cnt
        if bool(fin_both.any().item()):
            cur_max = float(ad.max().item())
            if cur_max > max_abs:
                max_abs = cur_max
    return {
        "deterministic": total_diff == 0 and not has_nan_diff,
        "total_elements": total_elems,
        "diff_count": total_diff,
        "diff_ratio": round(total_diff / total_elems, 6) if total_elems > 0 else 0.0,
        "max_abs_diff": _safe_scalar(float("nan") if has_nan_diff else max_abs),
    }


def summarize_tensor_error(
    cand_tensors: list,
    ref_tensors: list,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    max_error_cap: float | None = None,
    eval_status: str = "",
    required_ratio: float | None = None,
    top_k: int = 5,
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
            "tolerance_used": {"atol": atol, "rtol": rtol, "max_error_cap": max_error_cap},
        }
        if list(c_raw.shape) != list(r_raw.shape):
            item["shape_mismatch"] = True
            details.append(item)
            continue
        total = int(r_raw.numel())
        item["total_elements"] = total
        if total == 0:
            item["mismatch_count"] = 0
            item["mismatch_ratio"] = 0.0
            item["mismatch_basis"] = "empty"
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
            item["cand_stats"] = _tensor_basic_stats(c)
            item["ref_stats"] = _tensor_basic_stats(r)

            abs_diff = (c - r).abs()
            tol = atol + rtol * r.abs()
            inf_sign_bad = c_inf & r_inf & (torch.sign(c) != torch.sign(r))
            tol_mismatch = (abs_diff > tol) | (c_nan != r_nan) | (c_inf != r_inf) | inf_sign_bad
            tol_bad_count = int(tol_mismatch.sum().item())
            item["matched_ratio"] = round(1.0 - (tol_bad_count / total), 6)
            if required_ratio is not None:
                item["required_matched_ratio"] = required_ratio
            mismatch = tol_mismatch
            if max_error_cap is not None:
                cap_exceeded = abs_diff > float(max_error_cap)
                item["cap_exceeded_count"] = int(cap_exceeded.sum().item())
                mismatch = mismatch | cap_exceeded

            # Always locate the worst error (NaN/Inf mismatch first, else max finite abs_diff)
            nan_inf_bad = (c_nan != r_nan) | (c_inf != r_inf) | inf_sign_bad
            flat_c = c.reshape(-1)
            flat_r = r.reshape(-1)
            flat_abs = abs_diff.reshape(-1)
            top_errors: list[dict] = []
            if bool(nan_inf_bad.any().item()):
                bad_idx_t = torch.nonzero(nan_inf_bad.reshape(-1), as_tuple=False).reshape(-1)
                max_flat = int(bad_idx_t[0].item())
                probe_max_abs = float("nan")
                for fi_t in bad_idx_t[: max(1, int(top_k))]:
                    fi = int(fi_t.item())
                    top_errors.append({
                        "coord": _unravel_index(fi, list(r.shape)),
                        "cand": _safe_scalar(float(flat_c[fi].item())),
                        "ref": _safe_scalar(float(flat_r[fi].item())),
                        "abs_err": "NaN",
                        "rel_err": "NaN",
                    })
            else:
                finite_diff = torch.where(torch.isfinite(abs_diff), abs_diff, torch.full_like(abs_diff, -1.0))
                flat_fin = finite_diff.reshape(-1)
                k = min(max(1, int(top_k)), total)
                top_vals, top_idxs = torch.topk(flat_fin, k=k)
                max_flat = int(top_idxs[0].item())
                probe_max_abs = float(top_vals[0].item())
                if probe_max_abs < 0:
                    probe_max_abs = 0.0
                for tv, ti in zip(top_vals.tolist(), top_idxs.tolist()):
                    if tv <= 0.0 and top_errors:
                        break
                    cv = float(flat_c[ti].item())
                    rv = float(flat_r[ti].item())
                    rel_v = tv / max(abs(rv), 1e-12) if tv >= 0.0 else 0.0
                    top_errors.append({
                        "coord": _unravel_index(int(ti), list(r.shape)),
                        "cand": _safe_scalar(cv),
                        "ref": _safe_scalar(rv),
                        "abs_err": _safe_scalar(max(0.0, tv)),
                        "rel_err": _safe_scalar(rel_v),
                    })
            max_coord = _unravel_index(max_flat, list(r.shape))
            item["probe_max_abs"] = _safe_scalar(probe_max_abs)
            item["max_error_coord"] = max_coord
            item["candidate_at_max"] = _safe_scalar(flat_c[max_flat].item())
            item["reference_at_max"] = _safe_scalar(flat_r[max_flat].item())
            item["top_errors"] = top_errors

            # Always compute quantiles over finite differences (strided cap <= 262144)
            step = max(1, total // 262144)
            s_abs = flat_abs[::step]
            s_r = flat_r[::step]
            fin_mask = torch.isfinite(s_abs) & torch.isfinite(s_r)
            q_stats: dict = {}
            if bool(fin_mask.any().item()):
                fa = s_abs[fin_mask]
                fr = s_r[fin_mask]
                frel = fa / torch.clamp(fr.abs(), min=1e-12)
                q = torch.tensor([0.5, 0.99], dtype=torch.float64)
                qa = torch.quantile(fa, q)
                qr = torch.quantile(frel, q)
                q_stats["p50_abs"] = _safe_scalar(float(qa[0].item()))
                q_stats["p99_abs"] = _safe_scalar(float(qa[1].item()))
                q_stats["p50_rel"] = _safe_scalar(float(qr[0].item()))
                q_stats["p99_rel"] = _safe_scalar(float(qr[1].item()))

            bad_count = int(mismatch.sum().item())
            active_mask: torch.Tensor | None = None
            if bad_count > 0:
                item["mismatch_basis"] = "tolerance"
                item["mismatch_count"] = bad_count
                item["mismatch_ratio"] = round(bad_count / total, 6)
                active_mask = mismatch
            elif eval_status and eval_status != "PASSED":
                # Never emit a contradictory mismatch_count=0 when evaluator rejected the output!
                item["tolerance_mismatch_warning"] = True
                item["mismatch_count"] = None
                item["mismatch_ratio"] = None
                if probe_max_abs > 0.0:
                    item["mismatch_basis"] = "max_error_fallback"
                    thresh = max(1e-12, 0.5 * probe_max_abs)
                    active_mask = abs_diff >= thresh
                    item["hotspot_count"] = int(active_mask.sum().item())
                    item["note"] = (
                        "Evaluator reported non-PASSED while probe tolerance mask was empty "
                        "(tolerance formula mismatch); coordinates below locate top-error hotspots (>=50% max_abs)."
                    )
                else:
                    item["mismatch_basis"] = "probe_exact_match_contradiction"
                    item["note"] = (
                        "Evaluator reported non-PASSED while probe tensors matched exactly "
                        "(check non-determinism, aliasing/in-place mutation, or extra evaluator constraint)."
                    )
            else:
                item["mismatch_basis"] = "tolerance"
                item["mismatch_count"] = 0
                item["mismatch_ratio"] = 0.0

            if active_mask is not None and bool(active_mask.any().item()):
                flat_mask = active_mask.reshape(-1)
                first_flat = int(torch.nonzero(flat_mask, as_tuple=False)[0].item())
                item["first_mismatch_coord"] = _unravel_index(first_flat, list(r.shape))
                item["candidate_at_first"] = _safe_scalar(c.reshape(-1)[first_flat].item())
                item["reference_at_first"] = _safe_scalar(r.reshape(-1)[first_flat].item())
                item["bad_dims"] = _compute_bad_dims(active_mask)

                c_bad = c.reshape(-1)[flat_mask]
                r_bad = r.reshape(-1)[flat_mask]
                mask_n = int(c_bad.numel())
                c_bad_zero = int((c_bad == 0).sum().item())
                c_bad_nan = int(torch.isnan(c_bad).sum().item())
                c_bad_inf = int(torch.isinf(c_bad).sum().item())
                finite_bad = torch.isfinite(c_bad) & torch.isfinite(r_bad) & (r_bad.abs() > max(atol, 1e-12))
                neg_cnt = 0
                fin_bad_n = int(finite_bad.sum().item())
                if fin_bad_n > 0:
                    neg_cnt = int(((c_bad[finite_bad] + r_bad[finite_bad]).abs() <= (atol + rtol * r_bad[finite_bad].abs())).sum().item())
                pattern: dict = {
                    "cand_all_zero_at_bad": c_bad_zero == mask_n,
                    "cand_zero_at_bad_ratio": round(c_bad_zero / mask_n, 4),
                    "cand_all_nan_at_bad": c_bad_nan == mask_n,
                    "cand_nan_at_bad_count": c_bad_nan,
                    "cand_inf_at_bad_count": c_bad_inf,
                    "cand_negated_at_bad_ratio": round(neg_cnt / fin_bad_n, 4) if fin_bad_n > 0 else 0.0,
                    **q_stats,
                }
                item["error_pattern"] = pattern
            elif q_stats:
                item["error_pattern"] = q_stats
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
    argv = list(sys.argv[1:])
    repeat = max(1, int(os.environ.get("SEAM_PROBE_REPEAT", "1") or "1"))
    pos_args: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--repeat" and i + 1 < len(argv):
            repeat = max(1, int(argv[i + 1]))
            i += 2
        elif argv[i].startswith("--repeat="):
            repeat = max(1, int(argv[i].split("=", 1)[1]))
            i += 1
        else:
            pos_args.append(argv[i])
            i += 1
    task = Path(pos_args[0]).resolve()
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
        stage = "input_gen"
        try:
            if checks.get(workload.uuid):
                workload = workload.model_copy(update={"tolerance": ToleranceSpec(**checks[workload.uuid])})
            inputs = None
            if callable(prepare):
                inputs = prepare(workload, "npu:0", config.seed)
                _npu_sync()
            if inputs is not None:
                if not isinstance(inputs, (list, tuple)):
                    inputs = [inputs]
                stage = "reference"
                ref_t0 = time.perf_counter()
                outputs = _run_reference(definition.reference, list(inputs), output_keys)
                _npu_sync()
                ref_time_s = round(time.perf_counter() - ref_t0, 4)
                baseline = BaselineHandle(
                    definition_name=definition.name, device="npu:0",
                    workload_uuid=workload.uuid, inputs=list(inputs), outputs=outputs,
                )
            else:
                # Always delegate to official DefaultEvaluator.build_baseline() so L4 custom-input tasks
                # get exact official inputs (stage is refined to input_gen via traceback on error).
                stage = "reference"
                ref_t0 = time.perf_counter()
                baseline = evaluator.build_baseline(definition, workload, "npu:0", config)
                _npu_sync()
                ref_time_s = round(time.perf_counter() - ref_t0, 4)

            ref_out_norm = _normalize_outputs(baseline.outputs, output_keys)
            ref_alias_in = detect_tensor_aliasing(getattr(baseline, "inputs", None) or [], ref_out_norm)
            ref_tensors = [
                t.detach().cpu() for t in ref_out_norm
                if torch.is_tensor(t)
            ]
            reference_outputs = [
                {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
                for t in ref_tensors
            ]
            # Snapshot cloned inputs onto CPU BEFORE candidate runs so in-place mutations never corrupt
            # --repeat 2 checks AND we never double NPU HBM peak memory on huge L4 workloads.
            repeat_inputs_snap = None
            if repeat >= 2 and isinstance(getattr(baseline, "inputs", None), (list, tuple)):
                repeat_inputs_snap = [
                    (True, t.detach().cpu().clone(), t.device) if torch.is_tensor(t) else (False, t, None)
                    for t in baseline.inputs
                ]

            stage = "candidate"
            captured: dict = {
                "tensors": None, "outputs": None, "error": None, "call_snap": None, "cand_time_s": None,
                "cand_alias_in": [], "cand_alias_ref": [], "called_with_kwargs": False,
            }
            gm_map_path = os.environ.get("SEAM_DUMP_GM_MAP", "").strip()
            input_keys = list(definition.inputs.keys())
            gm_state: dict = {"workload": workload.uuid, "entries": []}

            def _snap_cpu(obj):
                if torch.is_tensor(obj):
                    return ("tensor", obj.detach().cpu().clone(), obj.device)
                return ("raw", obj, None)

            def _restore_dev(entry):
                kind, val, dev = entry
                return val.to(dev) if kind == "tensor" else val

            def _wrapped_fn(*args, **kwargs):
                if kwargs:
                    captured["called_with_kwargs"] = True
                if repeat >= 2 and captured["call_snap"] is None:
                    captured["call_snap"] = (
                        [_snap_cpu(a) for a in args],
                        {k: _snap_cpu(v) for k, v in kwargs.items()},
                    )
                if gm_map_path:
                    in_entries = collect_gm_entries(list(args), input_keys, role="input")
                    if kwargs:
                        in_entries.extend(collect_gm_entries(list(kwargs.values()), list(kwargs.keys()), role="input"))
                    gm_state["entries"] = list(in_entries)
                    _write_gm_map(gm_map_path, gm_state)
                try:
                    cand_t0 = time.perf_counter()
                    val = fn(*args, **kwargs)
                    norm = _normalize_outputs(val, output_keys)
                    captured["cand_alias_in"] = detect_tensor_aliasing(list(args) + list(kwargs.values()), norm)
                    captured["cand_alias_ref"] = detect_tensor_aliasing(ref_out_norm, norm)
                    # Record output GM pointers BEFORE _npu_sync() so async 507015/OOB crashes still map outputs!
                    if gm_map_path:
                        out_entries = collect_gm_entries(list(norm), output_keys, role="output")
                        gm_state["entries"] = list(gm_state["entries"]) + out_entries
                        _write_gm_map(gm_map_path, gm_state)
                    _npu_sync()
                    captured["cand_time_s"] = round(time.perf_counter() - cand_t0, 4)
                except Exception as exc:  # noqa: BLE001
                    captured["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    raise
                captured["tensors"] = [t.detach().cpu() for t in norm if torch.is_tensor(t)]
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
            out_max_abs = getattr(correctness, "max_absolute_error", None)
            out_max_rel = getattr(correctness, "max_relative_error", None)
            out_has_nan = getattr(correctness, "has_nan", None)
            out_has_inf = getattr(correctness, "has_inf", None)
            out_log = (evaluation.log or "")[:500]
            error_details = None
            input_summary = None

            def _clear_npu_cache():
                try:
                    if hasattr(torch, "npu") and hasattr(torch.npu, "empty_cache"):
                        torch.npu.empty_cache()
                except Exception:  # noqa: BLE001
                    pass

            aliasing = None
            if ref_alias_in or captured["cand_alias_in"] or captured["cand_alias_ref"]:
                aliasing = {
                    "detected": True,
                    "ref_aliases_input": bool(ref_alias_in),
                    "cand_aliases_input": bool(captured["cand_alias_in"]),
                    "cand_aliases_ref": bool(captured["cand_alias_ref"]),
                    "false_pass_detected": False,
                    "isolated_verified": False,
                }
                # Only re-verify on independent fresh inputs when shared-input eval reported PASSED
                # (zero overhead on normal non-aliasing ops!).
                if status_str == "PASSED" and ref_tensors and not captured["called_with_kwargs"]:
                    tol = getattr(workload, "tolerance", None)
                    atol = _tol_float(tol, "atol", "max_atol", default=None)
                    rtol = _tol_float(tol, "rtol", "max_rtol", default=None)
                    max_error_cap = _tol_float(tol, "max_error_cap", default=None)
                    req_ratio = _tol_float(tol, "required_matched_ratio", "required_ratio", default=None)
                    if (atol is None or rtol is None) and callable(_official_resolve_tol) and ref_tensors:
                        try:
                            r_atol, r_rtol = _official_resolve_tol(tol, ref_tensors[0].dtype)
                            atol = r_atol if atol is None else atol
                            rtol = r_rtol if rtol is None else rtol
                        except Exception:  # noqa: BLE001
                            pass
                    if max_error_cap is None and callable(_official_resolve_cap) and ref_tensors:
                        try:
                            max_error_cap = _official_resolve_cap(tol, ref_tensors[0])
                        except Exception:  # noqa: BLE001
                            pass
                    orig_ref_out = baseline.outputs
                    orig_out_kind = (
                        "dict" if isinstance(orig_ref_out, dict)
                        else ("tuple" if isinstance(orig_ref_out, tuple)
                              else ("list" if isinstance(orig_ref_out, list) else "tensor"))
                    )
                    orig_dict_keys = list(orig_ref_out.keys()) if isinstance(orig_ref_out, dict) else list(output_keys)
                    try:
                        del orig_ref_out, baseline, ref_out_norm
                        _clear_npu_cache()
                        fresh_inputs = None
                        if callable(prepare):
                            fresh_inputs = prepare(workload, "npu:0", config.seed)
                            _npu_sync()
                            if fresh_inputs is not None and not isinstance(fresh_inputs, (list, tuple)):
                                fresh_inputs = [fresh_inputs]
                        elif callable(_official_gen_inputs):
                            fresh_inputs = _official_gen_inputs(definition, workload, "npu:0", config.seed)
                            _npu_sync()
                        if fresh_inputs is not None:
                            fresh_val = fn(*list(fresh_inputs))
                            _npu_sync()
                            fresh_norm = _normalize_outputs(fresh_val, output_keys)
                            fresh_cand_cpu = [t.detach().cpu() for t in fresh_norm if torch.is_tensor(t)]

                            def _official_iso_check():
                                if not hasattr(evaluator, "check_correctness"):
                                    return None
                                try:
                                    ref_npu_clean = [t.to("npu:0") for t in ref_tensors]
                                    if orig_out_kind == "dict":
                                        ref_out_clean = dict(zip(orig_dict_keys, ref_npu_clean))
                                    elif orig_out_kind == "tuple":
                                        ref_out_clean = tuple(ref_npu_clean)
                                    elif orig_out_kind == "list":
                                        ref_out_clean = list(ref_npu_clean)
                                    else:
                                        ref_out_clean = ref_npu_clean[0] if len(ref_npu_clean) == 1 else tuple(ref_npu_clean)
                                    iso_base = BaselineHandle(
                                        definition_name=definition.name, device="npu:0",
                                        workload_uuid=workload.uuid, inputs=list(fresh_inputs), outputs=ref_out_clean,
                                    )
                                    iso_ev = evaluator.check_correctness(definition, workload, iso_base, fresh_val)
                                    _npu_sync()
                                    iso_corr = getattr(iso_ev, "correctness", iso_ev)
                                    iso_ok = (
                                        status_value(iso_ev.status) == "PASSED"
                                        if hasattr(iso_ev, "status")
                                        else bool(iso_ev[0] if isinstance(iso_ev, tuple) else False)
                                    )
                                    if isinstance(iso_ev, tuple) and len(iso_ev) >= 2:
                                        iso_corr = iso_ev[1]
                                    del ref_npu_clean, iso_base
                                    return {
                                        "passed": iso_ok,
                                        "max_abs": getattr(iso_corr, "max_absolute_error", None),
                                        "max_rel": getattr(iso_corr, "max_relative_error", None),
                                        "has_nan": bool(getattr(iso_corr, "has_nan", False)),
                                        "has_inf": bool(getattr(iso_corr, "has_inf", False)),
                                        "error_details": None if iso_ok else summarize_tensor_error(
                                            fresh_cand_cpu,
                                            ref_tensors,
                                            atol=1e-5 if atol is None else atol,
                                            rtol=1e-5 if rtol is None else rtol,
                                            max_error_cap=max_error_cap,
                                            eval_status="INCORRECT_NUMERICAL",
                                            required_ratio=req_ratio,
                                        ),
                                    }
                                except Exception:  # noqa: BLE001
                                    return None

                            iso = evaluate_isolated_alias_check(
                                fresh_cand_cpu,
                                ref_tensors,
                                atol=1e-5 if atol is None else atol,
                                rtol=1e-5 if rtol is None else rtol,
                                max_error_cap=max_error_cap,
                                required_ratio=req_ratio,
                                official_check_fn=_official_iso_check,
                            )
                            del fresh_inputs, fresh_val, fresh_norm
                            _clear_npu_cache()
                            aliasing["isolated_verified"] = True
                            aliasing["isolated_status"] = "PASSED" if iso["passed"] else "INCORRECT_NUMERICAL"
                            aliasing["isolated_max_abs"] = iso.get("max_abs")
                            aliasing["isolated_has_nan"] = iso.get("has_nan")
                            if not iso["passed"]:
                                aliasing["false_pass_detected"] = True
                                status_str = "INCORRECT_NUMERICAL"
                                out_max_abs = iso.get("max_abs")
                                out_max_rel = iso.get("max_rel")
                                out_has_nan = iso.get("has_nan")
                                out_has_inf = iso.get("has_inf")
                                error_details = iso.get("error_details")
                                out_log = (
                                    f"FALSE_PASS_ALIASING_DETECTED: shared-input eval returned PASSED (0.0) "
                                    f"due to input/output buffer aliasing, but independent-input check FAILED "
                                    f"(max_abs={out_max_abs}, has_nan={out_has_nan}). " + out_log
                                )[:500]
                    except Exception as exc:  # noqa: BLE001
                        aliasing["isolated_check_error"] = f"{type(exc).__name__}: {exc}"[:200]

            no_diag = os.environ.get("SEAM_ABLATION_NO_DIAG") == "1"
            if status_str != "PASSED" and not no_diag:
                raw_inputs = getattr(baseline, "inputs", None) if "baseline" in locals() else None
                if isinstance(raw_inputs, (list, tuple)):
                    input_summary = summarize_int_inputs(list(raw_inputs), list(definition.inputs.keys())) or None
            if status_str != "PASSED" and not no_diag and error_details is None and captured["tensors"] is not None and ref_tensors:
                tol = getattr(workload, "tolerance", None)
                atol = _tol_float(tol, "atol", "max_atol", default=1e-5)
                rtol = _tol_float(tol, "rtol", "max_rtol", default=1e-5)
                max_error_cap = _tol_float(tol, "max_error_cap", default=None)
                req_ratio = _tol_float(tol, "required_matched_ratio", "required_ratio", default=None)
                error_details = summarize_tensor_error(
                    captured["tensors"],
                    ref_tensors,
                    atol=1e-5 if atol is None else atol,
                    rtol=1e-5 if rtol is None else rtol,
                    max_error_cap=max_error_cap,
                    eval_status=status_str,
                    required_ratio=req_ratio,
                )

            repeatability = None
            if repeat >= 2 and ref_tensors and captured["tensors"] is not None and repeat_inputs_snap is not None:
                def _materialize_repeat_inputs():
                    return [
                        val.to(dev) if is_t else val
                        for is_t, val, dev in repeat_inputs_snap
                    ]

                rep_info: dict = {"repeat": repeat}
                try:
                    ref_in = _materialize_repeat_inputs()
                    ref_2_raw = _run_reference(definition.reference, ref_in, output_keys)
                    _npu_sync()
                    ref_2 = [t.detach().cpu() for t in _normalize_outputs(ref_2_raw, output_keys) if torch.is_tensor(t)]
                    del ref_in, ref_2_raw
                    _clear_npu_cache()
                    rep_info["reference"] = compare_tensor_runs(ref_tensors, ref_2)
                except Exception as exc:  # noqa: BLE001
                    rep_info["reference_error"] = f"{type(exc).__name__}: {exc}"[:200]
                try:
                    if captured["call_snap"] is not None:
                        s_args, s_kwargs = captured["call_snap"]
                        cand_args = [_restore_dev(e) for e in s_args]
                        cand_kwargs = {k: _restore_dev(v) for k, v in s_kwargs.items()}
                        cand_2_raw = fn(*cand_args, **cand_kwargs)
                        _npu_sync()
                        # For DPS solutions that return None / mutate output args, prefer returned tensors else check norm
                        cand_2 = [t.detach().cpu() for t in _normalize_outputs(cand_2_raw, output_keys) if torch.is_tensor(t)]
                        del cand_args, cand_kwargs, cand_2_raw
                    else:
                        cand_in = _materialize_repeat_inputs()
                        cand_2_raw = fn(*cand_in)
                        _npu_sync()
                        cand_2 = [t.detach().cpu() for t in _normalize_outputs(cand_2_raw, output_keys) if torch.is_tensor(t)]
                        del cand_in, cand_2_raw
                    _clear_npu_cache()
                    rep_info["candidate"] = compare_tensor_runs(captured["tensors"], cand_2)
                except Exception as exc:  # noqa: BLE001
                    rep_info["candidate_error"] = f"{type(exc).__name__}: {exc}"[:200]
                repeatability = rep_info

            print(json.dumps({
                "workload": workload.uuid,
                "status": status_str,
                "stage": stage,
                "max_abs": out_max_abs,
                "max_rel": out_max_rel,
                "has_nan": out_has_nan,
                "has_inf": out_has_inf,
                "candidate_outputs": captured["outputs"],
                "reference_outputs": reference_outputs,
                "candidate_error": captured["error"],
                "error_details": error_details,
                "input_summary": input_summary,
                "repeatability": repeatability,
                "aliasing": aliasing,
                "ref_time_s": ref_time_s,
                "cand_time_s": captured["cand_time_s"],
                "log": out_log,
            }, ensure_ascii=False), flush=True)
        except Exception as exc:  # noqa: BLE001
            tb_text = traceback.format_exc()
            stage = classify_baseline_error_stage(stage, tb_text)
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
