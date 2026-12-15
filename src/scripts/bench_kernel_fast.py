#!/usr/bin/env python3
"""Ultra-fast (~5s) NPU micro-benchmark & accuracy probe for CANN Bench workspaces.

Bypasses full msprof export and multi-case wheel sweeps during rapid performance
iteration: runs selected cases on the exact same inputs through golden.py AND the
installed candidate (`torch.ops.cann_bench.<op>` or `cann_bench.<op>`), reporting
median latency (us), speedup vs golden, max_abs_err, and estimated perf score.

Usage:
  python3 src/scripts/bench_kernel_fast.py --task <workspace> --bench-root /opt/data/cann-bench \
      --case-ids 1,4,5 --warmup 3 --repeat 10 --device 0
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_adapters.cann_bench import CannBenchAdapter, _expand_case_ids_arg  # noqa: E402
from npu_pool import npu_lease  # noqa: E402


def _to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _parse_json_field(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("[", "{")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _load_golden_callable(task_dir: Path, op_name: str) -> tuple[str, Callable]:
    golden_path = task_dir / "golden.py"
    if not golden_path.is_file():
        golden_path = task_dir / "task_card" / "reference.py"
    if not golden_path.is_file():
        raise FileNotFoundError(f"golden.py / reference.py not found under {task_dir}")
    spec = importlib.util.spec_from_file_location("_seam_cb_golden", golden_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {golden_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    candidates = [
        _to_snake(op_name),
        task_dir.name,
        op_name,
        op_name.lower(),
    ]
    for cname in candidates:
        fn = getattr(mod, cname, None)
        if callable(fn) and not cname.startswith("_"):
            return cname, fn
    # Fallback: first top-level public function defined in golden.py
    for name, obj in inspect.getmembers(mod, inspect.isfunction):
        if obj.__module__ == mod.__name__ and not name.startswith("_"):
            return name, obj
    raise RuntimeError(f"No public operator function found in {golden_path}")


def _resolve_candidate_callable(fn_name: str, op_name: str, prefer_torch_ops: bool = True) -> tuple[str, Callable]:
    import torch  # noqa: PLC0415

    names = list(dict.fromkeys([fn_name, _to_snake(op_name), op_name.lower(), op_name]))
    if prefer_torch_ops:
        try:
            import cann_bench  # noqa: F401, PLC0415 - registers torch.ops.cann_bench
        except Exception:
            pass
        ns = getattr(torch.ops, "cann_bench", None)
        if ns is not None:
            for nm in names:
                fn = getattr(ns, nm, None)
                if callable(fn):
                    return f"torch.ops.cann_bench.{nm}", fn
    mod = importlib.import_module("cann_bench")
    for nm in names:
        fn = getattr(mod, nm, None)
        if callable(fn):
            return f"cann_bench.{nm}", fn
    raise RuntimeError(f"Candidate callable {names} not found in torch.ops.cann_bench or cann_bench")


def _build_inputs_for_case(
    case_raw: dict[str, Any],
    *,
    bench_root: Path | None,
    device: str,
    seed: int = 200,
) -> tuple[list[Any], dict[str, Any]]:
    """Build deterministic tensors & attrs for a CANN Bench case."""
    import torch  # noqa: PLC0415

    shapes = _parse_json_field(case_raw.get("input_shape"))
    if shapes is None:
        shapes = _parse_json_field(case_raw.get("shape"))
    shapes = shapes or []
    if shapes and all(isinstance(x, int) for x in shapes):
        shapes = [shapes]
    dtypes = _parse_json_field(case_raw.get("dtype")) or []
    vranges = _parse_json_field(case_raw.get("value_range"))
    attrs = _parse_json_field(case_raw.get("attrs")) or {}
    if not isinstance(attrs, dict):
        attrs = {}
    if isinstance(dtypes, str):
        dtypes = [dtypes]

    # Prefer official cann-bench/scripts/baseline/inputs.py when available
    if bench_root is not None:
        inputs_py = Path(bench_root) / "scripts" / "baseline" / "inputs.py"
        if inputs_py.is_file():
            try:
                spec = importlib.util.spec_from_file_location("_seam_cb_inputs", inputs_py)
                if spec and spec.loader:
                    imod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(imod)
                    build_fn = getattr(imod, "build_inputs", None) or getattr(imod, "make_inputs", None)
                    if callable(build_fn):
                        built = build_fn(shapes, dtypes, vranges, seed=seed)
                        if isinstance(built, (list, tuple)):
                            moved = [
                                [t.to(device) for t in x] if isinstance(x, list) else (x.to(device) if hasattr(x, "to") else x)
                                for x in built
                            ]
                            return moved, attrs
            except Exception:
                pass

    dtype_map = {
        "float16": torch.float16, "fp16": torch.float16,
        "float32": torch.float32, "fp32": torch.float32, "float": torch.float32,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float64": torch.float64, "int8": torch.int8, "uint8": torch.uint8,
        "int16": torch.int16, "int32": torch.int32, "int64": torch.int64,
        "bool": torch.bool,
    }
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    tensors: list[Any] = []
    for idx, sh in enumerate(shapes):
        dt_name = str(dtypes[idx] if idx < len(dtypes) else (dtypes[-1] if dtypes else "float32")).lower()
        dt = dtype_map.get(dt_name, torch.float32)
        lo, hi = -1.0, 1.0
        if isinstance(vranges, list) and vranges:
            entry = vranges[idx] if (isinstance(vranges[0], list) and idx < len(vranges)) else vranges
            if isinstance(entry, list) and len(entry) == 2:
                try:
                    lo, hi = float(entry[0]), float(entry[1])
                except (TypeError, ValueError):
                    lo, hi = -1.0, 1.0
        if dt == torch.bool:
            t = torch.randint(0, 2, tuple(sh), generator=gen, dtype=torch.int32).bool()
        elif dt in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            ilo = int(lo) if math.isfinite(lo) else 0
            ihi = int(hi) if math.isfinite(hi) else 10
            if ihi < ilo:
                ihi = ilo
            t = torch.randint(ilo, ihi + 1, tuple(sh), generator=gen, dtype=dt)
        else:
            if math.isnan(lo) and math.isnan(hi):
                t = torch.full(tuple(sh), float("nan"), dtype=dt)
            elif math.isinf(lo) or math.isinf(hi):
                t = torch.empty(tuple(sh), dtype=torch.float32).uniform_(-10.0, 10.0, generator=gen).to(dt)
            elif lo == hi:
                t = torch.full(tuple(sh), lo, dtype=dt)
            else:
                t = torch.empty(tuple(sh), dtype=torch.float32).uniform_(lo, hi, generator=gen).to(dt)
        tensors.append(t.to(device))
    return tensors, attrs


def _call_op(fn: Callable, tensors: list[Any], attrs: dict[str, Any]) -> Any:
    try:
        return fn(*tensors, **attrs)
    except TypeError:
        # Some torch.ops bindings accept positional args only
        return fn(*tensors, *attrs.values()) if attrs else fn(*tensors)


def _clone_inputs(tensors: list[Any]) -> list[Any]:
    return [
        [t.clone() for t in x] if isinstance(x, list) else (x.clone() if hasattr(x, "clone") else x)
        for x in tensors
    ]


def _max_abs_diff(ref_out: Any, cand_out: Any) -> float | None:
    import torch  # noqa: PLC0415

    def _flatten(obj: Any) -> list[Any]:
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, (list, tuple)):
            out = []
            for item in obj:
                out.extend(_flatten(item))
            return out
        if isinstance(obj, dict):
            out = []
            for v in obj.values():
                out.extend(_flatten(v))
            return out
        return []

    r_list = _flatten(ref_out)
    c_list = _flatten(cand_out)
    if not r_list or len(r_list) != len(c_list):
        return None
    worst = 0.0
    for r, c in zip(r_list, c_list):
        rf = r.detach().to("cpu", dtype=torch.float32)
        cf = c.detach().to("cpu", dtype=torch.float32)
        if rf.shape != cf.shape:
            return float("inf")
        finite_mask = torch.isfinite(rf) & torch.isfinite(cf)
        if finite_mask.any():
            d = float((rf[finite_mask] - cf[finite_mask]).abs().max().item())
            worst = max(worst, d)
        nan_mismatch = (torch.isnan(rf) != torch.isnan(cf)).any().item()
        if nan_mismatch:
            return float("inf")
    return worst


def _time_callable_us(
    fn: Callable,
    tensors: list[Any],
    attrs: dict[str, Any],
    *,
    use_npu: bool,
    warmup: int,
    repeat: int,
) -> float:
    import torch  # noqa: PLC0415

    for _ in range(max(1, warmup)):
        _call_op(fn, tensors, attrs)
    if use_npu:
        torch.npu.synchronize()
        samples: list[float] = []
        for _ in range(max(1, repeat)):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            _call_op(fn, tensors, attrs)
            end.record()
            torch.npu.synchronize()
            samples.append(float(start.elapsed_time(end)) * 1000.0)
        return round(statistics.median(samples), 3)
    samples = []
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        _call_op(fn, tensors, attrs)
        samples.append((time.perf_counter() - t0) * 1e6)
    return round(statistics.median(samples), 3)


def bench_cases(
    task_dir: Path,
    *,
    bench_root: Path | None = None,
    case_ids: list[str] | None = None,
    warmup: int = 3,
    repeat: int = 10,
    device: str = "0",
    cpu_mode: bool = False,
    golden_only: bool = False,
    rebuild: bool = False,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    adapter = CannBenchAdapter()
    task = adapter.load_task(task_dir)

    if rebuild:
        sub_dir = task_dir / "submission" if (task_dir / "submission").is_dir() else task_dir
        build_sh = sub_dir / "build.sh"
        if build_sh.is_file():
            proc = subprocess.run(["bash", str(build_sh), "--install"], cwd=str(sub_dir), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                return {"status": "build_error", "error": (proc.stdout + "\n" + proc.stderr)[-1500:]}

    fn_name, golden_fn = _load_golden_callable(task_dir, task.name)
    cand_name = ""
    cand_fn = None
    if not golden_only:
        cand_name, cand_fn = _resolve_candidate_callable(fn_name, task.name, prefer_torch_ops=True)

    want_ids = set(case_ids) if case_ids else None
    selected = [c for c in task.cases if (want_ids is None or str(c.case_id) in want_ids)]
    if not selected:
        selected = task.cases[:3]

    results: list[dict[str, Any]] = []
    use_npu = not cpu_mode

    def _run_on_dev(dev_str: str) -> None:
        for idx, c in enumerate(selected):
            cid = str(c.case_id)
            seed = 0xC0FFEE + (int(cid) if cid.isdigit() else idx) * 31337
            try:
                tensors, attrs = _build_inputs_for_case(c.raw, bench_root=bench_root, device=dev_str, seed=seed)
                ref_out = _call_op(golden_fn, _clone_inputs(tensors), attrs)
                golden_us = _time_callable_us(golden_fn, _clone_inputs(tensors), attrs, use_npu=use_npu, warmup=warmup, repeat=repeat)
                entry: dict[str, Any] = {
                    "case_id": cid,
                    "shape": c.shape_summary,
                    "dtype": c.dtype,
                    "golden_us": golden_us,
                }
                if cand_fn is not None:
                    cand_out = _call_op(cand_fn, _clone_inputs(tensors), attrs)
                    diff = _max_abs_diff(ref_out, cand_out)
                    cand_us = _time_callable_us(cand_fn, _clone_inputs(tensors), attrs, use_npu=use_npu, warmup=warmup, repeat=repeat)
                    sp = round(golden_us / cand_us, 4) if cand_us > 0 else 0.0
                    est_score = round((2.0 * sp / (3.0 + sp)) * 100.0, 1) if sp > 0 else 0.0
                    entry.update(
                        {
                            "cand_us": cand_us,
                            "speedup_vs_golden": sp,
                            "est_perf_score_100": est_score,
                            "max_abs_err": diff,
                        }
                    )
                results.append(entry)
            except Exception as exc:  # noqa: BLE001
                results.append({"case_id": cid, "error": f"{type(exc).__name__}: {exc}"})

    if cpu_mode:
        _run_on_dev("cpu")
    else:
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: F401, PLC0415

        with npu_lease(device, kind="fast") as leased:
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(leased)
            torch.npu.set_device(0)
            _run_on_dev("npu:0")

    speedups = [r["speedup_vs_golden"] for r in results if isinstance(r.get("speedup_vs_golden"), (int, float)) and r["speedup_vs_golden"] > 0]
    geomean_sp = round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 4) if speedups else None
    return {
        "status": "ok",
        "task": task.name,
        "golden_fn": fn_name,
        "candidate_fn": cand_name,
        "device": "cpu" if cpu_mode else str(device),
        "geomean_speedup_vs_golden": geomean_sp,
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="CANN Bench workspace or task directory")
    parser.add_argument("--bench-root", default="", help="Optional CANN Bench repo root (for official inputs.py)")
    parser.add_argument("--case-ids", default="1,4,5", help="Comma-separated case IDs or range (e.g. 1,4,5 or 1-5)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--device", default="0")
    parser.add_argument("--cpu", action="store_true", help="Run on CPU (for local tests only)")
    parser.add_argument("--golden-only", action="store_true", help="Benchmark golden.py only")
    parser.add_argument("--rebuild", action="store_true", help="Run submission/build.sh --install before timing")
    parser.add_argument("--json", action="store_true", help="Output raw JSON only")
    args = parser.parse_args()

    cids = _expand_case_ids_arg(args.case_ids) or None
    payload = bench_cases(
        Path(args.task),
        bench_root=Path(args.bench_root) if args.bench_root else None,
        case_ids=cids,
        warmup=args.warmup,
        repeat=args.repeat,
        device=args.device,
        cpu_mode=args.cpu,
        golden_only=args.golden_only,
        rebuild=args.rebuild,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Task: {payload.get('task')} | cand={payload.get('candidate_fn') or 'golden_only'} | geomean_sp={payload.get('geomean_speedup_vs_golden')}")
        print("| case_id | golden_us | cand_us | speedup | est_score | max_abs_err |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in payload.get("cases") or []:
            if r.get("error"):
                print(f"| {r['case_id']} | ERR | - | - | - | {r['error'][:80]} |")
            else:
                print(
                    f"| {r['case_id']} | {r.get('golden_us', '-')} | {r.get('cand_us', '-')} "
                    f"| {r.get('speedup_vs_golden', '-')}x | {r.get('est_perf_score_100', '-')} | {r.get('max_abs_err', '-')} |"
                )
    return 0 if payload.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
