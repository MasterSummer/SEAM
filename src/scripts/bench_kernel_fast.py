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

from bench_adapters.cann_bench import CannBenchAdapter, _ensure_card_venv, _expand_case_ids_arg  # noqa: E402
from npu_pool import npu_lease, run_with_pg_timeout  # noqa: E402


def _to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _infer_op_key(task_dir: Path, op_name: str, level: str = "") -> str:
    lvl = level.strip()
    op_slug = ""
    bp_file = task_dir / "task_card" / "boundary_profile.json"
    if bp_file.is_file():
        try:
            bp = json.loads(bp_file.read_text(encoding="utf-8", errors="replace"))
            lvl = str(bp.get("level") or lvl).strip()
        except (OSError, json.JSONDecodeError):
            pass
    if not lvl and task_dir.parent.name.startswith("level"):
        lvl = task_dir.parent.name
    if task_dir.name and task_dir.name != "workspace":
        op_slug = task_dir.name
    else:
        op_slug = _to_snake(op_name)
    return f"{lvl}/{op_slug}" if (lvl and op_slug) else op_slug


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
    case_id_int: int = 1,
    op_key: str = "",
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

    # Prefer official cann-bench/scripts/baseline/inputs.py when available.
    # Official signature: build_inputs(input_shape, dtype, value_range, case_id: int, op_key: str = "")
    # plus to_device(inputs, device) and apply_npu_op_aliases(inputs, op_key, attrs).
    if bench_root is not None:
        inputs_py = Path(bench_root) / "scripts" / "baseline" / "inputs.py"
        if inputs_py.is_file():
            try:
                spec = importlib.util.spec_from_file_location("_seam_cb_inputs", inputs_py)
                if spec and spec.loader:
                    imod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(imod)
                    build_fn = getattr(imod, "build_inputs", None)
                    if callable(build_fn):
                        sig = inspect.signature(build_fn)
                        if "case_id" in sig.parameters:
                            kwargs: dict[str, Any] = {"case_id": int(case_id_int)}
                            if "op_key" in sig.parameters:
                                kwargs["op_key"] = op_key
                            built = build_fn(shapes, dtypes, vranges, **kwargs)
                        else:
                            built = build_fn(shapes, dtypes, vranges, seed=seed)
                        if isinstance(built, (list, tuple)):
                            to_dev_fn = getattr(imod, "to_device", None)
                            if callable(to_dev_fn):
                                moved = to_dev_fn(list(built), device)
                            else:
                                moved = [
                                    None if x is None else (
                                        [t.to(device) if hasattr(t, "to") else t for t in x]
                                        if isinstance(x, list)
                                        else (x.to(device) if hasattr(x, "to") else x)
                                    )
                                    for x in built
                                ]
                            if device != "cpu":
                                npu_alias_fn = getattr(imod, "apply_npu_op_aliases", None)
                                if callable(npu_alias_fn):
                                    moved = npu_alias_fn(moved, op_key, attrs)
                            return list(moved), attrs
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
        if sh is None:
            tensors.append(None)
            continue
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
        None if x is None else (
            [t.clone() if hasattr(t, "clone") else t for t in x]
            if isinstance(x, list)
            else (x.clone() if hasattr(x, "clone") else x)
        )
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


def _resolve_card_venv(leased_dev: int) -> Path | None:
    venv_override = os.environ.get("SEAM_CANN_BENCH_VENV", "").strip()
    venv_base = os.environ.get("SEAM_CANN_BENCH_VENV_BASE", "").strip()
    if venv_override:
        p = Path(venv_override)
        return p if (p / "bin").is_dir() else None
    if venv_base:
        p = _ensure_card_venv(Path(venv_base), int(leased_dev))
        return p if (p / "bin").is_dir() else None
    return None


def _bench_cases_inproc(
    task_dir: Path,
    *,
    bench_root: Path | None = None,
    case_ids: list[str] | None = None,
    warmup: int = 3,
    repeat: int = 10,
    device_label: str = "cpu",
    cpu_mode: bool = False,
    golden_only: bool = False,
) -> dict[str, Any]:
    """Execute timing inside the current process (expects ASCEND_RT_VISIBLE_DEVICES already set for NPU)."""
    task_dir = Path(task_dir).resolve()
    adapter = CannBenchAdapter()
    task = adapter.load_task(task_dir)
    op_key = _infer_op_key(task_dir, task.name, task.level)

    use_npu = not cpu_mode
    dev_str = "cpu"
    if use_npu:
        import torch  # noqa: PLC0415
        import torch_npu  # noqa: F401, PLC0415

        torch.npu.set_device(0)
        dev_str = "npu:0"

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
    for idx, c in enumerate(selected):
        cid = str(c.case_id)
        cid_int = int(cid) if cid.isdigit() else (idx + 1)
        seed = 0xC0FFEE + cid_int * 31337
        try:
            tensors, attrs = _build_inputs_for_case(
                c.raw,
                bench_root=bench_root,
                device=dev_str,
                case_id_int=cid_int,
                op_key=op_key,
                seed=seed,
            )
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
        finally:
            if use_npu:
                try:
                    import torch  # noqa: PLC0415

                    torch.npu.empty_cache()
                except Exception:
                    pass

    speedups = [r["speedup_vs_golden"] for r in results if isinstance(r.get("speedup_vs_golden"), (int, float)) and r["speedup_vs_golden"] > 0]
    geomean_sp = round(math.exp(sum(math.log(s) for s in speedups) / len(speedups)), 4) if speedups else None
    return {
        "status": "ok",
        "task": task.name,
        "op_key": op_key,
        "golden_fn": fn_name,
        "candidate_fn": cand_name,
        "device": "cpu" if cpu_mode else str(device_label),
        "geomean_speedup_vs_golden": geomean_sp,
        "cases": results,
    }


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
    timeout: int = 600,
) -> dict[str, Any]:
    task_dir = Path(task_dir).resolve()
    if cpu_mode and not rebuild:
        return _bench_cases_inproc(
            task_dir,
            bench_root=bench_root,
            case_ids=case_ids,
            warmup=warmup,
            repeat=repeat,
            device_label="cpu",
            cpu_mode=True,
            golden_only=golden_only,
        )

    # For NPU runs (and/or --rebuild), acquire npu_lease FIRST, set ASCEND_RT_VISIBLE_DEVICES
    # & per-card venv BEFORE spawning the build and an isolated timing subprocess.
    # This guarantees:
    # 1. ASCEND_RT_VISIBLE_DEVICES is set before torch/torch_npu/ACL initializes.
    # 2. Per-card venv wheel is built & imported without cross-card races.
    # 3. A device trap or crash in one op never poisons the caller process.
    def _run_with_env(env: dict[str, str], dev_label: str, venv_path: Path | None) -> dict[str, Any]:
        if rebuild:
            sub_dir = task_dir / "submission" if (task_dir / "submission").is_dir() else task_dir
            build_sh = sub_dir / "build.sh"
            if build_sh.is_file():
                b_rc, b_out, b_err, b_to = run_with_pg_timeout(
                    ["bash", str(build_sh), "--install"],
                    timeout=max(120, int(timeout)),
                    cwd=str(sub_dir),
                    env=env,
                )
                if b_to or b_rc != 0:
                    return {
                        "status": "build_error",
                        "error": ("build timed out\n" if b_to else "") + (b_out + "\n" + b_err)[-1500:],
                    }

        if cpu_mode:
            return _bench_cases_inproc(
                task_dir,
                bench_root=bench_root,
                case_ids=case_ids,
                warmup=warmup,
                repeat=repeat,
                device_label="cpu",
                cpu_mode=True,
                golden_only=golden_only,
            )

        py_bin = str(venv_path / "bin" / "python3") if (venv_path and (venv_path / "bin" / "python3").is_file()) else sys.executable
        cmd = [
            py_bin,
            str(Path(__file__).resolve()),
            "--internal-worker",
            "--task", str(task_dir),
            "--warmup", str(warmup),
            "--repeat", str(repeat),
            "--device", dev_label,
            "--json",
        ]
        if bench_root is not None:
            cmd += ["--bench-root", str(bench_root)]
        if case_ids:
            cmd += ["--case-ids", ",".join(str(c) for c in case_ids)]
        if golden_only:
            cmd.append("--golden-only")

        rc, stdout, stderr, timed_out = run_with_pg_timeout(
            cmd,
            timeout=max(60, int(timeout)),
            cwd=str(task_dir),
            env=env,
        )
        if timed_out:
            return {"status": "timeout", "device": dev_label, "error": f"bench worker timed out after {timeout}s", "cases": []}
        # Extract JSON after sentinel marker so noisy CANN/torch stdout banners never break parsing.
        marker = "__SEAM_FAST_BENCH_JSON__"
        text = stdout or ""
        if marker in text:
            payload_str = text.rsplit(marker, 1)[1].strip()
        else:
            start_idx = text.find("{")
            payload_str = text[start_idx:].strip() if start_idx >= 0 else ""
        if payload_str:
            try:
                parsed = json.loads(payload_str)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {
            "status": "runtime_error" if rc != 0 else "parse_error",
            "device": dev_label,
            "error": (stdout + "\n" + stderr)[-1500:],
            "cases": [],
        }

    if cpu_mode:
        return _run_with_env(os.environ.copy(), "cpu", None)

    with npu_lease(device, kind="fast") as leased:
        env = os.environ.copy()
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(leased)
        env.setdefault("ASCEND_LAUNCH_MODE", "ACL")
        venv_path = _resolve_card_venv(int(leased))
        if venv_path is not None:
            env["VIRTUAL_ENV"] = str(venv_path)
            env["PATH"] = f"{venv_path / 'bin'}:{env.get('PATH', '')}"
        return _run_with_env(env, str(leased), venv_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, help="CANN Bench workspace or task directory")
    parser.add_argument("--bench-root", default="", help="Optional CANN Bench repo root (for official inputs.py)")
    parser.add_argument("--case-ids", default="1,4,5", help="Comma-separated case IDs or range (e.g. 1,4,5 or 1-5)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--device", default="0")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--cpu", action="store_true", help="Run on CPU (for local tests only)")
    parser.add_argument("--golden-only", action="store_true", help="Benchmark golden.py only")
    parser.add_argument("--rebuild", action="store_true", help="Run submission/build.sh --install before timing")
    parser.add_argument("--json", action="store_true", help="Output raw JSON only")
    parser.add_argument("--internal-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    cids = _expand_case_ids_arg(args.case_ids) or None
    if args.internal_worker:
        payload = _bench_cases_inproc(
            Path(args.task),
            bench_root=Path(args.bench_root) if args.bench_root else None,
            case_ids=cids,
            warmup=args.warmup,
            repeat=args.repeat,
            device_label=args.device,
            cpu_mode=args.cpu,
            golden_only=args.golden_only,
        )
        print("__SEAM_FAST_BENCH_JSON__")
        print(json.dumps(payload, ensure_ascii=False))
        return 0 if payload.get("status") == "ok" else 1
    else:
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
            timeout=args.timeout,
        )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if payload.get("status") != "ok":
            print(f"ERROR ({payload.get('status')}): {payload.get('error', '')}", file=sys.stderr)
            return 1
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
