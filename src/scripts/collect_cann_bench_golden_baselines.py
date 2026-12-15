#!/usr/bin/env python3
"""Collect missing 910B3 golden.py baselines non-destructively into tasks/metadata/910b3.json.

Fills the ~29 CANN Bench operators that lack registered scripts/baseline/refs/ entries by
timing golden.py directly on the local NPU (torch.npu.Event) with the same Option-B schema
(`baseline_perf_us` measured on-device, `t_hw_us = max(1.0, round(baseline_perf_us / 3.0, 3))`).
Existing entries in `--metadata` are preserved untouched unless `--overwrite` is passed.

Usage:
  python3 src/scripts/collect_cann_bench_golden_baselines.py \
    --bench-root /opt/data/cann-bench \
    --metadata /opt/data/cann-bench/tasks/metadata/910b3.json \
    --device 0 --warmup 5 --repeat 15
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_adapters.cann_bench import CannBenchAdapter  # noqa: E402
from bench_kernel_fast import bench_cases  # noqa: E402


def find_missing_tasks(
    bench_root: Path,
    existing: dict[str, Any],
    *,
    levels: list[str] | None = None,
    op_filter: str = "",
    overwrite: bool = False,
) -> list[tuple[str, str, Path, list[str]]]:
    adapter = CannBenchAdapter()
    tasks = adapter.discover_tasks(bench_root, levels=levels)
    missing: list[tuple[str, str, Path, list[str]]] = []
    for lvl, op_dir, tdir in tasks:
        rel = f"{lvl}/{op_dir}"
        if op_filter and op_filter not in {rel, op_dir}:
            continue
        task = adapter.load_task(tdir)
        existing_op = existing.get(lvl, {}).get(op_dir, {}) if isinstance(existing.get(lvl), dict) else {}
        need_cids: list[str] = []
        for c in task.cases:
            cid = str(c.case_id)
            if overwrite or cid not in existing_op or not isinstance(existing_op.get(cid), dict) or not existing_op[cid].get("baseline_perf_us"):
                need_cids.append(cid)
        if need_cids:
            missing.append((lvl, op_dir, tdir, need_cids))
    return missing


def merge_golden_baselines(
    bench_root: Path,
    metadata_path: Path,
    *,
    output_path: Path | None = None,
    levels: list[str] | None = None,
    op_filter: str = "",
    device: str = "0",
    warmup: int = 5,
    repeat: int = 15,
    op_timeout: int = 600,
    overwrite: bool = False,
    cpu_mode: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8", errors="replace"))

    missing = find_missing_tasks(
        bench_root,
        existing,
        levels=levels,
        op_filter=op_filter,
        overwrite=overwrite,
    )
    if dry_run:
        return {
            "dry_run": True,
            "missing_ops": len(missing),
            "missing_cases": sum(len(cids) for _, _, _, cids in missing),
            "ops": [{"op": f"{lvl}/{op}", "cases": len(cids)} for lvl, op, _, cids in missing],
        }

    merged = json.loads(json.dumps(existing)) if existing else {}
    meta_hdr = merged.setdefault("_metadata", {})
    meta_hdr.setdefault("hardware", "910b3")
    meta_hdr["golden_fallback_collected_at"] = dt.datetime.now().isoformat(timespec="seconds")
    meta_hdr["golden_fallback_formula"] = "t_hw_us = max(1.0, round(baseline_perf_us / 3.0, 3))"
    golden_ops_list = set(meta_hdr.get("golden_fallback_ops") or [])
    dest = output_path or metadata_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        meta_hdr["golden_fallback_ops"] = sorted(golden_ops_list)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(dest)

    collected_cases = 0
    failed_cases = 0
    failed_ops: list[dict[str, Any]] = []
    for lvl, op_dir, tdir, cids in missing:
        res = bench_cases(
            tdir,
            bench_root=bench_root,
            case_ids=cids,
            warmup=warmup,
            repeat=repeat,
            device=device,
            cpu_mode=cpu_mode,
            golden_only=True,
            timeout=op_timeout,
        )
        if res.get("status") != "ok":
            failed_cases += len(cids)
            failed_ops.append({"op": f"{lvl}/{op_dir}", "status": res.get("status"), "error": str(res.get("error") or "")[:300]})
            continue
        lvl_dict = merged.setdefault(lvl, {})
        op_dict = lvl_dict.setdefault(op_dir, {})
        any_ok = False
        for item in res.get("cases") or []:
            cid = str(item.get("case_id") or "")
            g_us = item.get("golden_us")
            if cid and isinstance(g_us, (int, float)) and g_us > 0:
                b_us = round(float(g_us), 3)
                t_hw = round(max(1.0, b_us / 3.0), 3)
                op_dict[cid] = {"baseline_perf_us": b_us, "t_hw_us": t_hw, "source": "golden_npu"}
                collected_cases += 1
                any_ok = True
            else:
                failed_cases += 1
        if any_ok:
            golden_ops_list.add(f"{lvl}/{op_dir}")
            _flush()

    _flush()
    return {
        "dry_run": False,
        "output": str(dest),
        "ops_processed": len(missing),
        "collected_cases": collected_cases,
        "failed_cases": failed_cases,
        "failed_ops": failed_ops,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-root", required=True)
    parser.add_argument("--metadata", required=True, help="Existing 910b3.json path (created if missing)")
    parser.add_argument("--output", default="", help="Optional output path (defaults to --metadata)")
    parser.add_argument("--levels", default="", help="Comma-separated levels, e.g. level4,level5")
    parser.add_argument("--op", default="", help="Filter single op (e.g. level4/attention_residual)")
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--op-timeout", type=int, default=600, help="Per-operator isolated subprocess timeout (s)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="CPU timing mode (local testing only)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    lvls = [x.strip() for x in args.levels.split(",") if x.strip()] or None
    summary = merge_golden_baselines(
        Path(args.bench_root),
        Path(args.metadata),
        output_path=Path(args.output) if args.output else None,
        levels=lvls,
        op_filter=args.op.strip(),
        device=args.device,
        warmup=args.warmup,
        repeat=args.repeat,
        op_timeout=args.op_timeout,
        overwrite=args.overwrite,
        cpu_mode=args.cpu,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
