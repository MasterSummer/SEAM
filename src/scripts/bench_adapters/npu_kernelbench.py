"""Thin BenchmarkAdapter wrapper for npu-kernelbench preserving 100% legacy behavior."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .base import BenchmarkAdapter, CanonicalTask, CaseSpec, EvalResult, PerfMetrics

SCRIPTS_DIR = Path(__file__).resolve().parents[1]


class NpuKernelBenchAdapter(BenchmarkAdapter):
    name = "npu_kernelbench"

    def discover_tasks(self, root: Path, levels: list[str] | None = None) -> list[tuple[str, str, Path]]:
        root = Path(root).resolve()
        want_levels = set(levels) if levels else None
        out: list[tuple[str, str, Path]] = []
        for level_dir in sorted(root.iterdir()):
            if not level_dir.is_dir() or not level_dir.name.startswith("level"):
                continue
            if want_levels and level_dir.name not in want_levels:
                continue
            for task_dir in sorted(level_dir.iterdir()):
                if (task_dir / "definition.json").is_file() and (task_dir / "workload.jsonl").is_file():
                    out.append((level_dir.name, task_dir.name, task_dir))
        return out

    def load_task(self, task_dir: Path) -> CanonicalTask:
        task_dir = Path(task_dir).resolve()
        defn_path = task_dir / "definition.json"
        defn: dict[str, Any] = {}
        if defn_path.is_file():
            defn = json.loads(defn_path.read_text(encoding="utf-8", errors="replace"))
        cases: list[CaseSpec] = []
        wl_path = task_dir / "workload.jsonl"
        if wl_path.is_file():
            for idx, line in enumerate(wl_path.read_text(encoding="utf-8", errors="replace").splitlines()):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cid = str(obj.get("uuid") or f"case-{idx:03d}")
                cases.append(CaseSpec(case_id=cid, raw=obj))
        level = task_dir.parent.name if task_dir.parent.name.startswith("level") else "unknown"
        return CanonicalTask(
            benchmark=self.name,
            level=level,
            name=str(defn.get("name") or task_dir.name),
            task_dir=task_dir,
            description=str(defn.get("description") or ""),
            proto=defn,
            reference_code=str(defn.get("reference") or ""),
            cases=cases,
            metadata={"op_type": defn.get("op_type", "")},
        )

    def build_task_card(
        self,
        task: CanonicalTask,
        output_dir: Path,
        *,
        track: str = "ascendc",
        kb_db: Path | None = None,
        no_kb: bool = False,
        no_reference_unfold: bool = False,
    ) -> dict[str, Any]:
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "make_task_card.py"),
            "--task", str(task.task_dir),
            "--output", str(output_dir),
        ]
        if kb_db is not None:
            cmd += ["--kb-db", str(kb_db)]
        if no_kb:
            cmd.append("--no-kb")
        if no_reference_unfold:
            cmd.append("--no-reference-unfold")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}

    def fast_eval(
        self,
        workspace: Path,
        *,
        bench_root: Path,
        track: str = "ascendc",
        case_ids: list[str] | None = None,
        device: str = "0",
        timeout: int = 300,
        feedback_path: Path | None = None,
    ) -> EvalResult:
        started = time.time()
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "fast_iter.py"),
            "run",
            "--task", str(workspace),
            "--device", str(device),
            "--timeout", str(timeout),
        ]
        if case_ids:
            cmd += ["--workloads", ",".join(case_ids)]
        else:
            cmd += ["--suite", "gate", "--limit", "8"]
        if feedback_path is not None:
            cmd += ["--feedback", str(feedback_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        dur = time.time() - started
        result_file = workspace / "fast_eval" / "result.json"
        parsed: dict[str, Any] = {}
        if result_file.is_file():
            try:
                parsed = json.loads(result_file.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed = {}
        passed = int(parsed.get("passed") or 0)
        total = int(parsed.get("total") or 0)
        status = str(parsed.get("status") or ("passed" if proc.returncode == 0 else "failed"))
        return EvalResult(
            benchmark=self.name,
            track=track,
            mode="fast",
            status=status,
            compile_ok=(status != "build_error"),
            passed=passed,
            total=total,
            failed_cases=list(parsed.get("failures") or []),
            error_stage=str(parsed.get("error_stage") or ""),
            error_summary=str(parsed.get("summary") or proc.stderr[-500:]),
            duration_s=dur,
            tested_case_ids=[str(u) for u in (parsed.get("tested_uuids") or [])],
            perf=PerfMetrics(),
            raw_report_path=str(result_file) if result_file.is_file() else "",
            candidate_id=str(parsed.get("candidate_id") or ""),
        )

    def full_eval(
        self,
        workspace: Path,
        *,
        bench_root: Path,
        track: str = "ascendc",
        device: str = "0",
        timeout: int = 2400,
        with_perf: bool = False,
        feedback_path: Path | None = None,
    ) -> EvalResult:
        started = time.time()
        fb = feedback_path or (workspace / "final-feedback.jsonl")
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "kernel_eval.py"),
            "full",
            "--task", str(workspace),
            "--solution", str(workspace / "solution.json"),
            "--device", str(device),
            "--timeout", str(timeout),
            "--output-dir", str(workspace / "evaluations"),
            "--feedback", str(fb),
            "--kernelbench-root", str(bench_root),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        dur = time.time() - started
        last_entry: dict[str, Any] = {}
        if fb.is_file():
            lines = [ln for ln in fb.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if lines:
                try:
                    last_entry = json.loads(lines[-1])
                except json.JSONDecodeError:
                    last_entry = {}
        metrics = last_entry.get("metrics") or {}
        total = int(metrics.get("total") or 0)
        passed = int(metrics.get("passed") or 0)
        op_passed = bool(metrics.get("operator_passed"))
        return EvalResult(
            benchmark=self.name,
            track=track,
            mode="full",
            status="passed" if op_passed else str(last_entry.get("status") or "failed"),
            compile_ok=bool(metrics.get("compile_ok", proc.returncode != 4)),
            passed=passed,
            total=total,
            failed_cases=list(last_entry.get("failures") or []),
            error_stage=str(last_entry.get("error_stage") or ""),
            error_summary=str(last_entry.get("summary") or proc.stderr[-500:]),
            duration_s=dur,
            tested_case_ids=[str(u) for u in (metrics.get("tested_uuids") or [])],
            perf=PerfMetrics(),
            raw_report_path=str(fb),
            candidate_id=str(last_entry.get("candidate_id") or ""),
        )
