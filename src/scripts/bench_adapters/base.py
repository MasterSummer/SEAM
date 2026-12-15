"""Abstract base interfaces and canonical schemas for benchmark adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_BENCHMARKS = ("npu_kernelbench", "cann_bench")
VALID_PERF_MODES = ("off", "eval_only", "optimize")

_BENCHMARK_ALIASES = {
    "npu_kernelbench": "npu_kernelbench",
    "npu-kernelbench": "npu_kernelbench",
    "kernelbench": "npu_kernelbench",
    "cann_bench": "cann_bench",
    "cann-bench": "cann_bench",
    "cannbench": "cann_bench",
}


def normalize_benchmark_name(raw: str | None) -> str:
    key = (raw or "npu_kernelbench").strip().lower()
    if not key:
        return "npu_kernelbench"
    if key in _BENCHMARK_ALIASES:
        return _BENCHMARK_ALIASES[key]
    raise ValueError(f"Unknown benchmark {raw!r}. Valid: {VALID_BENCHMARKS}")


def normalize_perf_mode(raw: str | None, benchmark: str = "npu_kernelbench") -> str:
    key = (raw or "").strip().lower()
    if not key:
        return "eval_only" if normalize_benchmark_name(benchmark) == "cann_bench" else "off"
    if key not in VALID_PERF_MODES:
        raise ValueError(f"Unknown perf_mode {raw!r}. Valid: {VALID_PERF_MODES}")
    return key


@dataclass
class CaseSpec:
    case_id: str
    shape_summary: str = ""
    dtype: str = ""
    tier: str = "medium"
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CanonicalTask:
    benchmark: str
    level: str
    name: str
    task_dir: Path
    description: str = ""
    proto: dict[str, Any] = field(default_factory=dict)
    reference_code: str = ""
    cases: list[CaseSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["task_dir"] = str(self.task_dir)
        return data


@dataclass
class PerfMetrics:
    latency_us: float | None = None
    reference_us: float | None = None
    roofline_us: float | None = None
    hap_score: float | None = None
    speedup: float | None = None
    bottleneck_hints: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def has_data(self) -> bool:
        return any(
            val is not None
            for val in (self.latency_us, self.reference_us, self.roofline_us, self.hap_score, self.speedup)
        ) or bool(self.bottleneck_hints)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalResult:
    benchmark: str
    track: str
    mode: str  # "fast" | "full" | "perf"
    status: str  # "passed" | "failed" | "build_error" | "timeout" | "infra_error"
    compile_ok: bool
    passed: int
    total: int
    failed_cases: list[dict[str, Any]] = field(default_factory=list)
    error_stage: str = ""
    error_summary: str = ""
    duration_s: float = 0.0
    tested_case_ids: list[str] = field(default_factory=list)
    perf: PerfMetrics = field(default_factory=PerfMetrics)
    raw_report_path: str = ""
    candidate_id: str = ""

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 0.0

    @property
    def operator_passed(self) -> bool:
        return self.compile_ok and self.status == "passed" and self.total > 0 and self.passed == self.total

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pass_rate"] = self.pass_rate
        data["operator_passed"] = self.operator_passed
        return data

    def to_feedback_envelope(self, task_name: str = "") -> dict[str, Any]:
        """Convert EvalResult to SEAM's standard kernelbench.feedback.v1 JSON schema.

        This allows replay_full.py, explain_failure.py, diagnose_agent.py, and
        triage_agent.py to consume CANN Bench results without rewriting downstream logic.
        """
        kind = "local_smoke" if self.mode == "fast" else "full"
        failed_uuids = [
            str(item.get("case_id") or item.get("uuid") or "")
            for item in self.failed_cases
            if item.get("case_id") or item.get("uuid")
        ]
        metrics: dict[str, Any] = {
            "benchmark": self.benchmark,
            "track": self.track,
            "mode": self.mode,
            "compile_ok": self.compile_ok,
            "total": self.total,
            "passed": self.passed,
            "total_workloads": self.total,
            "passed_workloads": self.passed,
            "valid_evaluation": bool(self.total > 0 or self.compile_ok),
            "failed": max(0, self.total - self.passed),
            "pass_rate": round(self.pass_rate, 6),
            "operator_passed": self.operator_passed,
            "duration_s": round(self.duration_s, 3),
            "tested_uuids": self.tested_case_ids,
            "failed_uuids": failed_uuids,
        }
        if self.perf.has_data():
            metrics["perf"] = self.perf.to_dict()
            if self.perf.hap_score is not None:
                metrics["hap_score"] = self.perf.hap_score
            if self.perf.latency_us is not None:
                metrics["latency_us"] = self.perf.latency_us
            if self.perf.speedup is not None:
                metrics["speedup"] = self.perf.speedup
        return {
            "schema": "kernelbench.feedback.v1",
            "benchmark": self.benchmark,
            "track": self.track,
            "task": task_name,
            "kind": kind,
            "status": self.status,
            "candidate_id": self.candidate_id,
            "error_stage": self.error_stage,
            "summary": self.error_summary,
            "metrics": metrics,
            "failures": self.failed_cases,
            "raw_report_path": self.raw_report_path,
        }


class BenchmarkAdapter(ABC):
    """Contract implemented by every benchmark backend."""

    name: str

    @abstractmethod
    def discover_tasks(self, root: Path, levels: list[str] | None = None) -> list[tuple[str, str, Path]]:
        """Return list of (level, task_name, task_dir)."""

    @abstractmethod
    def load_task(self, task_dir: Path) -> CanonicalTask:
        """Load task metadata, specification, golden reference, and cases."""

    @abstractmethod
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
        """Generate workspace task_card/ artifacts."""

    @abstractmethod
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
        """Run fast diagnostic subset check (accuracy only, no heavy perf)."""

    @abstractmethod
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
        """Run authoritative full evaluation (and optional performance/HAP collection)."""
