"""Benchmark adapter layer decoupling SEAM's agent loop from specific benchmark suites."""
from __future__ import annotations

from .base import (
    VALID_BENCHMARKS,
    BenchmarkAdapter,
    CanonicalTask,
    CaseSpec,
    EvalResult,
    PerfMetrics,
    normalize_benchmark_name,
)
from .cann_bench import CannBenchAdapter
from .npu_kernelbench import NpuKernelBenchAdapter

_ADAPTERS: dict[str, type[BenchmarkAdapter]] = {
    "npu_kernelbench": NpuKernelBenchAdapter,
    "cann_bench": CannBenchAdapter,
}


def get_adapter(name: str) -> BenchmarkAdapter:
    canonical = normalize_benchmark_name(name)
    cls = _ADAPTERS.get(canonical)
    if cls is None:
        raise ValueError(f"Unsupported benchmark {name!r}. Valid: {VALID_BENCHMARKS}")
    return cls()


__all__ = [
    "VALID_BENCHMARKS",
    "BenchmarkAdapter",
    "CanonicalTask",
    "CaseSpec",
    "EvalResult",
    "PerfMetrics",
    "NpuKernelBenchAdapter",
    "CannBenchAdapter",
    "normalize_benchmark_name",
    "get_adapter",
]
