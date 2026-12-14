"""TileLang (tilelang-ascend) track plugin for CANN Bench."""
from __future__ import annotations

import re
from pathlib import Path

from .base import (
    REPO_ROOT,
    StaticAuditResult,
    TrackSpec,
    audit_python_math_bypass,
    iter_candidate_files,
    load_starter_cards,
)

_TILELANG_MARKER_RE = re.compile(
    r"(?:@T\.prim_func|import\s+tilelang|from\s+tilelang\b|T\.Kernel\s*\()",
    re.MULTILINE,
)


class TileLangTrack(TrackSpec):
    name = "tilelang"
    display_name = "TileLang (tilelang-ascend)"
    supports_multistage = True

    def kb_dir(self) -> Path:
        return REPO_ROOT / "knowledge" / "tilelang_ascend"

    def prompt_rules(self, benchmark: str) -> str:
        return (
            "- Track: **TileLang (`tilelang-ascend`)**.\n"
            "- Follow the official packaging layout in `<CANN_BENCH_ROOT>/examples/tilelang_cann_example`.\n"
            "- Express the operator computation inside `@T.prim_func` TileLang kernel(s) compiled for the target Ascend SoC.\n"
            "- Python wrapper code may allocate output/intermediate buffers, validate shapes/dtypes, and launch compiled TileLang kernels, "
            "but MUST NOT fall back to `torch.*` / `torch_npu.*` mathematical operators.\n"
            "- Start with a simple, provably correct tile schedule (explicit UB/L1 buffers, fp32 accumulation, boundary guards) "
            "before tuning pipelining, vector/cube overlap, or multi-core splitting for HAP."
        )

    def load_kb_context(self, op_name: str, kb_db: Path | None = None) -> str:
        cards = load_starter_cards(self.kb_dir())
        header = f"# TileLang-Ascend Track Context for `{op_name}`\n\n"
        return header + (cards or "Refer to local `tilelang-ascend` examples and `task_card/api_desc.md`.")

    def static_audit(self, workspace: Path, benchmark: str = "cann_bench") -> StaticAuditResult:
        res = StaticAuditResult()
        py_files = iter_candidate_files(workspace, (".py",))
        if not py_files:
            res.critical.append("no TileLang Python kernel files found in workspace")
            return res

        has_kernel_def = False
        for fp in py_files:
            text = fp.read_text(encoding="utf-8", errors="replace")
            if _TILELANG_MARKER_RE.search(text):
                has_kernel_def = True
            if "TODO" in text:
                res.critical.append(f"TODO left in TileLang source: {fp.name}")
        if not has_kernel_def:
            res.critical.append("no TileLang kernel definition (`@T.prim_func` / `tilelang` / `T.Kernel`) found")

        py_audit = audit_python_math_bypass(
            py_files,
            workspace,
            skip_decorators=("prim_func", "jit"),
        )
        res.critical.extend(py_audit.critical)
        res.warnings.extend(py_audit.warnings)
        return res
