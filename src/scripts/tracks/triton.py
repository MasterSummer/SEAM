"""Triton (triton-ascend) track plugin for CANN Bench."""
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

_TRITON_MARKER_RE = re.compile(
    r"(?:@triton\.jit|@triton\.autotune|import\s+triton|from\s+triton\b|triton\.language)",
    re.MULTILINE,
)


class TritonTrack(TrackSpec):
    name = "triton"
    display_name = "Triton (triton-ascend)"
    supports_multistage = True

    def kb_dir(self) -> Path:
        return REPO_ROOT / "knowledge" / "triton_ascend"

    def prompt_rules(self, benchmark: str) -> str:
        return (
            "- Track: **Triton (`triton-ascend`)**.\n"
            "- Follow the official packaging layout in `<CANN_BENCH_ROOT>/examples/triton_ascend_cann_example`.\n"
            "- Express the operator computation inside `@triton.jit` kernel(s) using `triton.language as tl` targeting Ascend NPU.\n"
            "- Python wrapper code may allocate output/intermediate buffers, compute launch grids, and launch the Triton kernel, "
            "but MUST NOT fall back to `torch.*` / `torch_npu.*` mathematical operators.\n"
            "- Keep `BLOCK_SIZE` within Ascend UB limits, always pass explicit `mask=` guards on `tl.load`/`tl.store`, "
            "and accumulate reductions/softmax/norms in `tl.float32` before optimizing grid/tiling for HAP."
        )

    def load_kb_context(self, op_name: str, kb_db: Path | None = None) -> str:
        cards = load_starter_cards(self.kb_dir())
        header = f"# Triton-Ascend Track Context for `{op_name}`\n\n"
        return header + (cards or "Refer to local `triton-ascend` examples and `task_card/api_desc.md`.")

    def static_audit(self, workspace: Path, benchmark: str = "cann_bench") -> StaticAuditResult:
        res = StaticAuditResult()
        py_files = iter_candidate_files(workspace, (".py",))
        if not py_files:
            res.critical.append("no Triton Python kernel files found in workspace")
            return res

        has_kernel_def = False
        for fp in py_files:
            text = fp.read_text(encoding="utf-8", errors="replace")
            if _TRITON_MARKER_RE.search(text):
                has_kernel_def = True
            if "TODO" in text:
                res.critical.append(f"TODO left in Triton source: {fp.name}")
        if not has_kernel_def:
            res.critical.append("no Triton kernel definition (`@triton.jit` / `import triton` / `triton.language`) found")

        py_audit = audit_python_math_bypass(
            py_files,
            workspace,
            skip_decorators=("jit", "autotune", "heuristics"),
        )
        res.critical.extend(py_audit.critical)
        res.warnings.extend(py_audit.warnings)
        return res
