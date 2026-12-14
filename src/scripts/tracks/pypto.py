"""PyPTO (Huawei Tile Programming Ecosystem) track plugin for CANN Bench."""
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

_PYPTO_MARKER_RE = re.compile(
    r"(?:import\s+pypto|from\s+pypto\b|import\s+pto\b|from\s+pto\b|@pypto\.|@pto\.)",
    re.MULTILINE,
)


class PyPTOTrack(TrackSpec):
    name = "pypto"
    display_name = "PyPTO (Tile Programming Stack)"
    supports_multistage = True

    def kb_dir(self) -> Path:
        return REPO_ROOT / "knowledge" / "pypto"

    def prompt_rules(self, benchmark: str) -> str:
        return (
            "- Track: **PyPTO**.\n"
            "- Follow the official packaging layout in `<CANN_BENCH_ROOT>/examples/pypto_example` or `<CANN_BENCH_ROOT>/examples/pypto_pro_example`.\n"
            "- Implement the operator using PyPTO tile programming primitives/frontend APIs targeting Ascend NPU.\n"
            "- Python host glue may allocate buffers and invoke the compiled PyPTO kernel, "
            "but MUST NOT bypass computation with `torch.*` / `torch_npu.*` math APIs.\n"
            "- Verify numerical accuracy (`--no-perf`) with a clean tile layout first, then optimize pipeline overlap and tiling for HAP."
        )

    def load_kb_context(self, op_name: str, kb_db: Path | None = None) -> str:
        cards = load_starter_cards(self.kb_dir())
        header = f"# PyPTO Track Context for `{op_name}`\n\n"
        return header + (cards or "Refer to local PyPTO examples and `task_card/api_desc.md`.")

    def static_audit(self, workspace: Path, benchmark: str = "cann_bench") -> StaticAuditResult:
        res = StaticAuditResult()
        py_files = iter_candidate_files(workspace, (".py",))
        if not py_files:
            res.critical.append("no PyPTO Python kernel files found in workspace")
            return res

        has_kernel_def = False
        for fp in py_files:
            text = fp.read_text(encoding="utf-8", errors="replace")
            if _PYPTO_MARKER_RE.search(text):
                has_kernel_def = True
            if "TODO" in text:
                res.critical.append(f"TODO left in PyPTO source: {fp.name}")
        if not has_kernel_def:
            res.critical.append("no PyPTO kernel import or decorator (`pypto` / `pto`) found")

        py_audit = audit_python_math_bypass(
            py_files,
            workspace,
            skip_decorators=("kernel", "jit", "tile_func"),
        )
        res.critical.extend(py_audit.critical)
        res.warnings.extend(py_audit.warnings)
        return res
