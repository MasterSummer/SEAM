"""Ascend C native track plugin (primary track for SEAM)."""
from __future__ import annotations

from pathlib import Path

from .base import (
    REPO_ROOT,
    StaticAuditResult,
    TrackSpec,
    audit_python_math_bypass,
    iter_candidate_files,
    load_starter_cards,
)


class AscendCTrack(TrackSpec):
    name = "ascendc"
    display_name = "Ascend C (Native)"
    supports_multistage = True

    def kb_dir(self) -> Path:
        return REPO_ROOT / "knowledge" / "ascendc_8.3rc1"

    def prompt_rules(self, benchmark: str) -> str:
        if benchmark == "cann_bench":
            return (
                "- Track: **Ascend C (Native)** for CANN Bench.\n"
                "- **Prefer `<CANN_BENCH_ROOT>/examples/direct_launch_example`** (`<<<>>>` self-registering kernel + tiling + launch — much simpler and faster to iterate than `aclnn_launch_example`; fall back to `aclnn_launch_example` only if explicitly required).\n"
                "- On CMake 3.31+, keep `set(CMAKE_LINK_DEPENDS_USE_LINKER FALSE)` before `add_library()` so `cce-ld` does not reject `--dependency-file`.\n"
                "- Implement all mathematical computation inside native Ascend C `__aicore__` kernels; NEVER bypass computation with `torch.*` or `torch_npu.*` math APIs in Python wrapper OR C++ plugin (CANN Bench enforces both Python TorchFunctionMode and C++ ATen TorchDispatchMode guards).\n"
                "- For complex L4/L5 fused operators, you may decompose correctness into 2–3 clean sequential native Ascend C sub-kernels "
                "first (verifying intermediate tensors against `task_card/reference.py`), then fuse/tune in the performance phase."
            )
        return (
            "- Track: **Ascend C (Native)** for npu-kernelbench.\n"
            "- All mathematical computation MUST run inside custom Ascend C `op_kernel`."
        )

    def load_kb_context(self, op_name: str, kb_db: Path | None = None) -> str:
        header = (
            f"# Ascend C KB Context for `{op_name}`\n\n"
            "Use `python3 src/scripts/query_kb.py symbol|error|search|example` against the local CANN 8.3.RC1 index "
            "before writing or editing host/kernel code.\n"
        )
        cards = load_starter_cards(self.kb_dir())
        if not cards:
            return header
        # Keep starter digest compact (~12KB cap) while pointing to full cards
        excerpt = cards[:12000]
        if len(cards) > 12000:
            excerpt += "\n\n_(Truncated — read full cards under `knowledge/ascendc_8.3rc1/cards/` or query `query_kb.py`.)_"
        return header + "\n" + excerpt

    def static_audit(self, workspace: Path, benchmark: str = "cann_bench") -> StaticAuditResult:
        res = StaticAuditResult()
        cpp_files = iter_candidate_files(workspace, (".cpp", ".cc", ".h", ".hpp"))
        py_files = iter_candidate_files(workspace, (".py",))

        kernel_cpp = [p for p in cpp_files if p.suffix in {".cpp", ".cc"}]
        if not kernel_cpp:
            res.critical.append("no Ascend C C++ source files found in workspace")
        else:
            non_todo = 0
            for path in kernel_cpp:
                text = path.read_text(encoding="utf-8", errors="replace")
                if "probe" in path.name.lower():
                    res.critical.append(f"probe file left as final kernel: {path.name}")
                if "TODO" in text:
                    res.critical.append(f"TODO left in Ascend C source: {path.name}")
                else:
                    non_todo += 1
                if "debug build" in text.lower():
                    res.critical.append(f"debug build marker in source: {path.name}")
                elif "DEBUG" in text:
                    res.warnings.append(f"DEBUG marker in source: {path.name}")
            if non_todo == 0:
                res.critical.append("all Ascend C sources contain TODO placeholders")

        py_audit = audit_python_math_bypass(py_files, workspace)
        res.critical.extend(py_audit.critical)
        res.warnings.extend(py_audit.warnings)
        return res
