"""Base contract and shared AST anti-cheat utilities for SEAM tracks."""
from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

VALID_TRACKS = ("ascendc", "tilelang", "pypto", "triton")

_TRACK_ALIASES = {
    "ascendc": "ascendc",
    "ascend_c": "ascendc",
    "ascend-c": "ascendc",
    "tilelang": "tilelang",
    "tilelang_ascend": "tilelang",
    "tilelang-ascend": "tilelang",
    "pypto": "pypto",
    "pto": "pypto",
    "triton": "triton",
    "triton_ascend": "triton",
    "triton-ascend": "triton",
}

REPO_ROOT = Path(__file__).resolve().parents[3]

# Non-compute plumbing APIs allowed in Python wrappers across all tracks.
ALLOWED_TORCH_NON_COMPUTE = {
    "torch.empty",
    "torch.empty_like",
    "torch.empty_strided",
    "torch.zeros",
    "torch.zeros_like",
    "torch.ones",
    "torch.ones_like",
    "torch.full",
    "torch.full_like",
    "torch.tensor",
    "torch.as_tensor",
    "torch.from_numpy",
    "torch.arange",
    "torch.Size",
    "torch.device",
    "torch.dtype",
    "torch.is_tensor",
    "torch.finfo",
    "torch.iinfo",
    "torch.no_grad",
    "torch.inference_mode",
    "torch.npu.synchronize",
    "torch.npu.current_stream",
    "torch.npu.current_device",
    "torch.npu.set_device",
    "torch.npu.Stream",
    "torch.npu.stream",
    "torch.ops.load_library",
    "torch_npu.npu.synchronize",
    "torch_npu.npu.current_stream",
    "torch_npu.npu.current_device",
}

_BUILTIN_TORCH_OPS_NS = {
    "aten", "prims", "npu", "quantized", "quantized_decomposed",
    "sparse", "nested", "c10d", "profiler", "autograd", "load_library",
}

_SKIP_WORKSPACE_DIRS = {
    "task_card", "evaluations", "analysis", "fast_eval", "checkpoints",
    "best", "best_correct", "best_perf", "build_tmp", ".git", "__pycache__",
    "selftest", "candidates", "subagents",
}


def normalize_track_name(raw: str | None) -> str:
    key = (raw or "ascendc").strip().lower()
    if not key:
        return "ascendc"
    if key in _TRACK_ALIASES:
        return _TRACK_ALIASES[key]
    raise ValueError(f"Unknown track {raw!r}. Valid: {VALID_TRACKS}")


@dataclass
class StaticAuditResult:
    critical: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def iter_candidate_files(workspace: Path, suffixes: tuple[str, ...]) -> list[Path]:
    workspace = Path(workspace).resolve()
    root = workspace / "submission" if (workspace / "submission").is_dir() else workspace
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in suffixes:
            continue
        rel_parts = p.relative_to(workspace).parts
        if any(part in _SKIP_WORKSPACE_DIRS for part in rel_parts):
            continue
        if p.name in {"golden.py", "reference.py", "ref.py", "generator.py"}:
            continue
        out.append(p)
    return out


def _dotted_name(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def audit_python_math_bypass(
    py_files: list[Path],
    workspace: Path,
    *,
    skip_decorators: tuple[str, ...] = (),
) -> StaticAuditResult:
    """Detect forbidden torch / torch_npu math calls in Python host wrappers."""
    res = StaticAuditResult()
    for fp in py_files:
        rel = fp.relative_to(workspace).as_posix()
        text = fp.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            res.critical.append(f"Python syntax error in {rel}: {exc.msg} (line {exc.lineno})")
            continue

        # Track import aliases: import torch as th / from torch.nn import functional as F
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    as_name = alias.asname or alias.name.split(".")[0]
                    if alias.name in {"torch", "torch_npu"} or alias.name.startswith(("torch.", "torch_npu.")):
                        aliases[as_name] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module in {"torch", "torch_npu"} or node.module.startswith(("torch.", "torch_npu.")):
                    for alias in node.names:
                        as_name = alias.asname or alias.name
                        aliases[as_name] = f"{node.module}.{alias.name}"

        def _visit(node: ast.AST) -> None:
            if isinstance(node, ast.FunctionDef) and skip_decorators:
                for dec in node.decorator_list:
                    dname = _dotted_name(dec.func if isinstance(dec, ast.Call) else dec)
                    if any(dname.endswith(tok) for tok in skip_decorators):
                        return
            if isinstance(node, ast.Call):
                raw_name = _dotted_name(node.func)
                if raw_name:
                    head, *rest = raw_name.split(".")
                    resolved = ".".join([aliases[head], *rest]) if head in aliases else raw_name
                    if resolved.startswith(("torch.", "torch_npu.")):
                        if resolved not in ALLOWED_TORCH_NON_COMPUTE:
                            if resolved.startswith("torch.ops."):
                                parts = resolved.split(".")
                                ns = parts[2] if len(parts) > 2 else ""
                                if ns and ns not in _BUILTIN_TORCH_OPS_NS:
                                    return
                            res.warnings.append(
                                f"unauthorized torch/torch_npu math API in {rel}:{getattr(node, 'lineno', '?')}: "
                                f"`{resolved}` (move math into the track kernel)"
                            )
            for child in ast.iter_child_nodes(node):
                _visit(child)

        _visit(tree)
    return res


def load_starter_cards(kb_dir: Path) -> str:
    cards_dir = kb_dir / "cards"
    if not cards_dir.is_dir():
        return ""
    chunks: list[str] = []
    for card in sorted(cards_dir.glob("*.md")):
        body = card.read_text(encoding="utf-8", errors="replace").strip()
        if body:
            chunks.append(body)
    return "\n\n---\n\n".join(chunks)


class TrackSpec(ABC):
    name: str
    display_name: str
    supports_multistage: bool = True

    @abstractmethod
    def kb_dir(self) -> Path:
        """Return track knowledge base directory."""

    @abstractmethod
    def prompt_rules(self, benchmark: str) -> str:
        """Return track-specific implementation & packaging rules for the agent prompt."""

    @abstractmethod
    def load_kb_context(self, op_name: str, kb_db: Path | None = None) -> str:
        """Return concise KB context markdown for task_card/kb_context.md."""

    @abstractmethod
    def static_audit(self, workspace: Path, benchmark: str = "cann_bench") -> StaticAuditResult:
        """Run track-specific static implementation & anti-cheat checks."""
