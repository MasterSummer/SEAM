#!/usr/bin/env python3
"""Build local Ascend C 8.3.RC1 Knowledge Base (SQLite FTS5, zero external deps).

Indexes three clean sources:
  1. Distilled T0/T1 reference cards (knowledge/ascendc_8.3rc1/cards/*.md) + repo .skills
  2. Local CANN 8.3.RC1 C++ headers (exact struct/class/enum/macro/function signatures)
  3. Optional official Markdown docs directories (--extra-docs)

No vector embeddings, no external DB server, atomic sqlite replacement for 8-card read safety.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_CARDS_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards"
DEFAULT_RAW_DOCS_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_docs"
DEFAULT_RAW_EXAMPLES_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_examples"
DEFAULT_OUTPUT_DB = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "index" / "kb.sqlite"
RAW_DOC_EXTS = {".md", ".markdown", ".rst", ".txt"}
EXAMPLE_EXTS = {".cpp", ".cc", ".c", ".h", ".hpp", ".md", ".rst"}
EXAMPLE_SKIP_DIRS = {
    "op_host", "op_kernel", "src", "inc", "include", "docs", "examples", "operator",
    "ascendc", "kernel", "host", "tiling", "common", "framework", "cmake",
    "01_simd_cpp_api", "00_introduction", "05_best_practices", "00_vector_compute",
    "01_matrix_compute", "03_fusion_compute",
}
ASCENDC_API_RE = re.compile(
    r"\b("
    r"DataCopyPadExtParams|DataCopyExtParams|DataCopyPad|DataCopy|"
    r"MatmulImpl|MatmulConfig|MatmulApiTiling|MultiCoreMatmulTiling|TCubeTiling|Matmul|"
    r"SetHF32TransMode|SetHF32Mode|SetHF32|"
    r"CrossCoreSetFlag|CrossCoreWaitFlag|SyncAll|FetchEventID|ReleaseEventID|SetFlag|WaitFlag|PipeBarrier|"
    r"ReduceMax|ReduceSum|ReduceMin|SoftMax|Cast|Sort|TopK|Gather|Scatter|SetAtomicAdd|"
    r"TQue|TPipe|TBuf|OpDef|BEGIN_TILING_DATA_DEF|GET_TILING_DATA|PlatformAscendC"
    r")\b"
)
DEFAULT_SKILLS = (
    REPO_ROOT / ".skills" / "ascendc-event-sync" / "SKILL.md",
    REPO_ROOT / ".skills" / "npu-kernelbench-numerics" / "SKILL.md",
)
TARGET_HEADER_SUBDIRS = ("tikcpp", "register", "tiling", "aclnn")

ERROR_CODE_RE = re.compile(r"\b(507014|507015|507033|507034|507035|500002|107020)\b")
CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
STRUCT_CLASS_RE = re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(struct|class)\s+(?:[A-Z0-9_]+\s+)*([A-Za-z_][A-Za-z0-9_]*)\b")
ENUM_RE = re.compile(r"^\s*enum(?:\s+class)?\s+([A-Za-z_][A-Za-z0-9_]*)\b")
MACRO_RE = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)")
ALIAS_RE = re.compile(
    r"^\s*(?:using\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^;]+;"
    r"|typedef\s+[^;]+?\b([A-Za-z_][A-Za-z0-9_]*)\s*;)\s*$"
)
FUNC_RE = re.compile(
    r"^\s*(?:(?:__aicore__|__global__|__gm__|inline|static|constexpr|extern|virtual|ASCENDC_INLINE|GE_FUNC_DEV_VISIBILITY)\s+)*"
    r"(?:(?:const\s+)?[A-Za-z_][A-Za-z0-9_:<> ,*&]*?\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
CONTROL_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "alignof", "decltype", "static_assert"}


def expand_tokens(text: str) -> str:
    """Split CamelCase and snake_case identifiers alongside original terms for FTS5."""
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text)
    out: list[str] = []
    seen_recent: set[str] = set()
    for w in words:
        if len(w) <= 1 and w.isascii():
            continue
        if w not in seen_recent:
            out.append(w)
            seen_recent.add(w)
        if w.isascii() and ("_" in w or any(c.isupper() for c in w[1:])):
            split_camel = CAMEL_SPLIT_RE.sub(r"\1\3 \2\4", w)
            for part in re.split(r"[_\s]+", split_camel):
                part_low = part.lower()
                if len(part_low) > 1 and part_low not in seen_recent:
                    out.append(part_low)
                    seen_recent.add(part_low)
        if len(out) >= 400:
            break
    return " ".join(out)


def detect_cann_root(explicit_include: str = "") -> Path | None:
    if explicit_include:
        p = Path(explicit_include).expanduser().resolve()
        return p if p.is_dir() else None
    candidates = []
    for env_var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH", "ASCEND_CANN_PACKAGE_PATH"):
        val = os.environ.get(env_var, "")
        if val:
            candidates.append(Path(val))
    candidates.append(Path("/usr/local/Ascend/ascend-toolkit/latest"))
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    return None


def detect_cann_version(cann_root: Path | None) -> str:
    if not cann_root:
        return "unknown"
    for base in (cann_root, cann_root.parent, cann_root.parent.parent):
        for cfg in ("version.cfg", "ascend_toolkit_install.info", "version.info"):
            p = base / cfg
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"(\d+\.\d+\.[A-Za-z0-9._-]+)", text)
                if m:
                    return m.group(1)
    return "8.3.RC1-local"


def _leading_comment(lines: list[str], idx: int, max_lines: int = 5) -> list[str]:
    result: list[str] = []
    j = idx - 1
    in_block = False
    while j >= 0 and len(result) < max_lines:
        s = lines[j].strip()
        if not s:
            if result:
                break
            j -= 1
            continue
        if s.startswith("//") or s.startswith("*") or s.startswith("/*") or s.endswith("*/"):
            if s.endswith("*/"):
                in_block = True
            result.append(lines[j].rstrip())
            if s.startswith("/*"):
                in_block = False
            j -= 1
        elif in_block:
            result.append(lines[j].rstrip())
            j -= 1
        else:
            break
    result.reverse()
    # Skip boilerplate copyright blocks
    joined = "\n".join(result).lower()
    if "copyright" in joined or "huawei technologies" in joined or "apache license" in joined:
        return []
    return result


def _collect_brace_block(lines: list[str], start: int, max_lines: int = 60, max_chars: int = 2400) -> tuple[str, int]:
    """Collect a balanced {...}; C++ block starting at line `start`."""
    collected: list[str] = []
    depth = 0
    seen_open = False
    total_chars = 0
    idx = start
    while idx < len(lines) and len(collected) < max_lines and total_chars < max_chars:
        raw = lines[idx].rstrip()
        collected.append(raw)
        total_chars += len(raw) + 1
        # Ignore comments on same line for brace count
        code_part = raw.split("//", 1)[0]
        opens = code_part.count("{")
        closes = code_part.count("}")
        if opens:
            seen_open = True
        depth += opens - closes
        if seen_open and depth <= 0:
            break
        if not seen_open and ";" in code_part:
            # Forward declaration only (e.g. `struct Foo;`)
            return "", idx
        idx += 1
    if not seen_open:
        return "", start
    return "\n".join(collected), idx


def extract_cpp_symbols(header_path: Path, relpath: str, cann_version: str) -> list[dict]:
    """Extract struct/class, enum, macro, and function signatures from one C++ header."""
    try:
        text = header_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = text.splitlines()
    symbols: list[dict] = []
    seen_keys: set[tuple[str, str, int]] = set()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            i += 1
            continue

        # 1. Macros (#define NAME...)
        m_mac = MACRO_RE.match(line)
        if m_mac:
            name = m_mac.group(1)
            # Skip include guards (*_H, *_HPP, *_INCLUDED)
            if not (name.endswith(("_H", "_H_", "_HPP", "_HPP_", "_INCLUDED")) or name.startswith("__")):
                block = [line.rstrip()]
                j = i
                while block[-1].endswith("\\") and j + 1 < n and len(block) < 12:
                    j += 1
                    block.append(lines[j].rstrip())
                sig = "\n".join(block)[:1200]
                key = (name, "macro", i + 1)
                if key not in seen_keys:
                    seen_keys.add(key)
                    symbols.append({
                        "name": name,
                        "kind": "macro",
                        "header_path": relpath,
                        "abs_path": str(header_path),
                        "line_no": i + 1,
                        "cann_version": cann_version,
                        "signature": sig,
                    })
                i = j + 1
                continue

        # 1b. type aliases: using Name = ...; / typedef ... Name;
        m_alias = ALIAS_RE.match(stripped)
        if m_alias:
            name = m_alias.group(1) or m_alias.group(2)
            key = (name, "alias", i + 1)
            if name and key not in seen_keys:
                seen_keys.add(key)
                symbols.append({
                    "name": name,
                    "kind": "alias",
                    "header_path": relpath,
                    "abs_path": str(header_path),
                    "line_no": i + 1,
                    "cann_version": cann_version,
                    "signature": stripped[:1200],
                })
            i += 1
            continue

        # 2. struct / class definitions
        m_sc = STRUCT_CLASS_RE.match(line)
        if m_sc:
            kind, name = m_sc.group(1), m_sc.group(2)
            # Include preceding `template <...>` line if immediately above
            start = i
            if i > 0 and lines[i - 1].strip().startswith("template"):
                start = i - 1
            body, end_i = _collect_brace_block(lines, start)
            if body:
                comments = _leading_comment(lines, start)
                sig = ("\n".join(comments) + "\n" + body if comments else body)[:2400]
                key = (name, kind, start + 1)
                if key not in seen_keys:
                    seen_keys.add(key)
                    symbols.append({
                        "name": name,
                        "kind": kind,
                        "header_path": relpath,
                        "abs_path": str(header_path),
                        "line_no": start + 1,
                        "cann_version": cann_version,
                        "signature": sig,
                    })
                i = max(i + 1, end_i + 1)
                continue

        # 3. enum / enum class
        m_en = ENUM_RE.match(line)
        if m_en:
            name = m_en.group(1)
            body, end_i = _collect_brace_block(lines, i, max_lines=40, max_chars=1600)
            if body:
                comments = _leading_comment(lines, i)
                sig = ("\n".join(comments) + "\n" + body if comments else body)[:1800]
                key = (name, "enum", i + 1)
                if key not in seen_keys:
                    seen_keys.add(key)
                    symbols.append({
                        "name": name,
                        "kind": "enum",
                        "header_path": relpath,
                        "abs_path": str(header_path),
                        "line_no": i + 1,
                        "cann_version": cann_version,
                        "signature": sig,
                    })
                i = max(i + 1, end_i + 1)
                continue

        # 4. Function / template function declarations (prefer Ascend C / public API lines)
        is_template_prev = i > 0 and lines[i - 1].strip().startswith("template")
        is_api_line = (
            is_template_prev
            or "__aicore__" in line
            or "inline " in line
            or "extern " in line
            or stripped.startswith(("void ", "bool ", "int", "uint", "ge::", "aclnn", "static "))
        )
        if is_api_line and "(" in line and not stripped.startswith("#"):
            m_fn = FUNC_RE.match(line)
            if m_fn:
                name = m_fn.group(1)
                if name not in CONTROL_KEYWORDS and not name.startswith("_"):
                    start = i - 1 if is_template_prev else i
                    sig_lines = [lines[k].rstrip() for k in range(start, i + 1)]
                    j = i
                    paren_depth = line.count("(") - line.count(")")
                    while paren_depth > 0 and j + 1 < n and len(sig_lines) < 10:
                        j += 1
                        sig_lines.append(lines[j].rstrip())
                        paren_depth += lines[j].count("(") - lines[j].count(")")
                    raw_sig = "\n".join(sig_lines)
                    # Trim function body after '{'
                    if "{" in raw_sig:
                        raw_sig = raw_sig.split("{", 1)[0].rstrip() + ";"
                    comments = _leading_comment(lines, start, max_lines=4)
                    sig = ("\n".join(comments) + "\n" + raw_sig if comments else raw_sig)[:1200]
                    key = (name, "func", start + 1)
                    if key not in seen_keys and paren_depth == 0:
                        seen_keys.add(key)
                        symbols.append({
                            "name": name,
                            "kind": "func",
                            "header_path": relpath,
                            "abs_path": str(header_path),
                            "line_no": start + 1,
                            "cann_version": cann_version,
                            "signature": sig,
                        })
                    i = j + 1
                    continue

        i += 1
    return symbols


def _split_long_markdown(body: str, max_chars: int = 1600) -> list[str]:
    """Split a long markdown section at blank lines without ever breaking inside ``` code fences."""
    if len(body) <= max_chars:
        return [body]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    in_fence = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        cur.append(line)
        cur_len += len(line) + 1
        if not in_fence and not line.strip() and cur_len >= max_chars:
            text = "\n".join(cur).strip()
            if text:
                chunks.append(text)
            cur = []
            cur_len = 0
    tail = "\n".join(cur).strip()
    if tail:
        chunks.append(tail)
    return chunks or [body]


def chunk_markdown(path: Path, tier: str, weight: float, base_dir: Path | None = None) -> list[dict]:
    """Clean and split a Markdown document into self-contained heading sections."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    # Strip HTML comments and image links
    cleaned = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", cleaned)
    lines = cleaned.splitlines()

    doc_title = path.stem
    sections: list[tuple[str, int, list[str]]] = []
    cur_section = "Overview"
    cur_line = 1
    cur_lines: list[str] = []
    in_fence = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            cur_lines.append(line)
            continue
        if not in_fence and stripped.startswith("# "):
            doc_title = stripped[2:].strip() or doc_title
            continue
        if not in_fence and (stripped.startswith("## ") or stripped.startswith("### ")):
            if any(l.strip() for l in cur_lines):
                sections.append((cur_section, cur_line, cur_lines))
            cur_section = stripped.lstrip("#").strip()
            cur_line = idx
            cur_lines = []
            continue
        cur_lines.append(line)

    if any(l.strip() for l in cur_lines):
        sections.append((cur_section, cur_line, cur_lines))

    rel = str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else str(path)
    abs_p = str(path.resolve())
    docs: list[dict] = []
    for sec_title, start_line, sec_lines in sections:
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(sec_lines)).strip()
        if not body:
            continue
        for part_i, part in enumerate(_split_long_markdown(body), start=1):
            sec_label = sec_title if part_i == 1 else f"{sec_title} (part {part_i})"
            codes = sorted(set(ERROR_CODE_RE.findall(sec_title + "\n" + part)))
            docs.append({
                "doc_id": f"{path.stem}#{sec_label}",
                "title": doc_title,
                "section": sec_label,
                "tier": tier,
                "weight": weight,
                "source_path": rel,
                "abs_path": abs_p,
                "line_no": start_line,
                "error_codes": ",".join(codes),
                "body": part,
            })
    return docs


def chunk_rst_or_text(path: Path, tier: str, weight: float, base_dir: Path | None = None) -> list[dict]:
    """Chunk Sphinx .rst or plain .txt official docs by underlined headings."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = raw.splitlines()
    doc_title = path.stem
    sections: list[tuple[str, int, list[str]]] = []
    cur_section = "Overview"
    cur_line = 1
    cur_lines: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        # RST heading: non-empty title line followed by === / --- / ~~~ / ^^^ underline of >=3 chars
        if (
            i + 1 < n
            and line.strip()
            and not line.startswith(" ")
            and re.match(r"^[=\-~^+#*]{3,}\s*$", lines[i + 1].strip())
            and len(lines[i + 1].strip()) >= min(3, len(line.strip()))
        ):
            if any(l.strip() for l in cur_lines):
                sections.append((cur_section, cur_line, cur_lines))
            heading = line.strip()
            if cur_section == "Overview" and not sections and lines[i + 1].strip().startswith("="):
                doc_title = heading
            cur_section = heading
            cur_line = i + 1
            cur_lines = []
            i += 2
            continue
        cur_lines.append(line)
        i += 1
    if any(l.strip() for l in cur_lines):
        sections.append((cur_section, cur_line, cur_lines))

    rel = str(path.relative_to(base_dir)) if base_dir and path.is_relative_to(base_dir) else str(path)
    abs_p = str(path.resolve())
    docs: list[dict] = []
    for sec_title, start_line, sec_lines in sections:
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(sec_lines)).strip()
        if not body:
            continue
        for part_i, part in enumerate(_split_long_markdown(body), start=1):
            sec_label = sec_title if part_i == 1 else f"{sec_title} (part {part_i})"
            codes = sorted(set(ERROR_CODE_RE.findall(sec_title + "\n" + part)))
            docs.append({
                "doc_id": f"{path.stem}#{sec_label}",
                "title": doc_title,
                "section": sec_label,
                "tier": tier,
                "weight": weight,
                "source_path": rel,
                "abs_path": abs_p,
                "line_no": start_line,
                "error_codes": ",".join(codes),
                "body": part,
            })
    return docs


def chunk_doc_file(path: Path, tier: str, weight: float, base_dir: Path | None = None) -> list[dict]:
    if path.suffix.lower() in (".md", ".markdown"):
        return chunk_markdown(path, tier=tier, weight=weight, base_dir=base_dir)
    return chunk_rst_or_text(path, tier=tier, weight=weight, base_dir=base_dir)


def _strip_license_header(text: str) -> str:
    lines = text.splitlines()
    start = 0
    while start < len(lines) and start < 40:
        s = lines[start].strip()
        if not s or s.startswith(("//", "/*", "*", "*/", "#!")):
            start += 1
        else:
            break
    if start > 0:
        head_low = "\n".join(lines[:start]).lower()
        if any(k in head_low for k in ("copyright", "license", "spdx", "apache", "huawei", "mulan")):
            return "\n".join(lines[start:]).strip()
    return text.strip()


def extract_example_entry(path: Path, raw_examples_dir: Path) -> dict | None:
    """Summarize one official operator/example file for the dedicated `examples` table."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rel = str(path.relative_to(raw_examples_dir))
    parts = Path(rel).parts
    repo = parts[0] if parts else "examples"
    low_rel = rel.lower()

    if path.suffix.lower() in (".md", ".rst"):
        role = "readme"
    elif "tiling" in low_rel:
        role = "tiling"
    elif "op_kernel" in low_rel or "/kernel/" in low_rel or "__aicore__" in raw[:3000]:
        role = "kernel"
    elif "op_host" in low_rel or "/host/" in low_rel or "OpDef" in raw[:3000]:
        role = "host"
    else:
        role = "other"

    # Infer operator name from nearest meaningful parent folder (falling back to filename stem)
    op_name = ""
    for part in reversed(parts[1:-1]):
        if part.lower() not in EXAMPLE_SKIP_DIRS:
            op_name = part
            break
    if not op_name:
        op_name = path.stem

    apis = sorted(set(ASCENDC_API_RE.findall(raw)))[:20]
    cleaned = _strip_license_header(raw) if path.suffix.lower() not in (".md", ".rst") else raw.strip()
    preview = cleaned[:550]
    return {
        "repo": repo,
        "op_name": op_name,
        "role": role,
        "rel_path": rel,
        "abs_path": str(path.resolve()),
        "api_calls": ",".join(apis),
        "preview": preview,
    }


def _collect_headers(cann_root: Path) -> list[tuple[Path, str]]:
    """Collect CANN host + Ascend C kernel headers.

    Accepts either the toolkit root (``.../latest``) or an include directory
    (``.../latest/include``).  The Ascend C kernel API lives under
    ``aarch64-linux/tikcpp/tikcfw`` (and ``tools/tikcpp/tikcfw``), not only
    under ``include``; scan both and follow directory symlinks.
    """
    candidates: list[Path] = []

    def add(path: Path) -> None:
        try:
            if path.is_dir():
                candidates.append(path.resolve())
        except OSError:
            pass

    add(cann_root)
    if cann_root.name == "include":
        # .../latest/include -> .../latest
        add(cann_root.parent.parent)
        add(cann_root.parent.parent.parent)

    for root in list(candidates):
        for sub in (
            "aarch64-linux/tikcpp/tikcfw",
            "x86_64-linux/tikcpp/tikcfw",
            "tools/tikcpp/tikcfw",
            "tools/tikcpp",
            "ascendc/include",
            "include",
            "include/tikcpp",
            "include/register",
            "include/tiling",
            "include/aclnn",
            "tikcpp/tikcfw",
        ):
            add(root / sub)

    existing_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for r in candidates:
        rr = r.resolve()
        if rr not in seen_roots:
            seen_roots.add(rr)
            existing_roots.append(rr)

    if not existing_roots:
        existing_roots = [cann_root.resolve()]

    found: list[tuple[Path, str]] = []
    seen_files: set[Path] = set()
    seen_dirs: set[Path] = set()
    cann_resolved = cann_root.resolve()
    for root in existing_roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            real_dir = Path(os.path.realpath(dirpath))
            if real_dir in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(real_dir)
            for filename in filenames:
                if not filename.endswith((".h", ".hpp")):
                    continue
                p = Path(dirpath) / filename
                try:
                    rp = p.resolve()
                except OSError:
                    continue
                if not rp.is_file() or rp in seen_files:
                    continue
                seen_files.add(rp)
                try:
                    rel = str(rp.relative_to(cann_resolved))
                except ValueError:
                    rel = str(p)
                found.append((rp, rel))
    return found


def build_kb(
    output_db: Path,
    cards_dir: Path = DEFAULT_CARDS_DIR,
    raw_docs_dir: Path | None = DEFAULT_RAW_DOCS_DIR,
    raw_examples_dir: Path | None = DEFAULT_RAW_EXAMPLES_DIR,
    cann_include: Path | None = None,
    extra_docs: list[Path] | None = None,
    include_skills: bool = False,
) -> dict:
    output_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = output_db.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    cann_version = detect_cann_version(cann_include)
    all_docs: list[dict] = []
    all_symbols: list[dict] = []
    all_examples: list[dict] = []
    indexed_sources: list[str] = []

    # 1. Distilled T0/T1 reference cards
    if cards_dir.is_dir():
        for md in sorted(cards_dir.glob("*.md")):
            tier = "T1_card" if "(T1)" in md.read_text(encoding="utf-8", errors="replace")[:200] else "T0_card"
            weight = 1.5 if tier == "T0_card" else 1.35
            all_docs.extend(chunk_markdown(md, tier=tier, weight=weight, base_dir=REPO_ROOT))
            indexed_sources.append(str(md.relative_to(REPO_ROOT)) if md.is_relative_to(REPO_ROOT) else str(md))

    # 2. Existing repo .skills (opt-in)
    if include_skills:
        for skill in DEFAULT_SKILLS:
            if skill.is_file():
                all_docs.extend(chunk_markdown(skill, tier="T0_skill", weight=1.45, base_dir=REPO_ROOT))
                indexed_sources.append(str(skill.relative_to(REPO_ROOT)))

    # 3. Auto-discovered official raw docs under knowledge/ascendc_8.3rc1/raw_docs/
    raw_doc_files = 0
    if raw_docs_dir and raw_docs_dir.is_dir():
        for doc_file in sorted(raw_docs_dir.rglob("*")):
            if not doc_file.is_file():
                continue
            if doc_file.parent == raw_docs_dir and doc_file.name == "README.md":
                continue
            if doc_file.suffix.lower() not in RAW_DOC_EXTS:
                continue
            all_docs.extend(chunk_doc_file(doc_file, tier="official_doc", weight=1.2, base_dir=raw_docs_dir))
            raw_doc_files += 1

    # 4. Optional additional official Markdown/RST docs (--extra-docs)
    extra_doc_files = 0
    for extra in extra_docs or []:
        extra = extra.expanduser().resolve()
        if extra.is_file() and extra.suffix.lower() in RAW_DOC_EXTS:
            all_docs.extend(chunk_doc_file(extra, tier="official_doc", weight=1.15))
            extra_doc_files += 1
        elif extra.is_dir():
            for doc_file in sorted(extra.rglob("*")):
                if doc_file.is_file() and doc_file.suffix.lower() in RAW_DOC_EXTS:
                    all_docs.extend(chunk_doc_file(doc_file, tier="official_doc", weight=1.15, base_dir=extra))
                    extra_doc_files += 1

    # 5. Official operator libraries & examples under knowledge/ascendc_8.3rc1/raw_examples/
    if raw_examples_dir and raw_examples_dir.is_dir():
        for ex_file in sorted(raw_examples_dir.rglob("*")):
            if not ex_file.is_file():
                continue
            if ex_file.parent == raw_examples_dir and ex_file.name == "README.md":
                continue
            if ex_file.suffix.lower() not in EXAMPLE_EXTS:
                continue
            entry = extract_example_entry(ex_file, raw_examples_dir)
            if entry is not None:
                all_examples.append(entry)

    # 6. Local CANN 8.3.RC1 C++ headers
    header_files = 0
    if cann_include and cann_include.is_dir():
        headers = _collect_headers(cann_include)
        header_files = len(headers)
        for h_path, rel in headers:
            all_symbols.extend(extract_cpp_symbols(h_path, rel, cann_version))

    conn = sqlite3.connect(str(tmp_db))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE symbols (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                name_lower TEXT NOT NULL,
                kind TEXT NOT NULL,
                header_path TEXT NOT NULL,
                abs_path TEXT NOT NULL,
                line_no INTEGER NOT NULL,
                cann_version TEXT NOT NULL,
                signature TEXT NOT NULL,
                tokens TEXT NOT NULL
            );
            CREATE INDEX idx_symbols_name_lower ON symbols(name_lower);
            CREATE INDEX idx_symbols_kind ON symbols(kind);
            CREATE VIRTUAL TABLE symbols_fts USING fts5(
                name, header_path, signature, tokens, content='symbols', content_rowid='id'
            );

            CREATE TABLE docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                tier TEXT NOT NULL,
                weight REAL NOT NULL,
                source_path TEXT NOT NULL,
                abs_path TEXT NOT NULL,
                line_no INTEGER NOT NULL,
                error_codes TEXT NOT NULL,
                body TEXT NOT NULL,
                tokens TEXT NOT NULL
            );
            CREATE INDEX idx_docs_tier ON docs(tier);
            CREATE INDEX idx_docs_error_codes ON docs(error_codes);
            CREATE VIRTUAL TABLE docs_fts USING fts5(
                title, section, error_codes, body, tokens, content='docs', content_rowid='id'
            );

            CREATE TABLE examples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo TEXT NOT NULL,
                op_name TEXT NOT NULL,
                op_name_lower TEXT NOT NULL,
                role TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                abs_path TEXT NOT NULL,
                api_calls TEXT NOT NULL,
                preview TEXT NOT NULL,
                tokens TEXT NOT NULL
            );
            CREATE INDEX idx_examples_op_lower ON examples(op_name_lower);
            CREATE INDEX idx_examples_repo ON examples(repo);
            CREATE VIRTUAL TABLE examples_fts USING fts5(
                repo, op_name, role, rel_path, api_calls, preview, tokens, content='examples', content_rowid='id'
            );
            """
        )

        for sym in all_symbols:
            tokens = expand_tokens(f"{sym['name']} {sym['header_path']} {sym['signature']}")
            cur.execute(
                """
                INSERT INTO symbols(name, name_lower, kind, header_path, abs_path, line_no, cann_version, signature, tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sym["name"], sym["name"].lower(), sym["kind"], sym["header_path"],
                    sym["abs_path"], sym["line_no"], sym["cann_version"], sym["signature"], tokens,
                ),
            )
        cur.execute("INSERT INTO symbols_fts(symbols_fts) VALUES('rebuild')")

        for doc in all_docs:
            tokens = expand_tokens(f"{doc['title']} {doc['section']} {doc['error_codes']} {doc['body']}")
            cur.execute(
                """
                INSERT INTO docs(doc_id, title, section, tier, weight, source_path, abs_path, line_no, error_codes, body, tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["doc_id"], doc["title"], doc["section"], doc["tier"], doc["weight"],
                    doc["source_path"], doc.get("abs_path") or doc["source_path"], doc["line_no"],
                    doc["error_codes"], doc["body"], tokens,
                ),
            )
        cur.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')")

        for ex in all_examples:
            tokens = expand_tokens(f"{ex['repo']} {ex['op_name']} {ex['role']} {ex['rel_path']} {ex['api_calls']} {ex['preview']}")
            cur.execute(
                """
                INSERT INTO examples(repo, op_name, op_name_lower, role, rel_path, abs_path, api_calls, preview, tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ex["repo"], ex["op_name"], ex["op_name"].lower(), ex["role"],
                    ex["rel_path"], ex["abs_path"], ex["api_calls"], ex["preview"], tokens,
                ),
            )
        cur.execute("INSERT INTO examples_fts(examples_fts) VALUES('rebuild')")

        built_at = dt.datetime.now().isoformat(timespec="seconds")
        # Cross-check symbols referenced in cards (`query_kb.py symbol <Name>`) against indexed local headers
        referenced_syms: list[str] = []
        for doc in all_docs:
            for m in re.finditer(r"query_kb\.py\s+symbol\s+([A-Za-z_][A-Za-z0-9_:]*)", doc.get("body") or ""):
                s_name = m.group(1).split("::")[-1]
                if s_name not in referenced_syms:
                    referenced_syms.append(s_name)
        indexed_names_low = {s["name"].lower() for s in all_symbols}
        verified_card_syms = [s for s in referenced_syms if s.lower() in indexed_names_low]
        missing_card_syms = [s for s in referenced_syms if s.lower() not in indexed_names_low] if all_symbols else []

        manifest = {
            "built_at": built_at,
            "cann_version": cann_version,
            "cann_include": str(cann_include) if cann_include else "",
            "header_files": header_files,
            "symbol_count": len(all_symbols),
            "doc_chunk_count": len(all_docs),
            "example_file_count": len(all_examples),
            "raw_doc_files": raw_doc_files,
            "extra_doc_files": extra_doc_files,
            "card_sources": indexed_sources,
            "card_symbol_check": {
                "referenced": referenced_syms,
                "verified_in_headers": verified_card_syms,
                "missing_in_headers": missing_card_syms,
            },
            "db_path": str(output_db),
        }
        for k, v in (
            ("built_at", built_at),
            ("cann_version", cann_version),
            ("cann_include", manifest["cann_include"]),
            ("symbol_count", str(len(all_symbols))),
            ("doc_chunk_count", str(len(all_docs))),
        ):
            cur.execute("INSERT INTO meta(key, value) VALUES (?, ?)", (k, v))
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_db, output_db)
    manifest_path = output_db.parent / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DB), help="output kb.sqlite path")
    parser.add_argument("--cards-dir", default=str(DEFAULT_CARDS_DIR), help="directory of distilled Markdown cards")
    parser.add_argument("--raw-docs-dir", default=str(DEFAULT_RAW_DOCS_DIR), help="directory of official raw docs (.md/.rst/.txt)")
    parser.add_argument("--raw-examples-dir", default=str(DEFAULT_RAW_EXAMPLES_DIR), help="directory of official operator libraries & examples")
    parser.add_argument("--cann-include", default="", help="local CANN toolkit root or include directory (auto-detected if omitted)")
    parser.add_argument("--no-headers", action="store_true", help="skip CANN C++ header indexing")
    parser.add_argument("--include-skills", action="store_true", help="also index legacy .skills markdown files (off by default to avoid duplicating cards 04/07)")
    parser.add_argument(
        "--extra-docs",
        action="append",
        default=[],
        help="extra official Markdown/RST doc file or directory (repeatable)",
    )
    args = parser.parse_args()

    cann_include = None if args.no_headers else detect_cann_root(args.cann_include)
    raw_dir = Path(args.raw_docs_dir).expanduser().resolve() if args.raw_docs_dir else None
    ex_dir = Path(args.raw_examples_dir).expanduser().resolve() if args.raw_examples_dir else None
    manifest = build_kb(
        output_db=Path(args.output).expanduser().resolve(),
        cards_dir=Path(args.cards_dir).expanduser().resolve(),
        raw_docs_dir=raw_dir,
        raw_examples_dir=ex_dir,
        cann_include=cann_include,
        extra_docs=[Path(p) for p in args.extra_docs],
        include_skills=args.include_skills,
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
