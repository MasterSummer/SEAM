#!/usr/bin/env python3
"""Fast, zero-dependency local lookup CLI for the Ascend C 8.3.RC1 Knowledge Base.

Not vector RAG: exact C++ symbol lookup + Ascend error-code lookup + SQLite FTS5 keyword search.
Opens kb.sqlite read-only (safe for 8 concurrent NPU cards) and caps output length so agent
context is never flooded.

Examples:
  python3 src/scripts/query_kb.py symbol DataCopyPadExtParams
  python3 src/scripts/query_kb.py error 507015
  python3 src/scripts/query_kb.py search "HF32 FP32 Matmul SetHF32"
  python3 src/scripts/query_kb.py cards
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_DB = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "index" / "kb.sqlite"
DEFAULT_CARDS_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "cards"
DEFAULT_RAW_DOCS_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_docs"
RAW_DOC_EXTS = {".md", ".markdown", ".rst", ".txt"}
ERROR_CODE_RE = re.compile(r"\b(507014|507015|507033|507034|507035|500002|107020)\b")
CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
KIND_RANK = {"struct": 0, "class": 1, "enum": 2, "macro": 3, "func": 4}


def _fts_query(raw: str) -> str:
    """Turn arbitrary user text/C++ identifiers into a safe FTS5 MATCH expression."""
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", raw or "")
    terms: list[str] = []
    seen: set[str] = set()
    for w in words:
        if len(w) <= 1 and w.isascii():
            continue
        low = w.lower()
        if low not in seen:
            seen.add(low)
            terms.append(f'"{w}"')
        if w.isascii() and ("_" in w or any(c.isupper() for c in w[1:])):
            split_camel = CAMEL_SPLIT_RE.sub(r"\1\3 \2\4", w)
            for part in re.split(r"[_\s]+", split_camel):
                p_low = part.lower()
                if len(p_low) > 1 and p_low not in seen:
                    seen.add(p_low)
                    terms.append(f'"{p_low}"')
        if len(terms) >= 16:
            break
    return " OR ".join(terms)


def _open_ro(db_path: Path) -> sqlite3.Connection | None:
    if not db_path.is_file():
        return None
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _fallback_cards_search(query: str, limit: int, cards_dir: Path = DEFAULT_CARDS_DIR) -> list[dict]:
    """Instant fallback over raw Markdown cards if kb.sqlite has not been built yet."""
    if not cards_dir.is_dir():
        return []
    needles = [w.lower() for w in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", query) if len(w) > 1 or not w.isascii()]
    hits: list[tuple[int, dict]] = []
    for md in sorted(cards_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="replace")
        sections = re.split(r"(?m)^(?=## )", text)
        doc_title = md.stem
        for sec in sections:
            low = sec.lower()
            score = sum(1 for n in needles if n in low)
            if score > 0:
                first_line = sec.splitlines()[0].lstrip("#").strip() if sec.splitlines() else md.stem
                hits.append((
                    score,
                    {
                        "title": doc_title,
                        "section": first_line,
                        "tier": "T0_card",
                        "source_path": str(md.relative_to(REPO_ROOT)) if md.is_relative_to(REPO_ROOT) else str(md),
                        "line_no": 1,
                        "error_codes": ",".join(sorted(set(ERROR_CODE_RE.findall(sec)))),
                        "body": sec.strip()[:800],
                    },
                ))
    hits.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in hits[:limit]]


def query_symbol(
    db_path: Path,
    name: str,
    kind: str = "",
    limit: int = 5,
    max_sig_chars: int = 900,
) -> dict:
    conn = _open_ro(db_path)
    if conn is None:
        return {
            "mode": "symbol",
            "query": name,
            "db_ready": False,
            "note": "kb.sqlite not built yet; run `python3 src/scripts/build_ascendc_kb.py` on the NPU host to index CANN 8.3.RC1 headers.",
            "results": [],
        }
    try:
        cur = conn.cursor()
        name_clean = name.strip()
        name_low = name_clean.lower()
        # Strip C++ namespace prefix if user passed e.g. AscendC::DataCopyPad
        short_name = name_clean.split("::")[-1]
        short_low = short_name.lower()
        kind_clause = " AND kind = ?" if kind else ""
        kind_args = (kind,) if kind else ()

        rows: list[sqlite3.Row] = []
        seen_ids: set[int] = set()

        def _add(fetched: list[sqlite3.Row]) -> None:
            for r in fetched:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    rows.append(r)

        # 1. Exact case-sensitive
        _add(cur.execute(
            f"SELECT * FROM symbols WHERE name = ?{kind_clause} LIMIT ?",
            (short_name, *kind_args, limit * 3),
        ).fetchall())
        # 2. Exact case-insensitive
        if len(rows) < limit:
            _add(cur.execute(
                f"SELECT * FROM symbols WHERE name_lower = ?{kind_clause} LIMIT ?",
                (short_low, *kind_args, limit * 3),
            ).fetchall())
        # 3. Prefix match
        if len(rows) < limit:
            _add(cur.execute(
                f"SELECT * FROM symbols WHERE name_lower LIKE ?{kind_clause} LIMIT ?",
                (f"{short_low}%", *kind_args, limit * 3),
            ).fetchall())
        # 4. Substring / FTS5 fallback
        if len(rows) < limit:
            fts = _fts_query(name_clean)
            if fts:
                try:
                    _add(cur.execute(
                        f"""
                        SELECT s.* FROM symbols_fts f
                        JOIN symbols s ON s.id = f.rowid
                        WHERE symbols_fts MATCH ?{kind_clause}
                        ORDER BY bm25(symbols_fts)
                        LIMIT ?
                        """,
                        (fts, *kind_args, limit * 3),
                    ).fetchall())
                except sqlite3.OperationalError:
                    pass

        # Prioritize exact match first, then struct/class/enum over generic functions
        rows.sort(key=lambda r: (
            0 if r["name"] == short_name else (1 if r["name_lower"] == short_low else 2),
            KIND_RANK.get(r["kind"], 9),
            len(r["header_path"]),
        ))
        results = [
            {
                "name": r["name"],
                "kind": r["kind"],
                "header_path": r["header_path"],
                "abs_path": r["abs_path"],
                "line_no": r["line_no"],
                "cann_version": r["cann_version"],
                "signature": r["signature"][:max_sig_chars],
            }
            for r in rows[:limit]
        ]
        meta = dict(cur.execute("SELECT key, value FROM meta").fetchall())
        return {
            "mode": "symbol",
            "query": name,
            "db_ready": True,
            "cann_version": meta.get("cann_version", ""),
            "total_symbols": int(meta.get("symbol_count", "0") or 0),
            "results": results,
        }
    finally:
        conn.close()


def query_error(db_path: Path, query: str, limit: int = 3, max_body_chars: int = 800) -> dict:
    codes = sorted(set(ERROR_CODE_RE.findall(query or "")))
    conn = _open_ro(db_path)
    if conn is None:
        return {
            "mode": "error",
            "query": query,
            "codes": codes,
            "db_ready": False,
            "results": _fallback_cards_search(query, limit),
        }
    try:
        cur = conn.cursor()
        rows: list[sqlite3.Row] = []
        seen_ids: set[int] = set()

        def _add(fetched: list[sqlite3.Row]) -> None:
            for r in fetched:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    rows.append(r)

        for code in codes:
            _add(cur.execute(
                "SELECT * FROM docs WHERE error_codes LIKE ? ORDER BY weight DESC LIMIT ?",
                (f"%{code}%", limit * 2),
            ).fetchall())

        if len(rows) < limit:
            fts = _fts_query(query)
            if fts:
                try:
                    _add(cur.execute(
                        """
                        SELECT d.* FROM docs_fts f
                        JOIN docs d ON d.id = f.rowid
                        WHERE docs_fts MATCH ?
                        ORDER BY (bm25(docs_fts) / d.weight)
                        LIMIT ?
                        """,
                        (fts, limit * 2),
                    ).fetchall())
                except sqlite3.OperationalError:
                    pass

        results = [
            {
                "title": r["title"],
                "section": r["section"],
                "tier": r["tier"],
                "source_path": r["source_path"],
                "abs_path": r["abs_path"] if "abs_path" in r.keys() else r["source_path"],
                "line_no": r["line_no"],
                "error_codes": r["error_codes"],
                "body": r["body"][:max_body_chars],
            }
            for r in rows[:limit]
        ]
        return {
            "mode": "error",
            "query": query,
            "codes": codes,
            "db_ready": True,
            "results": results,
        }
    finally:
        conn.close()


def query_search(
    db_path: Path,
    query: str,
    kind: str = "all",
    tier: str = "",
    limit: int = 5,
    max_body_chars: int = 750,
) -> dict:
    conn = _open_ro(db_path)
    if conn is None:
        return {
            "mode": "search",
            "query": query,
            "db_ready": False,
            "docs": _fallback_cards_search(query, limit) if kind in ("all", "docs") else [],
            "symbols": [],
        }
    try:
        cur = conn.cursor()
        fts = _fts_query(query)
        docs_out: list[dict] = []
        syms_out: list[dict] = []

        if fts and kind in ("all", "docs"):
            tier_clause = " AND d.tier = ?" if tier else ""
            tier_args = (tier,) if tier else ()
            try:
                rows = cur.execute(
                    f"""
                    SELECT d.* FROM docs_fts f
                    JOIN docs d ON d.id = f.rowid
                    WHERE docs_fts MATCH ?{tier_clause}
                    ORDER BY (bm25(docs_fts) / d.weight)
                    LIMIT ?
                    """,
                    (fts, *tier_args, limit),
                ).fetchall()
                docs_out = [
                    {
                        "title": r["title"],
                        "section": r["section"],
                        "tier": r["tier"],
                        "source_path": r["source_path"],
                        "abs_path": r["abs_path"] if "abs_path" in r.keys() else r["source_path"],
                        "line_no": r["line_no"],
                        "error_codes": r["error_codes"],
                        "body": r["body"][:max_body_chars],
                    }
                    for r in rows
                ]
            except sqlite3.OperationalError:
                pass

        if fts and kind in ("all", "symbols"):
            sym_limit = limit if kind == "symbols" else min(3, limit)
            try:
                rows = cur.execute(
                    """
                    SELECT s.* FROM symbols_fts f
                    JOIN symbols s ON s.id = f.rowid
                    WHERE symbols_fts MATCH ?
                    ORDER BY bm25(symbols_fts)
                    LIMIT ?
                    """,
                    (fts, sym_limit),
                ).fetchall()
                syms_out = [
                    {
                        "name": r["name"],
                        "kind": r["kind"],
                        "header_path": r["header_path"],
                        "line_no": r["line_no"],
                        "cann_version": r["cann_version"],
                        "signature": r["signature"][:max_body_chars],
                    }
                    for r in rows
                ]
            except sqlite3.OperationalError:
                pass

        return {
            "mode": "search",
            "query": query,
            "db_ready": True,
            "docs": docs_out,
            "symbols": syms_out,
        }
    finally:
        conn.close()


def query_example(
    db_path: Path,
    query: str,
    repo: str = "",
    role: str = "",
    limit: int = 8,
    max_preview_chars: int = 350,
) -> dict:
    conn = _open_ro(db_path)
    if conn is None:
        return {
            "mode": "example",
            "query": query,
            "db_ready": False,
            "note": "kb.sqlite not built yet; run `python3 src/scripts/sync_ascendc_docs.py --group all` on the NPU host.",
            "results": [],
        }
    try:
        cur = conn.cursor()
        has_table = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='examples'"
        ).fetchone()
        if not has_table:
            return {
                "mode": "example",
                "query": query,
                "db_ready": True,
                "note": "No `examples` table in kb.sqlite yet; run `python3 src/scripts/sync_ascendc_docs.py --group ops`.",
                "results": [],
            }

        filters = []
        filter_args: list[str] = []
        if repo:
            filters.append("repo = ?")
            filter_args.append(repo)
        if role:
            filters.append("role = ?")
            filter_args.append(role)
        where_extra = (" AND " + " AND ".join(filters)) if filters else ""

        rows: list[sqlite3.Row] = []
        seen_ids: set[int] = set()

        def _add(fetched: list[sqlite3.Row]) -> None:
            for r in fetched:
                if r["id"] not in seen_ids:
                    seen_ids.add(r["id"])
                    rows.append(r)

        q_clean = re.sub(r"[\s_-]+", "", (query or "").strip().lower())
        q_low = (query or "").strip().lower()
        repo_order_sql = (
            "ORDER BY CASE "
            "WHEN lower(repo) LIKE '%samples%' THEN 0 "
            "WHEN lower(repo) LIKE '%devkit%' THEN 1 "
            "ELSE 2 END, length(rel_path)"
        )
        if q_low and " " not in q_low:
            _add(cur.execute(
                f"SELECT * FROM examples WHERE (op_name_lower = ? OR replace(replace(op_name_lower, '_', ''), '-', '') = ?){where_extra} {repo_order_sql} LIMIT ?",
                (q_low, q_clean, *filter_args, limit * 3),
            ).fetchall())
            has_standalone = any(
                "samples" in (r["repo"] or "").lower() or "devkit" in (r["repo"] or "").lower()
                for r in rows
            )
            if len(rows) < limit:
                _add(cur.execute(
                    f"SELECT * FROM examples WHERE op_name_lower LIKE ?{where_extra} {repo_order_sql} LIMIT ?",
                    (f"%{q_low}%", *filter_args, limit * 3),
                ).fetchall())
            elif not repo and not has_standalone:
                # Exact hit came only from heavy production repos (e.g. ops-math/matmul); also pull
                # matching standalone samples (e.g. cann-samples/matmul_custom) so they aren't hidden.
                _add(cur.execute(
                    f"SELECT * FROM examples WHERE op_name_lower LIKE ? AND (lower(repo) LIKE '%samples%' OR lower(repo) LIKE '%devkit%'){where_extra} {repo_order_sql} LIMIT ?",
                    (f"%{q_low}%", *filter_args, max(4, limit)),
                ).fetchall())

        if len(rows) < limit:
            fts = _fts_query(query)
            if fts:
                extra_e = (" AND " + " AND ".join(f"e.{f}" for f in filters)) if filters else ""
                try:
                    _add(cur.execute(
                        f"""
                        SELECT e.* FROM examples_fts f
                        JOIN examples e ON e.id = f.rowid
                        WHERE examples_fts MATCH ?{extra_e}
                        ORDER BY bm25(examples_fts)
                        LIMIT ?
                        """,
                        (fts, *filter_args, limit * 3),
                    ).fetchall())
                except sqlite3.OperationalError:
                    pass

        def _repo_rank(repo_name: str) -> int:
            low = (repo_name or "").lower()
            if "cann-samples" in low or "samples" in low:
                return 0
            if "asc-devkit" in low or "devkit" in low:
                return 1
            return 2

        def _match_tier(r: sqlite3.Row) -> int:
            is_standalone = _repo_rank(r["repo"]) < 2
            op_low = (r["op_name_lower"] or "").lower()
            op_clean = re.sub(r"[\s_-]+", "", op_low)
            is_exact = bool(q_low) and (op_low == q_low or (bool(q_clean) and op_clean == q_clean))
            is_name_hit = is_exact or (bool(q_low) and " " not in q_low and (q_low in op_low or (bool(q_clean) and q_clean in op_clean)))
            if is_standalone and is_name_hit:
                return 0
            if is_exact:
                return 1
            if is_standalone:
                return 2
            return 3

        role_rank = {"kernel": 0, "host": 1, "tiling": 2, "readme": 3, "other": 4}
        rows.sort(key=lambda r: (
            _match_tier(r),
            _repo_rank(r["repo"]),
            role_rank.get(r["role"], 9),
            len(r["rel_path"]),
        ))
        results = [
            {
                "repo": r["repo"],
                "op_name": r["op_name"],
                "role": r["role"],
                "rel_path": r["rel_path"],
                "abs_path": r["abs_path"],
                "api_calls": r["api_calls"],
                "preview": r["preview"][:max_preview_chars],
            }
            for r in rows[:limit]
        ]
        return {
            "mode": "example",
            "query": query,
            "db_ready": True,
            "results": results,
        }
    finally:
        conn.close()


def list_cards(cards_dir: Path = DEFAULT_CARDS_DIR) -> dict:
    cards = []
    if cards_dir.is_dir():
        for md in sorted(cards_dir.glob("*.md")):
            first = md.read_text(encoding="utf-8", errors="replace").splitlines()
            title = first[0].lstrip("#").strip() if first else md.stem
            cards.append({
                "name": md.name,
                "title": title,
                "path": str(md),
            })
    return {"mode": "cards", "cards": cards}


def list_raw_docs(raw_dir: Path = DEFAULT_RAW_DOCS_DIR, limit: int = 80) -> dict:
    docs = []
    if raw_dir.is_dir():
        for p in sorted(raw_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in RAW_DOC_EXTS:
                continue
            if p.parent == raw_dir and p.name == "README.md":
                continue
            docs.append({
                "rel_path": str(p.relative_to(raw_dir)),
                "abs_path": str(p.resolve()),
            })
    return {"mode": "raw-docs", "raw_dir": str(raw_dir), "total": len(docs), "docs": docs[:limit]}


def _format_text(payload: dict) -> str:
    mode = payload.get("mode")
    lines: list[str] = []
    if payload.get("note"):
        lines.append(f"[note] {payload['note']}")

    if mode == "cards":
        for c in payload.get("cards") or []:
            lines.append(f"- {c['name']}: {c['title']} ({c['path']})")
        return "\n".join(lines)

    if mode == "raw-docs":
        docs = payload.get("docs") or []
        if not docs:
            lines.append("No official raw docs synced yet. Run `python3 src/scripts/sync_ascendc_docs.py`.")
            return "\n".join(lines)
        lines.append(f"Official raw docs ({len(docs)}/{payload.get('total', len(docs))}):")
        for d in docs:
            lines.append(f"- {d['rel_path']} ({d['abs_path']})")
        return "\n".join(lines)

    if mode == "example":
        results = payload.get("results") or []
        if not results:
            lines.append(f"No official operator example matched '{payload.get('query')}'.")
            return "\n".join(lines)
        for idx, r in enumerate(results, 1):
            apis = f" | apis: {r['api_calls']}" if r.get("api_calls") else ""
            lines.append(f"[{idx}] [{r['repo']}/{r['role']}] {r['op_name']} -> {r['abs_path']}{apis}")
            if r.get("preview"):
                lines.append("```cpp")
                lines.append(r["preview"])
                lines.append("```")
        return "\n".join(lines)

    if mode == "symbol":
        results = payload.get("results") or []
        if not results:
            lines.append(f"No symbol match for '{payload.get('query')}'.")
            return "\n".join(lines)
        for idx, r in enumerate(results, 1):
            lines.append(f"[{idx}] {r['kind']} {r['name']} ({r['header_path']}:{r['line_no']}, CANN {r['cann_version']})")
            lines.append("```cpp")
            lines.append(r["signature"])
            lines.append("```")
        return "\n".join(lines)

    if mode == "error":
        results = payload.get("results") or []
        if not results:
            lines.append(f"No troubleshooting card matched '{payload.get('query')}'.")
            return "\n".join(lines)
        for idx, r in enumerate(results, 1):
            loc = r.get("abs_path") or r["source_path"]
            lines.append(f"[{idx}] {r['title']} > {r['section']} ({loc}:{r['line_no']})")
            lines.append(r["body"])
            lines.append("")
        return "\n".join(lines).strip()

    # mode == "search"
    docs = payload.get("docs") or []
    syms = payload.get("symbols") or []
    if not docs and not syms:
        lines.append(f"No KB matches for '{payload.get('query')}'.")
        return "\n".join(lines)
    if docs:
        lines.append("## Cards & Official Docs")
        for idx, r in enumerate(docs, 1):
            loc = r.get("abs_path") or r["source_path"]
            lines.append(f"[{idx}] [{r['tier']}] {r['title']} > {r['section']} ({loc}:{r['line_no']})")
            lines.append(r["body"])
            lines.append("")
    if syms:
        lines.append("## CANN Header Symbols")
        for idx, r in enumerate(syms, 1):
            lines.append(f"[{idx}] {r['kind']} {r['name']} ({r['header_path']}:{r['line_no']})")
            lines.append("```cpp")
            lines.append(r["signature"])
            lines.append("```")
    return "\n".join(lines).strip()


def main() -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="emit raw JSON instead of compact text")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("SEAM_ASCENDC_KB", str(DEFAULT_DB)))
    parser.add_argument("--json", action="store_true", help="emit raw JSON instead of compact text")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sym = sub.add_parser("symbol", parents=[common], help="exact/prefix lookup of CANN 8.3.RC1 C++ header symbol")
    p_sym.add_argument("name")
    p_sym.add_argument("--kind", choices=["", "struct", "class", "func", "macro", "enum"], default="")
    p_sym.add_argument("--limit", type=int, default=5)

    p_err = sub.add_parser("error", parents=[common], help="lookup CANN error code or mssanitizer message")
    p_err.add_argument("query")
    p_err.add_argument("--limit", type=int, default=3)

    p_sea = sub.add_parser("search", parents=[common], help="keyword search over T0/T1 cards, official raw docs, and header symbols")
    p_sea.add_argument("query")
    p_sea.add_argument("--kind", choices=["all", "docs", "symbols"], default="all")
    p_sea.add_argument("--tier", default="")
    p_sea.add_argument("--limit", type=int, default=5)

    sub.add_parser("cards", parents=[common], help="list all distilled T0/T1 reference cards")
    p_raw = sub.add_parser("raw-docs", parents=[common], help="list locally synced official raw doc files")
    p_raw.add_argument("--limit", type=int, default=80)

    p_ex = sub.add_parser("example", parents=[common], help="search official Ascend C operator libraries & examples (ops-nn/math/transformer/cv, cann-samples)")
    p_ex.add_argument("query")
    p_ex.add_argument("--repo", default="", help="filter by repo (e.g. ops-math, ops-nn, ops-transformer, cann-samples)")
    p_ex.add_argument("--role", choices=["", "kernel", "host", "tiling", "readme", "other"], default="")
    p_ex.add_argument("--limit", type=int, default=8)

    args = parser.parse_args()
    if os.environ.get("SEAM_ABLATION_NO_KB") == "1":
        disabled = {"disabled": True, "reason": "SEAM_ABLATION_NO_KB=1"}
        if args.json:
            print(json.dumps(disabled, ensure_ascii=False, indent=2))
        else:
            print("KB disabled (SEAM_ABLATION_NO_KB=1)")
        return 0
    db_path = Path(args.db).expanduser().resolve()

    if args.command == "cards":
        payload = list_cards()
    elif args.command == "raw-docs":
        payload = list_raw_docs(limit=args.limit)
    elif args.command == "example":
        payload = query_example(db_path, args.query, repo=args.repo, role=args.role, limit=args.limit)
    elif args.command == "symbol":
        payload = query_symbol(db_path, args.name, kind=args.kind, limit=args.limit)
    elif args.command == "error":
        payload = query_error(db_path, args.query, limit=args.limit)
    else:
        payload = query_search(db_path, args.query, kind=args.kind, tier=args.tier, limit=args.limit)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(_format_text(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
