#!/usr/bin/env python3
"""Sync official Huawei Ascend / CANN Markdown & RST docs into knowledge/ascendc_8.3rc1/raw_docs/.

Uses git sparse-checkout + strict doc-only pruning so ONLY official documentation
files (.md/.markdown/.rst/.txt) are kept and NO operator .cpp/.py implementations
are ever brought into the knowledge base.

Automatically rebuilds knowledge/ascendc_8.3rc1/index/kb.sqlite after syncing.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_docs"
ALLOWED_DOC_EXTS = {".md", ".markdown", ".rst", ".txt"}

# Official doc-only source specs (sparse checkout paths keep downloads tiny & leak-free)
OFFICIAL_SOURCES: dict[str, dict] = {
    "ascendc-api-adv": {
        "url": "https://gitee.com/ascend/ascendc-api-adv.git",
        "sparse_paths": ["README.md", "docs"],
        "description": "Official Ascend C high-level API docs (Matmul, Softmax, Quant, Norm, Activation)",
    },
    "catlass": {
        "url": "https://gitee.com/ascend/CATLASS.git",
        "sparse_paths": ["README.md", "docs"],
        "description": "Official CATLASS matrix & FlashAttention template architecture docs",
    },
    "agent-skills": {
        "url": "https://github.com/Ascend/agent-skills.git",
        "sparse_paths": ["README.md", "skills"],
        "skill_prefixes": ("ascendc", "catlass", "cann", "npu", "prof", "debug", "sanitizer", "ms"),
        "description": "Official Ascend Agent Skills docs (ascendc-*, catlass-*, profiling/debug)",
    },
}


def prune_non_doc_files(target_dir: Path, skill_prefixes: tuple[str, ...] = ()) -> dict:
    """Keep ONLY documentation files (.md/.markdown/.rst/.txt); delete all code (.cpp/.py/etc.) and .git."""
    removed_files = 0
    kept_files = 0

    git_dir = target_dir / ".git"
    if git_dir.exists():
        shutil.rmtree(git_dir, ignore_errors=True)

    # For agent-skills, keep only relevant skill subdirectories under skills/
    skills_dir = target_dir / "skills"
    if skill_prefixes and skills_dir.is_dir():
        for child in list(skills_dir.iterdir()):
            if child.is_dir():
                low = child.name.lower()
                if not any(low.startswith(pref) for pref in skill_prefixes):
                    shutil.rmtree(child, ignore_errors=True)

    for path in list(target_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in ALLOWED_DOC_EXTS:
            path.unlink(missing_ok=True)
            removed_files += 1
        else:
            kept_files += 1

    # Remove empty directories bottom-up
    for path in sorted(target_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass

    return {"kept_docs": kept_files, "removed_non_docs": removed_files}


def sync_one_source(
    name: str,
    spec: dict,
    raw_dir: Path,
    ref: str = "",
    url_override: str = "",
    timeout: int = 180,
    dry_run: bool = False,
) -> dict:
    url = url_override or spec["url"]
    sparse_paths = list(spec.get("sparse_paths") or ["docs", "README.md"])
    target = raw_dir / name
    if dry_run:
        return {
            "source": name,
            "status": "dry_run",
            "url": url,
            "ref": ref or "default",
            "sparse_paths": sparse_paths,
            "target": str(target),
        }

    staging = raw_dir / f".{name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    raw_dir.mkdir(parents=True, exist_ok=True)

    clone_cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse"]
    if ref:
        clone_cmd += ["--branch", ref]
    clone_cmd += [url, str(staging)]

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        p1 = subprocess.run(clone_cmd, env=env, capture_output=True, text=True, timeout=timeout)
        if p1.returncode != 0:
            shutil.rmtree(staging, ignore_errors=True)
            return {
                "source": name,
                "status": "failed",
                "url": url,
                "error": (p1.stderr or p1.stdout)[-400:].strip(),
            }
        # Sparse-checkout requested doc paths (non-cone to allow both files like README.md and dirs like docs)
        p2 = subprocess.run(
            ["git", "sparse-checkout", "set", "--no-cone", *sparse_paths],
            cwd=str(staging),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p2.returncode != 0:
            # Fallback to cone mode if older git version lacks --no-cone
            dirs_only = [p for p in sparse_paths if "." not in p]
            if dirs_only:
                subprocess.run(
                    ["git", "sparse-checkout", "set", *dirs_only],
                    cwd=str(staging),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
        prune_stats = prune_non_doc_files(staging, tuple(spec.get("skill_prefixes") or ()))
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        return {
            "source": name,
            "status": "ok",
            "url": url,
            "ref": ref or "default",
            "target": str(target),
            **prune_stats,
        }
    except subprocess.TimeoutExpired:
        shutil.rmtree(staging, ignore_errors=True)
        return {"source": name, "status": "timeout", "url": url, "error": f"git sync timed out after {timeout}s"}
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(staging, ignore_errors=True)
        return {"source": name, "status": "failed", "url": url, "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument(
        "--sources",
        default="ascendc-api-adv,catlass,agent-skills",
        help="comma-separated subset of: ascendc-api-adv, catlass, agent-skills",
    )
    parser.add_argument("--api-adv-ref", default="", help="optional git tag/branch for ascendc-api-adv (e.g. CANN 8.3 tag)")
    parser.add_argument("--catlass-ref", default="", help="optional git tag/branch for CATLASS")
    parser.add_argument("--skills-ref", default="", help="optional git tag/branch for Ascend/agent-skills")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--skip-build", action="store_true", help="do not rebuild kb.sqlite after syncing")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir).expanduser().resolve()
    refs = {
        "ascendc-api-adv": args.api_adv_ref,
        "catlass": args.catlass_ref,
        "agent-skills": args.skills_ref,
    }
    wanted = [s.strip() for s in args.sources.split(",") if s.strip()]
    results = []
    for name in wanted:
        spec = OFFICIAL_SOURCES.get(name)
        if not spec:
            results.append({"source": name, "status": "unknown_source"})
            continue
        results.append(sync_one_source(name, spec, raw_dir, ref=refs.get(name, ""), timeout=args.timeout, dry_run=args.dry_run))

    build_result = None
    if not args.dry_run and not args.skip_build:
        proc = subprocess.run(
            [sys.executable, str(HERE / "build_ascendc_kb.py"), "--raw-docs-dir", str(raw_dir)],
            capture_output=True,
            text=True,
        )
        try:
            build_result = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {"rc": proc.returncode}
        except json.JSONDecodeError:
            build_result = {"rc": proc.returncode, "output": (proc.stdout + "\n" + proc.stderr)[-400:]}

    payload = {"raw_dir": str(raw_dir), "sources": results, "kb_build": build_result}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    ok_any = any(r.get("status") in ("ok", "dry_run") for r in results)
    return 0 if ok_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
