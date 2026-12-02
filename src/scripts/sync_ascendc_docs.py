#!/usr/bin/env python3
"""Sync official Huawei Ascend / CANN docs, CANNBot skills, and operator libraries/examples.

Groups:
  --group docs  -> knowledge/ascendc_8.3rc1/raw_docs/
      Official guides, best practices, tool docs, and CANNBot/Ascend Agent skills
      (asc-devkit-docs, cannbot, cannbot-skills, asc-tools, oam-tools,
       ascendc-api-adv, catlass, agent-skills).
  --group ops   -> knowledge/ascendc_8.3rc1/raw_examples/
      Official Ascend C operator libraries and full examples
      (ops-nn, ops-math, ops-transformer, ops-cv, cann-samples, asc-devkit-examples).
  --group all   -> both docs and ops.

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
DEFAULT_RAW_DOCS_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_docs"
DEFAULT_RAW_EXAMPLES_DIR = REPO_ROOT / "knowledge" / "ascendc_8.3rc1" / "raw_examples"

DOC_EXTS = {".md", ".markdown", ".rst", ".txt"}
CODE_AND_DOC_EXTS = DOC_EXTS | {".h", ".hpp", ".cpp", ".cc", ".c", ".cmake", ".json"}
KEEP_FILENAMES = {"cmakelists.txt"}

OFFICIAL_SOURCES: dict[str, dict] = {
    # --- Group: docs (raw_docs/) ---
    "asc-devkit-docs": {
        "group": "docs",
        "url": "https://gitcode.com/cann/asc-devkit.git",
        "sparse_paths": ["README.md", "docs", "examples/01_simd_cpp_api/00_introduction", "examples/01_simd_cpp_api/05_best_practices"],
        "mode": "docs_only",
        "description": "Official Ascend C devkit docs & vector/matrix/fusion best-practice + debug READMEs",
    },
    "cannbot": {
        "group": "docs",
        "url": "https://gitcode.com/cann/cannbot.git",
        "sparse_paths": ["README.md", "plugins-official"],
        "mode": "docs_only",
        "description": "Official CANNBot Ascend C operator dev & perf-optimize agent plugins",
    },
    "cannbot-skills": {
        "group": "docs",
        "url": "https://gitcode.com/cann/cannbot-skills.git",
        "sparse_paths": ["README.md", "ops"],
        "mode": "docs_only",
        "description": "Official CANNBot operator skills (including ascendc-cross-gen-migration)",
    },
    "asc-tools": {
        "group": "docs",
        "url": "https://gitcode.com/cann/asc-tools.git",
        "sparse_paths": ["README.md", "docs"],
        "mode": "docs_only",
        "description": "Official Ascend operator debug & profiling tools docs",
    },
    "oam-tools": {
        "group": "docs",
        "url": "https://gitcode.com/cann/oam-tools.git",
        "sparse_paths": ["README.md", "docs"],
        "mode": "docs_only",
        "description": "Official Ascend fault-diagnosis (OAM) tools docs",
    },
    "ascendc-api-adv": {
        "group": "docs",
        "url": "https://gitee.com/ascend/ascendc-api-adv.git",
        "sparse_paths": ["README.md", "docs"],
        "mode": "docs_only",
        "description": "Official Ascend C high-level API docs (Matmul, Softmax, Quant, Norm, Activation)",
    },
    "catlass": {
        "group": "docs",
        "url": "https://gitee.com/ascend/CATLASS.git",
        "sparse_paths": ["README.md", "docs"],
        "mode": "docs_only",
        "description": "Official CATLASS matrix & FlashAttention template architecture docs",
    },
    "agent-skills": {
        "group": "docs",
        "url": "https://github.com/Ascend/agent-skills.git",
        "sparse_paths": ["README.md", "skills"],
        "skill_prefixes": ("ascendc", "catlass", "cann", "npu", "prof", "debug", "sanitizer", "ms"),
        "mode": "docs_only",
        "description": "Official Ascend Agent Skills docs (ascendc-*, catlass-*, profiling/debug)",
    },
    # --- Group: ops (raw_examples/) ---
    "asc-devkit-examples": {
        "group": "ops",
        "url": "https://gitcode.com/cann/asc-devkit.git",
        "sparse_paths": ["examples"],
        "mode": "code_and_docs",
        "description": "Official Ascend C examples (vector, matrix, fusion, best practices)",
    },
    "cann-samples": {
        "group": "ops",
        "url": "https://gitcode.com/cann/cann-samples.git",
        "sparse_paths": ["README.md", "operator"],
        "mode": "code_and_docs",
        "description": "Official CANN operator samples",
    },
    "ops-nn": {
        "group": "ops",
        "url": "https://gitcode.com/cann/ops-nn.git",
        "sparse_paths": [],
        "mode": "code_and_docs",
        "description": "Official CANN neural-network Ascend C operator library",
    },
    "ops-math": {
        "group": "ops",
        "url": "https://gitcode.com/cann/ops-math.git",
        "sparse_paths": [],
        "mode": "code_and_docs",
        "description": "Official CANN math/matmul Ascend C operator library",
    },
    "ops-transformer": {
        "group": "ops",
        "url": "https://gitcode.com/cann/ops-transformer.git",
        "sparse_paths": [],
        "mode": "code_and_docs",
        "description": "Official CANN Transformer/Attention/MoE Ascend C operator library",
    },
    "ops-cv": {
        "group": "ops",
        "url": "https://gitcode.com/cann/ops-cv.git",
        "sparse_paths": [],
        "mode": "code_and_docs",
        "description": "Official CANN CV/interpolation/box Ascend C operator library",
    },
}


def prune_files(
    target_dir: Path,
    mode: str = "docs_only",
    skill_prefixes: tuple[str, ...] = (),
    max_file_bytes: int = 512 * 1024,
) -> dict:
    """Clean .git and unwanted files according to mode ('docs_only' or 'code_and_docs')."""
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

    allowed_exts = DOC_EXTS if mode == "docs_only" else CODE_AND_DOC_EXTS
    for path in list(target_dir.rglob("*")):
        if not path.is_file():
            continue
        ext_ok = path.suffix.lower() in allowed_exts or path.name.lower() in KEEP_FILENAMES
        size_ok = True
        try:
            size_ok = path.stat().st_size <= max_file_bytes
        except OSError:
            size_ok = False
        if not (ext_ok and size_ok):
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

    return {"kept_files": kept_files, "removed_files": removed_files}


def prune_non_doc_files(target_dir: Path, skill_prefixes: tuple[str, ...] = ()) -> dict:
    """Backward-compatible helper for docs-only pruning."""
    res = prune_files(target_dir, mode="docs_only", skill_prefixes=skill_prefixes)
    return {"kept_docs": res["kept_files"], "removed_non_docs": res["removed_files"]}


def sync_one_source(
    name: str,
    spec: dict,
    dest_root: Path,
    ref: str = "",
    url_override: str = "",
    timeout: int = 300,
    dry_run: bool = False,
) -> dict:
    url = url_override or spec["url"]
    sparse_paths = list(spec.get("sparse_paths") or [])
    mode = str(spec.get("mode") or "docs_only")
    target = dest_root / name
    if dry_run:
        return {
            "source": name,
            "group": spec.get("group"),
            "mode": mode,
            "status": "dry_run",
            "url": url,
            "ref": ref or "default",
            "sparse_paths": sparse_paths or ["<full-repo>"],
            "target": str(target),
        }

    staging = dest_root / f".{name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    dest_root.mkdir(parents=True, exist_ok=True)

    clone_cmd = ["git", "clone", "--depth", "1"]
    if sparse_paths:
        clone_cmd += ["--filter=blob:none", "--sparse"]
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
                "group": spec.get("group"),
                "status": "failed",
                "url": url,
                "error": (p1.stderr or p1.stdout)[-400:].strip(),
            }
        if sparse_paths:
            p2 = subprocess.run(
                ["git", "sparse-checkout", "set", "--no-cone", *sparse_paths],
                cwd=str(staging),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if p2.returncode != 0:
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
        prune_stats = prune_files(staging, mode=mode, skill_prefixes=tuple(spec.get("skill_prefixes") or ()))
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
        return {
            "source": name,
            "group": spec.get("group"),
            "mode": mode,
            "status": "ok",
            "url": url,
            "ref": ref or "default",
            "target": str(target),
            **prune_stats,
        }
    except subprocess.TimeoutExpired:
        shutil.rmtree(staging, ignore_errors=True)
        return {"source": name, "group": spec.get("group"), "status": "timeout", "url": url, "error": f"git sync timed out after {timeout}s"}
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(staging, ignore_errors=True)
        return {"source": name, "group": spec.get("group"), "status": "failed", "url": url, "error": f"{type(exc).__name__}: {exc}"}


def select_sources(group: str, explicit_sources: str) -> list[str]:
    if explicit_sources:
        return [s.strip() for s in explicit_sources.split(",") if s.strip()]
    if group == "all":
        return list(OFFICIAL_SOURCES.keys())
    return [name for name, spec in OFFICIAL_SOURCES.items() if spec.get("group") == group]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DOCS_DIR), help="destination for group=docs")
    parser.add_argument("--examples-dir", default=str(DEFAULT_RAW_EXAMPLES_DIR), help="destination for group=ops")
    parser.add_argument("--group", choices=["docs", "ops", "all"], default="all", help="which source group to sync (default: all)")
    parser.add_argument("--sources", default="", help="comma-separated explicit source names (overrides --group)")
    parser.add_argument("--api-adv-ref", default="", help="optional git tag/branch for ascendc-api-adv")
    parser.add_argument("--catlass-ref", default="", help="optional git tag/branch for CATLASS")
    parser.add_argument("--skills-ref", default="", help="optional git tag/branch for Ascend/agent-skills")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--skip-build", action="store_true", help="do not rebuild kb.sqlite after syncing")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw_docs_dir = Path(args.raw_dir).expanduser().resolve()
    raw_examples_dir = Path(args.examples_dir).expanduser().resolve()
    refs = {
        "ascendc-api-adv": args.api_adv_ref,
        "catlass": args.catlass_ref,
        "agent-skills": args.skills_ref,
    }
    wanted = select_sources(args.group, args.sources)
    results = []
    for name in wanted:
        spec = OFFICIAL_SOURCES.get(name)
        if not spec:
            results.append({"source": name, "status": "unknown_source"})
            continue
        dest_root = raw_examples_dir if spec.get("group") == "ops" else raw_docs_dir
        results.append(sync_one_source(name, spec, dest_root, ref=refs.get(name, ""), timeout=args.timeout, dry_run=args.dry_run))

    build_result = None
    if not args.dry_run and not args.skip_build:
        proc = subprocess.run(
            [
                sys.executable, str(HERE / "build_ascendc_kb.py"),
                "--raw-docs-dir", str(raw_docs_dir),
                "--raw-examples-dir", str(raw_examples_dir),
            ],
            capture_output=True,
            text=True,
        )
        try:
            build_result = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {"rc": proc.returncode}
        except json.JSONDecodeError:
            build_result = {"rc": proc.returncode, "output": (proc.stdout + "\n" + proc.stderr)[-400:]}

    payload = {
        "raw_docs_dir": str(raw_docs_dir),
        "raw_examples_dir": str(raw_examples_dir),
        "sources": results,
        "kb_build": build_result,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    ok_any = any(r.get("status") in ("ok", "dry_run") for r in results)
    return 0 if ok_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
