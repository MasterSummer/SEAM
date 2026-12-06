#!/usr/bin/env python3
"""Build a KernelBench solution directly with AscendCBuilder (no official eval)."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from npu_kernelbench.builder.ascendc_builder import AscendCBuilder
from npu_kernelbench.data.definition import Definition
from npu_kernelbench.data.solution import Solution


def main() -> int:
    task = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    solution_path = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 and sys.argv[3] else task / "solution.json"
    compile_timeout = 600
    if len(sys.argv) > 4 and sys.argv[4]:
        try:
            compile_timeout = max(30, int(sys.argv[4]))
        except ValueError:
            pass
    else:
        raw_ct = os.environ.get("SEAM_COMPILE_TIMEOUT", "").strip()
        if raw_ct:
            try:
                compile_timeout = max(30, int(raw_ct))
            except ValueError:
                pass
    solution = Solution.model_validate(json.loads(solution_path.read_text()))
    definition = Definition.model_validate(json.loads((task / "definition.json").read_text()))
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy2(solution_path, work / "solution.json")
    sources_dir = work / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    for entry in solution.sources:
        dst = sources_dir / entry.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(entry.content)
    AscendCBuilder().build(definition, solution, work_dir=str(work), compile_timeout=compile_timeout)
    print(json.dumps({
        "status": "success",
        "work": str(work),
        "solution": str(solution_path),
        "kernel": str(work / "kernel.so"),
        "sources": str(work / "sources"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
