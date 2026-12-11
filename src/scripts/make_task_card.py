#!/usr/bin/env python3
"""Generate a task card from definition.json + workload.jsonl.

The card is intentionally built without any solution/answer.  It makes the
task contract explicit: semantics, input/output descriptions, a per-case
shape/dtype/attr table, and a grouped shape matrix.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any

GE_DTYPE = {
    "float32": "ge::DT_FLOAT", "float16": "ge::DT_FLOAT16", "bfloat16": "ge::DT_BF16",
    "int64": "ge::DT_INT64", "int32": "ge::DT_INT32", "int16": "ge::DT_INT16",
    "int8": "ge::DT_INT8", "uint8": "ge::DT_UINT8", "bool": "ge::DT_BOOL",
}
SIZE_BYTES = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint8": 1, "bool": 1,
}


def load_workloads(task: Path) -> list[dict]:
    result = []
    for line in (task / "workload.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            result.append(json.loads(line))
    return result


def _resolve_symbolic_shape(raw_shape: list, axes: dict) -> list[int] | None:
    resolved: list[int] = []
    for dim in raw_shape:
        if isinstance(dim, int) and not isinstance(dim, bool):
            resolved.append(dim)
        elif isinstance(dim, str):
            val = axes.get(dim)
            if isinstance(val, int) and not isinstance(val, bool):
                resolved.append(val)
            else:
                return None
        else:
            return None
    return resolved


def tensor_specs(workload: dict, definition: dict | None = None) -> list[tuple[str, list[int], str]]:
    result = []
    inputs = workload.get("inputs") or {}
    axes = workload.get("axes") if isinstance(workload.get("axes"), dict) else {}
    def_inputs = (definition.get("inputs") or {}) if isinstance(definition, dict) else {}
    seen_names: set[str] = set()
    for name, spec in inputs.items():
        if not isinstance(spec, dict):
            continue
        shape = spec.get("shape")
        dtype = spec.get("dtype", "")
        if not isinstance(shape, list) and name in def_inputs and isinstance(def_inputs[name], dict):
            raw_def_shape = def_inputs[name].get("shape")
            if isinstance(raw_def_shape, list):
                shape = _resolve_symbolic_shape(raw_def_shape, axes)
            if not dtype:
                dtype = str(def_inputs[name].get("dtype") or "")
        if isinstance(shape, list) and dtype:
            try:
                result.append((name, [int(dim) for dim in shape], str(dtype)))
                seen_names.add(name)
            except (TypeError, ValueError):
                pass
    # Also resolve definition inputs that are defined purely via axes (omitted from workload['inputs'])
    if axes and def_inputs:
        for name, dspec in def_inputs.items():
            if name in seen_names or not isinstance(dspec, dict):
                continue
            raw_def_shape = dspec.get("shape")
            dtype = str(dspec.get("dtype") or "")
            if isinstance(raw_def_shape, list) and dtype:
                resolved = _resolve_symbolic_shape(raw_def_shape, axes)
                if resolved is not None:
                    result.append((name, resolved, dtype))
    return result


def attrs(workload: dict) -> dict[str, Any]:
    result = {}
    for name, spec in (workload.get("inputs") or {}).items():
        if isinstance(spec, dict) and spec.get("type") == "scalar":
            result[name] = spec.get("value")
    return result


def classify(workload: dict, definition: dict | None = None) -> dict:
    specs = tensor_specs(workload, definition=definition)
    ranks = sorted({len(shape) for _, shape, _ in specs})
    dtypes = sorted({dtype for _, _, dtype in specs})
    tail = False
    empty = False
    non_last = False
    max_numel = 0
    for _, shape, dtype in specs:
        if any(dim == 0 for dim in shape):
            empty = True
        if len(shape) >= 2 and any(dim > 1 for dim in shape[:-1]):
            non_last = True
        if shape:
            width = SIZE_BYTES.get(dtype, 4)
            if int(shape[-1]) * width % 32 != 0:
                tail = True
        numel = 1
        for dim in shape:
            numel *= dim
        max_numel = max(max_numel, numel)
    if max_numel == 0 and isinstance(workload.get("axes"), dict):
        prod = 1
        found = False
        for v in workload["axes"].values():
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                if v == 0:
                    empty = True
                prod *= v
                found = True
        if found:
            max_numel = prod
    return {
        "shapes": specs,
        "dtypes": dtypes,
        "ranks": ranks,
        "attrs": attrs(workload),
        "tail": tail,
        "empty": empty,
        "non_last": non_last,
        "max_numel": max_numel,
    }


def _split_op_tokens(op_name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", op_name or "")
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    spaced = re.sub(r"[_\-]+", " ", spaced)
    return [tok for tok in spaced.split() if tok]


def _load_query_kb():
    qpath = Path(__file__).resolve().with_name("query_kb.py")
    if not qpath.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_seam_query_kb", qpath)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_reference_files(definition: dict, output: Path, fallback_name: str = "") -> dict[str, str]:
    """Unfold definition['reference'] and optional definition['custom_inputs'] into readable .py files."""
    output.mkdir(parents=True, exist_ok=True)
    name = str(definition.get("name") or fallback_name or "Operator")
    inputs = definition.get("inputs") or {}
    outputs = definition.get("outputs") or {}
    written: dict[str, str] = {}
    ref_code = str(definition.get("reference") or "").strip()
    if ref_code:
        ref_header = [
            f"# Reference specification for {name} (unfolded from definition.json — READ-ONLY spec; do NOT invoke as candidate)",
            f"# Inputs : {', '.join(inputs.keys())}",
            f"# Outputs: {', '.join(outputs.keys())}",
            "",
        ]
        ref_path = output / "reference.py"
        ref_path.write_text("\n".join(ref_header) + ref_code + "\n", encoding="utf-8")
        written["reference_py"] = str(ref_path)
    custom_inputs_code = str(definition.get("custom_inputs") or "").strip()
    if custom_inputs_code:
        ci_path = output / "custom_inputs.py"
        ci_path.write_text(
            f"# Custom input generator for {name} (unfolded from definition.json — READ-ONLY)\n\n"
            + custom_inputs_code
            + "\n",
            encoding="utf-8",
        )
        written["custom_inputs_py"] = str(ci_path)
    return written


def build_kb_context(
    op_name: str,
    boundary_profile: dict,
    output: Path,
    db_path: Path | None = None,
    reference_code: str = "",
) -> dict:
    """Preload task-specific CANN 8.3.RC1 KB context (cards + manifest + matched examples & docs)."""
    repo_root = Path(__file__).resolve().parents[2]
    kb_root = repo_root / "knowledge" / "ascendc_8.3rc1"
    cards_dir = kb_root / "cards"
    query_script = Path(__file__).resolve().with_name("query_kb.py")
    lowered = (op_name or "").lower()
    ref_lower = (reference_code or "").lower()

    has_tail_any = bool(boundary_profile.get("has_tail"))
    has_non_last_any = bool(boundary_profile.get("has_non_last"))
    int32_risk = bool(boundary_profile.get("int32_risk"))
    ub_row_risk = bool(boundary_profile.get("ub_row_risk"))

    # 1. Select relevant T0/T1 distilled cards
    relevant_cards: list[tuple[str, Path]] = [
        ("Registration & Tiling", cards_dir / "03_tiling_and_registration.md"),
    ]
    if has_tail_any or has_non_last_any:
        relevant_cards.append(("32B Alignment, DataCopyPad & Non-last Dim", cards_dir / "02_datacopy_tail_alignment.md"))
    if int32_risk or ub_row_risk:
        relevant_cards.append(("910B UB Budget, int64 Addressing & Workspace", cards_dir / "01_hardware_910b_specs.md"))
    uses_matmul = (
        any(tok in lowered for tok in ("matmul", "gemm", "linear", "attn", "attention", "ffn", "mamba", "conv", "gmm", "moe", "sla", "kda", "delta", "flux"))
        or bool(re.search(r"\b(?:matmul|bmm|mm|addmm|einsum|linear)\b| @ ", ref_lower))
    )
    if uses_matmul:
        relevant_cards.append(("Matmul API, HF32 vs FP32 & Split-K", cards_dir / "05_matmul_hf32_fp32_splitk.md"))
        relevant_cards.append(("Sync, EventID & Mix-Core (AIC+AIV)", cards_dir / "04_sync_and_mix_core.md"))
    relevant_cards.append(("General Numerics & Edge Patterns", cards_dir / "07_general_coding_patterns.md"))
    relevant_cards.append(("Error Codes (507014/507015/507033/507034/507035) & mssanitizer", cards_dir / "06_error_codes_and_sanitizer.md"))

    # 2. Pre-query local kb.sqlite (examples + official docs)
    resolved_db = db_path or Path(os.environ.get("SEAM_ASCENDC_KB", str(kb_root / "index" / "kb.sqlite"))).expanduser()
    manifest_path = resolved_db.parent / "manifest.json"
    manifest: dict = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}

    candidate_examples: list[dict] = []
    matched_docs: list[dict] = []
    tokens = _split_op_tokens(op_name)
    snake_name = "_".join(t.lower() for t in tokens) if tokens else lowered
    spaced_name = " ".join(tokens) if tokens else op_name

    # Prioritize standalone minimal examples (cann-samples / asc-devkit) ahead of heavy production repos
    def _repo_rank(item: dict) -> int:
        repo = str(item.get("repo") or "").lower()
        if "cann-samples" in repo or "samples" in repo:
            return 0
        if "asc-devkit" in repo or "devkit" in repo:
            return 1
        return 2

    qmod = _load_query_kb()
    if qmod is not None and resolved_db.is_file():
        seen_ex: set[str] = set()
        raw_queries = [op_name, snake_name, spaced_name]
        # Also try meaningful suffix/core tokens (e.g. BatchMatmul -> matmul, MoeFinalizeRouting -> moe_finalize)
        if len(tokens) >= 2:
            raw_queries.append("_".join(t.lower() for t in tokens[:2]))
            raw_queries.append(tokens[-1].lower())
        if uses_matmul:
            raw_queries.append("matmul")
        ex_queries: list[str] = []
        seen_q: set[str] = set()
        for rq in raw_queries:
            key_q = (rq or "").strip().lower()
            if key_q and key_q not in seen_q:
                seen_q.add(key_q)
                ex_queries.append(rq.strip())
        # Gather a broad candidate pool BEFORE repo-ranking so standalone samples are never truncated away
        for q in ex_queries:
            if len(candidate_examples) >= 24:
                break
            try:
                res = qmod.query_example(resolved_db, q, limit=10)
            except Exception:  # noqa: BLE001
                continue
            for item in res.get("results") or []:
                ap = str(item.get("abs_path") or "")
                if ap and ap not in seen_ex:
                    seen_ex.add(ap)
                    candidate_examples.append(item)
                    if len(candidate_examples) >= 24:
                        break
        # If production repos filled the pool before reaching broader standalone queries, query standalone repos directly
        if not any(_repo_rank(ex) < 2 for ex in candidate_examples):
            fallback_terms = []
            if len(tokens) >= 2:
                fallback_terms.append(tokens[-1].lower())
            if uses_matmul and "matmul" not in fallback_terms:
                fallback_terms.append("matmul")
            for term in fallback_terms:
                for repo_name in ("cann-samples", "asc-devkit"):
                    try:
                        res = qmod.query_example(resolved_db, term, repo=repo_name, limit=4)
                    except Exception:  # noqa: BLE001
                        continue
                    for item in res.get("results") or []:
                        ap = str(item.get("abs_path") or "")
                        if ap and ap not in seen_ex:
                            seen_ex.add(ap)
                            candidate_examples.append(item)
        try:
            doc_res = qmod.query_search(resolved_db, f"{spaced_name} Ascend C", kind="docs", limit=4)
            matched_docs = list(doc_res.get("docs") or [])[:4]
        except Exception:  # noqa: BLE001
            matched_docs = []

    standalone = [ex for ex in candidate_examples if _repo_rank(ex) < 2]
    standalone.sort(key=_repo_rank)
    prod = [ex for ex in candidate_examples if _repo_rank(ex) >= 2]
    # Show standalone minimal samples first (up to 3), then production repo logic references (up to 3),
    # and fill any remaining slots up to 6.
    matched_examples: list[dict] = standalone[:3] + prod[:3]
    if len(matched_examples) < 6:
        used = {str(ex.get("abs_path") or "") for ex in matched_examples}
        for ex in standalone[3:] + prod[3:]:
            ap = str(ex.get("abs_path") or "")
            if ap not in used:
                matched_examples.append(ex)
                used.add(ap)
                if len(matched_examples) >= 6:
                    break
    matched_examples.sort(key=_repo_rank)

    # 3. Render task_card/kb_context.md (hierarchy: cards -> manifest -> preloaded examples/docs -> query_kb CLI)
    ctx: list[str] = [
        f"# Preloaded Ascend C 8.3.RC1 KB Context ({op_name})",
        "",
        "Lookup hierarchy: **T0/T1 cards -> manifest -> `query_kb.py` -> official raw_docs / raw_examples**.",
        "",
        "## 1. Relevant T0/T1 Reference Cards (read before coding)",
        "",
    ]
    for label, cpath in relevant_cards:
        ctx.append(f"- {label}: `{cpath}`")

    ctx += ["", "## 2. Local KB Index Status (manifest)", ""]
    if resolved_db.is_file():
        ctx.append(
            f"- db: `{resolved_db}` | CANN: `{manifest.get('cann_version', 'unknown')}` | "
            f"headers: `{manifest.get('header_files', '?')}` (`{manifest.get('symbol_count', '?')}` symbols) | "
            f"docs: `{manifest.get('doc_chunk_count', '?')}` chunks (`{manifest.get('raw_doc_files', '?')}` raw files) | "
            f"examples: `{manifest.get('example_file_count', '?')}` files"
        )
    else:
        ctx.append(f"- db not built yet (`{resolved_db}`); use the cards above or build via `build_ascendc_kb.py`.")

    ctx += [
        "",
        "## 3. Preloaded Official Operator Library & Example Matches",
        "",
        "> **Usage rule**: Prefer `cann-samples` / `asc-devkit` standalone minimal skeletons for CANN 8.3 API wiring. "
        "For heavy production repos (`ops-math` / `ops-nn` / `ops-transformer` / `ops-cv`), study ONLY math/edge-case logic — "
        "**NEVER** copy repo-internal headers (e.g. `lib/matmul/matmul_intf.h`) or complex `mix_aic` double-buffer frameworks.",
        "",
    ]
    if matched_examples:
        for ex in matched_examples:
            apis = f" | APIs: `{ex['api_calls']}`" if ex.get("api_calls") else ""
            repo_tag = str(ex.get("repo") or "")
            note = " (standalone sample)" if _repo_rank(ex) < 2 else " (production repo — logic ref only)"
            ctx.append(f"- **[{repo_tag}] `{ex.get('op_name')}` ({ex.get('role')}){note}** -> `{ex.get('abs_path')}`{apis}")
    else:
        ctx.append(
            f"- No direct operator-name hit for `{op_name}` in `examples` table. "
            f"Run `python3 {query_script} example \"<related_op_or_api>\"` before coding."
        )

    if matched_docs:
        ctx += ["", "## 4. Preloaded Official Docs & Card Hits", ""]
        for d in matched_docs:
            loc = d.get("abs_path") or d.get("source_path") or ""
            snippet = " ".join(str(d.get("body") or "").split())[:220]
            ctx.append(f"- **[{d.get('tier')}] {d.get('title')} > {d.get('section')}** (`{loc}:{d.get('line_no')}`): {snippet}")

    ctx += [
        "",
        "## 5. Required `query_kb.py` Commands (log queries + key findings in `research.md`)",
        "",
        "```bash",
        f"python3 {query_script} example \"{op_name}\" --limit 6",
        f"python3 {query_script} symbol <StructOrAPI>      # verify exact CANN 8.3.RC1 header signature before using or on compile error",
        f"python3 {query_script} error <507015|507014|msg> # run immediately on runtime/timeout/sanitizer failure",
        f"python3 {query_script} search \"{spaced_name}\"   # search cards & official CANN raw docs",
        "```",
        "",
    ]
    output.mkdir(parents=True, exist_ok=True)
    ctx_path = output / "kb_context.md"
    ctx_path.write_text("\n".join(ctx), encoding="utf-8")

    # Keep kb_hints.md synchronized and pointing to kb_context.md for backward compatibility
    hints_lines = [
        f"# Ascend C 8.3.RC1 KB Pointers ({op_name})",
        "",
        f"Read full preloaded context first: `{ctx_path}`",
        "",
        "Use `query_kb.py symbol/error/search/example` (do NOT guess CANN 7.x/8.0 APIs or grep the entire include tree).",
        "",
        "Relevant reference cards:",
        *[f"- {label}: `{cpath}`" for label, cpath in relevant_cards],
    ]
    if matched_examples:
        hints_lines += ["", "Top preloaded official examples:"]
        for ex in matched_examples[:3]:
            hints_lines.append(f"- [{ex.get('repo')}] `{ex.get('op_name')}` ({ex.get('role')}): `{ex.get('abs_path')}`")
    (output / "kb_hints.md").write_text("\n".join(hints_lines) + "\n", encoding="utf-8")
    return {
        "kb_context": str(ctx_path),
        "kb_ready": resolved_db.is_file(),
        "matched_examples": len(matched_examples),
        "matched_docs": len(matched_docs),
    }


def _active_input_names(workload: dict, definition: dict | None = None) -> set[str]:
    """Return input names that are actively provided (non-None) in this workload."""
    active: set[str] = set()
    wl_inputs = workload.get("inputs") or {}
    for k, spec in wl_inputs.items():
        if spec is None:
            continue
        if isinstance(spec, dict):
            stype = str(spec.get("type") or "").lower()
            if stype == "none":
                continue
            if stype == "scalar" and spec.get("value") is None:
                continue
            if "value" in spec and spec.get("value") is None and "shape" not in spec:
                continue
        active.add(str(k))
    # Also include symbolic-axes tensor inputs resolved from definition
    for name, _shape, _dtype in tensor_specs(workload, definition=definition):
        active.add(str(name))
    return active


def make_card(
    task: Path,
    output: Path,
    db_path: Path | None = None,
    no_kb: bool = False,
    no_reference_unfold: bool = False,
) -> dict:
    definition = json.loads((task / "definition.json").read_text(encoding="utf-8"))
    workloads = load_workloads(task)
    output.mkdir(parents=True, exist_ok=True)
    (output / "question" / "op_host").mkdir(parents=True, exist_ok=True)
    (output / "question" / "op_kernel").mkdir(parents=True, exist_ok=True)
    (output / "validation").mkdir(parents=True, exist_ok=True)

    name = definition.get("name", task.name)
    inputs = definition.get("inputs") or {}
    outputs = definition.get("outputs") or {}
    description = definition.get("description") or ""

    lines = [f"# {name}", "", "## Functional Description", "", description.strip(), ""]
    lines += ["## Inputs", "", "| name | description |", "|---|---|"]
    for key, value in inputs.items():
        lines.append(f"| `{key}` | {str((value or {}).get('description', '')).replace('|', '/')} |")
    lines += ["", "## Outputs", "", "| name | description |", "|---|---|"]
    for key, value in outputs.items():
        lines.append(f"| `{key}` | {str((value or {}).get('description', '')).replace('|', '/')} |")
    lines += ["", "## Reference semantics", "", "```python", str(definition.get("reference", "")).strip(), "```", ""]
    lines += [
        "## Case matrix",
        "",
        "See `cases.csv` for every workload (shape/dtype/attr), and",
        "`shape_matrix.csv` for the grouped coverage matrix.",
        "",
        "## Packaging contract",
        "",
        "- `main.py::run` is the Python entry point.",
        "- Host registration and kernel are under `op_host/` and `op_kernel/`.",
        "- `solution.json` must embed all sources and the build spec.",
        "- Do not use the reference implementation as the candidate.",
        "- Shape, dtype, attribute, tail, and empty cases are explicit in `cases.csv`.",
        "",
    ]
    (output / "api_desc.md").write_text("\n".join(lines), encoding="utf-8")

    # Unfold reference & optional custom_inputs into clean, readable Python files so the agent
    # never has to parse escaped single-line JSON strings from definition.json.
    if no_reference_unfold:
        (output / "reference.py").unlink(missing_ok=True)
        (output / "custom_inputs.py").unlink(missing_ok=True)
    else:
        write_reference_files(definition, output, fallback_name=task.name)

    (output / "validation").mkdir(parents=True, exist_ok=True)
    (output / "cases.jsonl").write_text("", encoding="utf-8")
    # Identify inputs whose presence varies across workloads (or marked optional in definition)
    active_per_wl = [_active_input_names(w, definition=definition) for w in workloads]
    all_seen_inputs: set[str] = set().union(*active_per_wl) if active_per_wl else set()
    varying_inputs: set[str] = set()
    for inp_name, inp_spec in inputs.items():
        if isinstance(inp_spec, dict) and inp_spec.get("optional"):
            varying_inputs.add(str(inp_name))
    if len(active_per_wl) >= 2:
        for inp_name in all_seen_inputs:
            present_cnt = sum(1 for s in active_per_wl if inp_name in s)
            if 0 < present_cnt < len(active_per_wl):
                varying_inputs.add(inp_name)
    optional_keys_sorted = sorted(varying_inputs)

    case_rows = []
    matrix_groups: dict[tuple, list[str]] = {}
    check_rows = []
    for index, workload in enumerate(workloads):
        info = classify(workload, definition=definition)
        uuid = str(workload.get("uuid") or f"case-{index:03d}")
        shapes = "; ".join(f"{name}:{shape}" for name, shape, _ in info["shapes"])
        dtypes = ",".join(info["dtypes"])
        attrs_text = json.dumps(info["attrs"], ensure_ascii=False, sort_keys=True)
        opt_present = ",".join(k for k in optional_keys_sorted if k in active_per_wl[index])
        tolerance = workload.get("tolerance") or {}
        case_rows.append({
            "case_id": index,
            "uuid": uuid,
            "shapes": shapes,
            "dtypes": dtypes,
            "attrs": attrs_text,
            "optional_present": opt_present,
            "ranks": ",".join(map(str, info["ranks"])),
            "tail": int(info["tail"]),
            "empty": int(info["empty"]),
            "non_last": int(info["non_last"]),
            "max_numel": info["max_numel"],
            "atol": tolerance.get("max_atol"),
            "rtol": tolerance.get("max_rtol"),
            "required_ratio": tolerance.get("required_matched_ratio"),
            "max_error_cap": tolerance.get("max_error_cap"),
        })
        check_rows.append({"case_id": index, "uuid": uuid, "tolerance": tolerance})
        key = (dtypes, tuple(info["ranks"]), info["tail"], info["empty"], info["non_last"])
        matrix_groups.setdefault(key, []).append(uuid)
        with (output / "cases.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"case_id": index, **workload}, ensure_ascii=False) + "\n")

    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(case_rows[0]) if case_rows else ["case_id"])
        writer.writeheader()
        writer.writerows(case_rows)

    (output / "validation" / "cases.csv").write_text(
        (output / "cases.csv").read_text(encoding="utf-8"), encoding="utf-8")
    (output / "validation" / "cases.jsonl").write_text(
        (output / "cases.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (output / "validation" / "checks.json").write_text(
        json.dumps({"cases": check_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "validation" / "README.md").write_text(
        "# Validation contract\n\n"
        "`cases.csv` is the shape/dtype/attr/tolerance matrix; `checks.json` keeps the\n"
        "per-case tolerance. Task-specific custom checks belong here, not in a global evaluator.\n\n"
        "`prepare_inputs.py` may define `prepare(workload, device, seed)` returning a list\n"
        "of tensors in definition input order. Return None to use the official generator.\n",
        encoding="utf-8")
    (output / "validation" / "prepare_inputs.py").write_text(
        "def prepare(workload, device=\"npu:0\", seed=200):\n"
        "    \"\"\"Return a list of inputs in definition order, or None to use the official generator.\"\"\"\n"
        "    return None\n",
        encoding="utf-8")
    with (output / "shape_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dtypes", "ranks", "tail", "empty", "non_last", "cases", "count"])
        for (dtypes, ranks, tail, empty, non_last), uuids in sorted(matrix_groups.items()):
            writer.writerow([dtypes, ",".join(map(str, ranks)), int(tail), int(empty), int(non_last),
                             ";".join(uuids), len(uuids)])

    # Boundary profile: summarize actual boundary traits present in this task.
    all_ranks = sorted({r for row in case_rows for r in str(row.get("ranks") or "").split(",") if r})
    all_case_dtypes = sorted({d for row in case_rows for d in str(row.get("dtypes") or "").split(",") if d})
    max_numel_overall = max((int(row.get("max_numel") or 0) for row in case_rows), default=0)
    max_last_dim_bytes = 0
    scalar_values: dict[str, list[Any]] = {}
    for workload in workloads:
        for _, shape, dtype in tensor_specs(workload, definition=definition):
            if shape:
                max_last_dim_bytes = max(max_last_dim_bytes, int(shape[-1]) * SIZE_BYTES.get(dtype, 4))
        for k, v in attrs(workload).items():
            vals = scalar_values.setdefault(k, [])
            if v not in vals:
                vals.append(v)
    optional_combos = sorted({str(row.get("optional_present") or "") for row in case_rows}) if optional_keys_sorted else []
    has_tail_any = any(int(row.get("tail") or 0) == 1 for row in case_rows)
    has_empty_any = any(int(row.get("empty") or 0) == 1 for row in case_rows)
    has_non_last_any = any(int(row.get("non_last") or 0) == 1 for row in case_rows)
    int32_risk = max_numel_overall >= (1 << 28) or (max_numel_overall * 4) >= (1 << 30)
    ub_row_risk = max_last_dim_bytes > 32768
    boundary_profile = {
        "num_cases": len(case_rows),
        "dtypes": all_case_dtypes,
        "ranks": [int(r) for r in all_ranks],
        "has_tail": has_tail_any,
        "has_empty": has_empty_any,
        "has_non_last": has_non_last_any,
        "max_numel": max_numel_overall,
        "max_last_dim_bytes": max_last_dim_bytes,
        "int32_risk": int32_risk,
        "ub_row_risk": ub_row_risk,
        "scalar_values": scalar_values,
        "optional_inputs": optional_keys_sorted,
        "optional_combos": optional_combos,
    }
    (output / "boundary_profile.json").write_text(
        json.dumps(boundary_profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Implementation checklist + required local cases (no answer).
    op_name = name
    lowered = op_name.lower()
    checks = [
        "Output shape and dtype exactly match the reference.",
        "Every reduction axis is specified explicitly (dim/axis/keepdim).",
        "Scratch/UB buffer sizes are checked against the largest tile.",
        "dtype cast/round mode matches the reference (especially f32->f16/bf16).",
        "solution.json sources are byte-identical to the workspace sources.",
        "No debug/probe/TODO kernel is submitted as the final solution.",
        "Workspace, blockDim, and UB/queue sizes are checked for the largest case before full.",
        "One tiny and one largest case both ran without RUNTIME_ERROR before full.",
        "At least one tiny, one tail/edge, and one large local case passed.",
    ]
    if has_empty_any:
        checks.append("Empty tensors (dim==0) exist in this task: guard in Host/main without zero-block/zero-tile launch.")
    if has_tail_any:
        checks.append(
            "Non-32B-aligned tail exists in this task: use DataCopyPad with 4 args for GM->UB load "
            "(dstUb, srcGm, DataCopyExtParams, DataCopyPadExtParams) and 3 args ONLY for UB->GM store "
            "(dstGm, srcUb, DataCopyExtParams — NO padParams on store!); mask padding lanes before reduction."
        )
    if has_non_last_any:
        checks.append("Non-last-dim cases exist: treat as (Outer, Axis, Inner) with contiguous innerTile DMA; do not use 1-element-stride DataCopyPad.")
    if int32_risk:
        checks.append(f"Large shape int32 overflow risk (max_numel={max_numel_overall}): use int64_t for numel/offset/stride/workspace before multiplication.")
    if ub_row_risk:
        checks.append(f"Single-row bytes reach {max_last_dim_bytes}B: tile along the long axis (online/multi-pass) instead of assuming one full row fits in UB.")
    if "quant" in lowered:
        checks += [
            "Quantization: scale = max_abs / 127, clamped to >= 1e-10.",
            "Quantization: round is ties-to-even, then clamp to [-128,127].",
        ]
    if any(key in inputs for key in ("index", "indices")):
        checks += [
            "Index semantics: axis/dim, bounds, and duplicate indices are explicit.",
            "Scatter/index-put duplicate behavior is defined (last-wins or accumulate).",
        ]
    if "iou" in lowered or "nms" in lowered:
        checks += ["Zero-area boxes produce the defined result (no accidental 0/0 NaN)."]
    if "cumsum" in lowered:
        checks += ["Accumulation dtype and large-value overflow are explicit."]
    if any((spec or {}).get("type") == "scalar" for spec in inputs.values()):
        checks += ["Scalar attrs are passed as attrs, not tensor inputs."]
    checklist = [
        "# Implementation checklist",
        "",
        "## Detected boundary profile",
        "",
        f"- dtypes: {', '.join(all_case_dtypes) or 'none'}",
        f"- ranks: {', '.join(all_ranks) or 'none'}",
        f"- has_tail (non-32B): {has_tail_any}",
        f"- has_empty (dim==0): {has_empty_any}",
        f"- has_non_last: {has_non_last_any}",
        f"- max_numel: {max_numel_overall} (int32_risk={int32_risk})",
        f"- max_last_dim_bytes: {max_last_dim_bytes} (ub_row_risk={ub_row_risk})",
        "",
        "## Checks",
        "",
    ]
    checklist += [f"- [ ] {item}" for item in checks]
    checklist += ["", "Run `review_solution.py --task <workspace>` before final full.", ""]
    (output / "checklist.md").write_text("\n".join(checklist), encoding="utf-8")

    # Preload task-specific KB context (cards + manifest + matched official examples & docs)
    if no_kb:
        (output / "kb_context.md").unlink(missing_ok=True)
        (output / "kb_hints.md").unlink(missing_ok=True)
    else:
        build_kb_context(
            op_name,
            boundary_profile,
            output,
            db_path=db_path,
            reference_code=str(definition.get("reference") or ""),
        )

    # Required local cases ordered in 4 tiers (smallest-to-largest):
    # Tier 1: tiny; Tier 2: small edge (empty/tail/non_last/dtype/scalar);
    # Tier 3: medium multi-tile; Tier 4: largest.
    required: list[tuple[int, str, str]] = []
    seen_uuids: set[str] = set()
    if case_rows:
        sorted_rows = sorted(case_rows, key=lambda r: int(r.get("max_numel") or 0))

        def add(tier: int, reason: str, row: dict | None) -> None:
            if row and row.get("uuid") and row["uuid"] not in seen_uuids:
                seen_uuids.add(row["uuid"])
                required.append((tier, reason, str(row["uuid"])))

        def pick_first(pred):
            unseen = next((r for r in sorted_rows if pred(r) and str(r.get("uuid") or "") not in seen_uuids), None)
            return unseen if unseen is not None else next((r for r in sorted_rows if pred(r)), None)

        # Tier 1: smallest non-empty case (fallback to overall smallest)
        non_empty_rows = [r for r in sorted_rows if int(r.get("empty") or 0) == 0]
        add(1, "tiny", non_empty_rows[0] if non_empty_rows else sorted_rows[0])

        # Tier 2: smallest representative for each actual boundary trait (prefer distinct UUIDs)
        add(2, "empty", pick_first(lambda r: int(r.get("empty") or 0) == 1))
        add(2, "tail", pick_first(lambda r: int(r.get("tail") or 0) == 1))
        add(2, "non_last", pick_first(lambda r: int(r.get("non_last") or 0) == 1))
        by_dtype: dict[str, dict] = {}
        for row in sorted_rows:
            for dtype in str(row.get("dtypes") or "").split(","):
                if dtype and (dtype not in by_dtype or str(by_dtype[dtype].get("uuid")) in seen_uuids):
                    if str(row.get("uuid")) not in seen_uuids or dtype not in by_dtype:
                        by_dtype[dtype] = row
        for dtype, row in sorted(by_dtype.items()):
            add(2, f"dtype:{dtype}", row)

        # Tier 2 (branch coverage): only add smallest representative for optional-input combos
        # or discrete scalar attr values NOT already covered by earlier Tier 1/2 picks,
        # and avoid stealing the single largest case away from Tier 4.
        branch_added = 0
        largest_uuid = str(sorted_rows[-1].get("uuid") or "") if len(sorted_rows) > 1 else ""
        covered_rows = [r for r in sorted_rows if str(r.get("uuid") or "") in seen_uuids]
        if optional_keys_sorted:
            covered_opt_combos = {str(r.get("optional_present") or "") for r in covered_rows}
            seen_opt_combos = set(covered_opt_combos)
            for row in sorted_rows:
                combo = str(row.get("optional_present") or "")
                if combo not in seen_opt_combos and str(row.get("uuid") or "") != largest_uuid:
                    seen_opt_combos.add(combo)
                    label = f"optional:{combo or 'none'}"
                    before = len(required)
                    add(2, label, row)
                    if len(required) > before:
                        covered_rows.append(row)
                        branch_added += 1
                    if len(seen_opt_combos) >= 6:
                        break
        for k in sorted(scalar_values.keys()):
            vals = scalar_values[k]
            if not (2 <= len(vals) <= 8):
                continue
            # Only cover discrete primitive enum/bool/int/str attributes (skip floats, lists, dicts)
            if any(isinstance(v, (float, list, dict)) for v in vals):
                continue
            covered_vals = {
                json.dumps(json.loads(str(r.get("attrs") or "{}")).get(k), sort_keys=True)
                for r in covered_rows
            }
            for v in vals:
                v_key = json.dumps(v, sort_keys=True)
                if branch_added >= 12 or v_key in covered_vals:
                    continue
                target_row = next(
                    (
                        r for r in sorted_rows
                        if json.loads(str(r.get("attrs") or "{}")).get(k) == v
                        and str(r.get("uuid") or "") not in seen_uuids
                        and str(r.get("uuid") or "") != largest_uuid
                    ),
                    None,
                )
                if target_row is None:
                    continue
                before = len(required)
                add(2, f"attr:{k}={v}", target_row)
                if len(required) > before:
                    covered_rows.append(target_row)
                    covered_vals.add(v_key)
                    branch_added += 1

        # Tier 3: median-sized case for multi-tile / multi-core check
        if len(sorted_rows) >= 3:
            add(3, "medium", sorted_rows[len(sorted_rows) // 2])

        # Tier 4: largest overall + largest per additional dtype when large (catches per-dtype int32/UB issues)
        add(4, "largest", sorted_rows[-1])
        largest_by_dtype: dict[str, dict] = {}
        for row in sorted_rows:
            for dtype in str(row.get("dtypes") or "").split(","):
                if dtype:
                    largest_by_dtype[dtype] = row
        extra_large = 0
        for dtype, row in sorted(largest_by_dtype.items()):
            if int(row.get("max_numel") or 0) >= 65536 and str(row.get("uuid") or "") not in seen_uuids:
                add(4, f"largest:{dtype}", row)
                extra_large += 1
                if extra_large >= 3:
                    break

    with (output / "required_cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reason", "uuid", "tier"])
        for tier, reason, uuid in required:
            writer.writerow([reason, uuid, tier])

    rules = [
        "# Edge-case policy",
        "",
        "- GroupNorm: require C % num_groups == 0; otherwise mark the workload invalid.",
        "- IOU: zero-area boxes give 0/0; define the result or mark the workload invalid.",
        "- IndexPut: duplicate indices with accumulate=False are undefined; use unique indices or accumulate=True.",
        "- Scatter: duplicate indices are undefined; do not chase an unspecified overwrite order.",
        "- Large shapes: use int64 for numel/offset/stride; size workspace and tile from the largest case.",
    ]
    (output / "invalid_rules.md").write_text("\n".join(rules) + "\n", encoding="utf-8")

    # Engineering skeletons only: no algorithm, no answer.
    input_names = list(inputs)
    output_names = list(outputs)
    scalar_names = set()
    if workloads:
        for name in input_names:
            specs = [(workload.get("inputs") or {}).get(name) or {} for workload in workloads]
            if specs and all(spec.get("type") == "scalar" for spec in specs):
                scalar_names.add(name)
    tensor_inputs = [name for name in input_names if name not in scalar_names]
    all_dtypes = []
    for workload in workloads:
        for name in tensor_inputs:
            spec = (workload.get("inputs") or {}).get(name) or {}
            dtype = spec.get("dtype")
            if dtype and dtype not in all_dtypes:
                all_dtypes.append(dtype)
    ge_dtypes = [GE_DTYPE.get(dtype, "ge::DT_FLOAT16") for dtype in all_dtypes] or ["ge::DT_FLOAT16"]
    class_name = op_name[:1].upper() + op_name[1:]
    host = [
        '#include "register/op_def_registry.h"',
        '#include "tiling/platform/platform_ascendc.h"',
        '',
        '// SKELETON: fill tiling data and launch parameters; no algorithm here.',
        'namespace optiling {',
        'static ge::graphStatus TilingFunc(gert::TilingContext *context) {',
        '    context->SetBlockDim(platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv());',
        '    return ge::GRAPH_SUCCESS;',
        '}',
        '}  // namespace optiling',
        '',
        'namespace ops {',
        f'class {class_name} : public OpDef {{',
        'public:',
        f'    explicit {class_name}(const char *name) : OpDef(name) {{',
    ]
    for input_name in tensor_inputs:
        host += [f'        this->Input("{input_name}")',
                 '            .ParamType(REQUIRED)',
                 f'            .DataType({{{", ".join(ge_dtypes)}}})',
                 '            .Format({ge::FORMAT_ND});']
    for output_name in output_names:
        host += [f'        this->Output("{output_name}")',
                 '            .ParamType(REQUIRED)',
                 f'            .DataType({{{", ".join(ge_dtypes)}}})',
                 '            .Format({ge::FORMAT_ND});']
    for scalar_name in sorted(scalar_names):
        host += [f'        this->Attr("{scalar_name}").AttrType(OPTIONAL).Int(0);']
    host += [
        '        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b");',
        '    }',
        '};',
        f'OP_ADD({class_name});',
        '}  // namespace ops',
        '',
    ]
    host_path = output / "question" / "op_host" / f"{op_name.lower()}.cpp"
    host_path.write_text("\n".join(host), encoding="utf-8")
    kernel_args = ", ".join([f"GM_ADDR {item}" for item in tensor_inputs] + [f"GM_ADDR {item}" for item in output_names])
    kernel = [
        '#include "kernel_operator.h"',
        '',
        '// SKELETON: fill GET_TILING_DATA, queues, Compute, and tail handling.',
        '// For a tail smaller than 32B, pad to a 32B window and mask lanes;',
        '// do not issue a sub-32B DataCopyPad.',
        f'extern "C" __global__ __aicore__ void {op_name.lower()}({kernel_args}, GM_ADDR workspace, GM_ADDR tiling) {{',
        '    // TODO: GET_TILING_DATA(tilingData, tiling);',
        '    // TODO: allocate queues and implement CopyIn / Compute / CopyOut.',
        '}',
        '',
    ]
    kernel_path = output / "question" / "op_kernel" / f"{op_name.lower()}.cpp"
    kernel_path.write_text("\n".join(kernel), encoding="utf-8")
    (output / "question" / "README.md").write_text(
        "# Packaging skeleton\n\n"
        "`op_host/<name>.cpp` and `op_kernel/<name>.cpp` are skeletons only.\n"
        "Fill tiling, queues, compute, and tail handling; do not copy reference/answer.\n",
        encoding="utf-8",
    )
    metadata = {
        "name": name,
        "task": str(task),
        "num_cases": len(workloads),
        "inputs": inputs,
        "outputs": outputs,
        "shape_matrix_cases": len(matrix_groups),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def _needs_card_schema_upgrade(output: Path) -> bool:
    """Return True if an existing task_card lacks current metadata columns (e.g. optional_present)."""
    cases_csv = output / "cases.csv"
    bp_path = output / "boundary_profile.json"
    req_csv = output / "required_cases.csv"
    if not (cases_csv.is_file() and bp_path.is_file() and req_csv.is_file()):
        return True
    try:
        first_line = cases_csv.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        if "optional_present" not in first_line.split(","):
            return True
        bp = json.loads(bp_path.read_text(encoding="utf-8"))
        if not isinstance(bp, dict) or "optional_inputs" not in bp:
            return True
    except (OSError, IndexError, json.JSONDecodeError):
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--kb-db", default="")
    parser.add_argument("--refresh-kb-only", action="store_true", help="only refresh task_card/kb_context.md, kb_hints.md, and reference.py")
    parser.add_argument("--upgrade-if-stale", action="store_true", help="refresh KB/reference, and rebuild legacy task_card if missing current schema columns (preserving custom validation hooks)")
    parser.add_argument("--no-kb", action="store_true", help="ablation: skip generating kb_context.md and kb_hints.md")
    parser.add_argument("--no-reference-unfold", action="store_true", help="ablation: skip unfolding reference.py and custom_inputs.py")
    args = parser.parse_args()
    no_kb = bool(args.no_kb or os.environ.get("SEAM_ABLATION_NO_KB") == "1")
    no_ref_unfold = bool(args.no_reference_unfold or os.environ.get("SEAM_ABLATION_NO_MULTISTAGE") == "1")
    task = Path(args.task).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else task / "task_card"
    db_path = Path(args.kb_db).expanduser().resolve() if args.kb_db else None
    if args.upgrade_if_stale and _needs_card_schema_upgrade(output):
        # Preserve any user/task-customized validation hooks across schema upgrade
        saved_hooks: dict[str, str] = {}
        for hook_name in ("module.py", "prepare_inputs.py"):
            hp = output / "validation" / hook_name
            if hp.is_file():
                saved_hooks[hook_name] = hp.read_text(encoding="utf-8")
        metadata = make_card(task, output, db_path=db_path, no_kb=no_kb, no_reference_unfold=no_ref_unfold)
        for hook_name, content in saved_hooks.items():
            hp = output / "validation" / hook_name
            generated = hp.read_text(encoding="utf-8") if hp.is_file() else ""
            if hook_name == "module.py" or (content.strip() and content.strip() != generated.strip()):
                hp.write_text(content, encoding="utf-8")
        print(json.dumps({"status": "success", "upgraded": True, "output": str(output), **metadata}, ensure_ascii=False))
        return 0
    if args.refresh_kb_only or args.upgrade_if_stale:
        definition = json.loads((task / "definition.json").read_text(encoding="utf-8"))
        op_name = str(definition.get("name") or task.name)
        bp_path = output / "boundary_profile.json"
        boundary_profile = json.loads(bp_path.read_text(encoding="utf-8")) if bp_path.is_file() else {}
        if no_ref_unfold:
            (output / "reference.py").unlink(missing_ok=True)
            (output / "custom_inputs.py").unlink(missing_ok=True)
            ref_written: dict[str, Any] = {"reference_unfolded": False}
        else:
            ref_written = write_reference_files(definition, output, fallback_name=task.name)
        if no_kb:
            (output / "kb_context.md").unlink(missing_ok=True)
            (output / "kb_hints.md").unlink(missing_ok=True)
            info: dict[str, Any] = {"kb_disabled": True}
        else:
            info = build_kb_context(
                op_name,
                boundary_profile,
                output,
                db_path=db_path,
                reference_code=str(definition.get("reference") or ""),
            )
        print(json.dumps({"status": "success", "upgraded": False, "output": str(output), **ref_written, **info}, ensure_ascii=False))
        return 0
    metadata = make_card(task, output, db_path=db_path, no_kb=no_kb, no_reference_unfold=no_ref_unfold)
    print(json.dumps({"status": "success", "output": str(output), **metadata}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
