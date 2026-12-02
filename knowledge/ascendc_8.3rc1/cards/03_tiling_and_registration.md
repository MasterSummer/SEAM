# Host Registration, Tiling & Packaging Contract (T0)

> Verify exact CANN 8.3.RC1 host APIs via:
> `query_kb.py symbol TilingContext`
> `query_kb.py symbol OpDef`
> `query_kb.py symbol BEGIN_TILING_DATA_DEF`

## OpDef Registration Checklist

- Match input/output names, order, and `REQUIRED` / `OPTIONAL` flags strictly to `definition.json`.
- Register **every dtype** appearing in `task_card/boundary_profile.json` in `.DataType({...})` (do not only register `ge::DT_FLOAT16`).
- Scalar arguments from `definition.json` must be registered as `.Attr("name")` (with matching `Int` / `Float` / `Bool` type) rather than tensor inputs, unless the entry contract passes them as tensors.
- Bind target SoC config (`AddConfig("<soc>")` matching `--target-soc`, e.g. `ascend910b`, `ascend910_93`, `ascend310p` — do not hardcode a single SoC) and tiling (`SetTiling(optiling::TilingFunc)`).

## Official 4-Category Tiling Strategy (CANN 8)

Design Host Tiling explicitly for all 4 cases so boundary bugs never slip into Kernel code:
1. **Uniform multi-core**: total work evenly divisible across cores and basic blocks.
2. **Tail-core (non-uniform across cores)**: total work not divisible by `coreNum` -> distribute remainder across `formerNum` cores (`baseTasks + 1`) and `tailNum` cores (`baseTasks`) instead of dumping a tiny/huge remainder onto the last core.
3. **Tail-block (non-divisible within a core)**: per-core work not divisible by `tileLen` -> separate full-tile loop count (`fullLoops`) and explicit `tailLength = totalSize - fullLoops * tileLen` (never hardcode loop lengths).
4. **Combined tail-core + tail-block**: compute per-core offset and per-core `tailLength` independently; verify `blockLength`, `offset`, and `tailLength` on tiny + odd shapes before running full.

## TilingFunc & TilingData Best Practices

- **Guard empty tensors early**: if any required dimension is `0` (`totalElems == 0`), return early in Python `main.py` with an empty tensor of exact reference shape & dtype, OR handle cleanly without launching `blockDim == 0` or dividing by `0` in `TilingFunc`.
- **Balanced multi-core split (`formerNum / tailNum`)**:
  ```cpp
  int64_t coreNum = platform.GetCoreNumAiv();
  int64_t usedCores = std::min<int64_t>(coreNum, totalTasks);
  int64_t baseTasks = totalTasks / usedCores;
  int64_t remTasks  = totalTasks % usedCores; // cores [0, remTasks) get baseTasks + 1
  ```
  Never assign all work to `blockDim = 1` on large shapes.
- **Keep TilingData fields explicit and aligned**:
  - Use `int64_t` for counts, offsets, strides, and sizes that can exceed 32-bit.
  - Define `BEGIN_TILING_DATA_DEF(...) ... END_TILING_DATA_DEF;` in `op_host/*_tiling.h` and read with `GET_TILING_DATA(tilingData, tiling);` in `op_kernel/*.cpp`.
  - Keep struct field types identical between host and kernel; never exceed platform tiling data byte limits.
- **Normalize negative axes in Host**:
  `if (dim < 0) dim += rank;` and validate `0 <= dim < rank` before computing `(Outer, Axis, Inner)`.

## Kernel Launch Signature & Packaging Sync

- Kernel `extern "C" __global__ __aicore__ void <op_name>(...)` parameter order must exactly match:
  `(GM_ADDR input_0, ..., GM_ADDR output_0, ..., GM_ADDR workspace, GM_ADDR tiling)`.
- Keep `solution.json` `sources` byte-identical to workspace `main.py`, `op_host/*`, and `op_kernel/*` before every `fast_iter.py build` / `kernel_eval.py` run.
- Always run `review_solution.py --task <workspace>` before final `full` to catch source drift, leftover `TODO`, or missing required test cases.

## Frequent Compile Pitfalls (Quick Check)

- **Missing `.h` in `solution.json`**: whenever adding/renaming a header (e.g., `op_host/*_tiling.h`), embed it in `solution.json` `sources` or the isolated builder will fail with `file not found`.
- **`TilingData` field drift**: keep field names, order, and types identical between `BEGIN_TILING_DATA_DEF` (`op_host/`) and `GET_TILING_DATA` (`op_kernel/`).
- **Missing FP32 `Cast` on `bf16`/`fp16`**: many math/reduction APIs require `float` inputs; check `query_kb.py symbol <API>` and cast `bf16`/`fp16` -> `float` explicitly.
- **Entry signature mismatch**: `extern "C" __global__ __aicore__` parameter order must match `OpDef` inputs + outputs + `(workspace, tiling)`.
