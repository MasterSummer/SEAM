# TileLang-Ascend Quickstart Card (CANN Bench)

- Use `@T.prim_func` with explicit tile blocks (`T.Kernel(...)`) and on-chip UB/L1 buffer allocations (`T.alloc_ub` / `T.alloc_L1` / `T.alloc_fragment`).
- Correctness first:
  1. Accumulate reductions, norms, and softmax in `float32` before casting back to `float16`/`bfloat16`.
  2. Guard non-aligned tail dimensions (`shape[-1] % tile_k != 0`) so out-of-bounds elements never pollute reductions or writes.
  3. Never fall back to `torch.*` / `torch_npu.*` math ops in Python host glue.
- Performance (Phase 2 HAP):
  - Once `--no-perf` full accuracy passes 100%, inspect `msprof` / HAP bottleneck hints before adjusting block split, vector/cube pipelining, or multi-stage fusion.
