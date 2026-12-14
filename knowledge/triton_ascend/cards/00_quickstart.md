# Triton-Ascend Quickstart Card (CANN Bench)

- Write NPU kernels with `@triton.jit` and `import triton.language as tl`, launching via `kernel[grid](...)`.
- Correctness first:
  1. Always pass explicit `mask=` on `tl.load(..., other=0.0)` and `tl.store(...)` to handle non-power-of-two shapes and odd tails safely.
  2. Accumulate reductions, norms, and softmax in `tl.float32` before casting back to `float16`/`bfloat16`.
  3. Watch Ascend Unified Buffer (UB) capacity: oversized `BLOCK_SIZE` causes UB overflow / compile failure on NPU; start conservatively (e.g. 256–1024 elements per tile) and verify accuracy first.
  4. Never bypass computation with `torch.*` / `torch_npu.*` math APIs in Python host wrappers.
- Performance (Phase 2 HAP):
  - Lock 100% accuracy under `--no-perf`, then tune tile sizes, persistent/multi-core grid mapping, and stage fusion using HAP / `msprof` feedback.
