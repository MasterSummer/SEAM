# PyPTO Quickstart Card (CANN Bench)

- Express tensor tiling and compute via PyPTO frontend / PTO-ISA tile primitives with clean producer-consumer synchronization.
- Correctness first:
  1. Keep accumulation in `float32` for fp16/bf16 reductions, softmax, and normalization.
  2. Handle arbitrary shapes, odd tail tiles, and optional inputs explicitly.
  3. Never bypass computation with `torch.*` / `torch_npu.*` math APIs in Python wrapper code.
- Performance (Phase 2 HAP):
  - Lock a 100% accurate baseline first (`--no-perf`), then tune tile granularity, double buffering, and stage fusion using HAP / `msprof` feedback.
