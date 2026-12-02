# Ascend Hardware Specs & Resource Budget (T1)

> Applies across Ascend Atlas A2/A3 (910B table below as reference). Always query core counts & UB size dynamically via `PlatformAscendC` (`query_kb.py symbol PlatformAscendC`).

## Core Architecture (AIC / AIV)

- Ascend 910B uses a decoupled Cube (AIC) + Vector (AIV) architecture (typically 1:2 AIC:AIV ratio, e.g. 20 AIC / 40 AIV on 910B3 or 24 AIC / 48 AIV on 910B1/B2).
- **Never hardcode core counts or UB size** in Host Tiling. Always query dynamically via `PlatformAscendC` / `PlatformAscendCManager` (verify exact 8.3.RC1 method signatures with `query_kb.py symbol PlatformAscendC`).
- Clamp `blockDim = std::min<int64_t>(coreNum, totalTasks)` and **never launch `blockDim == 0`** (guard empty tensors in Host/Python).

## On-Chip Memory Hierarchy & Safe UB Budget

| Memory | Scope | Typical Size (910B) | Purpose |
|---|---|---|---|
| UB (Unified Buffer) | Per AIV | ~192 KB | Vector compute + DMA staging |
| L1 | Per AIC | ~512 KB | Cube matrix tile staging (A/B) |
| L0A / L0B | Per AIC | ~64 KB each | Cube MMA input fragments |
| L0C | Per AIC | ~128 KB | Cube fp32/int32 accumulation |

- **Safe UB budget**: reserve headroom for compiler temporaries and 32B alignment; plan user buffers within **~160–176 KB** (or `ubSize * 0.85`).
- **Parametric UB Tile Formula**:
  1. Count all buffers resident in UB simultaneously: inputs + outputs (×2 if `BUFFER_NUM = 2` double buffering) + fp32 cast buffers + mask/reduce scratch + `TBuf` workspace.
  2. Let `B_per_elem` be total bytes per tile element and `B_fixed` be fixed scratch bytes.
  3. Compute `tileLen = floor((UB_SAFE_BYTES - B_fixed) / B_per_elem)`, aligned down to a 32B (or 256B vector-repeat) multiple, and `>= 1` element (with minimum safe tile).
- **Long-axis streaming**: if a single reduction/softmax row exceeds safe UB (`row_bytes > 32 KB`), tile along the long axis with multi-pass or online streaming instead of forcing an entire row into UB.

## int32 Overflow Red Line & int64 Addressing

- Large 3D/4D workloads easily exceed `2^31 - 1` elements or byte offsets (`numel * sizeof(T)`).
- Always use `int64_t` / `uint64_t` for `totalElements`, `globalOffset`, `stride`, `workspaceSize`, and loop counters on large tensors.
- **Cast before multiplying**: write `static_cast<int64_t>(n) * c * h * w`, NOT `int64_t total = n * c * h * w` (which overflows in 32-bit first and can turn negative, causing infinite loops -> `507014`/`507034` timeout).

- **Workspace Allocation Rule**:
  - In `TilingFunc`, set workspace size as `currentWorkspace[0] = sysWorkspaceSize + userWorkspaceSize;`.
  - Always include framework `sysWorkspaceSize` (query via `PlatformAscendC` workspace helper or confirm with `query_kb.py symbol WorkSpaceInfo`, typically >= 16 MB for Cube/Matmul/high-level APIs).
  - Size `userWorkspaceSize` from the **largest** supported shape using `int64_t` arithmetic, aligned to 32B/512B boundaries per buffer slice.
  - Prefer in-place UB reuse and minimize intermediate temporary tensors to avoid UB overflow and bank conflicts.
