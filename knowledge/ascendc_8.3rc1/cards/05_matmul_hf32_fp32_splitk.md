# Matmul High-Level API, HF32 vs FP32 Precision & Large-K Split-K (T1)

> Verify exact CANN 8.3.RC1 Matmul headers via:
> `query_kb.py symbol Matmul`
> `query_kb.py symbol TCubeTiling`
> `query_kb.py symbol SetHF32`
> `query_kb.py symbol SetHF32Mode`
> `query_kb.py symbol MatmulConfig`

## CANN 8.3.RC1 Exact Headers & Correctness-First Guidance (Avoid Compile / Deadlock Traps)

- **Correctness-First Rule (CRITICAL when performance is NOT required)**:
  - Complex Cube+Vector (`mix_aic` + `CrossCoreSetFlag` + double buffering) is the #1 source of L4 `507015` illegal-read and `507014`/`507034` sync-deadlock failures.
  - Whenever an L4 operator can be implemented cleanly and without timing out using a simpler single-stage Vector/fp32 or straightforward per-(batch, head) sequential Matmul loop (no hand-rolled async double-buffer across AIC/AIV), **prefer the simpler, provably-correct design first**!
- **Exact CANN 8.3.RC1 Kernel Include (NEVER include `lib/matmul/matmul_intf.h`!)**:
  - **CORRECT**: `#include "lib/matmul_intf.h"`
  - **WRONG**: `#include "lib/matmul/matmul_intf.h"` — fails compilation with `fatal error: ../impl/kfc/kfc_register_obj.h: No such file or directory`.
- **Exact CANN 8.3.RC1 Host Tiling Includes (`MultiCoreMatmulTiling` / `MatmulApiTiling`)**:
  - Always include BOTH:
    ```cpp
    #include "tiling/platform/platform_ascendc.h"
    #include "tiling/tiling_api.h"
    ```
  - Verify exact namespace (`matmul_tiling::MultiCoreMatmulTiling` vs `matmul_tiling::MatmulApiTiling`) via `query_kb.py symbol MultiCoreMatmulTiling` before writing host tiling. Do NOT guess old CANN 7.x header paths (`bmm_tiling.h`, `lib/matmul/...`).

## High-Level Matmul Call Lifecycle

- Typical Ascend C Cube high-level API flow (`#include "lib/matmul_intf.h"` — verify exact template params and overloads with `query_kb.py symbol Matmul` before coding):
  1. Host: configure Matmul tiling (`TCubeTiling`), tensor types/formats/transpose flags, logical `(M, N, K)`, and bias flag, then serialize into `TilingData`.
  2. Host workspace: always include `sysWorkspaceSize` (>= 16 MB) plus Matmul API workspace (`context->GetWorkspaceSizes(1)[0] = sysWorkspaceSize + userWorkspaceSize`).
  3. Kernel: call `REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tiling.cubeTiling)` (check exact macro via `query_kb.py symbol REGIST_MATMUL_OBJ`), bind A/B/C tensors, set per-block tail `(curM, curN, curK)` via `SetTail`, iterate, and call `End()`.
  4. Verify on a **1-core tiny case FIRST** before enabling multi-core / large-shape tiling branches.

## HF32 vs True FP32 Precision on Ascend 910B (Critical for L3/L4)

- **Symptom**: fp16/bf16 cases pass 100%, but fp32 cases with **large K** fail with very small `max_rel` (e.g., `~1e-6` to `1e-4`, `p50_rel` uniform across the whole matrix) while `max_abs` exceeds `max_error_cap`.
- **Root Cause (Official CANN 8 spec)**:
  - **HF32 (Hi-Float 32)** keeps FP32's 8-bit exponent (same dynamic range) but uses an **11-bit mantissa** (between FP16's 10-bit and FP32's 23-bit).
  - When HF32 is enabled on Cube MMA, L0A/L0B FP32 operands are rounded to HF32 before multiply-add. If the reference (`torch.matmul` / `aclnnMatmul`) and candidate Ascend C `Matmul` disagree on HF32 vs true FP32 mode, large-K dot products diverge proportionally to `sqrt(K) * ||A|| * ||B||`.
- **Checklist**:
  1. Inspect local CANN 8.3.RC1 HF32 control APIs via `query_kb.py symbol SetHF32` and `query_kb.py symbol SetHF32Mode` (also check `SetHF32TransMode` and `MatmulConfig` in local headers — never guess parameter lists from older CANN 7.x/8.0 posts).
  2. Test on ONE failing large-K fp32 UUID: compare `(candidate, npu_reference, cpu_fp64_matmul)` at `max_error_coord`.
     - If `|npu_ref - cpu_fp64| << |cand - cpu_fp64|` -> candidate is using lower precision (HF32 or fp16 cast); disable HF32 or use high-precision fp32 accumulation.
     - If `|cand - cpu_fp64| <= |npu_ref - cpu_fp64|` -> check whether `npu_ref` itself used HF32 and align the HF32 mode to match reference semantics.

## Large-K Accumulation & Split-K Guidelines

- Always accumulate Cube MMA outputs in **FP32** in L0C (`DT_FLOAT`), casting to fp16/bf16 only on final output write.
- When `K` is very large and `M, N` are small (poor core utilization):
  - Split `K` across cores only if needed; size the fp32 partial-sum `userWorkspace` with `int64_t` (`splitK * M * N * sizeof(float)`).
  - Prefer **deterministic two-stage reduction** (each core writes its partial slice to workspace, then `SyncAll` + deterministic reduction across slices) over unordered `AtomicAdd` when tight fp32 tolerance is required.

## TransA / TransB / Batch / Grouped Edge Cases

- **Transpose strides**: double-check leading dimension (`ldA`, `ldB`) and offset calculation when `isTransA` or `isTransB` is true; `SetOrgShape(M, N, K)` still takes logical `(M, N, K)`, not swapped storage dims.
- **Batch broadcasting**: verify whether `A` or `B` has batch size `1` (broadcast) or multi-dim batch `[B0, B1, ...]`.
- **Grouped Matmul semantics**:
  - Confirm whether `group_list` / `offset` is **cumulative prefix sum** (`m_i = offset[i] - offset[i-1]`) or **per-group length** (`m_i = group_list[i]`) from `definition.reference`.
  - **Empty group (`m_i == 0`)**: explicitly `if (m_i == 0) continue;` on BOTH Host/AIC/AIV sides; never launch a zero-row Matmul or index `offset[-1]` out of bounds.
