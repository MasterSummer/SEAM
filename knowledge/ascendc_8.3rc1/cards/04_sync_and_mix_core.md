# Pipeline Synchronization, EventID & Mix-Core (AIC+AIV) Rules (T0)

> Verify exact CANN 8.3.RC1 sync APIs via:
> `query_kb.py symbol TEventID`
> `FetchEventID` is a `TPipe` method returning `TEventID`
> `query_kb.py symbol CrossCoreSetFlag`
> `query_kb.py symbol SyncAll`

## EventID Conservation (Deadlock Prevention)

- Hardware EventID pool per pipe pair is small and finite.
- **Acquire once, reuse in loop**: call `FetchEventID<HardEvent::...>` once in `Init()` or before the loop, store it, reuse it across iterations, and call `ReleaseEventID` once after the loop.
- **NEVER** call `FetchEventID` inside a per-tile / per-row / per-element loop without a matching `ReleaseEventID` after `WaitFlag`: exhausting the pool causes permanent hang (`507014`/`507034` timeout even on tiny shapes!).
- **Do not hardcode `EVENT_ID0/1/...`** when using `TQue` / `TPipe`: queues reserve event IDs internally; hardcoding causes collisions and hangs.

## SetFlag / WaitFlag Symmetry

- Every `SetFlag<HardEvent::X_Y>(ev)` must have **exactly one** matching `WaitFlag<HardEvent::X_Y>(ev)`.
- Never place `SetFlag` inside a conditional branch while `WaitFlag` is unconditional (or vice versa).
- Never rely on `PipeBarrier<PIPE_ALL>()` as a substitute for explicit cross-pipe (`MTE2 -> V`, `V -> MTE3`, `S -> V`, `MTE3 -> MTE2`) `SetFlag`/`WaitFlag` ordering when overlapping buffers.
- When reusing an EventID across loop iterations, ensure the previous iteration's `WaitFlag` has executed before issuing the next `SetFlag`.

## Cross-Core SyncAll Deadlock Rules

- `SyncAll()` requires **ALL launched blocks (`0 .. blockDim - 1`)** to reach the barrier the exact same number of times.
- **NEVER** put `SyncAll()` inside `if (GetBlockIdx() == 0)` or after an early `if (taskCount == 0) return;`!
- If some cores have fewer tasks or zero work in a multi-stage kernel:
  - Either clamp `blockDim = min(coreNum, totalTasks)` in Host Tiling so no idle cores launch, OR
  - Keep idle cores alive through every `SyncAll()` and guard only the compute work with `if (hasWork) { ... }`.

## Mix-Core (AIC + AIV) Synchronization Rules

- For fused Cube+Vector (Mix) kernels (e.g., Attention, Matmul+Epilogue, Mamba/FFN):
  - `CrossCoreSetFlag` and `CrossCoreWaitFlag` between AIC and AIV must match **1:1** (or exact ratio per `GetSubBlockIdx()` on 1:2 AIC:AIV) on **every single tile including the final tail tile**.
  - Verify that loop counts (`numTiles`, `kTiles`, empty-group skips) are computed identically on both AIC and AIV sides; if one side `continue`s on an empty tile while the other waits on a flag, the kernel deadlocks with `507014` (`fault kernel_name=*_mix_aic`).
- When debugging any suspected sync deadlock, run:
  `python3 src/scripts/run_sanitizer.py --task <workspace> --uuid <tiny_or_fail_uuid> --tool synccheck --device <card>`

## Multi-Stage Host Launch & Stream Sync Rules

- **NEVER discard `aclrtSynchronizeStream` or kernel launch return codes**: calling `(void)aclrtSynchronizeStream(stream);` or ignoring `aclError` silently hides asynchronous AIC/AIV failures or dropped launches, leaving output buffers as untouched zeros/biases and causing intermittent batch-only failures that pass in isolation! Always check `aclError rc = aclrtSynchronizeStream(stream); TORCH_CHECK(rc == ACL_SUCCESS, ...)` (and check `aclrtGetLastError` / launch status).
- **Multi-stage AIC + AIV pipelines (`KERNEL_TYPE_AIC_ONLY` + `KERNEL_TYPE_AIV_ONLY`)**: do NOT assume consecutive launches on separate cube and vector pipelines can safely share an uninitialized (`at::empty`) workspace or staging buffer across waves without explicit synchronization or `at::zeros` initialization. Give independent stages distinct workspace buffers (or synchronize & verify return codes before reuse).
