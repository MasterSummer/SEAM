# CANN Error Codes, plog Analysis & mssanitizer Reference (T0)

> Diagnostic CLI shortcuts:
> `python3 src/scripts/fast_iter.py run --task <ws> --workloads <uuid> --device <card> --isolate`
> `python3 src/scripts/run_sanitizer.py --task <ws> --uuid <uuid> --tool memcheck|synccheck|racecheck|initcheck --device <card>`
> `python3 src/scripts/diagnose_agent.py --task <ws> --device <card> --probe --no-notes`

## Core Ascend Error Code Lookup

### 507014 — AICore Execution Timeout
- **Meaning**: AICore (or Mix AIC+AIV) kernel exceeded hardware watchdog timeout.
- **First discriminating check**: run the `tiny` workload in isolation.
  - **Tiny also times out** -> almost certainly a **deadlock / infinite loop**:
    1. `FetchEventID` called inside loop without `ReleaseEventID`;
    2. Unmatched `SetFlag`/`WaitFlag` across conditional branches;
    3. `SyncAll` skipped by an idle core (`if (taskCount == 0) return;`);
    4. Mix-core `CrossCoreSetFlag`/`CrossCoreWaitFlag` count mismatch between AIC and AIV (check tail/empty tile!).
    -> Run `run_sanitizer.py --tool synccheck --uuid <tiny_uuid>`.
  - **Tiny passes, only large shape times out** -> large-shape trigger:
    1. `int32` loop counter / offset overflow turning negative (infinite loop);
    2. `blockDim = 1` single-core bottleneck or 1-element-stride DMA loop;
    3. Excessive tile iterations with tiny `tileLen`.
    -> Check `int64_t` counters, `blockDim`, and DMA `blockLen`.

### 507015 — AICore Hardware Exception
- **Meaning**: Hardware trapped an illegal memory access, alignment fault, or illegal instruction inside AICore.
- **Top root causes**:
  1. GM or UB buffer out-of-bounds read/write (e.g., wrong `tileLen`, missing tail clamp, `int32` offset overflow, under-sized `workspace`);
  2. Raw `DataCopy` or vector op on non-32B-aligned address/length;
  3. Out-of-bounds gather/scatter index (`idx < 0` or `idx >= dimSize`) used directly in address arithmetic;
  4. Mismatched kernel launch parameter order (`GM_ADDR` list vs `OpDef` registration).
- **Immediate action**: inspect `fast_eval/plog/<uuid>/` for `fault kernel_name` & hardware unit (`MTE2`/`MTE3`/`VEC`/`CUBE`), then run:
  `run_sanitizer.py --tool memcheck --uuid <uuid>`.

### 507033 — Vector Core Exception
- **Meaning**: Exception trapped specifically on AIV (Vector Core) — UB out-of-bounds, invalid vector repeat/stride, or unaligned UB access.
- **Immediate action**: check `plog` for `VEC`/`MTE2`/`MTE3` unit and run `run_sanitizer.py --tool memcheck --uuid <uuid>`.

### 507034 — Vector Core Execution Timeout
- **Meaning**: AIV kernel exceeded watchdog timeout.
- **Critical attribution check first**: check `stage` and `fault kernel_name` in `plog` / `stderr`:
  - If `aclnnInplaceUniform` / `DSARandomUniform` -> input generation issue (ensure `NPU_KB_INPUT_CPU=1`), NOT candidate code;
  - If `aclnnSub` / `aclnnReplicationPad` in `stage=reference` -> reference op timeout (`task_card/reference_audit.md`);
  - If candidate kernel -> apply the same tiny-vs-large bisection and `synccheck` as `507014`.

### 507035 — AIV Exception / Illegal Instruction (Unaligned UB Address)
- **Meaning**: AIV (Vector Core) trapped an illegal instruction (`ACL 0x31`), most commonly caused by an **unaligned UB (`UUB`) address** (e.g., `Brcb` source/dest `TBuf` not aligned to **256B**).
- **Stream-latch cascade pattern**: a single `507035` crash poisons the NPU stream so dozens of subsequent workloads fail inside `generator.py` (`value.to(target_dev)`) without ever launching the kernel! Always isolate ONLY the **first** crashing UUID (`--isolate`) and run `run_sanitizer.py --tool memcheck --uuid <first_uuid>` — fixing that single alignment/instruction bug unlocks all cascaded cases at once.

### 107020 / 500002 — Stream Sync / Internal ACL Error
- **Meaning**: Stream synchronization failed or previous kernel left the NPU stream in a wedged/error state.
- **Action**: replay ONLY the first failing UUID in an isolated blocking process (`--isolate`, `ASCEND_LAUNCH_BLOCKING=1`) to separate the root-cause UUID from cascaded failures.

## Reading plog Hardware Units

| Unit in plog | Meaning | Where to look in kernel |
|---|---|---|
| `MTE2` | GM -> UB / L1 load | Input GM offset (`int64_t`), `DataCopy`/`DataCopyPad` load length, UB buffer capacity |
| `MTE3` | UB -> GM store | Output GM offset (`int64_t`), tail store overflow, workspace size |
| `VEC` | Vector compute unit | UB operand 32B alignment, repeat count / mask, UB scratch size |
| `CUBE` / `MTE1` / `FIXP` | Cube MMA / L1->L0 / L0C->GM | `TCubeTiling`, `SetTail`, L1/L0 buffer bounds, `sysWorkspaceSize` |
| `SCALAR` | Scalar control unit | Division by zero, invalid tiling field, out-of-bounds host/scalar index |

## mssanitizer Quick Guide (CANN 8.3.RC1)

- Binary: `/usr/local/Ascend/ascend-toolkit/latest/bin/mssanitizer` (`run_sanitizer.py` auto-sources `set_env.sh`).
- Tool selection:
  - `--tool memcheck`: GM/UB out-of-bounds, unaligned access, invalid address (for `507015` / `507033` / `507035`).
  - `--tool synccheck`: Unmatched `SetFlag`/`WaitFlag`, cross-core sync deadlock (for `507014` / `507034`).
  - `--tool racecheck`: Pipeline/core data races (WAW/WAR/RAW) causing intermittent numerical corruption.
  - `--tool initcheck`: Reading uninitialized UB/GM memory (e.g., dirty padding lanes).
- Note on line numbers: exact `.cpp:line` stacks require compiling with `-g --cce-enable-sanitizer`; if a binary was not instrumented, `0 errors` is not conclusive (`instrumented_warning` in `sanitizer.json`).
