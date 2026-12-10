# DataCopy, 32B Alignment & Tail Handling (T0)

> Verify exact CANN 8.3.RC1 struct fields via:
> `query_kb.py symbol DataCopyExtParams`
> `query_kb.py symbol DataCopyPadExtParams`
> `query_kb.py symbol DataCopyPad`

## 32B Hardware Alignment & Bandwidth Rules

- Ascend AI Core raw `DataCopy` requires **32-byte alignment** for GM/UB addresses, copy lengths, and strides.
- Vector instructions (`Add`, `Mul`, `ReduceMax`, `ReduceSum`, `Cast`, etc.) operate on 32B datablocks (256B per full repeat); operand UB addresses must be 32B aligned.
- **Stricter 256B UB alignment for `Brcb` / broadcast / block instructions**: `AscendC::Brcb` (and certain repeat-level vector ops) require **256-byte aligned UB addresses** (not just 32B!). Putting a `TBuf` at a 64B/128B/192B offset causes AIV `507035` (`Illegal instruction: unaligned UUB address`) that poisons the stream for all subsequent workloads. Always round `TBuf` sizes up to 256B multiples before `Brcb` buffers.
- **Never leave uninitialized padding in `at::empty` + `narrow().copy_()` staging buffers**: if host code allocates a padded tensor with `at::empty` and only fills a `narrow` slice via `.copy_()`, the untouched padding columns contain allocator garbage and cause intermittent batch-only numerical failures; use `at::zeros` (or explicitly zero the padding slice).
- **Official CANN 8 bandwidth guidance**: on Atlas A2 (910B), **512B alignment** and larger single DMA transfers (e.g., >= 16 KB where feasible) maximize GM<->UB bandwidth; use `srcStride`/`dstStride`/`blockCount` for regular strided transfers instead of per-row scalar `for` loops.
- **Never use raw `DataCopy` to write back a non-32B-aligned tail** when multiple cores or adjacent rows share memory: writing extra padded bytes overwrites neighboring valid outputs (silent race corruption).

## Byte-Granular Tail Load/Store with DataCopyPad (Hardware-Dependent)

- **CRITICAL CANN 8.3.RC1 Overload Split (4-arg Load vs 3-arg Store — #1 compile error trap!)**:
  - **Load (GM -> UB): 4 arguments** — takes BOTH `DataCopyExtParams` AND `DataCopyPadExtParams<T>`:
    ```cpp
    AscendC::DataCopyExtParams loadParams{1, static_cast<uint32_t>(validElems * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> padParams{true, 0, rightPadElems, static_cast<T>(0)};
    AscendC::DataCopyPad(dstUb, srcGm, loadParams, padParams);  // 4 args ONLY for GM -> UB!
    ```
  - **Store (UB -> GM): 3 arguments** — takes ONLY `DataCopyExtParams` (**NEVER pass `DataCopyPadExtParams` to a GM-dst store!** Passing 4 args fails compilation with `no matching function for call to 'DataCopyPad'`):
    ```cpp
    AscendC::DataCopyExtParams storeParams{1, static_cast<uint32_t>(validElems * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(dstGm, srcUb, storeParams);  // 3 args ONLY for UB -> GM!
    ```
- On Ascend 910B / Atlas A2 and newer chips that support `DataCopyPad`, use `DataCopyPad` for exact byte-length transfers between GM and UB. *(Older SoCs without `DataCopyPad` support must use aligned-window fallback.)*
- **Verify exact field units** (bytes vs elements vs 32B blocks) directly from local 8.3.RC1 headers via `query_kb.py symbol DataCopyExtParams` and `query_kb.py symbol DataCopyPadExtParams`.
- **Safe `paddingValue` on Load (GM -> UB)**:
  - Always enable padding with a neutral value so uninitialized UB garbage never enters compute:
    - Sum / dot / elementwise: `0`
    - Max reduction / TopK: `-inf` (or lowest finite value for integer types)
    - Min reduction: `+inf` (or max finite value for integer types)
- **Store (UB -> GM)**:
  - Use the **3-argument** `DataCopyPad(dstGm, srcUb, storeParams)` with exact valid byte length (`validElems * sizeof(T)`) so adjacent rows/cores are never overwritten.

## Masking Padding Lanes Before Vector Compute & Reductions

- Even with `DataCopyPad`, verify that padding lanes in `[validElems, alignedElems)` do not pollute `ReduceSum`, `ReduceMax`, `ReduceMin`, `ArgMax`, or `Sort`/`TopK`.
- **Tail padding in elementwise `Select` / `Add` / `Mul` before reductions**: when `DataCopyPad` loads only `validWidth < tileWidth` into UB (e.g., a mask or bias/PSE tile on the last column block), do **NOT** run `Select` / `Add` across the full padded `tileWidth` unless `[validWidth, tileWidth)` in **every** operand buffer (including mask and bias UB buffers, not just the main score buffer) is explicitly zeroed or filled with a neutral value — otherwise uninitialized UB garbage in padding lanes corrupts mask selection or subsequent softmax/reductions.
- For reductions over a tail chunk:
  - Pass exact element count `validElems` to mask/reduction APIs where supported, OR explicitly fill `[validElems, alignedElems)` with neutral identity (`0` / `-inf` / `+inf`) before reducing across `alignedElems`.

## Non-Last Dimension Access Pattern

- Any axis operation on an arbitrary tensor shape can be viewed as 3D `(Outer, Axis, Inner)`:
  - `Outer = prod(shape[:axis])`
  - `Axis = shape[axis]`
  - `Inner = prod(shape[axis+1:])`
- **Last dim (`Inner == 1`)**: contiguous along `Axis`; vectorize along `Axis`.
- **Non-last dim (`Inner > 1`)**:
  - **NEVER** issue 1-element-wide strided `DataCopyPad` (`blockLen = sizeof(T)`) to gather along `Axis`: tiny DMA transactions explode latency (`507014`/`507034` timeout) and hit unsupported paths.
  - **Correct pattern**: tile along `Inner` in contiguous chunks (`innerTile`, 32B aligned), loop over `Axis`, load contiguous `innerTile` blocks into UB, and vectorize across `innerTile` lanes in UB.
