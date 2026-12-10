# General Ascend C Numerics & Coding Patterns (T0)

> Complements `.skills/npu-kernelbench-numerics/SKILL.md`. Priority always yields to `definition.json` and `definition.reference`.

## Precision & Dtype Casting Rules

- **Accumulate in FP32**: for `float16` / `bfloat16` inputs, cast to `float` (`fp32`) before reductions, softmax, variance, exp/log, normalization, or long dot products; cast back to output dtype only before writing out.
- **Check round mode**: verify `RoundMode::CAST_NONE` / `CAST_RINT` / `CAST_ROUND` via `query_kb.py symbol RoundMode` when casting `fp32 -> fp16/bf16/int8` (especially quantization: ties-to-even + clamp).
- **CRITICAL same-type `Cast(..., CAST_RINT)` trap in C++ templates**: calling `AscendC::Cast(dst, src, RoundMode::CAST_RINT, cnt)` when BOTH `src` and `dst` are `float` (`fp32 -> fp32`) is **NOT a no-op** — it rounds floating-point values to integers (e.g., quantizing softmax probabilities in `[0, 1]` into `{0, 1}`)! In templated kernels (`template <typename T>`), ALWAYS guard same-type casts with `if constexpr (std::is_same_v<DstT, SrcT>) { /* direct copy / DataCopy / Muls(..., 1.0f) */ } else { Cast(..., RoundMode::CAST_RINT, ...); }`.
- **Check reference NaN/Inf first**: always read `task_card/reference_audit.md`. If a specific workload's reference itself outputs `NaN`/`Inf`, do NOT corrupt candidate math to match it.

## Long-Axis Reductions: Softmax & Normalization Patterns

- **Online Softmax / Multi-pass Softmax (for rows > UB tile)**:
  - Never compute `exp(x)` directly without subtracting `row_max`.
  - **All-masked row guard (`row_max == -inf` or sentinel `-FLT_MAX`)**: if every element in a row is masked to `-inf` (or a huge negative sentinel like `-3.4e38`), `x - row_max` produces `NaN` or `+3.4e38` overflow!
  - Safe rule: guard `row_max <= -1e37` (or `isinf(row_max)`) before `Adds(..., -row_max)` / `Exp`, and handle `sum_exp == 0` according to `definition.reference` (typically output `0` or uniform mean matching reference).
  - When merging online softmax tiles `(m1, l1)` and `(m2, l2)`, guard `-inf` so `exp(m1 - m_new)` never evaluates `(-inf) - (-inf)`.
- **Variance / Mean (LayerNorm, GroupNorm, InstanceNorm, AdaIN)**:
  - **Never** use one-pass `E[x^2] - E[x]^2` on large shapes or fp16 inputs: catastrophic cancellation causes negative variance -> `sqrt(<0) = NaN`, and `x^2` overflows fp16 (`> 65504`).
  - Use **FP32 two-pass** (`Pass 1`: `mean`, `Pass 2`: `mean((x - mean)^2)`) or **FP32 Welford** merging across tiles, then `rsqrt(max(var, 0.0f) + eps)` matching exact `eps` placement in `definition.reference`.

## Sorting, TopK & Masking Sentinel Safety

- Check exact `k` boundaries: `k == 0`, `k == axisLen`, `axisLen < 32B` (needs padded window).
- Sentinel values (`-inf`, `+inf`, `-1`) used to pad non-aligned tails **must never** be selected into valid output positions or written back to GM.
- Preserve tie-breaking and `NaN` ordering rules defined by `definition.reference`.

## Indexing, Gather, Scatter & Routing Patterns

- Support both `int32` and `int64` index dtypes if present in `task_card/cases.csv`.
- Normalize negative indices (`idx = idx < 0 ? idx + dimSize : idx`) when reference allows them.
- **Bounds guard**: never multiply an unvalidated index into a GM byte offset (causes `507015`/`507033` hardware exception).
- **Avoid write-race corruption**: for routing / scatter / finalize ops, prefer **output-owner parallelism (gather view)** where each core exclusively owns disjoint output rows/elements; only use input-parallel scatter when combined with explicit atomic accumulation (`SetAtomicAdd`) or pre-computed conflict-free routing tables.

## Debugging Complex Multi-Stage & Fused Operators

- **Opaque `torch_npu.npu_*` reference semantics probing**: when `task_card/reference.py` calls an opaque fused API and only a specific `(layout, dim, mode, attr)` subset exhibits structured row/block mismatches, do **NOT** guess or oversimplify window/indexing rules into a single branch. Run a tiny synthetic impulse / one-hot / single-column mask probe against `reference.py` to measure the exact index and window mapping directly.
- **Discrete-selection (`TopK` / `ArgMax` / routing) 1-ULP tie-flip**: when only a tiny fraction of rows (<1%) show whole-block output jumps while candidate and reference share identical finite value ranges (zero NaN/Inf), compare the upstream score/index stage against `reference.py` before modifying downstream compute — 1–2 ULP score differences (e.g., Vector `ReduceSum` vs Cube GEMM) can flip tied top-k indices and swap entire downstream blocks; align the upstream reduction precision/unit and tie-breaking order.
