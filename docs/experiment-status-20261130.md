# Experiment status 2026-11-30

## 1. Current running work

7 cards are running the 5h-budget retry:

```
MoeFinalizeRouting      L2
SwigluQuant             L2
GroupedMatmul           L3
BatchMatmul             L3
MatmulBothTrans         L3
MatmulTransB            L3
MoeInitRouting          L2
```

Card 6 (`Adain`) was skipped because `device_probe` hung.

All tasks use:

```
--task-budget 18000
--full-timeout 2400
TMPDIR=/home/yiding/tmp
NPU_KB_INPUT_CPU=1
```

## 2. Current best results

### L1/L2

```
49/63 strict = 77.8%
49/58 valid = 84.5%
```

### L3

```
6/10
```

Passed:

```
ConvDepthwise2d
ConvStandard1d
ConvStandard2d
ConvTranspose2d
MatmulTransA
ConvStandard3d
```

Remaining:

```
BatchMatmul       49/51
MatmulBothTrans   49/50
GroupedMatmul     39/45
MatmulTransB      16/50
```

### L4

```
1/14 (partial)
```

Passed:

```
LinearAttention
```

L4 is not all run; 3 tasks were skipped/blocked.

## 3. Why L3 environment errors happened

The 507034 errors were:

```
aclnnInplaceUniform
DSARandomUniform
Vector core execution timed out
```

This is input generation on NPU, not reference or candidate math.

The fix is to generate the same workload tensors on CPU and copy them to NPU:

```
CPU rand/randn/uniform
-> .npu()
-> reference + candidate
```

After this change, `BatchMatmul` reached 49/51 instead of 0/51.

## 4. Why L4 has many "environment" errors

L4 environment is not one cause:

```
Mamba2Fwd: candidate kernel AICore timeout
ChunkKdaFwd: reference aclnnSub 507034
QuantMatmul / FFN: 507014 aicore timeout
```

So L4 contains:

```
candidate kernel timeout
reference op timeout
real device/stream issue
```

These should not all be counted as device failures.

## 5. Time accounting

```
L1/L2 v1pass 31: 9h23 wall, avg 106min, 9 timeout
L1/L2 rest   32: 11h25 wall, avg 147min, 18 timeout
L3            5: 12.95 agent-hours, avg 155min, 2 timeout
L4           14: 39.87 agent-hours, avg 171min, 11 timeout
L3/L4 wall:      9h54
```

Wall clock is lower than agent-hours because 8 cards run in parallel.

## 6. What is already in the repo

- `src/scripts/explain_failure.py`
- `src/scripts/failure_analyst.py`
- `src/scripts/triage_agent.py`
- `src/scripts/checkpoint.py`
- `src/scripts/device_probe.py`
- `src/scripts/make_task_card.py` with `invalid_rules.md`
- `src/scripts/run_operator_agent.sh` with build gate and `/home/yiding/tmp`

External package change: `npu_kernelbench/evaluator/generator.py` adds
`NPU_KB_INPUT_CPU=1`; see `docs/npu-kb-cpu-inputs.md`.

## 7. Next

```
1. finish the current 5h tasks
2. check BatchMatmul/MatmulBoth/Grouped closure
3. L4 needs 4-6h pilot, not 3h
4. split L4 environment into candidate vs reference
```
