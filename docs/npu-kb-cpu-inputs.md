# NPU KernelBench CPU input generation patch

The external package is not a git checkout here, so this records the change.

File:

```
/home/yiding/npu-kernelbench/src/npu_kernelbench/evaluator/generator.py
```

## Change

At the start of `gen_inputs`:

```python
import os

target_dev = torch.device(device)
cpu_inputs = (
    os.environ.get("NPU_KB_INPUT_CPU", "").lower() in ("1", "true", "yes")
    and target_dev.type == "npu"
)
dev = torch.device("cpu") if cpu_inputs else target_dev
```

At the end, before `return out`:

```python
if cpu_inputs:
    def _move(value):
        if isinstance(value, torch.Tensor):
            return value.to(target_dev, non_blocking=False)
        if isinstance(value, list):
            return [_move(item) for item in value]
        return value
    return [_move(value) for value in out]
return out
```

## Why

L3 large-shape generation used:

```
aclnnInplaceUniform
DSARandomUniform
507034 vector core timeout
```

CPU generation avoids the NPU uniform kernel timeout.

## Verification

```
BatchMatmul official smoke: 1/1 passed
BatchMatmul full: 49/51
MatmulTransA: 50/50
MatmulBothTrans: 49/50
GroupedMatmul: 39/45
ConvStandard3d: 60/60
```

## Note

This changes only the device where the random tensor is created. Shape, dtype,
distribution, and seed remain from the workload spec.
