# Official Ascend C Operator Libraries & Examples Directory

Holds locally synced official Huawei CANN operator libraries and Ascend C examples (`ops-nn`, `ops-math`, `ops-transformer`, `ops-cv`, `cann-samples`, `asc-devkit/examples`).

Automatically indexed into the dedicated `examples` table in `../index/kb.sqlite` by `src/scripts/build_ascendc_kb.py` and searchable via:

```bash
python3 src/scripts/query_kb.py example "<operator or Ascend C API>"
```

To sync official docs + operator libraries on the NPU server:

```bash
python3 src/scripts/sync_ascendc_docs.py --group all
```
