# Official Ascend / CANN Raw Documentation Directory

This directory holds original official documentation files (`.md`, `.rst`, `.txt`) synced from Huawei Ascend official repositories or exported from the Ascend Documentation Center (`hiascend.com`).

Everything placed here is automatically discovered and indexed by `src/scripts/build_ascendc_kb.py` into `../index/kb.sqlite`, with full local file paths preserved so agents can `read` the original document directly.

## Quick Sync (sparse-checkout docs only, zero operator `.cpp` leakage)

```bash
python3 src/scripts/sync_ascendc_docs.py
```

Default official sources synced (docs-only sparse checkout):
- `ascend-agent-skills` (`https://github.com/Ascend/agent-skills.git` — `ascendc*` / `catlass*` / `npu*` / `prof*` docs)
- `ascendc-api-adv` (`https://gitee.com/ascend/ascendc-api-adv.git` — `docs/` and `README.md` only)
- `catlass` (`https://gitee.com/ascend/CATLASS.git` — `docs/` and `README.md` only)

You can also drop exported CANN 8.3.RC1 Markdown/RST/TXT guides directly into any subdirectory here and re-run `python3 src/scripts/build_ascendc_kb.py`.
