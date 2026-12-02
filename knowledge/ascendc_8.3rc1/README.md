# Ascend C 8.3.RC1 local knowledge base

## Retrieval order

Use the smallest, most curated source first:

1. `cards/*.md` — T0/T1 distilled cards. Read these first.
2. `index/manifest.json` — check `cann_version`, coverage, and source status.
3. `query_kb.py symbol/error/search` — query the curated index.
4. Official raw docs under `raw_docs/` — only when the cards/index are insufficient.

Do not start by grepping raw docs or the entire CANN installation. Raw docs are
a fallback, not the first retrieval target.

## Index

- DB: `index/kb.sqlite`
- Manifest: `index/manifest.json`
- Header coverage includes `include/` and `tikcpp/tikcfw` (CANN kernel API),
  with symlinks followed.
- Operator examples depend on successful sync of the `ops-*` sources; if the
  example count is 0, `query_kb.py example` will return no matches.
