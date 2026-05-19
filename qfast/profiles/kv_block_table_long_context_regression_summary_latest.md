# KV block table long-context regression

## Scope

This regression checks KV block table consistency and table-entry-based INT8
profiling.  It does not enable runtime KV quantization and does not change the
default decode path.

Targets: 8k / 16k / 24k.  
Paths: normal / fallback / windowed.  
Recent window: 2048 tokens.  
Selected old window: first 4096 logical tokens.

## Result

| target | path | table validation | note |
| ---: | --- | --- | --- |
| 8192 | normal | pass | chunk prefill + normal dispatch entries are consistent |
| 8192 | fallback | pass | chunk prefill + fallback entries are consistent |
| 8192 | windowed | pass | overwritten physical slots are marked released |
| 16384 | normal | fail | `qfast fast argmax generate failed: 1481` |
| 16384 | fallback | fail | `qfast full layer failed: 151` |
| 16384 | windowed | pass | logical recent maps to physical window slots |
| 24576 | normal | fail | `qfast fast argmax generate failed: 1481` |
| 24576 | fallback | fail | `qfast full layer failed: 151` |
| 24576 | windowed | pass | logical recent maps to physical window slots |

## INT8 table-entry dump check

All passing cases dumped real KV through KV block table entries, not logical
range guessing.  Sampled statuses include `recent_raw`, `selected_old`, and
`unrelated_old`.

Worst sampled attention error across passing cases:

- max mean abs: `0.004570`
- min cosine: `0.99996161`

The largest sampled error is from windowed recent entries where logical
positions such as `16383..16384` and `24575..24576` map to physical
`2048..2049`.  This is the mapping the table was meant to expose.

## Decision

The KV block table is consistent enough for table-driven offline INT8 profiling
on the passing paths.  It is not yet enough to attach default/runtime old KV
INT8, because 16k/24k normal and fallback decode still fail before a complete
table can be validated.

Next safe step: keep old KV INT8 as offline/table-driven only, and fix the
16k/24k normal/fallback decode boundaries (`1481` and `151`) or restrict the
future env-gated candidate to the validated windowed path first.
