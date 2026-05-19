# Text + KV block index plan

## Scope

This pass adds a Python-level bridge between old-history text retrieval and the
KV block table.  It does not change attention, CUDA kernels, or the default
decode path.

## What is tracked

Each archived text chunk records:

- token range
- summary
- keywords
- entities
- key facts
- matched KV block ids

Each matched KV block table entry already records:

- layer
- logical token range
- physical KV range
- write path
- validity
- state label

## Sample run

Command:

```bash
python qfast/tools/plan_text_kv_block_index.py \
  --turns 220 \
  --recent-tokens 2048 \
  --chunk-token-target 512 \
  --kv-block-tokens 512 \
  --top-k 4 \
  --out qfast/profiles/text_kv_block_index_plan_latest.json
```

Result:

- archived chunks: 20
- selected chunks: 4
- decisions:
  - `quantize_candidate`: 4
  - `spill_or_summary_only`: 16

## Decision

The first-stage route is now clear:

1. Keep recent raw KV as `recent_raw`.
2. Archive old text chunks with summary/keywords/entities/facts.
3. Retrieve old chunks from the text index on new user input.
4. Map retrieved chunks to real KV block table entries.
5. Mark selected old KV as `quantized_candidate` or `selected_old`.
6. Mark unselected old KV as `spilled` or summary-only.

Next safe work is A/B validation with real long chats: compare raw long context
against recent raw + retrieved text + table-driven KV state planning.  Runtime
attention should still not read discontiguous selected old KV blocks until that
policy proves useful.
