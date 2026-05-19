# Recent Raw + Old Retrieval Plan

This route targets long multi-turn conversations where the user wants longer
sessions, not strict full-context equivalence.

## Default Status

- Default qfast decode path stays unchanged.
- Recent conversation remains raw text and can continue to use the current
  raw KV / splitseq / stable decode route.
- Older conversation is not blindly appended to the prompt.
- Retrieval is a conversation-layer planner, not a CUDA/runtime default path.

## Policy

1. Keep the latest raw window, usually 4k or 8k tokens.
2. Archive older messages into chunks, usually 512 or 1024 tokens.
3. Store per chunk:
   - short summary
   - keywords
   - simple entities
   - turn range
   - token range estimate
4. For each new user input, retrieve top-k old chunks with BM25-style keyword
   scoring.
5. Build a fresh prompt:
   - system prompt
   - older conversation summary
   - retrieved old chunks
   - recent raw messages
   - current user message
6. If the prompt exceeds budget, shrink in this order:
   - drop retrieved chunks from lowest rank
   - drop older global summary
   - trim oldest recent raw messages

## Why This Fits qfast Now

The current qfast bottleneck for very long multi-turn use is not only per-token
decode speed.  It is also the growing cost and fragility of keeping every old
turn as raw prompt/KV state.  This route reduces useless old-history prefill and
KV pressure while preserving a raw recent window for local coherence.

This is closer to the practical DS4/Lucebox direction:

- DS4-like: route state clearly and avoid scanning all old history.
- Lucebox-like: reduce effective prompt size before target-model work.
- qfast-specific: keep the stable decode kernels as-is until the conversation
  policy proves useful.

## Smoke Command

```bash
cd /home/zhao/projects/qwen-deploy
source envawq/bin/activate
python qfast/tools/plan_long_context_retrieval.py \
  --turns 96 \
  --raw-recent-tokens 4096 \
  --chunk-token-target 768 \
  --top-k 4 \
  --max-prompt-tokens 12288 \
  --out qfast/profiles/long_context_retrieval_plan_latest.json
```

Latest smoke result:

- prompt tokens estimate: about 5.1k
- recent raw tokens: 4096
- retrieved old context: about 285 tokens
- older summary: about 225 tokens
- archived chunks: 2

## Next Regression

Compare two paths on the same synthetic multi-turn transcript:

- Pure raw long context: feed everything until 12k/16k/24k.
- Retrieval prompt: keep 4k/8k recent raw plus top-k old chunks.

Measure:

- prompt tokens
- prefill wall time
- decode ms/token
- peak VRAM
- failure point / OOM point
- answer quality on old-history questions

Do not make retrieval default until it passes both speed/stability and quality
checks.

## Recent Window Sweep

Command:

```bash
cd /home/zhao/projects/qwen-deploy
source envawq/bin/activate
QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=0 QFAST_FULL_ATTN_SPLITSEQ_TILE=64 \
python qfast/tools/sweep_recent_window_retrieval.py \
  --budgets 6144,8192 \
  --recent-windows 1024,2048,4096,8192 \
  --turns 220 \
  --chunk-token-target 768 \
  --top-k 4 \
  --decode-tokens 32 \
  --out qfast/profiles/recent_window_sweep_latest.json
```

Latest result:

- all 8 qfast runs passed
- no fallback/window path triggered
- prompt evidence for old and recent facts:
  - 1k, 2k, 4k recent windows: old `3/3`, recent `3/3`
  - 8k recent window: old `0/3`, recent `3/3`
- 6k budget:
  - 1k recent: 3019 prompt tokens, 17.30 ms/token prefill, 50.01 ms/token decode
  - 2k recent: 4107 prompt tokens, 19.62 ms/token prefill, 54.29 ms/token decode
  - 4k recent: 6105 prompt tokens, 24.07 ms/token prefill, 63.61 ms/token decode
  - 8k recent: 6141 prompt tokens, old retrieval dropped
- 8k budget:
  - 1k recent: 3019 prompt tokens, 17.07 ms/token prefill, 48.84 ms/token decode
  - 2k recent: 4107 prompt tokens, 19.55 ms/token prefill, 53.98 ms/token decode
  - 4k recent: 6331 prompt tokens, 24.62 ms/token prefill, 64.40 ms/token decode
  - 8k recent: 8189 prompt tokens, old retrieval dropped

Current policy read:

- `2048` recent tokens is the best conservative default candidate for 6k/8k
  prompt budgets.
- `4096` recent tokens is viable when recent local coherence matters more and
  the extra prefill/decode cost is acceptable.
- `8192` recent tokens is too large for 6k/8k retrieval prompts because it
  crowds out old-history recall.
