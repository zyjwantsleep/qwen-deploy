# Selected-old KV scratch attention prototype

## Scope

This is an offline scratch-gather prototype.  It does not modify the default
attention kernel or the runtime decode path.

Pipeline:

1. structured retrieval selects old chunks
2. KV block table marks their blocks as `quantized_candidate` / `selected_old`
3. selected old KV is packed to INT8 offline
4. selected old KV is unpacked into temporary scratch
5. scratch-selected-old KV is concatenated with recent BF16 KV
6. reference attention runs on the temporary contiguous KV

## Result

Output:

- `qfast/profiles/selected_old_kv_scratch_attention_latest.json`

## 8k Profile

| layer | old tokens | recent tokens | recent-only mean abs | scratch INT8 mean abs | scratch INT8 cosine | gather ms | scratch attn ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1024 | 1024 | 0.028524 | 0.000190 | 0.99999982 | 42.5216 | 10.1867 |
| 7 | 1024 | 1024 | 0.050610 | 0.000196 | 0.99999994 | 33.3266 | 9.3670 |
| 11 | 1024 | 1024 | 0.049501 | 0.000132 | 0.99999994 | 31.1888 | 9.5508 |
| 15 | 1024 | 1024 | 0.064839 | 0.000183 | 0.99999982 | 31.1187 | 9.4841 |

Mean old KV INT8 ratio vs BF16:

- `0.5078125`

## Interpretation

The scratch-gather prototype shows:

- selected old KV adds useful signal versus recent-only
- INT8-selected-old scratch stays extremely close to raw selected-old+recent
- the temporary contiguous scratch path is feasible for experimentation

The gather step is currently CPU-side and dominates the prototype cost, so this
is still a validation path, not a production speedup.

## Decision

The scratch prototype is good enough to justify a next step:

1. keep it env-gated
2. test on more targets/layers if needed
3. only then consider a real attention-kernel path that can consume selected old
   KV blocks directly without building a CPU scratch concat each time
