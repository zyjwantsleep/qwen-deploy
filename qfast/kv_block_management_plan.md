# Simplified KV Block Management

This is a qfast planning layer inspired by vLLM-style block accounting, but it
does not implement paged attention yet.

## Current Scope

The first version only handles:

- block records
- KV memory budget estimates
- raw block reuse decisions
- old block compression/eviction plans
- explicit reasons for each block decision

It does not move KV cache pointers, change attention kernels, or make graph
replay/paged attention default.

## Block States

- `keep_raw`: resident raw KV should be preserved.
- `compress`: old reusable history can be represented by a compressed form
  later, such as summary, low-bit KV, or retrieval metadata.
- `evict`: block is not needed under the current budget.

Decision priority:

1. pinned blocks, usually system prefix
2. recent raw window
3. selected old blocks from retrieval
4. reusable old blocks that fit the raw budget
5. compress or evict the rest

## Smoke Commands

```bash
cd /home/zhao/projects/qwen-deploy
source envawq/bin/activate

python qfast/tools/plan_kv_blocks.py \
  --tokens 24576 \
  --block-tokens 512 \
  --recent-window-tokens 8192 \
  --budget-mib 1536 \
  --kv-cache-dtype bf16 \
  --compression-ratio 0.25 \
  --selected-blocks 0,4,8 \
  --out qfast/profiles/kv_block_plan_24k_latest.json

python qfast/tools/plan_kv_blocks.py \
  --tokens 32768 \
  --block-tokens 512 \
  --recent-window-tokens 8192 \
  --budget-mib 1536 \
  --kv-cache-dtype fp8 \
  --compression-ratio 0.25 \
  --selected-blocks 0,4,8 \
  --out qfast/profiles/kv_block_plan_32k_fp8_latest.json
```

## Latest Planning Result

With bf16 full-attention KV at about `0.125 MiB/token`:

- 24k tokens with 1536 MiB KV budget keeps about 12k raw tokens.
- 32k tokens with 1536 MiB KV budget also keeps about 12k raw tokens.
- Old unselected blocks must be evicted unless a real compressed storage path is
  attached.

With fp8/int8 KV at about `0.0625 MiB/token`:

- 32k tokens with 1536 MiB KV budget can keep about 24k raw tokens.

## Next Steps

1. Feed retrieval-selected chunk ids into `selected_block_ids`.
2. Connect the plan to conversation prompt construction:
   - raw recent blocks stay in prompt/KV
   - selected old blocks become retrieved context
   - evicted blocks remain only in durable transcript storage
3. Add a real compressed block representation.
4. Only after the policy is stable, add KV quantization or paged attention
   kernels.

## Retrieval-To-Block Planning

`qfast/tools/plan_retrieval_kv_blocks.py` maps retrieval chunks back to KV
block ids.  This lets qfast answer a practical question before implementing
kernel changes:

> How much raw KV is needed for recent window + retrieved old blocks, and how
> much unrelated old history can be released?

Example:

```bash
cd /home/zhao/projects/qwen-deploy
source envawq/bin/activate

python qfast/tools/plan_retrieval_kv_blocks.py \
  --targets 12288,24576,32768 \
  --turns 260 \
  --raw-recent-tokens 8192 \
  --chunk-token-target 768 \
  --top-k 4 \
  --block-tokens 512 \
  --budget-mib 1024,1536,2048 \
  --kv-cache-dtypes bf16,fp8 \
  --compression-ratio 0.25 \
  --out qfast/profiles/retrieval_kv_block_plan_latest.json
```

Latest result:

- retrieval selected blocks: `2,3,4,5,6,7,10,11`
- selected old raw KV: about 4096 tokens
- bf16 1536 MiB is slightly too small for pinned + 8k recent + 4k selected raw
  (`~1600 MiB` effective)
- bf16 2048 MiB can keep 16k raw tokens and release:
  - about 1024 MiB at 24k
  - about 2048 MiB at 32k
- fp8 1536 MiB can keep:
  - all 24k raw tokens
  - about 24k raw tokens at 32k, releasing about 512 MiB

This confirms the next useful kernel-facing optimization is FP8/INT8 KV or a
real compressed/disk representation for old unselected blocks.  Full paged
attention is still not required for this planning stage.

## Old KV INT8 Offline Validation

Current implementation:

- `qfast/runtime/old_kv_int8.py`
- `qfast/tools/profile_old_kv_int8.py`

This is an offline reference path only.  It does not change qfast runtime,
attention dispatch, cache pointers, graph replay, or any default kernel.

Command:

```bash
cd /home/zhao/projects/qwen-deploy
source envawq/bin/activate

python qfast/tools/profile_old_kv_int8.py \
  --tokens 512,1024,2048 \
  --contexts 16384,24576,32768 \
  --recent-tokens 2048 \
  --selected-old-tokens 4096 \
  --out qfast/profiles/old_kv_int8_profile_latest.json
```

Latest offline result with symmetric per-vector INT8:

- K/V mean absolute reconstruction error: about `0.00298`
- attention output mean absolute error: `0.000066` to `0.000129`
- attention output cosine similarity: about `0.999975`
- INT8 storage with per-vector FP32 scales is about `50.8%` of BF16 KV

Mixed policy estimate:

- recent 2048 tokens stay BF16
- selected old 4096 tokens use INT8
- unrelated old blocks are released or moved to durable storage

| context | all BF16 KV | mixed KV | saved |
| --- | ---: | ---: | ---: |
| 16k | 2048 MiB | 516 MiB | 1532 MiB |
| 24k | 3072 MiB | 516 MiB | 2556 MiB |
| 32k | 4096 MiB | 516 MiB | 3580 MiB |

Next gate before runtime integration:

1. Repeat with captured real qfast KV ranges instead of synthetic random KV.
2. Compare full-attention outputs on real layer snapshots.
3. Only then add an env-gated runtime candidate such as
   `QFAST_OLD_KV_QUANT=int8`.

## Real KV Validation

The first real runtime dump uses:

- `qfast/runtime/real_kv_dump.py`
- `qfast/tools/profile_real_old_kv_int8.py`

It captures actual full-attention KV blocks from qfast after a real
prefill/decode run, then re-evaluates INT8 pack/unpack on those blocks.

Latest real run:

- prompt: 4096 tokens
- decode: 8 tokens
- layers: 3, 7, 11, 15
- recent window: 2048
- selected old target: 4096 tokens

Observed real-KV error band:

- K/V mean abs error: roughly `0.012-0.016`
- attention output mean abs error: roughly `0.0003-0.0033`
- attention output cosine similarity: roughly `0.99995-0.999999`
- INT8 storage ratio vs BF16: `0.5078`

That is still in the same general band as the synthetic reference and is a good
sign for proceeding to an env-gated runtime candidate later.
