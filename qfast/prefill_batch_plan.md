# QFast Batched Prefill Plan

## Current State

Current qfast prefill is still token-by-token:

1. Load one token embedding into `hidden_a`.
2. Run all 32 decoder layers for that token.
3. Repeat for the next token.

`qfast_prefill_ids_bf16_f32` only moves this loop from Python to C/CUDA. It does not change the algorithm, so speed is nearly identical to Python append prefill.

Measured on the 63-token benchmark prompt:

- Python append prefill: about `1.628s`
- C prefill loop: about `1.626s`

So the bottleneck is not Python. The bottleneck is that every prompt token runs the whole decoder as a separate decode step.

## Why Mature Frameworks Are Faster

Mature frameworks use layer-wise/chunked prefill:

1. Embed a chunk of tokens into a matrix `[T, H]`.
2. For layer 0, process all `T` tokens together.
3. For layer 1, process all `T` tokens together.
4. Continue through all layers.

This lets kernels become matrix/matrix or many-row kernels instead of many tiny vector kernels. It also improves GPU occupancy and reduces launch overhead.

## Qwen3.5-4B Constraint

Qwen3.5-4B is hybrid:

- 32 total layers
- 24 linear-attention layers
- 8 full-attention layers: layers `3, 7, 11, 15, 19, 23, 27, 31`

This means batched prefill has two different problems:

- Full attention prefill can use causal attention over `[T, T]` within a chunk and write KV cache.
- Linear attention prefill has recurrent state and convolution state, so it needs a scan/chunked recurrent implementation, not just parallel independent tokens.

## Practical Implementation Stages

### Stage 1: Batched Embedding and Buffers

Add prefill buffers:

- `prefill_a`: `[chunk, hidden]`
- `prefill_b`: `[chunk, hidden]`
- per-layer temporary buffers sized by chunk

Add a kernel:

- `qfast_embedding_lookup_bf16_batch`
- input: token IDs `[T]`
- output: hidden matrix `[T, H]`

This alone will not speed up much, but it is required infrastructure.

Status:

- Implemented `qfast_embedding_lookup_bf16_batch_f32`.
- Implemented row-wise `qfast_rms_norm_rows_f32`.
- Runtime now allocates first-stage chunk buffers:
  - `prefill_a`: `[64, hidden]`
  - `prefill_b`: `[64, hidden]`
  - `prefill_partial`: `[64, 8]`
  - `prefill_mid`: `[64, intermediate]`
  - `prefill_mlp`: `[64, hidden]`
- Test: `qfast/tests/test_qfast_batched_embedding_norm.py`.
  - embedding max abs err: `0.0`
  - RMSNorm max abs err: about `1.6e-6`

### Stage 2: Batched RMSNorm/Add/MLP

Implement row-wise versions of the easy kernels:

- RMSNorm over `[T, H]`
- residual add over `[T, H]`
- INT4 MLP projections for multiple rows

This is the first place where real prefill speed can improve, because MLP is a large part of per-layer compute.

Status:

- Implemented `qfast_int4_tile8x64_mlp_batch_f32`.
- Test: `qfast/tests/test_qfast_batched_mlp.py`.
  - batch=4 output matches per-token MLP exactly in the smoke test.
- Benchmark: `qfast/bench/bench_batched_mlp.py`.
  - batch=16: about `4.06 ms/batch`, or `0.254 ms/token`.
  - per-token MLP baseline is about `0.395 ms/token`.
  - This confirms batched prefill can improve MLP throughput once the layer-wise prefill path exists.

### Stage 3: Full-Attention Batched Prefill

For full-attention layers:

- Compute Q/K/V for all chunk tokens.
- Apply q/k norm.
- Write all K/V rows into cache.
- Run causal attention over the current chunk plus previous cache.

This is similar to FlashAttention-style prefill, but can start with a simpler fixed-shape kernel.

### Stage 4: Linear-Attention Chunked Prefill

For linear-attention layers:

- Process the conv1d state over the chunk.
- Update recurrent state across tokens in order.
- Use a chunk scan/prefix method to avoid fully serial token loops.

This is the hardest part. A first version can keep a serial scan inside one C/CUDA layer function, then optimize to block-level parallel scan later.

Status:

- Implemented batched linear-attention projection API:
  - `qfast_linear_attention_proj_batch_f32`
  - computes `qkv`, `z`, `a`, and `b` projections for input `[T, H]`
- Test: `qfast/tests/test_qfast_batched_linear_proj.py`.
  - batch=4 output matches the existing single-token projection path exactly.
- Benchmark: `qfast/bench/bench_batched_linear_proj.py`.
  - old single-token projection group: about `0.2466 ms/token`.
  - batch=16 projection group: about `2.105 ms/batch`, or `0.1316 ms/token`.
  - This is about `1.87x` faster for the projection front-half.
- Remaining hard part: conv/state update and recurrent scan over the chunk.
- Added first sequential chunk-scan API:
  - `qfast_linear_attention_scan_batch_f32`
  - input: batched `mixed/qkv`, `a`, `b`, and `z`
  - output: batched `core`
  - internally still scans tokens in order to preserve existing math exactly
- Test: `qfast/tests/test_qfast_batched_linear_scan.py`.
  - batch=4 output matches repeated batch=1 calls exactly.
- Benchmark: `qfast/bench/bench_batched_linear_scan.py`.
  - batch=1: about `0.0425 ms/token`.
  - batch=16: about `0.0428 ms/token`.
  - No real speedup yet because this is still a serial scan internally.
- Added generic batched INT4 GEMV API:
  - `qfast_int4_tile8x64_gemv_batch_f32`
  - needed for `out_proj` over `core[T, 4096] -> attn_out[T, 2560]`
- Test: `qfast/tests/test_qfast_gemv_batch.py`.
  - batch=4 output matches repeated single-token GEMV exactly.
- Benchmark: `qfast/bench/bench_gemv_batch.py`.
  - batch=16 out-projection shape `2560 x 4096`: about `0.6976 ms/batch`, or `0.0436 ms/token`.
- Added complete linear-attention chunk layer API:
  - `qfast_add_rows_f32`
  - `qfast_linear_layer_chunk_int4_tile8x64_f32`
  - covers input RMSNorm, `qkv/z/a/b`, conv/state scan, out projection, residual, post RMSNorm, INT4 MLP, and final residual
- Test: `qfast/tests/test_qfast_linear_layer_chunk.py`.
  - batch=3 output matches repeated single-token `qfast_linear_layer_int4_tile8x64_f32` exactly.
- Benchmark: `qfast/bench/bench_linear_layer_chunk.py`.
  - old single-token linear layer: about `0.813 ms/token`.
  - batch=16 chunk linear layer: about `7.59 ms/batch`, or `0.474 ms/token`.
  - This is about `1.7x` faster for a full linear-attention layer.

### Stage 5: Chunked Prefill Scheduler

Add:

- `qfast_prefill_chunked_f32(token_ids, chunk_size)`
- choose chunk size based on VRAM, e.g. `32`, `64`, or `128`
- after prefill, leave the last hidden state ready for decode

Status:

- Added first scheduler entry for a real linear-attention prefix:
  - `qfast_prefill_linear_prefix_chunk_bf16_f32`
  - Python runtime method: `prefill_linear_prefix_chunk_bf16_to_current`
  - This currently supports only a prefix made entirely of linear-attention layers with INT4 MLP.
- For Qwen3.5-4B, this covers layers `0, 1, 2`; layer `3` is full-attention and still needs a chunk path.
- Test: `qfast/tests/test_qfast_prefill_linear_prefix_chunk.py`.
  - token batch through first 3 layers matches old token-by-token execution exactly.
- Benchmark: `qfast/bench/bench_prefill_linear_prefix_chunk.py`.
  - 32 tokens, first 3 layers:
    - token-by-token: about `83.80 ms`, `2.62 ms/token`
    - chunk: about `51.61 ms`, `1.61 ms/token`
    - speedup: about `1.62x`
- Added first full-attention chunk wrapper:
  - `qfast_full_layer_chunk_bf16_attn_int4_mlp_f32`
  - internally still runs tokens sequentially, but accepts `[T,H]` and updates KV `seq` correctly
  - test: `qfast/tests/test_qfast_full_layer_chunk.py`, `max_abs_err: 0.0`
- Added mixed prefix chunk scheduler:
  - `qfast_prefill_prefix_chunk_bf16_f32`
  - Python runtime method: `prefill_prefix_chunk_bf16_to_current`
  - covers Qwen3.5 layers `0, 1, 2, 3`, crossing the first full-attention layer
  - test: `qfast/tests/test_qfast_prefill_prefix_chunk.py`, `max_abs_err: 0.0`
- Benchmark: `qfast/bench/bench_prefill_prefix_chunk.py`.
  - 32 tokens, first 4 layers:
    - token-by-token: about `116.41 ms`, `3.64 ms/token`
    - chunk: about `81.79 ms`, `2.56 ms/token`
    - speedup: about `1.42x`
- Extended the mixed prefix scheduler across all 32 layers:
  - test: `qfast/tests/test_qfast_prefill_prefix_chunk_full32.py`
  - 2-token full 32-layer chunk prefill matches token-by-token with `max_abs_err: 0.0`
- Benchmark: `qfast/bench/bench_prefill_prefix_chunk_full32.py`.
  - 16 tokens, 32 layers:
    - token-by-token: about `424.25 ms`, `26.52 ms/token`
    - chunk: about `315.78 ms`, `19.74 ms/token`
    - speedup: about `1.34x`
  - 32 tokens, 32 layers:
    - token-by-token: about `868.38 ms`, `27.14 ms/token`
    - chunk: about `626.66 ms`, `19.58 ms/token`
    - speedup: about `1.39x`
- Wired `QFastSession.prefill_ids()` to the full chunk scheduler:
  - test: `qfast/tests/test_qfast_session_chunk_prefill.py`
  - session chunk prefill matches append-token state and next-token result.
  - 63-token long-agent prompt prefill improved to about `1.217s`.
- Started replacing full-attention sequential internals with batched building blocks:
  - added `qfast_bf16_gemv_batch_f32`
  - added exported single BF16 GEMV API `qfast_bf16_gemv_f32` for comparison
  - test: `qfast/tests/test_qfast_bf16_gemv_batch.py`
  - benchmark: `qfast/bench/bench_bf16_gemv_batch.py`
  - layer 3 `q_proj` shape `8192 x 2560`, batch=16:
    - single-token BF16 GEMV: about `0.240 ms/token`
    - batched BF16 GEMV: about `2.511 ms/batch`, `0.157 ms/token`
    - speedup: about `1.53x`
- Wired batched Q/K/V projection into full-attention chunk:
  - added `qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32`
  - `qfast_prefill_prefix_chunk_bf16_f32` now uses this path for full-attention layers
  - `QFastRuntime.prefill_prefix_chunk_bf16_to_current()` now passes `[chunk,Q/K/V]` scratch buffers
  - tests:
    - `qfast/tests/test_qfast_full_layer_chunk.py`, `batched_qkv_max_abs_err: 0.0`
    - `qfast/tests/test_qfast_prefill_prefix_chunk.py`, `max_abs_err: 0.0`
    - `qfast/tests/test_qfast_prefill_prefix_chunk_full32.py`, `max_abs_err: 0.0`
    - `qfast/tests/test_qfast_session_chunk_prefill.py`, hidden error `0.0`, next token unchanged
  - 32-token full 32-layer prefill remains about `1.39x` faster than token-by-token in the latest run:
    - token-by-token: about `878.32 ms`
    - chunk: about `630.32 ms`
    - speedup: about `1.39x`
  - Current bottleneck moved past Q/K/V projection into full-attention cache scan, O projection, and MLP.
- Extended the full-attention chunk batch region past Q/K/V:
  - the full-attention chunk now stores gated attention for the whole chunk as `[T, full_flat]`
  - O projection now uses `qfast_bf16_gemv_batch_kernel`
  - residual add, post RMSNorm, INT4 MLP, and final residual add now run over `[T,H]`
  - tests still match token-by-token exactly:
    - `qfast/tests/test_qfast_full_layer_chunk.py`
    - `qfast/tests/test_qfast_prefill_prefix_chunk.py`
    - `qfast/tests/test_qfast_prefill_prefix_chunk_full32.py`
    - `qfast/tests/test_qfast_session_chunk_prefill.py`
  - latest 32-token full 32-layer prefill:
    - token-by-token: about `899.91 ms`
    - chunk: about `573.81 ms`
    - speedup: about `1.57x`
  - latest 16-token full 32-layer run showed about `1.70x`, but that run should be repeated because timings varied.
- Reduced per-token full-attention scan launch overhead:
  - added `qfast_full_attention_store_cache_gated_kernel`
  - it fuses cache write, Q/K RMSNorm application, causal score scan, softmax, value scan, and gate activation for one token/head block
  - this keeps the token order unchanged, so it matches the previous path exactly
  - correctness:
    - `qfast/tests/test_qfast_full_layer_chunk.py`, all tracked intermediates still `0.0` max error
    - `qfast/tests/test_qfast_prefill_prefix_chunk_full32.py`, `max_abs_err: 0.0`
    - `qfast/tests/test_qfast_session_chunk_prefill.py`, hidden error `0.0`, next token unchanged
  - latest 32-token full 32-layer prefill:
    - token-by-token: about `881.45 ms`
    - chunk: about `557.30 ms`
    - speedup: about `1.58x`
  - 64-token full 32-layer prefill:
    - token-by-token: about `3531.10 ms`
    - chunk: about `1161.46 ms`
    - speedup: about `3.04x`

## Expected Impact

For short prompts like 63 tokens, gains may be modest.

For long prompts and agent sessions, this is one of the highest-value optimizations because it changes the compute shape from many tiny token steps to larger GPU work units.

Expected order of benefit:

1. Long prompt/system prompt prefill
2. Re-prefill after tool transcripts
3. Prefix-cache warmup
4. Multi-turn long-context sessions

## Key Risk

The linear-attention recurrent state must match token-by-token output. If the scan math changes order too much, generation quality or token IDs can diverge. Every stage needs comparison against the current token-by-token qfast path.

## Decode Follow-up

Decode optimization has started separately from prefill:

- single-token full-attention now uses the fused cache-write + gated-attention kernel
- linear/full decode layers now fuse residual add + RMSNorm sum-squares
- INT4 head C fast-generate path exists
- linear-attention decode now fuses `qkv`, `z`, `a`, and `b` projections in one launch
- current best BF16-head argmax decode test is about `32.0 tok/s`
- current INT4-head argmax decode test is about `32.1 tok/s`, but with more output drift/repetition

The next decode target is deeper linear-attention layer fusion or CUDA Graph capture, because Qwen3.5-4B has 24 linear-attention layers and they dominate decode time.
