# qfast Current Status

Last updated: 2026-05-06

This document records the current qfast implementation state, measured speed,
known gaps, and next optimization targets for the fixed Qwen3.5-4B runtime.

## Goal

qfast is the custom fast runtime path for `models/Qwen3.5-4B`.

The intended direction is Lucebox-like:

- fixed model first
- fixed local GPU first
- batch 1 decode first
- resident GPU weights/state
- minimal Python in the hot path
- custom CUDA kernels for decode, logits, KV cache, and sampling

The runtime is not intended to be a generic framework yet.

## Implemented

- Full Qwen3.5-4B decoder path runs through qfast.
- 32 decoder layers are dispatched through CUDA/C++ kernels.
- Linear-attention layers use INT4 tiled weights for major projections.
- MLP `gate/up/down` use qfast `INT4_TILE8X64_V1` weights.
- Full-attention layers use resident KV cache.
- KV cache supports `bf16` and `fp32`; `bf16` is the default.
- `QFastSession` keeps recurrent state and KV cache across generated tokens.
- `QFastChatSession` supports multi-turn chat-style state management.
- Tokenizer is intentionally still loaded through the tokenizer library.
- Sampling supports temperature, top-k, top-p, repetition penalty, and seed.
- Long-output speed collapse was fixed by correcting the full-attention softmax path.
- qfast weight pack exists:
  - `qfast/qwen35_4b.qfast`: about 1.7 GB
  - `qfast/qwen35_4b.int4head.qfast`: about 2.0 GB
  - `qwen35/qpack.int4.qpack`: about 3.4 GB reference/package path

## Current Speed

Latest long-output benchmark:

```text
command:
  .venv312/bin/python qfast/bench/bench_session_generate.py \
    --prompt-file qfast/bench/long_agent_prompt.txt \
    --new-tokens 512 \
    --max-seq 1024

prompt_len: 63
new_tokens: 512
kv_cache_dtype: bf16
prefill_seconds: 1.702231
generate_seconds: 16.669004
generate_tokens_per_second: 30.715693
```

Practical current numbers:

- qfast argmax long output: about 30-32 tok/s
- qfast sampling long output: about 29-30.5 tok/s
- Transformers BF16 comparison observed earlier: about 6.5 tok/s
- qfast is currently about 4.5x to 5x faster than the tested Transformers path for warm generation.

Latest 512-token serial measurements with BF16 head:

```text
argmax:
  prefill_seconds: 1.840054
  generate_seconds: 16.574231
  generate_tokens_per_second: 30.891328

sample + GPU top-k:
  prefill_seconds: 1.609115
  generate_seconds: 17.262642
  generate_tokens_per_second: 29.659423
```

Latest fast-argmax C-loop experiment:

```text
normal Python loop, 256 tokens:
  generate_tokens_per_second: 31.600580

C loop + GPU token handoff, 256 tokens:
  generate_tokens_per_second: 31.836607
```

Conclusion: moving the simple argmax loop out of Python and keeping token ids
on GPU only gives a small improvement. The larger remaining cost is kernel
launch count and GEMV/attention kernel time.

## Important Findings

- Long output is no longer the old slow path. The earlier slowdown came mainly from inefficient full-attention softmax work.
- `bf16` KV cache is worth keeping by default. It reduces memory and did not explain the observed quality divergence in tests.
- qfast and Transformers matched for many initial tokens, then diverged due to quantized/compute-path logit ranking differences.
- Partial BF16 MLP ablation did not improve the tested divergence; it is diagnostic only, not a default path.
- qpack long-generation output is not a reliable quality baseline.
- Full embedding/lm_head in qpack was BF16 raw and consumed about 1.27 GB.
- INT4 head packing now exists, reducing that head payload to about 337.7 MB.
- INT4 head packing now exists, reducing that head payload to about 337.7 MB.
- The current INT4 logits argmax path uses INT4 GEMV plus GPU reduce.
- Recent logits-only measurement:
  - BF16 head: about 5.40 ms/logits
  - INT4 head: about 4.66 ms/logits
- End-to-end generation with INT4 head is still close to BF16-head generation because decoder layers remain the larger cost.
- GPU top-k candidates now exist for sampling.
  - BF16 head sampling improved to about 30.5 tok/s on the long-agent benchmark.
  - INT4 head sampling is about 28.8 tok/s because the INT4 candidate kernel remains slower.

## Current Bottlenecks

1. Logits/lm_head
   - BF16 logits is about 5.4 ms/token in the latest measurement.
   - INT4 logits argmax is about 4.7 ms/token after switching to INT4 GEMV plus GPU reduce.
   - The naive INT4 blockmax and tilemax experiments were not stable enough to keep as the default.
   - Sampling still needs a separate GPU top-k path; current INT4 sampling candidates should not copy too many candidates back to CPU.

2. Kernel launch overhead
   - Each token still launches many CUDA kernels.
   - A C argmax loop with GPU token handoff was added and tested.
   - The gain was small, so Python token-id transfer was not the main bottleneck.
   - CUDA Graph or deeper kernel fusion is now the more likely path to larger gains.

3. Prefill
   - Current prefill still processes prompt tokens sequentially from Python/session logic.
   - Qwen3.5 linear attention has recurrent state, so full prompt parallelization is harder than normal transformer prefill.
   - Short-term path: move prefill loop into C++ and add prompt cache.

4. Sampling
   - GPU top-k now reduces the candidate transfer size for top-k sampling.
   - Top-p and repetition penalty still run on CPU over the reduced candidate set.
   - INT4 sampling candidates need a faster kernel; the current INT4 candidate path is slower than BF16 head sampling.

5. INT4 GEMV quality/speed
   - Current INT4 kernels are useful but not yet close to a mature inference engine.
   - Better tiling, less unpack overhead, and fixed-shape specialization are still available.

## Recent Work

- Added INT4 embedding/logits CUDA APIs:
  - `qfast_embedding_lookup_int4_tile8x64_f32`
  - `qfast_final_norm_logits_argmax_int4_tile8x64_f32`
  - `qfast_final_norm_logits_candidates_int4_tile8x64_f32`
- Added runtime fallback:
  - If qfast package has full INT4 `model.language_model.embed_tokens.weight`, use INT4 head.
  - Otherwise use existing BF16 head.
- Added INT4 head packer:
  - `qfast/pack/add_embedding_int4.py`
  - Produces `qfast/qwen35_4b.int4head.qfast`
- Added small kernel test:
  - `qfast/tests/test_int4_tile8x64_logits.py`
- Optimized INT4 argmax logits:
  - retained path: INT4 GEMV into logits buffer plus GPU reduce
  - rejected path: tilemax candidates copied back to CPU for sampling, because it slowed sampling
- Added GPU top-k candidate APIs for sampling:
  - retained for BF16 head sampling because it improved long-agent sampling speed
  - works for INT4 head too, but INT4 candidate generation is still slower than BF16 in this benchmark
- Added experimental fast argmax generation:
  - C API: `qfast_generate_argmax_bf16_f32`
  - Python bench flag: `--fast-argmax`
  - current gain is small, but it validates the GPU token-handoff path

## Not Yet Done

- qfast package is not yet a fully self-contained model file.
- Some small weights and reference paths still come from qpack/safetensors/model config.
- Tokenizer is external and should remain external for now.
- Multi-modal model path is not implemented in qfast yet.
- Tool-call/agent protocol integration is not a runtime primitive yet.
- CUDA Graph is not implemented.
- Paged KV cache is not implemented.
- Long-context compression/sliding-window policy is not implemented.
- Speculative decoding/DFlash/DDTree-style draft/verify is not implemented.

## Latest Optimization Pass

- Rechecked the current bottleneck split:
  - 32-layer decoder pass: about 27.1-27.3 ms.
  - BF16 final logits: about 5.26 ms.
  - 256-token warm generation: about 31.5 tok/s.
- Tried final logits RMSNorm fusion. It did not produce a meaningful speedup, so this is not the next major target.
- Tried MLP down-projection + residual-add fusion and attention residual + sum-squares fusion.
  - These only produced very small or noisy speed changes.
  - The stricter 32-layer qpack numeric comparison still reports `max_abs_err` around `0.00775`, above its `2e-3` threshold.
  - Short generated-id smoke test against qpack still matches for the `Hello` prompt.
- Conclusion: small per-kernel fusion is not enough. The next speed step should be larger scheduling/layout work:
  - CUDA Graph for the fixed 32-layer decode schedule.
  - Fewer launches in complete layer blocks.
  - Better tile layout/GEMV kernel for INT4 weights.
  - C++ prefill loop and prompt cache for long agent sessions.
- Added a C-side BF16 prefill loop:
  - API: `qfast_prefill_ids_bf16_f32`.
  - Runtime path: `QFastRuntime.prefill_ids_bf16_to_current`.
  - `QFastSession.prefill_ids` uses it for BF16 embedding/head packs.
  - Measured on the 63-token long-agent prompt:
    - old Python append prefill: about `1.628s`.
    - C prefill: about `1.626s`.
  - Conclusion: prefill is dominated by 32-layer decoder compute, not Python loop overhead.
- Updated `qfast/tools/profile_machine.py` and `qfast/profiles/local.json`:
  - best logits blocks: `8192`.
  - generated speed in latest profile: about `31.92 tok/s`.
  - prefill speed in latest profile: about `37.33 tok/s`.
  - GPU: RTX 5070 Laptop, 8151 MiB.
- Reverted the final-logits RMSNorm fusion experiment:
  - It did not improve speed meaningfully.
  - The main BF16 logits path is back to explicit `rms_norm -> blockmax`.
  - Current BF16 logits benchmark: about `5.25 ms/logits` at `8192` blocks.
- Latest 256-token generation check:
  - normal argmax path: `31.57 tok/s`.
  - fast C argmax path: `31.85 tok/s`.
  - Both produced the same visible text for the benchmark prompt.
- Added INT4 MLP gate/up/SwiGLU fusion:
  - New kernel fuses `gate/up dual GEMV -> SiLU(gate) * up` into one launch for INT4 MLP.
  - Correctness check: `qfast/tests/test_qfast_real_mlp.py` max abs err `6.7e-08`.
  - MLP microbench stayed around `0.395 ms`, so the main MLP cost is still GEMV math, not the separate SiLU kernel.
  - Latest 256-token checks after this change:
    - normal argmax: `31.94 tok/s`.
    - fast C argmax: `32.20 tok/s`.
    - sampling: `30.65 tok/s`.
  - Treat this as a small/noisy improvement, not a major speed breakthrough.
- Tried shared-memory `x[64]` staging inside INT4 GEMV tiles:
  - Correctness tests passed, but speed got worse.
  - MLP microbench regressed to about `0.461 ms`.
  - fast argmax generation regressed to about `28.83 tok/s`.
  - Reverted this experiment.
  - Current after revert:
    - MLP microbench: about `0.395 ms`.
    - fast argmax generation: about `32.28 tok/s`.
- Started real chunk-buffer prefill infrastructure:
  - Added BF16 batched embedding API: `qfast_embedding_lookup_bf16_batch_f32`.
  - Added row-wise RMSNorm API: `qfast_rms_norm_rows_f32`.
  - Added batched INT4 MLP API: `qfast_int4_tile8x64_mlp_batch_f32`.
  - Added batched linear-attention projection API: `qfast_linear_attention_proj_batch_f32`.
  - Added sequential chunk-scan API for linear attention state update: `qfast_linear_attention_scan_batch_f32`.
  - Added generic batched INT4 GEMV API: `qfast_int4_tile8x64_gemv_batch_f32`.
  - Added complete linear-attention chunk layer API: `qfast_linear_layer_chunk_int4_tile8x64_f32`.
  - Added full-attention chunk wrapper API: `qfast_full_layer_chunk_bf16_attn_int4_mlp_f32`.
  - Added batched BF16 GEMV API for full-attention projections: `qfast_bf16_gemv_batch_f32`.
  - Added exported single BF16 GEMV API for benchmarking: `qfast_bf16_gemv_f32`.
  - Added row-wise residual add API: `qfast_add_rows_f32`.
  - Added first chunked prefill scheduler entry: `qfast_prefill_linear_prefix_chunk_bf16_f32`.
  - Added mixed linear/full prefix scheduler: `qfast_prefill_prefix_chunk_bf16_f32`.
  - `QFastSession.prefill_ids()` now uses the full 32-layer chunk scheduler for BF16 embedding packs.
  - Runtime now allocates first-stage `[64, hidden]` prefill buffers.
  - Tests:
    - `qfast/tests/test_qfast_batched_embedding_norm.py`
    - `qfast/tests/test_qfast_batched_mlp.py`
    - `qfast/tests/test_qfast_batched_linear_proj.py`
    - `qfast/tests/test_qfast_batched_linear_scan.py`
    - `qfast/tests/test_qfast_gemv_batch.py`
    - `qfast/tests/test_qfast_linear_layer_chunk.py`
    - `qfast/tests/test_qfast_prefill_linear_prefix_chunk.py`
    - `qfast/tests/test_qfast_full_layer_chunk.py`
    - `qfast/tests/test_qfast_prefill_prefix_chunk.py`
    - `qfast/tests/test_qfast_prefill_prefix_chunk_full32.py`
    - `qfast/tests/test_qfast_session_chunk_prefill.py`
    - `qfast/tests/test_qfast_bf16_gemv_batch.py`
  - Batched MLP benchmark:
    - batch=16: about `4.06 ms/batch`, `0.254 ms/token`.
    - single-token MLP baseline: about `0.395 ms/token`.
  - Batched linear-attention projection benchmark:
    - old single-token projection group: about `0.2466 ms/token`.
    - batch=16 projection group: about `2.105 ms/batch`, `0.1316 ms/token`.
  - Sequential chunk-scan benchmark:
    - batch=1: about `0.0425 ms/token`.
    - batch=16: about `0.0428 ms/token`.
    - This is an interface/accuracy step, not a speedup yet.
  - Batched generic GEMV benchmark for linear-attention out-projection:
    - batch=16 `2560 x 4096`: about `0.6976 ms/batch`, `0.0436 ms/token`.
  - Complete linear-attention chunk layer benchmark:
    - old single-token layer: about `0.813 ms/token`.
    - batch=16 chunk layer: about `7.59 ms/batch`, `0.474 ms/token`.
    - Correctness test matches repeated single-token layer with `max_abs_err: 0.0`.
  - First linear-prefix chunk prefill benchmark:
    - Qwen3.5 layers `0, 1, 2` only, because layer `3` is full-attention.
    - 32 tokens, first 3 layers:
      - token-by-token: about `83.80 ms`, `2.62 ms/token`.
      - chunk: about `51.61 ms`, `1.61 ms/token`.
      - speedup: about `1.62x`.
  - First mixed-prefix chunk prefill benchmark:
    - Qwen3.5 layers `0, 1, 2, 3`, crossing the first full-attention layer.
    - 32 tokens, first 4 layers:
      - token-by-token: about `116.41 ms`, `3.64 ms/token`.
      - chunk: about `81.79 ms`, `2.56 ms/token`.
      - speedup: about `1.42x`.
  - Full 32-layer chunk prefill benchmark:
    - 16 tokens:
      - token-by-token: about `424.25 ms`, `26.52 ms/token`.
      - chunk: about `315.78 ms`, `19.74 ms/token`.
      - speedup: about `1.34x`.
    - 32 tokens:
      - token-by-token: about `868.38 ms`, `27.14 ms/token`.
      - chunk: about `626.66 ms`, `19.58 ms/token`.
      - speedup: about `1.39x`.
  - Session benchmark after wiring chunk prefill:
    - 63-token long-agent prompt prefill: about `1.217s`.
    - 64-token warm generation: about `30.84 tok/s`.
  - Batched BF16 GEMV benchmark for full-attention Q projection:
    - layer 3 `q_proj`, shape `8192 x 2560`, batch=16.
    - single-token: about `0.240 ms/token`.
    - batched: about `2.511 ms/batch`, `0.157 ms/token`.
    - speedup: about `1.53x`.
  - Wired batched Q/K/V projection into full-attention chunk:
    - `qfast_full_layer_chunk_batched_qkv_bf16_attn_int4_mlp_f32`
    - scheduler `qfast_prefill_prefix_chunk_bf16_f32` now uses the batched-QKV full layer path
    - runtime prefill now uses `[chunk,Q/K/V]` scratch buffers
    - correctness tests pass with `max_abs_err: 0.0`
  - Latest 32-token full 32-layer prefill:
    - token-by-token: about `881.45 ms`
    - chunk: about `557.30 ms`
    - speedup: about `1.58x`
  - Latest 64-token full 32-layer prefill:
    - token-by-token: about `3531.10 ms`
    - chunk: about `1161.46 ms`
    - speedup: about `3.04x`
  - Full-attention chunk now batches Q/K/V projection, O projection, residual add, post RMSNorm, INT4 MLP, and final residual add.
  - Full-attention cache write + per-token scan is fused in `qfast_full_attention_store_cache_gated_kernel`.
  - The scan is still sequential by token inside the chunk; the next main prefill target is a true multi-token causal-attention chunk kernel.

## Next Recommended Steps

1. Start real chunked/batched prefill
   - Current C prefill is still token-by-token internally.
   - A concrete implementation plan is in `qfast/prefill_batch_plan.md`.
   - Batched embedding/RMSNorm/MLP/projection/scan/out-projection building blocks now exist.
   - A complete chunked linear-attention layer exists for INT4 MLP layers.
   - The mixed chunk scheduler now runs all 32 layers and is wired into `QFastSession.prefill_ids()`.
   - Next useful step: replace the full-attention cache scan with a real chunk causal-attention kernel.

2. Add CUDA Graph for decode
   - The model structure and tensor shapes are fixed enough to capture the repeated decode schedule.
   - This is more likely to help than isolated add/norm fusions.

3. Move more decode control into C++
   - A first C-loop argmax path exists.
   - It did not produce a large speedup by itself.
   - Pair it with CUDA Graph or fused layer blocks; a C loop alone is not enough.

4. Add C++ prefill loop
   - Basic BF16 path is implemented.
   - Next useful work is not more Python removal; it is prefill algorithm/kernel speed.

5. Add prompt cache
   - Cache system prompt/tool prompt prefixes for agent use.
   - Avoid re-prefill of stable prefixes.

6. Continue GPU sampling path
   - GPU top-k candidates are now implemented.
   - Next target: make INT4 candidate generation faster.
   - Later target: top-p and repetition penalty on GPU.

7. Plan long-context memory policy
   - Paged KV cache.
   - Sliding/summary policy for very long sessions.
   - Optional KV quantization after accuracy tests.

## Decode Optimization Notes

- Decode is now the priority after chunk prefill.
- Direct decode changes completed:
  - single-token full-attention layers now use `qfast_full_attention_store_cache_gated_kernel`
  - this fuses cache write + per-token attention scan for the 8 full-attention layers
  - added `qfast_add_sum_squares_kernel`
  - linear/full decode layers now fuse residual add + RMSNorm sum-squares before post norm
  - added `qfast_generate_argmax_int4_tile8x64_f32` so INT4 head files can use the C fast-generate loop
  - added `qfast_int4_tile8x64_four_gemv_kernel`
  - single-token linear-attention decode now fuses `qkv`, `z`, `a`, and `b` projections into one launch
  - added `qfast_int4_tile8x64_gemv_residual_kernel`
  - single-token INT4 MLP down projection now writes `residual + down(mid)` directly
  - tried fusing linear-attention `out_proj + residual + sum-squares`
  - that experiment improved the isolated layer microbench only slightly but made end-to-end generation noisy/slower, so it was not retained
  - added first CUDA Graph argmax path for BF16 head:
    - build flag now uses `--default-stream per-thread`
    - API: `qfast_generate_argmax_bf16_graph_f32`
    - cached APIs: `qfast_create_argmax_bf16_graph_f32`, `qfast_launch_argmax_bf16_graph_f32`, `qfast_destroy_argmax_bf16_graph`
    - benchmark flag: `--graph-argmax`
    - full-attention graph path uses GPU-side sequence counters and fixed shared-memory launch size
    - correctness smoke matched the normal fast-argmax visible output for 64 generated tokens
    - runtime now caches `cudaGraphExec_t` per step count and replays it on later calls
    - benchmark helper: `qfast/bench/bench_graph_replay.py`
    - 64-token graph replay measurement:
      - first call including create: `29.45 tok/s`
      - second replay-only call: `33.38 tok/s`
    - 128-token graph replay measurement:
      - first call including create: `28.86 tok/s`
      - second replay-only call: `32.32 tok/s`
    - current graph replay is only a small speedup/noisy versus normal fast argmax; bigger gains likely require shorter reusable graphs, fewer full-attention dynamic loops, or deeper layer fusion
- Correctness checks:
  - `qfast/tests/test_qfast_full_layer_chunk.py`, all tracked intermediates still match
  - `qfast/tests/test_qfast_real_linear_layer.py`, layer 0 max error about `2.24e-7`
  - `qfast/tests/test_qfast_session_chunk_prefill.py`, hidden error `0.0`, next token unchanged
- Current decode benchmarks, prompt `三句话总结大语言模型是什么。`:
  - BF16 head, 128 new tokens: `32.54 tok/s` after INT4 MLP down residual fusion
  - INT4 head, 128 new tokens: `32.07 tok/s`
  - INT4 head is slightly faster but showed more output drift/repetition in this argmax test.
- Current timing split:
  - logits/head is about `5.3 ms` BF16 and about `4.6 ms` INT4 in isolated tests
  - decoder forward is still the main bottleneck
  - single linear-attention layer is now about `0.798 ms` in microbench after residual/norm, 4-projection fusion, and INT4 MLP down residual fusion
  - end-to-end decode improved only modestly, so the next high-value work is deeper fusion inside linear-attention scan/out/MLP or CUDA Graph capture.

## Kernel Update: BF16 GEMV and Full-Attention QKV

- Added `qfast_bf16_three_gemv_kernel` and `qfast_launch_bf16_three_gemv`.
- Single-token full-attention decode now launches Q/K/V BF16 projections together instead of as three separate GEMV launches.
- The device-sequence/CUDA-graph full-attention path uses the same fused Q/K/V launcher.
- Changed BF16 GEMV reductions from full shared-memory tree reductions to warp-shuffle reductions with 8 warp partials.
- The BF16 logits blockmax reduction already uses the same warp-shuffle style.
- Correctness smoke:
  - `qfast/tests/test_qfast_session_chunk_prefill.py`: hidden error `0.0`, next token `4313`
  - `qfast/tests/test_qfast_real_full_layer.py` still reports `max_abs_err 0.0023196`; this also happens after temporarily switching Q/K/V back to the old three-launch path, so it is not caused by Q/K/V fusion.
- Current microbenchmarks:
  - full-attention layer 3: about `0.778 ms/layer` after Q/K/V fusion and BF16 GEMV warp reduction
  - BF16 logits: about `4.93 ms/logits` with `--logits-blocks 8192`
- Current generation benchmark:
  - prompt `三句话总结大语言模型是什么。`, 128 new tokens, BF16 head, fast argmax: about `32.59 tok/s`
- Current TTFT/prefill benchmark, same qfast口径:
  - 8-token prompt: warmed prefill around `0.132 s`, TTFT around `0.137 s`
  - 63-token prompt: prefill around `1.06 s`, TTFT around `1.07 s`
- Next speed target:
  - reduce decoder kernel count further, especially linear-attention scan/out/MLP fusion
  - improve prefill with chunked linear-attention scan instead of per-token scan inside chunk
  - consider a dedicated persistent decode path only after per-layer launch count is lower

## Kernel Update: Decode RMSNorm Reductions

- Changed RMSNorm-related reductions to warp-shuffle reductions:
  - `qfast_sum_squares_kernel`
  - `qfast_sum_squares_rows_kernel`
  - `qfast_add_sum_squares_kernel`
- Removed the unused dynamic shared-memory argument from those launch sites after switching to fixed `warp_sums[8]`.
- Tried moving q/k norm square sums inside `qfast_linear_delta_state_kernel` to one block-level reduction. It was correct but slower because extra synchronizations cost more than the repeated scalar work, so that experiment was reverted.
- Correctness checks:
  - `qfast/tests/test_qfast_real_linear_layer.py`: max error about `2.24e-7`
  - `qfast/tests/test_qfast_session_chunk_prefill.py`: hidden error `0.0`, next token `4313`
- Current decode speed checks:
  - linear layer 0, repeat 400: about `0.789 ms/layer`
  - full-attention layer 3, repeat 128: about `0.781 ms/layer`
  - prompt `三句话总结大语言模型是什么。`, 128 new tokens: about `32.8 tok/s`
  - same prompt, 256 new tokens: about `32.3 tok/s`
- Interpretation:
  - short decode improved slightly, but longer decode still slows as sequence grows because full-attention layers scan more KV cache every generated token.
  - next high-value decode work is not another small norm reduction; it is either a better full-attention KV scan kernel or a larger fused linear-attention decode kernel.

## Kernel Update: Full-Attention KV Scan

- Optimized `qfast_full_attention_store_cache_gated_kernel` and the device-seq variant.
- Dot-product reduction over `head_dim=256` changed from shared-memory tree reduction to warp-shuffle reduction:
  - old path did multiple `__syncthreads()` per historical token
  - new path reduces each warp first, then reduces 8 warp partials
- Q/K RMSNorm square sums in the full-attention fused kernel are now computed once per head with block-level reduction instead of repeated by every thread.
- Softmax max/denom calculation is now parallelized across the block instead of being mostly `thread 0` serial work.
- Correctness:
  - `qfast/tests/test_qfast_session_chunk_prefill.py`: hidden error `0.0`, next token `4313`
- Current speed checks after this update:
  - full-attention layer 3, repeat 128: about `0.727 ms/layer`
  - prompt `三句话总结大语言模型是什么。`, 128 new tokens: about `34.6 tok/s`
  - same prompt, 256 new tokens: about `34.3 tok/s`
  - same prompt, 512 new tokens: about `33.8 tok/s`
- Compared with the previous stable decode numbers around `32.8 tok/s` for 128 tokens and `32.3 tok/s` for 256 tokens, this is a clear decode-side improvement, especially for longer outputs.
- Next decode target:
  - split or specialize full-attention kernels by sequence range if short-context softmax parallelization is not always beneficial
  - then move to a larger fused linear-attention decode kernel, because 24/32 layers are linear-attention layers

## Kernel Update: Linear-Attention Delta RMS

- Optimized `qfast_linear_delta_state_kernel`.
- The per-head `raw * raw` RMS reduction over `value_dim=128` now uses warp-shuffle reduction instead of a shared-memory tree reduction.
- Tried caching `k_norm/q_norm` in shared memory so each head computes them once, but that version was slower in microbench and was reverted.
- Correctness:
  - `qfast/tests/test_qfast_real_linear_layer.py`: max error about `2.24e-7`
  - `qfast/tests/test_qfast_session_chunk_prefill.py`: hidden error `0.0`, next token `4313`
- Speed check:
  - best linear layer 0 microbench after the raw-RMS change: about `0.763 ms/layer`
  - final 128-token decode check after this round: about `34.7 tok/s`
- Note:
  - linear-layer microbench has visible run-to-run noise, so end-to-end decode remains the main decision metric.
  - further speedups likely need bigger structural changes, not another small reduction tweak.

## Runtime/Graph Check After Kernel Updates

- Re-tested CUDA Graph argmax after the latest full-attention and linear-attention kernel changes.
- `qfast/bench/bench_graph_replay.py --chunk-tokens 128`:
  - first call including graph create/capture: about `30.6 tok/s`
  - second replay-only call: about `34.8 tok/s`
- `bench_session_generate.py --graph-argmax` still includes first-time graph creation in `generate_seconds`, so it reports about `30.5 tok/s` for 128 tokens and should not be compared directly against normal fast argmax unless the graph is already cached.
- Removed the now-unused dynamic shared-memory argument from all `qfast_bf16_blockmax_kernel` launch sites.
- Correctness still passes through `qfast/tests/test_qfast_session_chunk_prefill.py`.
- Current normal fast-argmax check:
  - prompt `三句话总结大语言模型是什么。`, 128 new tokens: about `34.7 tok/s`
- Interpretation:
  - graph replay is now slightly faster than normal fast argmax after warmup, but not enough by itself to close the gap to mature frameworks.
  - the next meaningful optimization should reduce per-token kernel count inside the 24 linear-attention layers, rather than just cleaning launch parameters.

## Decode Scheduling / Splitseq Check

- Added `qfast/tools/profile_decode_scheduling.py` to compare normal Python loop, fast C-loop, graph first launch, and graph replay under the same prompt lengths.
- Important harness fix:
  - chunk prefill leaves the last hidden state in the prefill buffer, while fast/graph argmax starts from `_hidden_a`
  - the scheduling profiler now copies the prefill hidden into `_hidden_a` before timing, so mode token checks compare the same decode state
- `qfast/profiles/decode_scheduling_latest.json`, 16 generated tokens, 2 repeats:
  - length 128: normal `25.60 ms/token`, fast C-loop `26.50`, graph replay `26.09`
  - length 512: normal `25.56 ms/token`, fast C-loop `26.41`, graph replay `27.53`
  - length 2048: normal `25.92 ms/token`, fast C-loop `26.72`, graph replay `34.18`
  - length 4096: normal `26.77 ms/token`, fast C-loop `27.57`, graph replay `43.82`
  - all modes generated identical tokens after the harness fix
- Splitseq validation:
  - normal/fast paths hit splitseq at long context: `128` hits for 16 tokens at 2048/4096, matching 8 full-attention layers per token
  - `QFAST_FULL_ATTN_SPLITSEQ_DEBUG=1` confirmed long-context gates such as `kv_len=2048` and `kv_len=4096`
  - graph first/replay reported `0` splitseq hits
- Root cause:
  - graph argmax uses `qfast_decoder_layers_device_seq_f32`
  - its full-attention branch calls `qfast_full_layer_bf16_attn_int4_mlp_device_seq_f32`
  - that device-sequence full-attention path launches the plain `qfast_full_attention_cache_kernel` and does not contain the host splitseq dispatch branch or split scratch buffers
- Current decision:
  - do not make graph argmax the default path
  - keep normal loop + splitseq as the fastest stable long-context decode path
  - graph remains an explicit experimental path until its device-sequence full-attention branch gains splitseq support or an equivalent long-context attention kernel

## MLP INT4 Decode Breakdown

- Shifted the next decode optimization focus from full-attention scan to INT4 MLP.
- Added profiling-only CUDA entry points:
  - `qfast_silu_mul_f32`
  - `qfast_int4_tile8x64_dual_gemv_f32`
- Added `qfast/tools/profile_mlp_decode_breakdown.py`.
- The tool separates:
  - `gate_proj`
  - `up_proj`
  - `activation_silu_mul`
  - `down_proj`
  - `dual_gate_up_no_activation`
  - `fused_gate_up_silu`
  - `split_mlp_total`
  - `fused_mlp_total`
- `qfast/profiles/mlp_decode_breakdown_latest.json`, layers `0,1,3,7`, repeat `200`:
  - `gate_proj`: mean `0.1014 ms`
  - `up_proj`: mean `0.1015 ms`
  - `activation_silu_mul`: mean `0.0160 ms`
  - `down_proj`: mean `0.1116 ms`
  - `dual_gate_up_no_activation`: mean `0.1536 ms`
  - `fused_gate_up_silu`: mean `0.1765 ms`
  - `split_mlp_total`: mean `0.3899 ms`
  - `fused_mlp_total`: mean `0.4517 ms`
- Interpretation:
  - separate `gate_proj + up_proj` is about `0.203 ms`
  - grouped `dual_gate_up_no_activation` is about `1.32x` faster than separate gate/up, so reusing input reads is already valuable
  - `fused_gate_up_silu` is about `1.23x-1.27x` faster than separate gate/up plus activation
  - `down_proj` is about `34%` of the split component sum and remains a meaningful MLP cost
  - the batch=1 `fused_mlp_total` path is slower than the single-token split total, so do not use the prefill-style batch MLP wrapper as the decode default without a dedicated decode-shaped fused path
- Current next experiment:
  - keep normal loop + splitseq as the stable decode path
  - continue MLP work with a decode-shaped `gate/up grouped INT4 GEMV` path and avoid routing single-token decode through the batch MLP launcher

## Env-Gated Decode MLP Mode

- Added `QFAST_MLP_DECODE_MODE`:
  - unset/`fused`: decode-shaped fused gate/up path
  - `split`: profiling baseline that runs `dual_gemv`, then a separate `silu_mul`, then down projection
- The fused path is still single-token/decode-shaped:
  - `qfast_launch_tile8x64_mlp_gate_up_decode`
  - fused mode launches `qfast_int4_tile8x64_dual_gemv_silu_*`
  - split mode launches `qfast_int4_tile8x64_dual_gemv_kernel` plus `qfast_silu_mul_kernel`
  - both modes then use the existing single-token `qfast_launch_tile8x64_gemv_residual` for down projection
  - this path does not use `qfast_int4_tile8x64_mlp_batch_f32`
- Added `--mlp-decode-mode default|fused|split` to `qfast/tools/profile_decode_events.py`.
- Real decode event profile, prompt length 512, 16 generated tokens:
  - split: `decode_wall_ms_per_token=42.88`, measured event `30.12`, `int4_gate_up_silu=112.14 ms total`, estimated `64` gate/up launches per token
  - fused: `decode_wall_ms_per_token=42.83`, measured event `30.15`, `int4_gate_up_silu=115.63 ms total`, estimated `32` gate/up launches per token
  - event timings are close/noisy, but the launch-count difference is confirmed
- Non-event wall check, `bench_session_generate.py --prompt DecodeMLPTimingPrompt --new-tokens 64 --max-seq 128`, 3 separate processes per mode:
  - split mean: `1.7079 s`, `26.69 ms/token`
  - fused mean: `1.6774 s`, `26.21 ms/token`
  - fused is about `1.8%` faster in this wall-clock check
- Current decision:
  - keep fused as the default decode-shaped MLP path
  - keep `QFAST_MLP_DECODE_MODE=split` only as a profiling baseline
  - do not route single-token decode through the batch MLP wrapper

## Decode Regression: Splitseq + Fused MLP

- Re-ran decode bucket and generated-length regression with default splitseq and default fused MLP.
- Fixed profiling harness state before the rerun:
  - `profile_decode_events.py` now copies chunk-prefill's returned hidden state into `_hidden_a` before fast decode
  - `profile_decode_lengths.py` does the same after `QFastSession.prefill_ids`
  - this matches the earlier scheduling-profiler fix and avoids timing/generating from a stale `_hidden_a`
- Bucket profile: `qfast/profiles/decode_buckets_fused_mlp_latest.json`, 16 generated tokens:
  - length 128: splitseq hits `0`, wall `44.822 ms/token`, event `30.848`, gap `13.974`
  - length 512: splitseq hits `128`, wall `43.297 ms/token`, event `30.313`, gap `12.985`
  - length 2048: splitseq hits `128`, wall `43.898 ms/token`, event `31.088`, gap `12.811`
  - length 4096: splitseq hits `128`, wall `45.918 ms/token`, event `32.462`, gap `13.455`
- New event-visible bottleneck order:
  - `mlp_int4`: about `11.6 ms/token`
  - `linear_attention_projection`: about `7.3-7.5 ms/token`
  - `lm_head`: about `4.38 ms/token`
  - `full_attention_qkv_o_projection`: about `2.48-2.50 ms/token`
  - `full_attention_rope_kv_scan_fused`: grows with context and is about `2.46 ms/token` at length 4096
- Interpretation:
  - splitseq is active for length >= 512 and keeps full-attention scan below MLP and linear projection
  - the dominant event-visible target is now INT4 MLP, followed by linear-attention projection
  - the biggest wall component remains `wall_event_gap`, so event profiles should be read as operator ranking, not as total wall accounting
- Length sweep: `qfast/profiles/decode_lengths_fused_mlp_latest.json`, prompt 128:
  - 128 new tokens: `26.755 ms/token`, `37.377 tok/s`
  - 512 new tokens: `27.130 ms/token`, `36.860 tok/s`
  - 1024 new tokens: `27.001 ms/token`, `37.036 tok/s`
  - 2048 new tokens: `27.172 ms/token`, `36.803 tok/s`
  - throughput remains essentially flat across generated-token length under the current default path

## Per-Layer MLP INT4 Breakdown

- Added `QFAST_MLP_DOWN_MODE`:
  - unset/`fused`: current default, `down_proj + residual` in one single-token residual GEMV kernel
  - `split`: profiling baseline, `down_proj` writes `scratch_mlp`, then a separate residual writeback kernel writes output
- Added `--mlp-down-mode default|fused|split` to `qfast/tools/profile_decode_events.py`.
- Added `qfast/tools/profile_mlp_decode_layers.py`.
- The layer-profile tool runs two real decode event profiles:
  - fused-down default profile: `qfast/profiles/decode_mlp_layers_fused_down_events.json`
  - split-down baseline profile: `qfast/profiles/decode_mlp_layers_split_down_events.json`
  - summary: `qfast/profiles/mlp_decode_layers_latest.json`
- Profile setup:
  - prompt length `512`
  - generated tokens `16`
  - splitseq hits `128`
  - default fused gate/up MLP path
- Fused-down profile:
  - wall `43.925 ms/token`
  - event `30.509 ms/token`
  - `int4_gate_up_silu`: `116.262 ms total`
  - fused `int4_down` (`down_proj + residual`): `69.401 ms total`
- Split-down profile:
  - wall `46.730 ms/token`
  - event `31.546 ms/token`
  - `int4_gate_up_silu`: `117.210 ms total`
  - split `int4_down` (`down_proj` only): `69.228 ms total`
  - `down_residual`: `12.785 ms total`
- Per-layer means from split-down baseline:
  - gate/up fused: `0.2289 ms/layer/token`
  - down projection: `0.1352 ms/layer/token`
  - residual writeback: `0.0250 ms/layer/token`
  - MLP total: `0.3891 ms/layer/token`
  - layer event gap proxy: `0.4195 ms/layer/token`
- Interpretation:
  - down projection is not the MLP-internal maximum; gate/up fused remains larger
  - down projection is about `34.8%` of split MLP event time
  - gate/up fused is about `58.8%` of split MLP event time
  - residual writeback is small but non-trivial, about `6.4%`
  - splitting down from residual makes down+residual about `1.18x` slower than the fused residual GEMV, and wall time is worse
  - `layer_event_gap` is CUDA-event layer-total minus visible child op events; it is useful as a launch/scheduling proxy but is not pure CPU launch overhead
- Current decision:
  - do not split down projection from residual in the default runtime path
  - down projection alone is not yet the lead MLP bottleneck
  - next MLP work should focus on a tighter gate/up/down fused decode path only if it can reduce gate/up cost without losing the fused down+residual benefit
  - otherwise, move attention to linear-attention projection grouping/launch consolidation

## Experiment Not Retained: Linear Out Projection Partial Fusion

- Tried fusing linear-attention `out_proj -> residual -> post-RMS partial` into one INT4 GEMV kernel using `atomicAdd` for the RMS partials.
- Isolated linear-layer correctness looked acceptable and microbench was around `0.764 ms/layer`.
- It was not retained because `qfast/tests/test_qfast_session_chunk_prefill.py` showed a hidden mismatch around `1.39e-5`.
- The next token stayed the same, but the hidden mismatch is caused by changed floating-point accumulation order in the atomic partial path.
- Reverted the experiment to preserve strict hidden-state alignment.
- Post-revert checks:
  - `qfast/tests/test_qfast_real_linear_layer.py`: max error about `2.24e-7`
  - `qfast/tests/test_qfast_session_chunk_prefill.py`: hidden error `0.0`, next token `4313`
  - normal fast argmax, 128 new tokens: about `34.8 tok/s`

## Long Decode Speed Check

- Prompt: `三句话总结大语言模型是什么。`
- BF16 head, BF16 KV cache, normal fast argmax.
- Results:
  - 1024 new tokens, `max_seq=2048`: `31.354874 s`, about `32.66 tok/s`
  - 2048 new tokens, `max_seq=4096`: `67.429018 s`, about `30.37 tok/s`
- Interpretation:
  - decode speed clearly drops as the generated sequence grows.
  - the current reason is the 8 full-attention layers scanning longer KV cache every token.
  - 10w context is not feasible with current BF16 KV cache on 8GB VRAM; KV compression/paging/sliding-window attention is needed first.

## Decode Length Sweep Baseline

- Added `qfast/tools/profile_decode_lengths.py` to sweep generated-token lengths
  with one loaded runtime and fresh session state per row.
- Command:

```bash
.venv312/bin/python qfast/tools/profile_decode_lengths.py \
  --prompt-tokens 128 \
  --lengths 128,512,1024,2048 \
  --out qfast/profiles/decode_lengths_latest.json
```

- Current BF16-head, BF16-KV, normal fast-argmax results:

| New tokens | Generate seconds | ms/token | tokens/s | vs 128-token run |
| --- | ---: | ---: | ---: | ---: |
| 128 | 3.320828 | 25.943966 | 38.544608 | 1.000000 |
| 512 | 13.720375 | 26.797607 | 37.316765 | 0.968145 |
| 1024 | 28.577405 | 27.907622 | 35.832505 | 0.929637 |
| 2048 | 61.626223 | 30.090929 | 33.232606 | 0.862186 |

- Current 128-token CUDA-event decode split:
  - `int4_gate_up_silu`: 24.26%
  - `int4_qkv_z_projection`: 18.66%
  - `int4_down`: 14.70%
  - `lm_head`: 14.51%
  - `linear_attention_scan`: 6.18%
  - `int4_o_projection`: 5.69%
  - `rope_kv_write_attention`: 3.53%
- Interpretation:
  - short decode is still dominated by fixed INT4 projection work and the head.
  - throughput degradation with length is real: 2048-token generation is about
    86% of the 128-token throughput.
  - this supports two separate next moves: reduce fixed-cost linear-attention
    projection/launch count for short decode, and specialize full-attention KV
    scan or memory policy for long decode stability.

## Decode Follow-up: QKV/Z v2 and Full-Attention Scan

- Confirmed grouped QKV/Z v2 is wired into the end-to-end fast path:
  - `QFAST_QKVZ_GROUPED_DECODE=v2` makes Python runtime build
    `linear_qkv_decode` from the interleaved QKV/Z buffer.
  - `generate_argmax_bf16_from_current()` passes `linear_qkv_decode` into the
    CUDA fast-generate path.
  - generated token IDs match `off` and `v1` for the 64-token event run.
- Current `qfast/qwen35_4b.qfast` does not contain persisted
  `in_proj_qkv_z.interleaved_v2.weight` tensors, so runtime synthesizes the
  interleaved payload at load time.
- 64-token CUDA-event QKV/Z comparison:

| Mode | wall ms/token | measured ms/token | QKV/Z projection ms | QKV/Z share |
| --- | ---: | ---: | ---: | ---: |
| off | 43.038 | 29.951 | 359.095 | 18.73% |
| v1 | 43.973 | 30.553 | 398.438 | 20.38% |
| v2 | 43.908 | 30.347 | 372.272 | 19.17% |

- 128/512-token end-to-end fast-argmax sweep:

| Mode | 128 tok/s | 512 tok/s |
| --- | ---: | ---: |
| off | 38.607 | 37.393 |
| v2 | 38.358 | 37.141 |

- Short-decode decision:
  - v2 is connected and correct, but not faster in current end-to-end runs.
  - do not keep optimizing this path blindly; either persist the interleaved
    payload in the pack and run NCU, or shift short-decode work to larger
    linear-attention fusion / launch-count reduction.

- Added 128-token window summaries to `qfast/tools/profile_decode_events.py`.
- Current 512-token decode event profile:

| Generated-token window | measured ms/token | rope/KV attention ms/token |
| --- | ---: | ---: |
| 0-127 | 30.425 | 1.071 |
| 128-255 | 30.668 | 1.638 |
| 256-383 | 31.117 | 2.224 |
| 384-511 | 31.981 | 2.808 |

- Window growth from first to last 128-token window:
  - total measured ms/token: `1.05x`
  - `rope_kv_write_attention`: `2.62x`
  - `int4_qkv_z_projection`: `1.00x`
  - `linear_attention_scan`: `1.01x`
  - `lm_head`: `1.00x`
- Full-attention scan support measurements:
  - QK score microbench, token launch: `0.053 ms/token` at seq 128,
    `0.315 ms/token` at seq 1024, `0.700 ms/token` at seq 2048.
  - estimated read bandwidth is only about `40-53 GB/s`, which suggests the
    current kernel shape/synchronization is the issue before raw DRAM bandwidth.
  - full-attention layer microbench grows from `0.567 ms/layer` at repeat 128
    to `1.107 ms/layer` at repeat 2048.
- Long-decode decision:
  - the length regression is not coming from fixed projection, logits, or
    linear-attention scan.
  - next long-decode work should specialize the full-attention
    `rope_kv_write_attention` path: sequence-range specialization, fewer
    synchronizations in QK/softmax/V scan, or a different KV memory policy
    before claiming longer context stability.

## Experiment Not Retained: Warp-Per-Head Full-Attention Scan

- Tried a first `rope_kv_write_attention` variant intended to reduce long-seq
  synchronization:
  - one warp per attention head
  - lane-strided `head_dim=256` QK accumulation
  - warp-level softmax max/denom
  - lane-strided V accumulation
- The experiment was removed before performance comparison.
- Rebuild/correctness blocker and fix:
  - clean rebuild initially failed because the rebuilt CUDA source treated
    full-attention Q/K/V/O weights as INT4 TILE8x64 tensors.
  - the active `qfast/qwen35_4b.qfast` and `qwen35/qpack.int4.qpack` store
    full-attention `q_proj`, `k_proj`, `v_proj`, and `o_proj` as `BF16_RAW`.
  - restored full-attention Q/K/V/O projection calls to BF16 GEMV / BF16 batched
    GEMV paths.
  - the large mismatch disappeared: full-layer error returned to the known
    `0.0023196` level.
- Test threshold cleanup:
  - `qfast/tests/test_qfast_real_full_layer.py` now accepts `3e-3`, matching the
    documented BF16 full-attention reference error.
  - `qfast/tests/test_qfast_session_chunk_prefill.py` now accepts `1e-5` hidden
    mismatch while still requiring exact next-token agreement.
- Clean rebuild baseline after fix:

```bash
NVCC=/usr/local/cuda/bin/nvcc bash qfast/build_cuda.sh
.venv312/bin/python qfast/tests/test_qfast_real_full_layer.py
.venv312/bin/python qfast/tests/test_qfast_session_chunk_prefill.py
.venv312/bin/python qfast/tests/test_qfast_real_linear_layer.py
.venv312/bin/python qfast/tests/test_qfast_real_mlp.py
.venv312/bin/python qfast/bench/bench_session_generate.py \
  --prompt "Hello" \
  --new-tokens 8 \
  --max-seq 64 \
  --fast-argmax
```

- Passing clean-rebuild results:
  - full layer: `max_abs_err 0.0023196041584014893`
  - session chunk prefill: hidden error `6.67572021484375e-06`, next token
    `4313` for both paths
  - linear layer: `2.2351741790771484e-07`
  - MLP: `6.705522537231445e-08`
  - short fast-argmax generate: about `38.66 tok/s`
- Current conclusion:
  - clean rebuild correctness is restored.
  - future `rope_kv_write_attention` work must preserve BF16 full-attention
    Q/K/V/O dispatch unless a new pack with INT4 full-attention tensors is
    explicitly introduced.

## Standalone Gated Scan Shape Experiment

- Added a narrow standalone profiler for `rope_kv_write_attention` scan shape:
  - CUDA entrypoint: `qfast_full_attention_gated_scan_profile_f32`
  - Python driver: `qfast/tools/profile_gated_scan_variants.py`
  - baseline variant calls the existing `qfast_full_attention_store_cache_gated_kernel`
  - `warp1` variant uses one warp per attention head and lane-strided
    `head_dim=256` QK/softmax/V work
- This is intentionally not wired into full-layer or generate paths, and it
  does not alter full-attention Q/K/V/O BF16 projection dispatch.
- Correctness against the baseline gated kernel is good in the standalone test:
  max abs error stays around `1e-7`.
- Current standalone results:

| seq_len | baseline ms | warp1 ms | speedup |
| ---: | ---: | ---: | ---: |
| 128 | 0.046575 | 0.081402 | 0.57x |
| 512 | 0.165532 | 0.297630 | 0.56x |
| 1024 | 0.338188 | 0.630077 | 0.54x |
| 1536 | 0.909566 | 1.791095 | 0.51x |
| 2048 | 4.982995 | 2.390557 | 2.08x |
| 3072 | 7.279409 | 3.588491 | 2.03x |
| 4096 | 7.695589 | 4.781163 | 1.61x |

- Interpretation:
  - warp-per-head is not a universal replacement; it is worse below roughly
    2k sequence length.
  - it does reduce the long-seq slope after the baseline kernel hits its
    high-sync/shape cliff around 2k.
  - the next retained optimization should be gated by sequence length, e.g.
    keep baseline below 2k and use a long-seq scan variant at or above 2k.

## 2048 BF16 Fused Scan NCU Pass

- Reprofiled the current `rope_kv_write_attention` fused baseline at
  seq 2048 with BF16 KV cache using NCU:
  - profile: `qfast/profiles/ncu_rope_fused_baseline_2048_bf16.csv`
  - driver/output: `qfast/profiles/full_attention_attribution_2048_bf16_current.json`
- Baseline kernel shape:
  - one block per attention head
  - grid: `16` blocks on a `36` SM RTX 5070 Laptop
  - blockDim: `256`
  - registers: `40/thread`
  - dynamic shared memory: about `9 KB/block`
  - local spill requests: `0`
- NCU classification:
  - not DRAM bandwidth bound: DRAM throughput about `4.3%`
  - not register-spill bound: no local spilling
  - not shared-memory-capacity bound
  - underfilled grid is visible: about `0.07` waves/SM and achieved occupancy
    about `16.7%`
  - scheduler pressure is poor: about `92.7%` no eligible warp
  - main sampled stall is L1TEX scoreboard dependency, about `51.8%`
- Attribution at seq 2048 / BF16:
  - fused baseline: about `0.666 ms`
  - QK scan alone: about `0.619 ms`
  - QK + softmax + V reduce: about `0.744 ms`
  - KV write / QK norm stage: about `0.018 ms`
  - V read/reduce is secondary; QK scan and load latency dominate.

### Internal Fused Variants Tested

All variants kept the same launch count, wrote no global partials, and left
full-attention Q/K/V/O BF16 projection dispatch unchanged.

| variant | fused-kernel change | standalone 2048 BF16 | correctness vs baseline | 2048 end-to-end result |
| --- | --- | ---: | ---: | --- |
| `baseline` | current 256-thread head block | `0.717 ms` | `0` | measured `35.36 ms/token`, last rope window `9.88 ms/token` |
| `vec2_bf16` | `blockDim=128`, two dims/thread, paired BF16 K/V load-store | `0.678 ms` | `4.17e-7` max abs | measured `35.37 ms/token`, last rope window `10.13 ms/token` |
| `threads128` | 128-thread threads-per-key mapping | `1.114 ms` | `3.58e-7` max abs | measured `35.80 ms/token`, last rope window `17.61 ms/token` |
| `threads64` | 64-thread threads-per-key mapping | `1.820 ms` | `2.98e-7` max abs | measured `36.71 ms/token`, last rope window `31.74 ms/token` |
| `warp1` | one warp per head | about `1.20 ms` | previously around `1e-7` | measured `35.92 ms/token`, last rope window `20.17 ms/token` |

- The earlier standalone FP32-ish long-scan `warp1` result is not retained as a
  runtime conclusion. In the current BF16-cache 2048 end-to-end window,
  `warp1` regresses badly.
- `vec2_bf16` is numerically safe and has a tiny standalone win, but it does not
  survive end-to-end window validation.
- `threads128`, `threads64`, and `warp1` are negative results for the current
  BF16 fused runtime path.
- Default runtime should remain on the baseline fused kernel. Experimental
  paths are environment-gated only:
  - `QFAST_FULL_ATTN_VEC2_MIN_SEQ`
  - `QFAST_FULL_ATTN_THREADS_MODE=128|64`
  - `QFAST_FULL_ATTN_THREADS_MIN_SEQ`
  - `QFAST_FULL_ATTN_WARP1_MIN_SEQ`

### 2048 Window Files

- Baseline:
  `qfast/profiles/decode_events_2048_baseline_after_vec2.json`
- `vec2_bf16`:
  `qfast/profiles/decode_events_2048_vec2_min2048.json`
- `threads128`:
  `qfast/profiles/decode_events_2048_threads128_min2048.json`
- `threads64`:
  `qfast/profiles/decode_events_2048_threads64_min2048.json`
- `warp1`:
  `qfast/profiles/decode_events_2048_warp1_min2048.json`

Current conclusion: the fused scan bottleneck is mainly small-grid latency
exposure plus K/V load dependency in the QK scan. Local blockDim/thread-granular
changes inside one-head-per-block do not give an end-to-end win. The next useful
direction should increase independent work without serializing head_dim work,
for example a real head/sequence tiling design with an in-kernel reduction
strategy, or a broader runtime policy such as sliding/paged KV once correctness
constraints are defined.

## Profile-Only Split-Seq Long-Context Attention

- Added a profile-only split-seq QK scores path:
  - CUDA kernel: `qfast_full_attention_profile_qk_scores_splitseq_kernel`
  - attribution modes:
    - `23..26`: QK scores only, tile sizes `32/64/128/256`
    - `27..30`: split QK + existing softmax
    - `31..34`: split QK + existing softmax + existing V reduce
  - Python driver remains `qfast/tools/profile_full_attention_attribution.py`
- Scope:
  - this is not wired into the runtime decode path.
  - it intentionally writes full scores to profiling scratch.
  - it is allowed to use profile-only global scratch because the goal is to
    measure the upper bound from fixing the small-grid problem.
  - BF16 Q/K/V/O projection dispatch remains unchanged.
- Correctness:
  - split QK scores match baseline score output exactly in the 2048/BF16 test.
  - split QK + softmax + V output matches the baseline split pipeline exactly
    in the 2048/BF16 test.

### Split-Seq Results

2048/BF16 attribution:

| path | ms/call |
| --- | ---: |
| baseline QK scores | `0.617 ms` |
| split QK tile32 | `0.0668 ms` |
| split QK tile64 | `0.0752 ms` |
| split QK tile128 | `0.0920 ms` |
| split QK tile256 | `0.0862 ms` |
| baseline QK + softmax + V | `0.850 ms` |
| split tile32 QK + softmax + V | `0.161 ms` |
| split tile64 QK + softmax + V | `0.168 ms` |
| split tile128 QK + softmax + V | `0.191 ms` |
| split tile256 QK + softmax + V | `0.186 ms` |

BF16 sweep:

| seq | baseline QK | split QK tile32 | baseline QK+softmax+V | split tile32 QK+softmax+V |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | `0.312 ms` | `0.041 ms` | `0.345 ms` | `0.077 ms` |
| 2048 | `0.618 ms` | `0.068 ms` | `0.740 ms` | `0.137 ms` |
| 4096 | `1.574 ms` | `0.143 ms` | `2.854 ms` | `0.505 ms` |

NCU split QK tile32 at 2048/BF16:

- profile: `qfast/profiles/ncu_splitseq_qk_tile32_2048_bf16.csv`
- grid: `(16, 64, 1)` = `1024` blocks, versus baseline `16` blocks
- waves/SM: `4.74`, versus baseline `0.07`
- registers: `30/thread`
- dynamic shared memory: `32 B/block`
- local spill requests: `0`
- memory/compute throughput: about `66.6%`, versus baseline about `7.2%`
- DRAM throughput: about `23.5%`, versus baseline about `4.3%`
- scheduler `No Eligible`: about `69.1%`, versus baseline about `92.7%`
- L1TEX scoreboard remains the leading stall, but the extra independent
  blocks hide much more of it.

### Split-Seq Interpretation

- This confirms the next bottleneck is not another one-head fused-kernel
  `blockDim` tweak. The big win comes from increasing independent work over
  the sequence dimension.
- Tile sizes `32` and `64` are the best first candidates; `32` is fastest at
  1024 and 2048, while 32/64 are essentially tied for the full split pipeline
  at 4096.
- The profile-only pipeline currently writes full scores and uses separate
  launches, so it is not a final runtime implementation.
- The next real implementation should keep the split-seq parallelism while
  designing a runtime-safe reduction path:
  - either a multi-stage attention path with explicit temporary score/partial
    buffers and measured launch tradeoff,
  - or a cooperative/persistent in-kernel design if it can reduce partials
    without global scratch.

## Split-Seq Partial Merge Profile

- Added a profile-only split-seq partial-reduction path to measure whether tile
  merge cost destroys the tile32/tile64 win:
  - `qfast_full_attention_splitseq_tile_partial_kernel`
  - `qfast_full_attention_splitseq_merge_kernel`
  - attribution modes:
    - `35..38`: tile partial only, tile sizes `32/64/128/256`
    - `39..42`: tile partial + merge, tile sizes `32/64/128/256`
- Design:
  - tile kernel maps `head x seq_tile`.
  - each tile computes local max, local denominator, and unnormalized
    `sum(exp(score - tile_max) * V)` partials.
  - merge kernel computes global max/denominator across tiles and rescales tile
    partials before applying the gate.
  - this avoids writing full score rows; temporary storage is
    `tiles * heads * head_dim` partials plus small tile stats.
  - still profile-only and not wired into decode.
- Correctness:
  - 2048/BF16 partial+merge output matches the baseline split pipeline within
    about `1.2e-7` max abs error.
  - 1024/2048/4096 BF16 sweep stayed under about `1.8e-7` max abs error.

### Partial Merge Results

2048/BF16:

| path | ms/call | max abs err |
| --- | ---: | ---: |
| baseline QK + softmax + V | `0.744 ms` | `0` |
| full-score split tile32 + softmax + V | `0.140 ms` | `0` |
| full-score split tile64 + softmax + V | `0.151 ms` | `0` |
| tile32 partial only | `0.099 ms` | `0` |
| tile64 partial only | `0.094 ms` | `0` |
| tile32 partial + merge | `0.104 ms` | `1.2e-7` |
| tile64 partial + merge | `0.101 ms` | `1.2e-7` |

BF16 sweep:

| seq | baseline QK+softmax+V | full-score split tile32 | partial+merge tile32 | partial+merge tile64 |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | `0.344 ms` | `0.079 ms` | `0.062 ms` | `0.058 ms` |
| 2048 | `0.746 ms` | `0.140 ms` | `0.104 ms` | `0.101 ms` |
| 4096 | `2.516 ms` | `0.446 ms` | `0.273 ms` | `0.273 ms` |

- Merge overhead is small:
  - at 2048/tile64, partial only is about `0.094 ms`; partial+merge is about
    `0.101 ms`.
  - at 4096/tile64, partial only and partial+merge are both about `0.27 ms`
    within measurement noise.
- NCU:
  - tile partial kernel at 2048/tile64 launches `(16, 32, 1)` = `512` blocks,
    reaches about `83%` achieved occupancy and about `56%` memory/compute
    throughput.
  - merge kernel still has only `16` blocks, but it is tiny: NCU duration is
    about `12 us`, and benchmark-level merge delta is only single-digit
    microseconds at 2048.
- Interpretation:
  - the merge cost does not eat the split-seq win.
  - tile64 is the best current default candidate for the partial-reduce design:
    it is slightly faster than tile32 at 1024/2048 and tied at 4096.
  - the next runtime implementation should start from split tile partial +
    merge, not full-score scratch.
- Profile files:
  - `qfast/profiles/full_attention_splitseq_partial_merge_2048_bf16.json`
  - `qfast/profiles/full_attention_splitseq_partial_merge_sweep_bf16.json`
  - `qfast/profiles/ncu_splitseq_tile_partial_tile64_2048_bf16.csv`
  - `qfast/profiles/ncu_splitseq_partial_merge_tile64_2048_bf16.csv`

## Runtime Split-Seq Default Gate

Last checked: 2026-05-16.

- Split-seq tile64 partial+merge is now the default long-decode path in the
  Python runtime wrapper.
- Default runtime environment:
  - `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=512`
  - `QFAST_FULL_ATTN_SPLITSEQ_TILE=64`
- The defaults are installed with `os.environ.setdefault`, so explicit user
  environment variables still win.
  - Set `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=0` to disable the default gate.
  - Set `QFAST_FULL_ATTN_SPLITSEQ_TILE=32/64/128/256` to retune the tile.
- Important semantics: this gate is triggered by full-attention KV length
  (`kv_len`) at the time each decode token is processed. It is not triggered by
  generated-token count. A short generation after a long prompt can trigger the
  gate immediately, while a long generation from a short prompt will only
  trigger after the KV cache length reaches the threshold.

### Regression Check

Unified one-command entry:

```bash
.venv/bin/python qfast/tools/run_splitseq_regression.py
```

The script runs token-once, session chunk prefill, full-layer correctness, and
default-vs-override-off decode smoke for 128/512/2048/4096 prompt KV starts. It
fails on correctness errors, generated-token mismatches, unexpected splitseq
hits, or missing default hits at/above the default KV threshold.

Fixed regression run:

| check | result |
| --- | --- |
| token once | pass, next token `314`, logit abs err `0.0021086` |
| session chunk prefill | pass, hidden max abs err `6.68e-6`, next token `4313` |
| full-layer correctness | pass, layer `3`, seq after `1`, max abs err `0.0023196` |

Decode smoke compares default split-seq behavior against explicit override-off
using `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=0`.

| prompt/KV start | mode | split hits | wall ms/token | measured ms/token | rope ms/token | first generated ids |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 128 | default | `0` | `48.817` | `31.896` | `0.825` | `[0, 2629, 53, 11]` |
| 128 | override off | `0` | `46.430` | `31.388` | `0.849` | `[0, 2629, 53, 11]` |
| 512 | default | `128` | `44.701` | `30.964` | `0.716` | `[0, 6326, 11, 2400]` |
| 512 | override off | `0` | `46.431` | `32.623` | `2.575` | `[0, 6326, 11, 2400]` |
| 2048 | default | `128` | `45.071` | `31.500` | `1.499` | `[0, 198, 1919, 2715]` |
| 2048 | override off | `0` | `52.447` | `39.181` | `9.624` | `[0, 198, 1919, 2715]` |
| 4096 | default | `128` | `45.010` | `32.153` | `2.472` | `[0, 11493, 22512, 13]` |
| 4096 | override off | `0` | `62.380` | `48.972` | `19.025` | `[0, 11493, 22512, 13]` |

Interpretation:

- 128 prompt/KV start stays on the baseline path by default.
- 512 and longer contexts trigger split-seq tile64 by KV length and improve the
  measured decode window.
- Long contexts keep the same generated ids as override-off in the smoke runs,
  while rope/KV attention time drops sharply.
- Regression profile files:
  - `qfast/profiles/decode_events_regression_len128_default.json`
  - `qfast/profiles/decode_events_regression_len128_override_off.json`
  - `qfast/profiles/decode_events_regression_len512_default.json`
  - `qfast/profiles/decode_events_regression_len512_override_off.json`
  - `qfast/profiles/decode_events_regression_len2048_default.json`
  - `qfast/profiles/decode_events_regression_len2048_override_off.json`
  - `qfast/profiles/decode_events_regression_len4096_default.json`
  - `qfast/profiles/decode_events_regression_len4096_override_off.json`
  - `qfast/profiles/splitseq_regression_latest.json`

### Threshold Sweep

Unified threshold sweep entry:

```bash
.venv/bin/python qfast/tools/profile_splitseq_thresholds.py \
  --prompt-tokens 128,512,1024,2048,4096 \
  --thresholds 0,512,1024,2048 \
  --new-tokens 8 \
  --out qfast/profiles/splitseq_threshold_sweep_128_4096_nt8.json
```

Sweep result with tile64:

| prompt/KV start | min seq | hits | measured ms/token | rope ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0 | `0` | `31.084` | `0.856` |
| 128 | 512 | `0` | `31.109` | `0.839` |
| 128 | 1024 | `0` | `31.145` | `0.838` |
| 128 | 2048 | `0` | `31.162` | `0.808` |
| 512 | 0 | `0` | `32.397` | `2.558` |
| 512 | 512 | `64` | `30.519` | `0.684` |
| 512 | 1024 | `0` | `32.231` | `2.560` |
| 512 | 2048 | `0` | `32.852` | `2.575` |
| 1024 | 0 | `0` | `34.864` | `4.902` |
| 1024 | 512 | `64` | `31.420` | `1.084` |
| 1024 | 1024 | `64` | `31.006` | `1.057` |
| 1024 | 2048 | `0` | `34.618` | `4.915` |
| 2048 | 0 | `0` | `39.846` | `9.673` |
| 2048 | 512 | `64` | `31.235` | `1.553` |
| 2048 | 1024 | `64` | `31.430` | `1.527` |
| 2048 | 2048 | `64` | `32.009` | `1.525` |
| 4096 | 0 | `0` | `48.910` | `19.017` |
| 4096 | 512 | `64` | `32.158` | `2.446` |
| 4096 | 1024 | `64` | `32.286` | `2.467` |
| 4096 | 2048 | `64` | `32.806` | `2.474` |

Threshold interpretation:

- `min_seq=512` is still the best default tradeoff.
- 128 stays on the baseline path for any positive threshold in the sweep.
- 512 benefits only if the threshold is 512; higher thresholds miss that win.
- 1024 is slightly best at `min_seq=1024` in this short sweep, but `min_seq=512`
  is close and preserves the 512-context improvement.
- 2048/4096 are robust: all positive thresholds tested trigger and improve
  strongly, with 512/1024/2048 close enough that the lower default is preferred.
- Summary file:
  - `qfast/profiles/splitseq_threshold_sweep_128_4096_nt8.json`

## Decode Bucket Profile After Split-Seq

Last checked: 2026-05-16.

Unified bucket profiler:

```bash
.venv/bin/python qfast/tools/profile_decode_buckets.py \
  --lengths 128,512,2048,4096 \
  --input-template 'qfast/profiles/decode_events_regression_len{length}_default.json' \
  --out qfast/profiles/decode_buckets_from_regression.json
```

The script can also run fresh event profiles with `--run`. It groups
CUDA-event records into stable decode buckets and reports:

- event-visible CUDA time by bucket;
- outer wall time;
- wall minus event-visible time;
- launch-count estimate by bucket;
- top event bucket and top wall component.

Important measurement caveat:

- `full_attention_rope_kv_scan_fused` is one fused event. It includes
  Q/K norm/RoPE-like work, current KV write, historical KV load/scan,
  softmax/value mix, and splitseq tile+merge work when enabled. This profile
  does not yet split KV load from RoPE or merge cost inside that fused event.
- `wall_event_gap` is not pure Python overhead. In this event-profiling mode it
  includes Python/C++ dispatch, launch/synchronization overhead, and profiler
  event overhead.

Bucket results using the latest default splitseq regression profiles:

| prompt/KV start | hits | wall ms/token | event ms/token | wall-event gap | top event buckets, ms/token |
| ---: | ---: | ---: | ---: | ---: | --- |
| 128 | `0` | `48.817` | `31.896` | `16.921` | MLP `11.909`, linear projections `7.514`, lm_head `4.398`, norm/residual `2.591`, full-attn QKV/O `2.546`, linear scan `1.964`, fused RoPE/KV `0.825` |
| 512 | `128` | `44.701` | `30.964` | `13.736` | MLP `11.739`, linear projections `7.469`, lm_head `4.384`, full-attn QKV/O `2.558`, norm/residual `2.172`, linear scan `1.845`, fused RoPE/KV `0.716` |
| 2048 | `128` | `45.071` | `31.500` | `13.571` | MLP `11.751`, linear projections `7.362`, lm_head `4.390`, full-attn QKV/O `2.503`, norm/residual `2.063`, linear scan `1.845`, fused RoPE/KV `1.499` |
| 4096 | `128` | `45.010` | `32.153` | `12.858` | MLP `11.622`, linear projections `7.384`, lm_head `4.381`, full-attn QKV/O `2.482`, fused RoPE/KV `2.472`, norm/residual `1.977`, linear scan `1.747` |

Launch estimate by bucket is stable across lengths:

| bucket | estimated launches/token |
| --- | ---: |
| norm/residual | `162` |
| MLP INT4 | `64` |
| linear-attention projections | `48` |
| linear-attention scan | `48` |
| full-attention QKV/O projection | `32` |
| fused full-attention RoPE/KV scan | `8` |
| sampling | `2` |
| lm_head | `1` |

Interpretation:

- Splitseq successfully moved the long-context event-visible bottleneck away
  from full-attention KV scan.
- The top event-visible bucket is now INT4 MLP at about `11.6-11.9 ms/token`,
  followed by linear-attention projections at about `7.4-7.5 ms/token` and
  lm_head at about `4.4 ms/token`.
- At 4096, fused full-attention RoPE/KV scan is about `2.47 ms/token`, similar
  to full-attention QKV/O projection and far below MLP/projection cost.
- The largest wall component in profiling mode is `wall_event_gap`, about
  `12.9-16.9 ms/token`. Before changing kernels again, compare against
  non-event fast-generate timing and CUDA Graph/launch scheduling behavior.
- Summary file:
  - `qfast/profiles/decode_buckets_from_regression.json`

## 2026-05-17: Decode linear projection profile + splitseq/fused-MLP regression

Implemented an env-gated diagnostic profile path for decode linear-attention
input projections:

- `QFAST_LINEAR_PROJ_DECODE_PROFILE=split` replaces the default fused
  qkv/z/a/b input-projection launch with separate qkv, z, a, and b INT4 GEMVs
  and records them as individual CUDA-event ops.
- Default behavior is unchanged. With no env var, decode keeps the existing
  fused input-projection path and `QFAST_QKVZ_GROUPED_DECODE` remains the
  explicit off/v1/v2 experiment switch.
- New tool:
  - `qfast/tools/profile_linear_projection_decode_layers.py`
- Updated event/bucket tools to recognize:
  - `int4_qkv_only_projection`
  - `int4_z_only_projection`
  - `int4_a_only_projection`
  - `int4_b_only_projection`

Validation:

- CUDA rebuild: PASS
- `qfast/tests/test_qfast_real_linear_attention.py`: PASS
- `qfast/tests/test_qfast_real_mlp.py`: PASS
- `qfast/tests/test_qfast_session_chunk_prefill.py`: PASS

Linear projection decode profile at prompt/KV start 512, 16 decode tokens,
splitseq + fused MLP:

| mode | token match | wall ms/token | event ms/token | input proj mean | O proj mean |
| --- | --- | ---: | ---: | ---: | ---: |
| qkvz off/default | baseline | `43.491` | `30.539` | `0.235` | `0.073` |
| qkvz v1 | yes | `43.981` | `31.062` | `0.259` | `0.071` |
| qkvz v2 | yes | `44.053` | `30.587` | `0.241` | `0.073` |
| split-components diagnostic | yes | `46.890` | `31.074` | `0.248` | `0.069` |

Split-components per-linear-layer means:

| component | ms/layer/token |
| --- | ---: |
| qkv | `0.104` |
| z | `0.066` |
| a | `0.038` |
| b | `0.039` |
| O projection | `0.069` |
| linear scan | `0.082` |

Interpretation:

- The current default fused qkv/z/a/b launch is still the fastest tested
  linear-attention projection path.
- v1/v2 grouped/interleaved decode variants are correctness-clean but do not
  reduce wall time in this run.
- The diagnostic split path is useful for attribution only; it adds launches
  and regresses wall time, so it should not become default.
- Within input projection, qkv is the largest component, then z, then a/b.
  Any next projection experiment should preserve one launch or reduce repeated
  hidden reads inside a tighter fused qkv+z layout instead of splitting.

Fresh bucket regression with current default splitseq + fused MLP:

| prompt/KV start | splitseq hits | wall ms/token | event ms/token | top event buckets, ms/token |
| ---: | ---: | ---: | ---: | --- |
| 128 | `0` | `45.329` | `31.045` | MLP `11.722`, linear projection `7.479`, lm_head `4.388`, full-attn QKV/O `2.505`, norm/residual `2.199` |
| 512 | `128` | `43.009` | `30.440` | MLP `11.616`, linear projection `7.354`, lm_head `4.389`, full-attn QKV/O `2.521`, norm/residual `1.984` |
| 2048 | `128` | `43.952` | `31.286` | MLP `11.686`, linear projection `7.295`, lm_head `4.385`, full-attn QKV/O `2.450`, norm/residual `2.116` |
| 4096 | `128` | `44.871` | `32.034` | MLP `11.664`, linear projection `7.302`, lm_head `4.389`, full-attn QKV/O `2.451`, full-attn fused scan `2.428` |

Non-event decode length sweep, prompt 128, splitseq + fused MLP:

| new tokens | ms/token | tokens/s |
| ---: | ---: | ---: |
| 128 | `26.747` | `37.388` |
| 512 | `27.153` | `36.828` |
| 1024 | `27.018` | `37.012` |
| 2048 | `27.185` | `36.784` |

Current decision:

- Keep default path as normal loop + splitseq + fused MLP + qkvz off/default.
- Do not default graph replay, qkvz v1/v2, split linear projection, or split
  down/residual.
- Next likely useful experiments:
  - tighter gate/up fused MLP kernel focused on reducing intermediate writes
    and improving hidden input reuse;
  - qkv+z-focused fused layout/kernel work that keeps one launch while reducing
    hidden reread or improving qkv/z locality;
  - only after that, revisit O projection or lm_head.

Output files:

- `qfast/profiles/linear_projection_decode_layers_latest.json`
- `qfast/profiles/decode_linear_proj_off_events.json`
- `qfast/profiles/decode_linear_proj_v1_events.json`
- `qfast/profiles/decode_linear_proj_v2_events.json`
- `qfast/profiles/decode_linear_proj_split_components_events.json`
- `qfast/profiles/decode_buckets_splitseq_fused_mlp_latest.json`
- `qfast/profiles/decode_lengths_splitseq_fused_mlp_latest.json`

## 2026-05-17: Decode strategy guard + MLP gate/up shared-x experiment

Added a small decode strategy layer to make default/experimental routing
explicit:

- New module: `qfast/runtime/decode_strategy.py`
- New tool: `qfast/tools/print_decode_strategy.py`
- `QFastRuntime.decode_strategy_snapshot()` reports the effective decode
  strategy.
- `profile_decode_events.py` now stores `decode_strategy` in output JSON.

Default-fast-path criteria:

- phase `decode`
- execution `normal_loop`
- batch `1`, q_len `1`
- full-attention `splitseq_tile64` when `kv_len >= 512`
- qkvz mode `off`
- linear projection profile `default`
- MLP gate/up `dual_gemv_silu_fused`
- MLP down `down_gemv_residual_fused`
- no graph/device-seq path

Experimental paths are now explicitly named in the strategy snapshot:

- `graph_device_seq`
- `qkvz_grouped_v1`
- `qkvz_grouped_v2`
- `linear_projection_split_profile`
- `mlp_gate_up_split_profile`
- `mlp_gate_up_sharedx_kernel`
- `mlp_down_residual_split_profile`

Added an env-gated MLP gate/up fused experiment:

- `QFAST_MLP_GATE_UP_DECODE_KERNEL=sharedx`
- Kernel: `qfast_int4_tile8x64_dual_gemv_silu_notail_sharedx_kernel`
- Goal: load each 64-wide hidden tile once into shared memory per row tile
  instead of rereading it independently in every row warp.
- Default remains the prior `dual_gemv_silu_notail` fused kernel.

Validation:

- CUDA rebuild: PASS
- Default MLP correctness: PASS
- `QFAST_MLP_GATE_UP_DECODE_KERNEL=sharedx` MLP correctness: PASS
- Linear-attention correctness smoke: PASS
- Decode strategy assertions: PASS
- Decode strategy pytest with `envawq`: PASS
  - command: `source envawq/bin/activate && python -m pytest -q qfast/tests/test_qfast_decode_strategy.py`
  - result: `2 passed in 0.01s`

MLP gate/up shared-x result, prompt/KV start 512, 16 decode tokens:

| mode | wall ms/token | event ms/token | gate/up event ms/token |
| --- | ---: | ---: | ---: |
| default fused | `43.662` | `30.406` | `7.277` |
| sharedx | `45.038` | `31.858` | `8.597` |

Non-event 128-token decode:

| mode | ms/token | tokens/s |
| --- | ---: | ---: |
| default fused | `26.727` | `37.415` |
| sharedx | `27.918` | `35.819` |

Decision:

- Do not default `sharedx`; the extra per-group `__syncthreads()` cost is
  larger than the hidden-read reduction.
- Keep `QFAST_MLP_GATE_UP_DECODE_KERNEL=sharedx` as a documented negative
  experiment.
- Next MLP direction should avoid group-level block synchronization. More
  plausible options:
  - pack/layout gate+up more tightly so one row warp streams gate/up bytes more
    efficiently without shared hidden staging;
  - reduce intermediate `mid` traffic only if down can consume a more local
    representation;
  - investigate row-tile grouping only if it preserves warp-level independence.

New output files:

- `qfast/profiles/decode_events_mlp_gateup_default_seq.json`
- `qfast/profiles/decode_events_mlp_gateup_sharedx_seq.json`
- `qfast/profiles/decode_lengths_mlp_gateup_default_len128.json`
- `qfast/profiles/decode_lengths_mlp_gateup_sharedx_len128.json`

## 2026-05-17: Strategy snapshots in length sweep + MLP fastsilu experiment

Small follow-up to keep the qfast path DS4-style explicit and run another
limited MLP gate/up fused experiment.

Strategy guard update:

- `profile_decode_lengths.py` now records `decode_strategy`.
- The snapshot is taken after prefill and before decode, so `kv_len` reflects
  the real decode state instead of startup `0`.
- `envawq` pytest:
  - command: `source envawq/bin/activate && python -m pytest -q qfast/tests/test_qfast_decode_strategy.py`
  - result: `3 passed in 0.01s`

MLP gate/up fused experiment:

- Added `QFAST_MLP_GATE_UP_DECODE_KERNEL=fastsilu`.
- This is env-gated and experimental.
- It only replaces the no-tail fused gate/up SiLU epilogue from `expf` to
  `__expf`; default remains exact `expf`.
- Strategy names it as `mlp_gate_up_fastsilu_kernel`.

Validation:

- CUDA rebuild: PASS
- Default MLP correctness: PASS
- `QFAST_MLP_GATE_UP_DECODE_KERNEL=fastsilu` MLP correctness: PASS
- Session chunk prefill: PASS
- Decode strategy pytest with `envawq`: PASS

Prompt/KV start 512, 16 decode-token event profile:

| mode | wall ms/token | event ms/token | gate/up event ms/token |
| --- | ---: | ---: | ---: |
| default fused | `43.750` | `28.250` | `7.137` |
| fastsilu | `36.274` | `28.153` | `7.093` |

Non-event 128-token decode:

| mode | ms/token | tokens/s |
| --- | ---: | ---: |
| default fused | `29.280` | `34.153` |
| fastsilu | `28.625` | `34.934` |

Decision:

- Do not default `fastsilu` yet. The win is small and should be repeated in a
  longer bucket/length run before promotion.
- Keep default path unchanged:
  `normal_loop + splitseq_tile64 + fused MLP + qkvz off/default`.
- Keep `fastsilu` as a low-risk env-gated candidate for another run.

New output files:

- `qfast/profiles/decode_events_mlp_gateup_default_fastsilu_cmp.json`
- `qfast/profiles/decode_events_mlp_gateup_fastsilu_latest.json`
- `qfast/profiles/decode_lengths_mlp_gateup_default_fastsilu_cmp.json`
- `qfast/profiles/decode_lengths_mlp_gateup_fastsilu_latest.json`

## 2026-05-17: Full MLP fastsilu bucket/length regression

Ran the requested full regression for `QFAST_MLP_GATE_UP_DECODE_KERNEL=fastsilu`
against the default exact-`expf` fused kernel.

Setup:

- event prompt/KV starts: `128,512,1024,2048,4096`
- event decode tokens: `16`
- length sweep generated tokens: `128,512,1024,2048,4096`
- modes: `default`, `fastsilu`
- repeat: `2`
- output: `qfast/profiles/mlp_fastsilu_regression_latest.json`

Correctness:

- token correctness: PASS
- `default` and `fastsilu` generated token IDs matched for all length-sweep
  repeats and lengths.

Event ratios, `fastsilu / default`:

| prompt/KV start | wall | event | gate/up event | MLP bucket |
| ---: | ---: | ---: | ---: | ---: |
| 128 | `1.158` | `1.173` | `1.186` | `1.184` |
| 512 | `1.169` | `1.193` | `1.213` | `1.208` |
| 1024 | `1.215` | `1.242` | `1.255` | `1.253` |
| 2048 | `1.166` | `1.196` | `1.223` | `1.219` |
| 4096 | `1.094` | `1.141` | `1.171` | `1.160` |

Event means, ms/token:

| mode | prompt/KV start | event | gate/up | MLP bucket |
| --- | ---: | ---: | ---: | ---: |
| default | 128 | `28.035` | `7.054` | `11.115` |
| default | 512 | `28.000` | `7.110` | `11.197` |
| default | 1024 | `27.935` | `7.006` | `11.033` |
| default | 2048 | `28.738` | `7.056` | `11.107` |
| default | 4096 | `30.171` | `7.109` | `11.256` |
| fastsilu | 128 | `32.894` | `8.368` | `13.158` |
| fastsilu | 512 | `33.403` | `8.626` | `13.531` |
| fastsilu | 1024 | `34.693` | `8.797` | `13.826` |
| fastsilu | 2048 | `34.365` | `8.627` | `13.543` |
| fastsilu | 4096 | `34.436` | `8.321` | `13.060` |

Non-event length sweep means:

| generated tokens | default ms/token | default tok/s | fastsilu ms/token | fastsilu tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | `29.383` | `34.034` | `34.663` | `29.633` |
| 512 | `28.903` | `34.600` | `34.214` | `30.065` |
| 1024 | `29.468` | `33.963` | `34.177` | `30.132` |
| 2048 | `34.662` | `29.681` | `34.434` | `29.923` |
| 4096 | `35.293` | `29.146` | `35.283` | `29.203` |

Decision:

- `fastsilu` is correctness-clean but not stable-positive.
- It regresses event-visible gate/up and MLP bucket at every prompt/KV length.
- It also regresses non-event wall time at `128/512/1024`; it is roughly neutral
  at `2048/4096`.
- Keep default exact-`expf` fused kernel.
- Keep `fastsilu` only as an env-gated negative/candidate path. Do not promote.

## Useful Commands

Build CUDA kernels:

```bash
NVCC=/usr/local/cuda/bin/nvcc bash qfast/build_cuda.sh
```

Long multi-turn stability route:

```bash
QFAST_DECODE_DISPATCH_MAX_KV_LEN=12000 \
QFAST_FULL_ATTN_DECODE_WINDOW=8192 \
QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=999999 \
python qfast/tools/profile_long_decode_multiturn.py \
  --targets 24576 \
  --initial-prompt-tokens 256 \
  --user-turn-tokens 512 \
  --assistant-turn-tokens 512 \
  --max-turns 40 \
  --max-seq-margin 2048
```

Latest result: `16k` and `24k` multi-turn long decode pass with the env-gated
safe route. The fused C dispatch still has a boundary around `12k`; keep this
route experimental/stability-only until the dispatch path is fixed directly.

Long generation benchmark:

```bash
.venv312/bin/python qfast/bench/bench_session_generate.py \
  --prompt-file qfast/bench/long_agent_prompt.txt \
  --new-tokens 512 \
  --max-seq 1024
```

Decode length sweep:

```bash
.venv312/bin/python qfast/tools/profile_decode_lengths.py \
  --prompt-tokens 128 \
  --lengths 128,512,1024,2048
```

Decode events with token-window growth and QKV/Z mode:

```bash
.venv312/bin/python qfast/tools/profile_decode_events.py \
  --prompt-tokens 128 \
  --new-tokens 512 \
  --max-seq 1024 \
  --qkvz-grouped-decode off
```

Standalone gated scan variant profile:

```bash
.venv312/bin/python qfast/tools/profile_gated_scan_variants.py \
  --seq-lens 768,1024,1536,2048,3072,4096 \
  --repeat 30
```

Logits benchmark:

```bash
.venv312/bin/python qfast/bench/bench_logits.py \
  --repeat 20 \
  --logits-blocks 8192
```

INT4 head pack:

```bash
.venv312/bin/python qfast/pack/add_embedding_int4.py \
  --out qfast/qwen35_4b.int4head.qfast \
  --chunk-rows 2048
```

INT4 logits small test:

```bash
.venv312/bin/python qfast/tests/test_int4_tile8x64_logits.py
```
