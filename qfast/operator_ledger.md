# qfast Operator Ledger

Last updated: 2026-05-10

This ledger classifies the current Qwen3.5-4B qfast inference path by compute
cost, memory traffic, scheduling overhead, statefulness, and optimization
strategy. It is meant to guide the next optimization pass so work is driven by
the bottleneck shape, not by adding isolated fusions.

## Current Model Shape

- Model target: fixed `models/Qwen3.5-4B`.
- Runtime target: batch-1 decode first, chunked prefill second.
- Layers: 32 decoder layers.
- Layer mix: 24 linear-attention layers, 8 full-attention layers.
- Hidden size: 2560.
- MLP intermediate size: 9728.
- Full attention: 32 query heads, 8 KV heads, head dim 256.
- Main resident dtype path: INT4 major weights, FP32 activations/scratch, BF16
  KV cache by default.

## Decision Tags

| Tag | Meaning | Default action |
| --- | --- | --- |
| `compute-bound` | Dominated by arithmetic, unpack, reductions, or GEMV work. | Optimize kernel math/layout before wrapping it in more scheduling. |
| `memory-bound` | Dominated by global reads/writes or cache traffic. | Reduce traffic, reuse data, change layout, or fuse only when it saves a real read/write. |
| `launch-bound` | Per-token kernel count is the visible cost. | Fuse larger blocks or use CUDA Graph after the launch schedule is stable. |
| `stateful` | Depends on recurrent state, KV cache, sequence position, or sampler state. | Keep on GPU and make state layout explicit. |
| `precomputable` | Values can be fixed for max context/model shape. | Precompute on host or once on GPU, then keep resident. |
| `fusible` | Can be merged with a neighbor without harming accuracy or layout. | Fuse only when it removes a launch or a full hidden/intermediate pass. |
| `quality-sensitive` | Floating-point order or quantization can change output. | Require hidden/logit tests, not just same next token. |

## Decode Ledger

| Stage | Current role | Dominant cost | Tags | Current qfast state | Recommended next action |
| --- | --- | --- | --- | --- | --- |
| Token embedding lookup | Load next token row into `hidden_a`. | Small memory copy over hidden. | `memory-bound`, `launch-bound`, `precomputable-ish` | BF16 and INT4 embedding paths exist. C fast loop can keep token id on GPU. | Keep simple. Only fuse with token handoff if it falls naturally into a persistent decode path. |
| Input RMSNorm | Normalize hidden before attention block. | Full hidden read, sum-square reduction, scale write. | `memory-bound`, `launch-bound`, `fusible` | Warp-shuffle reduction path exists. | Do not optimize alone. Fuse only into a larger layer block or into a projection kernel if it removes a full hidden pass cleanly. |
| Linear-attention QKV/Z/A/B projections | Produce linear-attention projection vectors for 24/32 layers. | INT4 GEMV unpack, scale loads, dot products. | `compute-bound`, `memory-bound`, `launch-bound`, `quality-sensitive` | Single-token path uses `qfast_int4_tile8x64_four_gemv_kernel` for qkv/z/a/b. | High priority. Improve INT4 tile layout/GEMV mapping before more small fusions. Consider a larger linear-attention decode kernel after GEMV bottleneck is understood. |
| Linear-attention conv/state update | Update convolution and recurrent state. | Small state reads/writes, per-channel math. | `stateful`, `memory-bound`, `fusible` | Resident conv and recurrent states exist. Chunk scan path exists but remains sequential for state update. | Keep on GPU. Optimize state layout and combine with adjacent projection/scan work only if it reduces state traffic. |
| Linear-attention delta/scan core | Applies linear attention recurrent update and produces attention output core. | State traffic, per-head reductions, dynamic recurrence. | `stateful`, `memory-bound`, `compute-bound`, `quality-sensitive` | `qfast_linear_delta_state_kernel` has warp-shuffle reduction for value RMS. Shared caching experiment was slower. | High priority after GEMV. Avoid extra synchronization-heavy rewrites. Explore larger fused linear-attention decode only with end-to-end benchmark as judge. |
| Linear-attention out projection | Project attention output back to hidden. | INT4 GEMV over hidden output. | `compute-bound`, `memory-bound`, `fusible` | Generic INT4 GEMV path; tried `out_proj + residual + RMS partial` but reverted due to hidden mismatch. | Keep strict correctness. Revisit fusion only if deterministic accumulation order is preserved or tests accept defined tolerance. |
| Attention residual + post RMSNorm | Residual add and post norm before MLP. | Full hidden read/write and reduction. | `memory-bound`, `launch-bound`, `fusible` | `qfast_add_sum_squares_kernel` fuses residual add plus RMS partial. | Already a reasonable local fusion. Further work belongs inside a larger layer fusion. |
| MLP gate/up projections | Produce gate/up intermediate vectors. | Large INT4 GEMV, intermediate writes. | `compute-bound`, `memory-bound`, `launch-bound` | INT4 MLP gate/up/SwiGLU fusion exists. Microbench stayed around 0.395 ms, so GEMV remains the cost. | Optimize INT4 GEMV and intermediate layout. Do not spend more time on activation-only fusion. |
| MLP SwiGLU | `SiLU(gate) * up`. | Intermediate pass over 9728 values. | `memory-bound`, `fusible` | Fused with gate/up path in retained implementation. | Keep fused. Only revisit with MLP block fusion or different intermediate layout. |
| MLP down projection + residual | Project intermediate to hidden and add residual. | Large INT4 GEMV plus hidden write. | `compute-bound`, `memory-bound`, `fusible` | `qfast_int4_tile8x64_gemv_residual_kernel` writes `residual + down(mid)` directly. | Keep. Further gains likely require better down GEMV tiling, not another add fusion. |
| Full-attention Q/K/V projections | Produce Q/K/V for 8 full-attention layers. | BF16 GEMV projections. | `compute-bound`, `launch-bound`, `quality-sensitive` | `qfast_bf16_three_gemv_kernel` launches Q/K/V together. Warp-shuffle reductions are used. | Keep fused. Next gains likely come from KV scan and sequence-length specialization. |
| Q/K RMSNorm and RoPE-like position handling | Normalize Q/K and apply position-dependent transform where needed. | Small per-head math plus reads/writes. | `precomputable`, `fusible`, `launch-bound` | Q/K RMS sums in fused full-attention kernel are computed once per head. | Treat as fixed-shape auxiliary work. Precompute position tables and keep resident; apply inside Q/K or attention kernel, not as standalone kernels. |
| Full-attention KV cache write | Store new K/V into resident cache. | Sequential cache write. | `stateful`, `memory-bound`, `fusible` | Fused into `qfast_full_attention_store_cache_gated_kernel`. BF16 KV is default. | Keep fused. Plan paged/sliding/quantized KV before very long context. |
| Full-attention KV scan + softmax + value mix | Scan historical KV for current token. | Grows with sequence length; KV reads and softmax reductions. | `stateful`, `memory-bound`, `compute-bound`, `quality-sensitive` | Optimized fused kernel uses warp-shuffle dot reductions and parallel max/denom. Improved long decode to about 33-35 tok/s range, but speed still drops with long output. | Highest priority for long decode. Specialize by sequence range, improve cache layout, then design paging/sliding policies. |
| Full-attention O projection + residual/post norm/MLP | Finish full-attention layer and MLP. | Projection/GEMV plus hidden/intermediate passes. | `compute-bound`, `memory-bound`, `fusible` | Chunk path batches Q/K/V, O projection, residual, post RMSNorm, INT4 MLP, final residual. Decode path has local fusions. | Decode still needs larger block-level fusion only after KV scan cost is under control. |
| Final RMSNorm | Normalize final hidden before logits. | Full hidden reduction. | `memory-bound`, `launch-bound`, `fusible` | Final logits RMSNorm fusion was tried and reverted due to no meaningful speedup. | Leave as is unless logits path is redesigned. |
| LM head / logits argmax | Compute vocab logits and select token. | Large vocab x hidden dot product. | `compute-bound`, `memory-bound`, `launch-bound` | BF16 head around 4.9-5.4 ms/logits; INT4 head around 4.6-4.7 ms for argmax. GPU reduce exists. | Continue only after decoder bottleneck work. INT4 head helps memory, but decoder layers dominate end-to-end. |
| Sampling | Temperature/top-k/top-p/repetition penalty. | Candidate reduction plus CPU/GPU state handling. | `stateful`, `launch-bound`, `quality-sensitive` | GPU top-k candidates exist. Top-p and repetition penalty still partly CPU over reduced candidates. | Keep argmax/top-k on GPU. Move more sampler state to GPU only when sampling becomes visible in the profile. |

## Prefill Ledger

| Stage | Current role | Dominant cost | Tags | Current qfast state | Recommended next action |
| --- | --- | --- | --- | --- | --- |
| Batched embedding | Load prompt rows into `[chunk, hidden]`. | Memory bandwidth. | `memory-bound`, `launch-bound` | `qfast_embedding_lookup_bf16_batch_f32` exists. | Good enough. Keep resident and avoid host round trips. |
| Row RMSNorm | Normalize chunk rows. | Row-wise reductions. | `memory-bound`, `launch-bound`, `fusible` | `qfast_rms_norm_rows_f32` exists. | Fuse only where it removes row buffer traffic. |
| Batched INT4 GEMV projections | Run prompt-token projections. | INT4 GEMV over chunk rows. | `compute-bound`, `memory-bound` | Generic batch GEMV and batched projection APIs exist. Batch=16 improves per-token projection cost. | High value for prefill. Continue batching projection-heavy sections. |
| Linear-attention chunk scan | Update recurrent state across prompt chunk. | Sequential dependence over tokens. | `stateful`, `memory-bound`, `quality-sensitive` | Sequential chunk-scan API exists; correctness step more than speedup. | Build a better chunk scan only if recurrence math permits useful parallelism; otherwise focus on reducing surrounding GEMV cost. |
| Full-attention chunk Q/K/V | Prompt Q/K/V projection for full-attention layers. | BF16 GEMV. | `compute-bound`, `memory-bound` | Batched Q/K/V wired into full-attention chunk path. | Keep batched. |
| Full-attention chunk causal scan | Prompt full attention inside chunk. | Causal attention over chunk plus KV history. | `stateful`, `memory-bound`, `compute-bound`, `quality-sensitive` | Current scan is still sequential by token inside chunk. | Highest prefill priority: true multi-token causal-attention chunk kernel. |
| Prompt cache | Reuse stable prefixes. | Avoided compute rather than faster compute. | `stateful`, `precomputable` | Not implemented. | High practical value for agent/tool prompts. Add before chasing marginal kernel improvements if use case has stable prefixes. |

## Precompute And Fixed-Shape Ledger

| Item | Why it can be fixed | Current/desired handling | Priority |
| --- | --- | --- | --- |
| RoPE sin/cos or equivalent positional tables | Max sequence, head dim, scale, and model are fixed. | Precompute once and keep resident. Apply inside Q/K or attention kernels. | Medium. Valuable mostly to remove small dynamic work and standalone launches. |
| Layer schedule | 32 layers and layer types are fixed. | Store layer dispatch plan once. CUDA Graph path already exists for argmax. | High. Use for graph capture and specialized decode paths. |
| Tensor pointer tables | Resident weights and scratch layout are fixed after load. | Runtime already passes pointer arrays. | Medium. Can be packed into C++ runtime structs later to reduce ctypes/API complexity. |
| KV cache layout metadata | Max seq, heads, head dim, dtype fixed per session. | Keep explicit. Add paging/sliding metadata before long context. | High for long context. |
| Quant scales/layout | INT4 tile shape and groups are fixed per qfast pack. | Already packaged with kernel-friendly layout. | High. Main opportunity is better layout, not more metadata. |
| Sampling masks/repetition state | Depends on generated history. | Not fully precomputable. Keep compact candidate/state data on GPU if sampling cost grows. | Low/medium. |

## Quantization Position

The current qfast INT4 path should be treated as an internal execution layout,
not as a new quantization algorithm.

- Source quantization is simple symmetric INT4 block quantization with 64-column
  groups and one FP16 scale per group.
- qfast repacks that data into `INT4_TILE8X64_V1` so the CUDA kernels can read
  weights in the layout they expect.
- This is useful for fixed-shape kernel execution, but it is not expected to
  beat calibrated AWQ/GPTQ-style quantization on quality by default.
- Until the INT4 kernels and layer schedule are more mature, avoid making the
  external model format more special. Keep qfast-specific packing behind the
  runtime boundary.

Near-term rule: improve kernel/layout execution first, while keeping BF16 and
existing qpack paths as quality references. Add AWQ/GPTQ import or calibration
only after the current bottleneck split is stable enough that quantization
quality/speed can be measured in isolation.

## Optimization Triage

### Keep On GPU And Optimize Deeply

- INT4 GEMV for linear attention and MLP.
- Full-attention KV scan and value mix.
- Full-attention Q/K/V and O projections.
- LM head argmax/top-k reductions.
- Recurrent state and KV cache updates.

These define the real speed envelope. They should be judged by end-to-end decode
and prefill benchmarks, not only by microbenchmarks.

### Fuse When It Saves A Full Pass Or Launch

- Residual add with RMSNorm sum-square collection.
- MLP down projection with residual add.
- Q/K/V projection groups.
- Gate/up with SwiGLU only if intermediate traffic is reduced.
- Cache write with attention scan.

These fusions are worth keeping because they remove either a launch or a full
hidden/intermediate read-write pass. The reverted `out_proj + residual + RMS
partial` experiment is the warning case: a fusion that changes accumulation
order can be too expensive in correctness risk.

### Fixed-Shape Or Precompute

- RoPE/position tables.
- Layer schedule and graph-capture schedule.
- Static tensor pointer tables and shape metadata.
- Prompt/system prefixes through a prompt cache.

These should not become standalone per-token work. If they are needed during
decode, they should be resident data read by the larger kernel that already owns
the nearby math.

### Lower Priority For Now

- More standalone add/norm reductions.
- Python-loop removal without CUDA Graph or larger layer fusion.
- Activation-only MLP fusion.
- INT4 lm_head work beyond the current argmax path, unless logits becomes the
  measured top bottleneck again.
- Full sampler migration to GPU before sampling dominates the profile.

## Next Measurement Plan

1. Record one stable decode split:
   - full 32-layer decoder time
   - 24 linear-attention layers total
   - 8 full-attention layers total
   - final norm + logits
   - sampling

2. Add per-layer launch count estimates:
   - linear-attention layer launch count
   - full-attention layer launch count
   - logits launch count
   - fast-generate loop launch count per token

3. Run sequence-length sensitivity:
   - 128, 512, 1024, 2048 generated tokens
   - separate the full-attention KV scan growth from the fixed linear-attention cost

4. Run chunk-size sensitivity for prefill:
   - 8, 16, 32, 64 prompt-token chunks
   - measure full 32-layer prefill and full-attention-only chunk time

5. Decide the next implementation by bottleneck class:
   - If full-attention grows with sequence length: specialize KV scan or add memory policy.
   - If linear layers are fixed dominant cost: build larger fused linear-attention decode.
   - If launch count dominates after fusion: improve CUDA Graph reuse or persistent decode.
   - If logits becomes dominant: revisit INT4 head candidate generation and reduction.

## Working Hypothesis

The current qfast decode path is no longer blocked by Python. It is blocked by a
mix of fixed per-layer INT4/BF16 projection cost, launch count inside 24
linear-attention layers, and sequence-length-dependent KV scanning in 8
full-attention layers. The next meaningful speedup should come from either a
better full-attention KV scan/memory policy for long outputs or a larger fused
linear-attention decode kernel for the fixed-cost majority of layers.

## Latest Decode Split Update

- Grouped QKV/Z v2 is wired into the end-to-end fast-generate path, but the
  current pack does not persist interleaved v2 tensors and runtime-synthesized
  v2 is slightly slower than `off` in both event profiling and 128/512-token
  fast-argmax sweeps.
- Treat grouped QKV/Z v2 as not retained for short-decode speed until the pack
  persists the interleaved payload and NCU shows a real memory-access win.
- The 512-token event profile shows `rope_kv_write_attention` is the only major
  operator with strong window growth:
  - first 128-token window: about `1.07 ms/token`
  - last 128-token window: about `2.81 ms/token`
  - growth: about `2.62x`
- Fixed-cost operators stayed flat across the same windows:
  - `int4_qkv_z_projection`: about `1.00x`
  - `linear_attention_scan`: about `1.01x`
  - `lm_head`: about `1.00x`
- Current priority split:
  - short decode: larger linear-attention fusion or launch-count reduction.
  - long decode: specialize full-attention KV scan/kernel shape before changing
    unrelated memory policy layers.

## Kernel Optimization Blocker

- A warp-per-head full-attention scan experiment was attempted and removed.
- Root cause of the clean-rebuild mismatch was dispatch/layout drift:
  - current qfast/qpack packages store full-attention Q/K/V/O as `BF16_RAW`.
  - rebuilt CUDA source was using INT4 TILE8x64 GEMV for full-attention
    Q/K/V/O.
- Restored full-attention Q/K/V/O to BF16 GEMV paths and relaxed only the
  tests whose old thresholds were stricter than the already documented BF16
  full-attention numeric noise.
- Clean rebuild is correctness-clean again:
  - full layer: known `0.0023196` max error
  - session chunk prefill: `6.68e-6` hidden mismatch and exact next token
  - linear layer and MLP remain under `1e-6`
- Next long-decode kernel work can continue from this baseline. Keep BF16
  full-attention Q/K/V/O dispatch fixed unless a new pack format stores those
  tensors in INT4.

## Standalone Gated Scan Variant

- Added a standalone `rope_kv_write_attention` scan-shape profiler without
  wiring the experiment into full-layer/generate paths.
- Scope is deliberately narrow:
  - keep full-attention Q/K/V/O BF16 projection paths unchanged.
  - compare only the existing gated scan kernel against a one-warp-per-head
    scan variant.
- Standalone correctness against the existing gated scan is good:
  max abs error is around `1e-7`.
- Performance split:
  - `warp1` is slower below about 2k sequence length.
  - `warp1` becomes faster at long sequence lengths:
    about `2.08x` at seq 2048, `2.03x` at seq 3072, and `1.61x` at seq 4096.
- Retention rule:
  - do not replace the default scan globally.
  - next implementation should be sequence-gated, keeping the current kernel
    for short/mid contexts and using the long-scan variant only near/above 2k.

## 2048 BF16 Fused Scan Follow-Up

- Re-ran `rope_kv_write_attention` at seq 2048 with BF16 KV cache using NCU and
  the current runtime build.
- NCU says the baseline is not primarily limited by DRAM bandwidth, register
  spill, or shared-memory capacity:
  - DRAM throughput is only about `4.3%`.
  - local spill requests are `0`.
  - registers are about `40/thread`.
  - dynamic shared memory is about `9 KB/block`.
- The visible issues are small-grid latency exposure and load dependency:
  - grid is only `16` blocks on `36` SMs.
  - achieved occupancy is about `16.7%`.
  - scheduler `No Eligible` is about `92.7%`.
  - sampled L1TEX scoreboard stall is about `51.8%`.
- Attribution at seq 2048 / BF16:
  - fused baseline is about `0.666 ms`.
  - QK scan alone is about `0.619 ms`.
  - QK + softmax + V reduce is about `0.744 ms`.
  - KV write/QK norm is about `0.018 ms`.
  - Therefore QK scan and K/V load dependency are the main target; softmax/V
    reduce and KV write are secondary.
- Tested fused-internal variants without changing launch count, writing global
  partials, or altering BF16 Q/K/V/O projection dispatch:
  - `vec2_bf16`: `blockDim=128`, two dims per thread, paired BF16 K/V
    load-store. Standalone `0.678 ms` vs checked baseline `0.717 ms`,
    max abs error `4.17e-7`, but 2048 end-to-end did not improve
    (`35.37 ms/token`, last rope window `10.13 ms/token` vs baseline
    `35.36 ms/token`, `9.88 ms/token`).
  - `threads128`: standalone `1.114 ms`, end-to-end regressed
    (`35.80 ms/token`, last rope window `17.61 ms/token`).
  - `threads64`: standalone `1.820 ms`, end-to-end regressed
    (`36.71 ms/token`, last rope window `31.74 ms/token`).
  - `warp1`: current BF16 end-to-end regressed
    (`35.92 ms/token`, last rope window `20.17 ms/token`).
- Updated retention rule:
  - keep the current fused baseline as the default.
  - do not promote `warp1`, `threads128`, `threads64`, or `vec2_bf16` to the
    runtime path based on this pass.
  - keep the env-gated variants only as diagnostics.
- Next kernel direction:
  - do not spend more time on simply reducing `blockDim` or serializing more
    head_dim work per thread.
  - a worthwhile redesign must add independent work while preserving in-kernel
    final output, e.g. head/sequence tiling with an in-kernel reduction strategy,
    or move up a level to KV memory policy once sliding/paged semantics are
    chosen.

## Profile-Only Split-Seq Result

- Added a profile-only split-sequence QK scores path to test the small-grid
  hypothesis directly.
- The profile-only kernel maps grid as `head x seq_tile`, e.g. tile32 at
  seq 2048 launches `(16, 64, 1)` = `1024` blocks instead of the fused
  baseline's `16` blocks.
- Correctness:
  - split QK scores match baseline score output exactly in the 2048/BF16 check.
  - split QK + existing softmax + existing V reduce matches the baseline split
    pipeline exactly in the 2048/BF16 output check.
- Performance:
  - 2048/BF16 QK scores: baseline `0.617 ms`, split tile32 `0.0668 ms`.
  - 2048/BF16 QK + softmax + V: baseline `0.850 ms`, split tile32 `0.161 ms`.
  - 4096/BF16 QK + softmax + V: baseline `2.854 ms`, split tile32 `0.505 ms`.
- NCU confirms the reason:
  - baseline fused QK-ish kernel: `16` blocks, `0.07` waves/SM, about `7.2%`
    memory/compute throughput, about `92.7%` scheduler No Eligible.
  - split tile32 QK: `1024` blocks, `4.74` waves/SM, about `66.6%`
    memory/compute throughput, about `69.1%` scheduler No Eligible.
- Updated optimization direction:
  - stop spending time on single-kernel internal blockDim/head-lane remapping.
  - keep split-seq as the next long-context attention direction.
  - runtime work should now answer how to preserve this sequence parallelism
    while producing the final fused output safely:
    - explicit temporary score/partial buffers with measured launch overhead, or
    - a cooperative/persistent kernel design that performs the tile reductions
      without committing global partials as a permanent interface.
- This is still profile-only. It should not be wired into default decode until
  a runtime-safe reduction/design is selected and verified end-to-end.

## Split-Seq Partial Merge Decision

- Added a second profile-only split-seq path that avoids full score rows:
  - tile kernel emits per-tile max, denominator, and unnormalized V partials.
  - merge kernel rescales tile partials using the global max/denominator and
    writes final gated output.
- This directly tests whether partial reduction overhead eats the split-seq
  benefit.
- Result: merge cost is small enough.
  - 2048/BF16 baseline QK + softmax + V: `0.744 ms`.
  - 2048/BF16 full-score split tile32: `0.140 ms`.
  - 2048/BF16 partial+merge tile32: `0.104 ms`.
  - 2048/BF16 partial+merge tile64: `0.101 ms`.
  - 4096/BF16 baseline QK + softmax + V: `2.516 ms`.
  - 4096/BF16 partial+merge tile32/tile64: about `0.273 ms`.
- Correctness:
  - partial+merge stays within about `1.2e-7` max abs error at 2048/BF16.
  - 1024/2048/4096 sweep stayed below about `1.8e-7`.
- NCU:
  - tile partial 2048/tile64 launches `512` blocks, reaches about `83%`
    achieved occupancy and about `56%` throughput.
  - merge remains a `16` block kernel, but its measured contribution is tiny
    relative to the tile work.
- Updated decision:
  - the next runtime candidate should be split-seq tile partial + merge,
    probably tile64 first.
  - do not build the runtime path around full score rows unless needed for
    debugging; full-score split is slower and uses more scratch.
  - next risk to measure is not merge cost, but integration cost:
    extra launches, temporary buffer lifetime/layout, and end-to-end 2048/4096
    decode window behavior when Q/K norm + current KV write are included.

## Runtime Split-Seq Gate

- Split-seq tile64 partial+merge has been promoted from profile-only to the
  default long-decode path in the Python runtime wrapper.
- Default gate:
  - `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=512`
  - `QFAST_FULL_ATTN_SPLITSEQ_TILE=64`
- The gate condition is based on current full-attention KV length (`kv_len`),
  not generated-token length. This matters for real sessions:
  - a long prompt with only a few generated tokens can trigger split-seq on the
    first decode token;
  - a short prompt with many generated tokens will stay on the baseline path
    until accumulated KV length reaches the threshold.
- Explicit environment overrides still win:
  - `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=0` disables the runtime default.
  - `QFAST_FULL_ATTN_SPLITSEQ_TILE` can retune tile size.

Regression smoke after promotion:

| prompt/KV start | mode | split hits | measured ms/token | rope ms/token |
| ---: | --- | ---: | ---: | ---: |
| 128 | default | `0` | `31.896` | `0.825` |
| 128 | override off | `0` | `31.388` | `0.849` |
| 512 | default | `128` | `30.964` | `0.716` |
| 512 | override off | `0` | `32.623` | `2.575` |
| 2048 | default | `128` | `31.500` | `1.499` |
| 2048 | override off | `0` | `39.181` | `9.624` |
| 4096 | default | `128` | `32.153` | `2.472` |
| 4096 | override off | `0` | `48.972` | `19.025` |

Correctness guardrails in the same regression round:

- token once passed: expected/got next token `314`, logit abs err `0.0021086`.
- session chunk prefill passed: hidden max abs err `6.68e-6`, next token
  `4313`.
- full-layer correctness passed: layer `3`, seq after `1`, max abs err
  `0.0023196`.

Unified verification tools:

- `qfast/tools/run_splitseq_regression.py`
  - one-command correctness and decode smoke gate.
  - runs token once, session chunk prefill, full-layer correctness, and
    default-vs-override-off decode smoke.
  - validates splitseq hit behavior and generated-token equality.
- `qfast/tools/profile_splitseq_thresholds.py`
  - parameterized threshold sweep over prompt/KV starts and `kv_len` thresholds.
  - records hit counts, measured decode window, and rope/KV time.

Latest threshold sweep:

| prompt/KV start | best retained threshold read | decision |
| ---: | --- | --- |
| 128 | no positive threshold triggers | keep baseline below 512 |
| 512 | `min_seq=512` triggers and improves measured/rope time | keep 512 default |
| 1024 | `min_seq=512` and `1024` both trigger; `1024` is slightly faster in the short sweep | keep 512 to preserve 512-context win |
| 2048 | `512/1024/2048` all trigger and strongly improve | threshold choice not sensitive |
| 4096 | `512/1024/2048` all trigger and strongly improve | threshold choice not sensitive |

The sweep summary is stored at
`qfast/profiles/splitseq_threshold_sweep_128_4096_nt8.json`.

Latest decode bucket profile after splitseq:

- Tool: `qfast/tools/profile_decode_buckets.py`.
- Summary: `qfast/profiles/decode_buckets_from_regression.json`.
- Scope: consumes default splitseq regression event profiles for
  128/512/2048/4096 prompt KV starts.
- Measurement caveat: `full_attention_rope_kv_scan_fused` is still one fused
  event and includes RoPE-like work, current KV write, historical KV load/scan,
  softmax/value mix, and splitseq tile+merge when enabled.

| prompt/KV start | top event bucket | event ms/token | fused RoPE/KV ms/token | wall-event gap ms/token |
| ---: | --- | ---: | ---: | ---: |
| 128 | MLP INT4 | `31.896` | `0.825` | `16.921` |
| 512 | MLP INT4 | `30.964` | `0.716` | `13.736` |
| 2048 | MLP INT4 | `31.500` | `1.499` | `13.571` |
| 4096 | MLP INT4 | `32.153` | `2.472` | `12.858` |

Event-visible bottleneck order after splitseq:

1. MLP INT4: about `11.6-11.9 ms/token`.
2. Linear-attention projections: about `7.4-7.5 ms/token`.
3. LM head: about `4.4 ms/token`.
4. Full-attention QKV/O projection: about `2.5 ms/token`.
5. Fused full-attention RoPE/KV scan: about `0.7 ms/token` at 512 and
   `2.47 ms/token` at 4096.

Scheduling interpretation:

- Launch-count estimate remains dominated by norm/residual (`162` launches per
  token), MLP INT4 (`64`), and linear-attention work (`48 + 48`).
- The profiling wall-event gap is larger than any event bucket, but it includes
  event profiler synchronization overhead. Treat it as a signal to run a
  non-event fast-generate/CUDA Graph scheduling check before attributing it all
  to Python.
- Do not make further full-attention kernel changes solely on old long-KV
  bottleneck assumptions. After splitseq, MLP/projection/lm_head and scheduling
  deserve the next measurement pass.

Ledger interpretation:

- For `kv_len < 512`, full-attention KV scan remains on the baseline fused
  kernel.
- For `kv_len >= 512`, split-seq tile64 is the retained default for long decode.
- Future full-attention work should treat this as the baseline long-context
  path unless a new candidate beats it in default-vs-override-off event windows.

## Product Priority: Long Conversations

The main target is stable long-conversation serving, not only short-prompt peak
tokens per second. This changes the optimization order:

1. Keep decode speed stable as sequence length grows.
   - Measure 128, 512, 1024, 2048, and 4096 generated-token runs.
   - Track whether slowdown comes from the 8 full-attention KV scans, allocator
     behavior, sampler state, or Python/session bookkeeping.
   - Optimize full-attention KV scan and memory policy before chasing another
     small local fusion.

2. Add a real conversation persistence layer.
   - Store message text, role, token ids, and generation parameters.
   - Store enough runtime metadata to resume or replay a session deterministically.
   - Treat GPU KV/recurrent state as a cache derived from persisted tokens, not
     as the only copy of conversation state.

3. Add prompt and prefix cache.
   - Cache stable system/tool/developer prefixes.
   - Reuse prefilled state for repeated agent sessions.
   - Invalidate by model id, pack hash, tokenizer/config hash, max sequence, and
     cache dtype.

4. Add long-context memory policy before very long context claims.
   - Sliding window for full-attention KV.
   - Optional summarization/checkpoint policy at the conversation layer.
   - Later: paged KV and KV quantization/compression after correctness tests.

5. Keep quantization conservative.
   - Use qfast INT4 as an internal execution layout.
   - Do not make conversation stability depend on an uncalibrated custom
     quantization variant.
   - Preserve BF16/reference comparison paths for quality regressions.
