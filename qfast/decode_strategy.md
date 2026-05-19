# qfast Decode Strategy

This document is the DS4-style routing contract for qfast. Its purpose is to
keep the runtime state clear and keep experimental kernels out of the default
path until they win correctness and wall-time regressions.

The current default target is fixed-model, fixed-GPU, batch-1 decode:

```text
normal loop + splitseq tile64 + fused MLP + qkvz off/default + exact expf
```

The executable strategy snapshot lives in:

- `qfast/runtime/decode_strategy.py`
- `qfast/tools/print_decode_strategy.py`
- `QFastRuntime.decode_strategy_snapshot()`

Run:

```bash
python qfast/tools/print_decode_strategy.py --kv-len 4096
```

Expected default:

```text
is_default_fast_path: true
execution: normal_loop
full_attention_path: splitseq_tile64
linear_attention_input_projection: decode_qkv_z_a_b_fused_default
mlp_gate_up_path: dual_gemv_silu_fused
mlp_down_path: down_gemv_residual_fused
qkvz_mode: off
experimental_paths: []
```

## State Machine

```mermaid
flowchart TD
    A["Request state"] --> B{"Phase"}
    B -->|"prefill"| C["Chunk prefill path"]
    B -->|"decode"| D{"Execution"}
    D -->|"normal loop"| E{"Layer type"}
    D -->|"graph/device-seq"| G["Experimental graph path"]
    E -->|"full-attn"| F{"kv_len >= splitseq_min_seq?"}
    F -->|"yes"| F1["splitseq tile64 full-attn"]
    F -->|"no"| F2["plain full-attn"]
    E -->|"linear-attn"| L["single-launch qkv/z/a/b projection + scan + O"]
    E -->|"MLP"| M["fused gate/up SiLU + fused down/residual"]
    G --> G1["not default: no host splitseq dispatch"]
```

## Phase Routes

| State | Default route | Why |
| --- | --- | --- |
| Prefill | chunk prefill | Fewer Python round trips; keeps resident state warm. |
| Short decode | normal loop | Stable, correctness-tested, no graph capture staleness. |
| Long decode | normal loop + splitseq tile64 | Full-attention KV scan stays bounded enough through 4k. |
| Graph decode | experimental only | Device-seq graph path does not currently use host splitseq dispatch. |
| 12k+ multi-turn decode | env-gated safe route | `QFAST_DECODE_DISPATCH_MAX_KV_LEN=12000` switches away from fused C dispatch; pair with `QFAST_FULL_ATTN_DECODE_WINDOW=8192` for a recent-raw sliding window. |

`short` and `long` are separated by the full-attention KV length gate:

```text
QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=512
QFAST_FULL_ATTN_SPLITSEQ_TILE=64
```

Setting `QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=0` disables the default splitseq
gate for experiments only.

## Layer Routes

| Layer family | Default route | Notes |
| --- | --- | --- |
| Full-attention | BF16 Q/K/V projection, KV write, splitseq tile64 scan when gated, INT4/BF16 O projection as currently packed | At 4096 this is no longer the top bottleneck after splitseq. |
| Linear-attention | single-launch qkv/z/a/b fused decode projection, recurrent scan, single O projection | Split qkv/z/a/b is diagnostic only and regresses wall time. |
| MLP gate/up | `dual_gemv_silu_fused` with exact `expf` | Main current bottleneck. Optimize here with small env-gated experiments. |
| MLP down | `down_gemv_residual_fused` | Splitting down and residual adds launch/write cost. |
| LM head | current logits path | Still a visible fixed per-token cost; optimize after MLP/projection work. |

## Default Fast Path Criteria

`decode_strategy.py` marks a path as default-fast only when all are true:

- phase is `decode`
- execution is `normal_loop`
- batch is `1`
- q_len is `1`
- qkvz mode is `off`
- MLP gate/up mode is fused
- MLP down mode is fused
- MLP gate/up kernel is default exact-`expf`
- linear projection profile mode is `default`
- weight layout is `tile8x64`

Any graph, split profile, grouped qkvz variant, non-default MLP kernel, or
non-batch-1 decode shape is marked experimental.

## Experimental Paths

| Path | Env/flag | Why not default |
| --- | --- | --- |
| Graph/device-seq decode | `--graph-argmax` / graph API | Does not use host splitseq branch; long kv_len regresses badly. |
| qkvz grouped v1 | `QFAST_QKVZ_GROUPED_DECODE=v1` | Correctness-clean but slower than qkvz off in latest decode profile. |
| qkvz grouped v2 | `QFAST_QKVZ_GROUPED_DECODE=v2` | Correctness-clean but not faster; also needs interleaved payload. |
| split linear projection | `QFAST_LINEAR_PROJ_DECODE_PROFILE=split` | Diagnostic only; adds qkv/z/a/b launches and regresses wall. |
| split gate/up | `QFAST_MLP_DECODE_MODE=split` | Profiling baseline only; extra SiLU launch and buffers. |
| split down/residual | `QFAST_MLP_DOWN_MODE=split` | Down plus residual split was slower than fused down/residual. |
| shared-x gate/up | `QFAST_MLP_GATE_UP_DECODE_KERNEL=sharedx` | Correctness-clean but slower due to per-group block sync. |
| fastsilu gate/up | `QFAST_MLP_GATE_UP_DECODE_KERNEL=fastsilu` | Correctness-clean but full regression regressed event MLP/gate-up. |

## Promotion Rule

An experimental path can be considered for default only if all are true:

- correctness matches default tokens or error thresholds;
- event-visible target bucket improves;
- non-event wall time or tok/s improves;
- no regression across `128/512/1024/2048/4096`;
- strategy snapshot still marks the new intended path clearly;
- the old path remains available behind an explicit fallback until the next
  regression cycle.

Current `fastsilu` result fails the no-regression rule, so exact `expf` remains
default.

## Current Bottleneck Order

With splitseq tile64 and fused MLP at up to 4k:

1. MLP INT4
2. linear-attention projection
3. lm_head
4. full-attention QKV/O
5. full-attention fused scan

For much larger contexts, full-attention scan and KV cache capacity should be
re-tested at 8k/16k because they can become dominant again.

## Long Multi-Turn Stability

The fused C decode dispatch hits a long-session boundary around `kv_len ~= 12k`
in multi-turn `append_user` / assistant generation. Keep the speed default for
shorter sessions, but use this env-gated safe route for 12k+ stability:

```bash
QFAST_DECODE_DISPATCH_MAX_KV_LEN=12000 \
QFAST_FULL_ATTN_DECODE_WINDOW=8192 \
QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ=999999 \
python qfast/tools/profile_long_decode_multiturn.py --targets 16384
```

Latest checked baselines:

- `16k`: reached `kv_len_before=17328`, `73.848 ms/token` wall,
  `60.582 ms/token` event.
- `24k`: reached `kv_len_before=25600`, `73.633 ms/token` wall,
  `60.523 ms/token` event.

This path is a DS4/Lucebox-style recent-raw window stabilization step, not the
default speed path. It proves the session/cache state can survive 16k/24k
multi-turn growth before KV quantization or paged KV work starts.

## Next Optimization Tracks

Primary:

- MLP gate/up fused layout/kernel experiments that avoid block-level sync.
- Better gate/up or gate+up pack locality for fixed batch-1 decode.
- Reduce intermediate traffic only if down can consume the representation
  without adding launches.

Secondary:

- linear-attention projection with a single-launch qkv+z tighter layout.
- Do not return to split projection except for attribution.

Large fusion:

- Do not start a megakernel yet. The DS4 path needs stable state routing and
  small reproducible wins first.
