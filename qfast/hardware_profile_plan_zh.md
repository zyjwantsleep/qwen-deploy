# qfast INT4 Qwen 硬件性能画像计划

目标：用数据决定 qfast 下一步应该优化 fused INT4 dequant-matmul、KV cache layout，还是 QKV/RoPE/KV write、Gate/Up/SwiGLU、Down/Residual 这类融合。

## 默认采集项

脚本：`qfast/tools/profile_hardware.py`

默认会采：

- 端到端生成：
  - prefill seconds
  - generate seconds
  - tokens/s
  - GPU memory peak MiB
- TTFT：
  - prefill mean
  - first logits mean
  - TTFT mean
- 主要算子 latency：
  - linear-attention full layer
  - full-attention full layer
  - linear-attention projection group
  - Gate/Up/Down MLP
  - LM Head/logits
- 长上下文矩阵：
  - 1K/2K/4K/8K/16K prompt
  - TTFT
  - decode tokens/s
  - GPU memory peak

快速 smoke：

```bash
.venv312/bin/python qfast/tools/profile_hardware.py --quick --context-lengths 1024 --decode-tokens 16
```

完整长上下文：

```bash
.venv312/bin/python qfast/tools/profile_hardware.py --context-lengths 1024,2048,4096,8192,16384 --decode-tokens 128
```

输出：

```text
qfast/profiles/hardware_profile_latest.json
```

## Nsight 指标

SM utilization、DRAM bandwidth、L2 hit rate、occupancy 需要 Nsight Compute：

```bash
.venv312/bin/python qfast/tools/profile_hardware.py --quick --ncu
```

如果环境没有 `ncu`，脚本会把 `ncu` 标记为 unavailable，不影响普通 latency profile。

建议重点看：

- `qfast_int4_tile8x64_gemv_kernel`
- `qfast_bf16_blockmax_kernel`
- full-attention KV scan kernel
- Gate/Up/Down MLP 相关 INT4 kernel

## Kernel Launch 数

真实 kernel launch 数建议用 Nsight Systems 采：

```bash
nsys profile --stats=true -o qfast/profiles/nsys_decode \
  .venv312/bin/python qfast/bench/bench_session_generate.py \
  --prompt-file qfast/bench/long_agent_prompt.txt \
  --new-tokens 64 --max-seq 1024
```

如果没有 `nsys`，先用代码路径估算 launch 数，但最终决策应以 nsys 真实计数为准。

## 判断标准

### 如果 INT4 GEMV 的 DRAM throughput 高、SM utilization 低

说明更像带宽/访存受限。优先：

- 改 `INT4_TILE8X64_V1` layout
- 减少 scale 读取
- 减少 unpack 开销
- 合并连续 projection，减少重复读取 hidden

### 如果 INT4 GEMV 的 SM utilization 低、DRAM throughput 也低

说明可能没有吃满 GPU。优先：

- 改 block/warp 映射
- 增大每 launch 的工作量
- 减少小 kernel launch
- 考虑更大的 fused layer block

### 如果长上下文下 decode latency 随 seq 线性增长

说明瓶颈转移到 KV cache。优先：

- full-attention KV cache layout
- KV scan kernel
- paged/sliding/summary 策略
- KV dtype/压缩

### 如果小算子 kernel 数过多

优先融合：

- QKV + RoPE + KV write
- Gate/Up + SiLU + Mul
- Down + Residual
- residual + RMSNorm partial

不要先做孤立 RMSNorm 或 add 优化，除非它能减少一次完整 hidden/intermediate 读写或一个高频 launch。

## 当前注意事项

- qfast 的 Python 入口会有冷启动加载时间，profile 里要区分 load、prefill、decode。
- same-session hot reuse 会影响 prefill/replay 时间，端到端 profile 要明确是否使用 hot reuse。
- GPU memory peak 目前由 `nvidia-smi` 采样，精度不如 CUDA allocator 内部统计，但足够做趋势判断。

## 异常点定向拆解

不要只做泛测。当前 quick profile 中最需要解释的两个点是：

- `lm_head_logits` 约 4.8ms。
- 1K prompt 的 TTFT 约 17s。

脚本：

```bash
.venv312/bin/python qfast/tools/profile_anomalies.py \
  --prompt-tokens 1024 \
  --decode-tokens 32 \
  --logits-repeat 10 \
  --max-seq 1200
```

最新拆解结果：

```text
load_runtime_seconds: 15.205227
tokenize_seconds: 0.034372
prefill_seconds: 17.217811
first_logits_seconds: 0.005418
ttft_seconds: 17.223230
lm_head_mean_ms: 4.813978
decode_tpot_mean_ms: 32.470889
decode_tokens_per_second: 30.796817
lm_head_share_of_tpot: 0.148255
prefill_ms_per_token: 16.814269
token_by_token_sample_ms_per_token: 24.531363
```

结论：

- 1K TTFT 的异常不在 LM head，也不在 tokenizer。
- first logits 只有约 5.4ms，和 TTFT 的 17.2s 相比可以忽略。
- 1K TTFT 几乎全部来自 prefill，当前 1K chunk prefill 约 16.8ms/token。
- LM head 约 4.8ms，占 decode TPOT 约 15%，是 decode 优化项，但不是 TTFT 主因。
- token-by-token replay 样本约 24.5ms/token，chunk prefill 比 token-by-token 好，但 1K prefill 仍然太慢。
- full-attention layer 在 seq 约 1K 时约 0.98ms/layer，说明 KV scan 已开始增长，但还不能解释 17s TTFT 的大头。

下一步应该优先拆 prefill：

- 按 64-token chunk 统计每个 chunk 的耗时，确认是否后段 chunk 因 full-attention KV scan 变慢。
- 分离 24 个 linear-attention 层和 8 个 full-attention 层在 prefill 中的耗时。
- 检查 full-attention chunk 内部是否仍然 token-by-token scan。
- 再看 LM head 优化；它影响 decode TPOT，但不是 1K TTFT 的第一瓶颈。

## Prefill Chunk 拆解

脚本：

```bash
.venv312/bin/python qfast/tools/profile_prefill_chunks.py \
  --prompt-tokens 1024 \
  --chunk 64 \
  --max-seq 1200 \
  --aux
```

输出：

```text
qfast/profiles/prefill_chunks_latest.json
```

本轮 1K prompt、64-token chunk 的结果：

```text
token_by_token_ms_per_token: 26.252692
chunked_ms_per_token: 16.883685
token_by_token_last_over_first: 1.169261
chunked_last_over_first: 1.116554
chunked_vs_token_by_token_speedup: 1.554915

chunk 0  seq 0-64      16.097000 ms/token
chunk 1  seq 64-128    15.853090 ms/token
chunk 2  seq 128-192   16.011013 ms/token
chunk 3  seq 192-256   16.188158 ms/token
chunk 4  seq 256-320   16.332910 ms/token
chunk 5  seq 320-384   16.482875 ms/token
chunk 6  seq 384-448   16.679507 ms/token
chunk 7  seq 448-512   16.799797 ms/token
chunk 8  seq 512-576   16.971478 ms/token
chunk 9  seq 576-640   17.073572 ms/token
chunk 10 seq 640-704   17.273777 ms/token
chunk 11 seq 704-768   17.371121 ms/token
chunk 12 seq 768-832   17.542280 ms/token
chunk 13 seq 832-896   17.673061 ms/token
chunk 14 seq 896-960   17.814136 ms/token
chunk 15 seq 960-1024  17.973176 ms/token
```

辅助算子结果：

```text
linear_attention_layer: 0.769445 ms/layer
full_attention_layer_seq128: 0.730223 ms/layer
full_attention_layer_seq1024: 0.997432 ms/layer
projection_group: 0.240527 ms/group
mlp: 0.436984 ms/mlp
lm_head: 5.404669 ms/logits
```

当前判断：

- 1K prefill 的后段 chunk 确实变慢，但幅度只有约 12%，不是明显的灾难性历史 KV 全量 scan 退化。
- `append_tokens` 的 token-by-token replay 约 26.4ms/token，chunk prefill 约 16.9ms/token，chunk 路径已经快约 1.56x，但绝对值仍然很慢。
- 因为每个 chunk 从开头就有约 16ms/token 的固定高成本，大头更像是每 token 每层的基础计算开销，而不是只由后段上下文长度增长导致。
- 优先怀疑 qfast INT4 prefill GEMM/dequant/layout 没有批量化吃满，或者 linear-attention recurrence/scan 在 prefill 中仍然没有充分按 chunk 批处理。
- full-attention KV scan 有增长趋势，但目前看更像次要放大项；它会影响长上下文，但不能单独解释 1K TTFT 17s。

这份脚本当前还不能真实拆出 RoPE、KV cache write、mask/scale、residual、SiLU/Mul 的独立耗时。这些需要继续在 CUDA/C++ prefill 路径里加 CUDA event 或 NVTX/Nsight marker。下一步不要再泛测，应该把事件打点放进每层 prefill 内部，至少拆成：

- QKV projection
- RoPE
- KV write
- attention/scan
- O projection
- Gate/Up projection
- SiLU/Mul
- Down projection
- residual/RMSNorm

如果这些细分后发现 QKV/O/Gate/Up/Down 占大头，就优先做 fused INT4 dequant-matmul 和 TILE8X64 layout；如果 linear-attention scan/recurrence 占大头，就先改 prefill 批量化；如果 KV write/attention scan 随 seq 明显线性涨，再优先改 KV cache layout。

## CUDA Event 分段画像

脚本：

```bash
.venv312/bin/python qfast/tools/profile_prefill_events.py \
  --prompt-tokens 1024 \
  --chunk 64 \
  --max-seq 1200
```

输出：

```text
qfast/profiles/prefill_events_latest.json
```

这份 profile 在 C++/CUDA prefill 路径里打开 CUDA event profiler，按 chunk、layer、operator 三级记录。正常运行默认关闭，不影响普通 benchmark。

1K prompt、64-token chunk 的本轮结果：

```text
wall_ms_per_token: 17.070565
records: 5008
measured_operator_ms: 17141.645599
first_priority: int4_tile8x64_fused_dequant_matmul

int4_gate_up_silu:        4983.304093 ms, 29.07%
int4_down:                3383.609856 ms, 19.74%
int4_qkv_z_projection:    3315.807484 ms, 19.34%
rope_kv_write_attention:  1489.401759 ms,  8.69%
full_qkv_projection:      1432.539588 ms,  8.36%
int4_o_projection:        1139.572897 ms,  6.65%
linear_attention_scan:    1022.256737 ms,  5.96%
bf16_o_projection:         296.715617 ms,  1.73%
int4_a_b_projection:        29.661280 ms,  0.17%
residual_norm:              21.017824 ms,  0.12%
input_norm:                 13.797152 ms,  0.08%
down_residual:              10.746720 ms,  0.06%
```

按优化方向归类：

- INT4 projection 家族约 74.97%：
  - Gate/Up+SiLU 29.07%
  - Down 19.74%
  - linear-attention QKV/Z 19.34%
  - linear-attention O 6.65%
  - A/B projection 0.17%
- Full-attention BF16 projection 约 10.09%：
  - full Q/K/V 8.36%
  - full O 1.73%
- RoPE + KV write + full attention scan 约 8.69%。
- Linear-attention scan/recurrence 约 5.96%。
- norm、residual、copy back 等小算子合计低于 1%。

当前决策：

1. 第一优先级不是 linear-attention scan，而是 `INT4_TILE8X64_V1` 的 fused dequant-matmul / batch GEMV 路径。
2. MLP 是最大单块，先看 `Gate/Up+SiLU` 和 `Down`：
   - Gate/Up 已经把 dual GEMV + SiLU 放在一个 kernel 族里，但仍然占 29.07%，说明瓶颈更像 INT4 dequant/GEMV 本身或 TILE8X64 layout 访存效率，而不是单纯少融合一个 SiLU。
   - Down 单独 19.74%，可以考虑 Down+Residual 融合，但 residual 本身只有 0.06%，所以真正收益仍主要来自 Down GEMV 本体。
3. linear-attention scan 只有约 5.96%，暂时不是 1K prefill 第一瓶颈；可以继续关注它在更长上下文下是否增长，但不应该先重写 scan。
4. RoPE/KV write/full-attention scan 约 8.69%，是长上下文风险项，但 1K prefill 下不如 INT4 projection 重要。
5. 小算子融合不是当前最高优先级。`QKV+RoPE+KV write`、`Gate/Up+SiLU/Mul`、`Down+Residual` 可以作为减少 launch 和访存的后续工程，但从这轮占比看，先优化 GEMV/dequant/layout 更有胜率。

## INT4 Projection Microbenchmark

脚本：

```bash
.venv312/bin/python qfast/tools/profile_int4_projection_microbench.py \
  --batches 1,2,4,8,16,32,64 \
  --repeat 80
```

输出：

```text
qfast/profiles/int4_projection_microbench_latest.json
```

这个 microbenchmark 对比两个 kernel 形态：

- `v1_token_gemv`：现有 `grid(row_tile, token)`，每个 token 独立重读 INT4 weight tile。
- `batch4_weight_reuse`：实验版 prefill kernel，`grid(row_tile, token_group_of_4)`，同一份 INT4 weight tile 一次算 4 个 token。

关键结果：

```text
mlp_gate_up_silu batch=1   v1 0.152023 ms/token, batch4 0.191744, speedup 0.79x
mlp_gate_up_silu batch=16  v1 0.154260 ms/token, batch4 0.053924, speedup 2.86x
mlp_gate_up_silu batch=64  v1 0.157442 ms/token, batch4 0.058367, speedup 2.70x

mlp_down batch=1           v1 0.117338 ms/token, batch4 0.148402, speedup 0.79x
mlp_down batch=16          v1 0.098379 ms/token, batch4 0.037770, speedup 2.60x
mlp_down batch=64          v1 0.098070 ms/token, batch4 0.036851, speedup 2.66x

linear_qkv batch=64        v1 0.096329 ms/token, batch4 0.031232, speedup 3.08x
linear_o batch=64          v1 0.044837 ms/token, batch4 0.017305, speedup 2.59x
```

判断：

- 现有 `INT4_TILE8X64_V1` kernel 明显 decode-friendly：batch=1 时 v1 更好或相当。
- 现有 kernel 明显 prefill-batch 不友好：batch>=4 时 batch4 weight reuse 有 2.3x 到 3.1x 的 per-token 加速。
- 第一批集成目标应该是 MLP `Gate/Up+SiLU` 和 `Down`，因为它们之前合计接近 49% 的 1K prefill 时间。

已接入的实验优化：

- 在 linear-attention chunk prefill 的 MLP 段中，batch>=4 时启用 batch4 `Gate/Up+SiLU` 和 batch4 `Down`。
- 在 full-attention chunk prefill 的 MLP 段中，batch>=4 时启用同样的 batch4 MLP projection。
- decode batch=1 路径不走 batch4，避免牺牲 TPOT。

接入后的 1K CUDA event profile：

```text
wall_ms_per_token: 11.657912
measured_operator_ms: 11609.082763

int4_qkv_z_projection:    3241.689246 ms, 27.92%
int4_gate_up_silu:        1677.558817 ms, 14.45%
rope_kv_write_attention:  1455.217282 ms, 12.54%
full_qkv_projection:      1428.590665 ms, 12.31%
int4_down:                1273.049697 ms, 10.97%
int4_o_projection:        1100.437024 ms,  9.48%
linear_attention_scan:    1051.415937 ms,  9.06%
```

对比接入前：

- event wall 从约 17.07ms/token 降到约 11.66ms/token，约 1.46x。
- `Gate/Up+SiLU` 从约 29.07% 降到 14.45%。
- `Down` 从约 19.74% 降到 10.97%。

下一步优先级随之变化：

1. 继续把 batch4/prefill-specialized 思路接到 linear-attention `QKV/Z` 和 `O projection`。
2. full-attention Q/K/V 当前是 BF16 projection，占比已经上升到约 12%，需要判断是否转 INT4 或做 batched GEMM。
3. RoPE/KV write/full-attention scan 和 linear-attention scan 现在都接近 9%-13%，在 MLP 降下来后值得进入下一轮优化。

## QKV/Z 与 O Projection Batch4 接入

继续沿用同一条优化线：不先转向 attention/scan，而是把 prefill-specialized batch4 kernel 接到剩余 linear-attention INT4 projection。

新增接入：

- `linear_attn.in_proj_qkv` + `linear_attn.in_proj_z`：
  - 新增 two-GEMV batch4 kernel。
  - `batch >= 4` 时一次复用同一份 INT4 tile 计算 4 个 token。
- `linear_attn.out_proj`：
  - 复用单投影 batch4 kernel。
  - `batch >= 4` 时启用。
- decode batch=1 仍然走原 v1 kernel。

接入后的 1K CUDA event profile：

```text
wall_ms_per_token: 8.920830
measured_operator_ms: 8784.289404

int4_gate_up_silu:        1652.329023 ms, 18.81%
rope_kv_write_attention:  1429.333564 ms, 16.27%
full_qkv_projection:      1418.732641 ms, 16.15%
int4_down:                1255.423456 ms, 14.29%
int4_qkv_z_projection:    1186.283424 ms, 13.50%
linear_attention_scan:    1062.382913 ms, 12.09%
int4_o_projection:         392.242303 ms,  4.47%
bf16_o_projection:         288.265952 ms,  3.28%
```

对比上一轮只接 MLP batch4：

- event wall 从约 11.66ms/token 降到约 8.92ms/token，约 1.31x。
- `QKV/Z` 从约 3241.69ms 降到约 1186.28ms，约 2.73x。
- `O projection` 从约 1100.44ms 降到约 392.24ms，约 2.81x。

对比最初 event profile：

- event wall 从约 17.07ms/token 降到约 8.92ms/token，约 1.91x。
- chunked prefill 端到端从约 16.88ms/token 降到约 10.10ms/token，约 1.67x。

当前判断：

- INT4 projection 总占比已经被明显压低，但还没有完全消失。
- 剩余瓶颈已经更均衡：
  - MLP INT4：Gate/Up 18.81% + Down 14.29%。
  - linear-attention INT4：QKV/Z 13.50% + O 4.47%。
  - full-attention BF16 QKV/O 约 19.43%。
  - RoPE/KV write/full-attention scan 16.27%。
  - linear-attention scan 12.09%。

下一步可以先不急着做小算子融合。更合理的顺序是：

1. 看 batch4 是否还能扩成 batch8，进一步压 MLP 和 QKV/Z。
2. 分析 full-attention BF16 Q/K/V 是否需要 batch-GEMM 或 INT4 化。
3. 再进入 RoPE/KV write/full-attention scan 与 linear-attention scan。

## Batch8 Shape-Based A/B

继续沿着 INT4 projection 优化做 batch8，但不盲目替换 batch4。A/B 规则：

- batch1/2/4：优先保持 v1 或 batch4，避免 batch8 寄存器压力。
- batch>=8：逐 shape 比较 batch4 和 batch8。
- 如果 batch8 不稳定优于 batch4，就按 projection shape 做混合选择。

microbenchmark：

```bash
.venv312/bin/python qfast/tools/profile_int4_projection_microbench.py \
  --batches 1,2,4,8,16,32,64 \
  --repeat 80
```

关键 A/B 结果：

```text
mlp_gate_up_silu batch=64:
  batch4 0.058193 ms/token
  batch8 0.043262 ms/token
  batch8_vs_batch4: 1.35x

mlp_down batch=64:
  batch4 0.036332 ms/token
  batch8 0.039270 ms/token
  batch8_vs_batch4: 0.93x

linear_qkv batch=64:
  batch4 0.031819 ms/token
  batch8 0.031469 ms/token
  batch8_vs_batch4: 1.01x

linear_o batch=64:
  batch4 0.015709 ms/token
  batch8 0.015302 ms/token
  batch8_vs_batch4: 1.03x
```

判断：

- batch8 对 `Gate/Up+SiLU` 有明确收益。
- batch8 对 `QKV/Z` 和 `O` 只有小幅收益，但没有明显变差。
- batch8 对 `Down` 在 batch=64 反而更慢，说明寄存器压力/并行度权衡不适合这个 shape。

最终采用 shape-based prefill 策略：

- `Gate/Up+SiLU`：batch>=8 用 batch8，batch4-7 用 batch4，decode batch=1 仍用 v1。
- `QKV/Z`：batch>=8 用 batch8，batch4-7 用 batch4，decode batch=1 仍用 v1。
- `O projection`：batch>=8 用 batch8，batch4-7 用 batch4，decode batch=1 仍用 v1。
- `Down`：继续用 batch4，不启用 batch8。

shape-based 组合后的 1K CUDA event profile：

```text
wall_ms_per_token: 8.410366
measured_operator_ms: 8262.041848

rope_kv_write_attention:  1404.495164 ms, 16.999%
full_qkv_projection:      1392.251936 ms, 16.851%
int4_gate_up_silu:        1363.310015 ms, 16.501%
int4_down:                1241.494302 ms, 15.027%
linear_attention_scan:    1085.536608 ms, 13.139%
int4_qkv_z_projection:    1012.246654 ms, 12.252%
int4_o_projection:         382.208480 ms,  4.626%
bf16_o_projection:         286.122433 ms,  3.463%
```

对比：

- batch4 QKV/O 后：约 8.92ms/token。
- 全 batch8：约 8.60ms/token。
- shape-based batch8：约 8.41ms/token。

端到端 chunk prefill：

```text
chunked_ms_per_token: 9.478200
```

当前结论：

- batch8 还能继续压低 INT4 projection，但收益已经变小，且必须按 shape 选择。
- INT4 projection 已经从绝对主瓶颈变成多个瓶颈之一。
- 现在满足转向条件：下一轮应该看 `RoPE/KV write/full-attention scan`、`BF16 full QKV` 和 `linear-attention scan`。

## Full-Attention 细分 Probe

这一步不是继续改主 kernel，而是把新的第一梯队瓶颈拆细。当前 qfast full-attention 的 fused kernel 里没有独立 RoPE kernel；`RoPE/KV/attention` 更准确地说是：

- Q/K norm / RoPE bucket
- KV write
- QK score
- softmax
- V accumulate

为避免先重写主路径，当前实现的是 profiling-only probe：开启 `profile_prefill_events.py` 时额外跑分段 probe kernel，主 fused kernel 仍然照常执行。因此这轮 profile 的 `wall_ms_per_token` 包含 probe overhead，不能和普通 prefill wall 直接对比；决策看分段 `by_op`。

脚本：

```bash
.venv312/bin/python qfast/tools/profile_prefill_events.py \
  --prompt-tokens 1024 \
  --chunk 64 \
  --max-seq 1200
```

1K detail profile 稳定结果：

```text
full_qk_scores:          1424.063872 ms, 16.03%
full_qkv_projection:     1365.416290 ms, 15.37%
int4_gate_up_silu:       1348.922399 ms, 15.18%
int4_down:               1217.369762 ms, 13.70%
linear_attention_scan:   1069.728160 ms, 12.04%
int4_qkv_z_projection:   1002.854657 ms, 11.29%
int4_o_projection:        378.655648 ms,  4.26%
bf16_o_projection:        279.427232 ms,  3.15%
full_v_accumulate:        263.507200 ms,  2.97%
full_softmax:             203.298880 ms,  2.29%
full_kv_write:            198.623200 ms,  2.24%
full_qk_norm_rope:         47.909088 ms,  0.54%
```

full-attention 内部拆分：

- QK scores 是最大项，约 1424ms。
- V accumulate 约 264ms。
- softmax 约 203ms。
- KV write 约 199ms。
- Q/K norm / RoPE bucket 约 48ms，很小。

第二阶段判断：

1. full-attention 方向如果要优化，优先不是 KV write 或 RoPE，而是 QK score 计算。
2. `BF16 full QKV` 和 `full_qk_scores` 是同一梯队，二者都比 softmax/KV write 更值得先看。
3. `linear_attention_scan` 也已经和这些瓶颈接近，下一轮应做它的内部拆分，判断是 conv/state update、delta update、还是 recurrent read/write。
4. 小算子融合仍不是第一优先级；当前 norm/residual 级别远小于 QK、BF16 QKV、linear scan。

## Full QK Scores Microbenchmark

脚本：

```bash
.venv312/bin/python qfast/tools/profile_full_qk_scores.py --repeat 50
```

输出：

```text
qfast/profiles/full_qk_scores_latest.json
```

Nsight Compute 可选：

```bash
.venv312/bin/python qfast/tools/profile_full_qk_scores.py \
  --seq-lens 1024 \
  --chunks 64 \
  --repeat 10 \
  --ncu \
  --ncu-repeat 3
```

当前环境结果：

```text
ncu: unavailable, reason: ncu not found
```

默认 sweep 结果：

```text
seq=128  chunk=1   head_dim=256  0.046388 ms/token  22.781 GOP/s  45.562 GB/s
seq=128  chunk=64  head_dim=256  0.051838 ms/token  25.364 GOP/s  50.728 GB/s
seq=1024 chunk=1   head_dim=256  0.313014 ms/token  26.826 GOP/s  53.651 GB/s
seq=1024 chunk=64  head_dim=256  0.336880 ms/token  25.691 GOP/s  51.382 GB/s
seq=2048 chunk=1   head_dim=256  2.235952 ms/token   7.507 GOP/s  15.014 GB/s
seq=2048 chunk=64  head_dim=256  0.794453 ms/token  21.453 GOP/s  42.906 GB/s
```

head_dim sweep：

```text
seq=1024 chunk=64 head_dim=64   0.311808 ms/token   6.939 GOP/s  13.878 GB/s
seq=1024 chunk=64 head_dim=128  0.313429 ms/token  13.807 GOP/s  27.613 GB/s
seq=1024 chunk=64 head_dim=256  0.320422 ms/token  27.011 GOP/s  54.022 GB/s

seq=2048 chunk=64 head_dim=64   0.610992 ms/token   6.974 GOP/s  13.947 GB/s
seq=2048 chunk=64 head_dim=128  0.613608 ms/token  13.888 GOP/s  27.776 GB/s
seq=2048 chunk=64 head_dim=256  0.791927 ms/token  21.522 GOP/s  43.043 GB/s
```

判断：

- `full_qk_scores` 明显随 seq 增长，核心问题是历史 KV scan。
- 估算读带宽只有几十 GB/s，远低于 GPU 显存峰值；这不像已经吃满 DRAM bandwidth。
- GOP/s 也很低，说明不是纯算力吃满。
- 更像朴素 attention 实现导致：当前形态是每个 token 每个 head 一个 block，在 block 内循环扫 seq，chunk 内 token 没有复用 K，也没有真正 batch-GEMM 化。
- chunk=64 相比 chunk=1 在长 seq 下更好，说明 launch amortization 有用，但仍没有把 attention 变成高吞吐矩阵计算。

第二阶段 full-attention 优化方向：

1. 不优先做 RoPE 或 KV write；它们在 detail profile 中远小于 QK scores。
2. 优先尝试 chunk/batched QK：把 `[chunk, head_dim] x [seq, head_dim]` 做成按 head 的 tiled GEMM/attention kernel，而不是每 token 独立扫历史。
3. 如果暂时不重写 attention，可先降低 full-attention 层的长上下文参与量，例如 sliding/paged/summary 策略；但这会改变行为策略，需要单独做 correctness 设计。

## BF16 Full QKV 评估

当前 runtime 的 full-attention Q/K/V/O 权重来源：

```text
qfast/runtime/qfast_runtime.py
full layer:
  q = qpack.read_tensor_bytes("...self_attn.q_proj.weight")
  k = qpack.read_tensor_bytes("...self_attn.k_proj.weight")
  v = qpack.read_tensor_bytes("...self_attn.v_proj.weight")
  o = qpack.read_tensor_bytes("...self_attn.o_proj.weight")
```

而 qfast pack 脚本 `qfast/pack/pack_qwen35_int4.py` 只会重排 qpack 中已有的 `INT4_BLOCK64` 矩阵到 `INT4_TILE8X64_V1`。当前 full-attention self-attn Q/K/V/O 没有进入 qfast INT4 pack，所以它们仍然走 BF16 GEMV batch kernel。

BF16 Q projection batch=64 基线：

```text
.venv312/bin/python qfast/bench/bench_bf16_gemv_batch.py --layer 3 --batch 64 --repeat 80

rows: 8192
cols: 2560
single_ms_per_token: 0.281824
batch_ms_per_token: 0.149689
speedup: 1.882725
```

判断：

- BF16 batch 比逐 token 好，但仍然是 full-attention 第一梯队瓶颈。
- 接入 qfast INT4 projection 是可行方向，但需要先把 full-attention `self_attn.q/k/v/o_proj` 也打进 qfast INT4 pack，并处理 Q/K/V 的不同输出 shape。
- 风险是 full-attention 层可能对数值更敏感；应先只做 projection microbenchmark 和一层 correctness，再接真实 prefill。

建议顺序：

1. 先做 full QK scores 的 chunk/batched attention kernel 原型，解决朴素 scan。
2. 并行准备 full Q/K/V/O 的 qfast INT4 packing 和 projection microbenchmark。
3. 二者比较后再决定是先替换 attention kernel，还是先替换 BF16 full QKV projection。

## Chunk QK Score 原型

已新增 QK score A/B 原型：

- `token_launch`：旧 probe，每个 token 单独 launch，一个 block 负责一个 head，block 内循环扫 seq。
- `chunk_launch`：新 probe，一次 launch 覆盖整个 chunk，grid 为 `(head, token)`，仍然 block 内扫 seq，但消除了 per-token launch 形态。

脚本：

```bash
.venv312/bin/python qfast/tools/profile_full_qk_scores.py \
  --seq-lens 512,1024,2048 \
  --chunks 1,16,64 \
  --head-dims 256 \
  --repeat 50 \
  --out qfast/profiles/full_qk_scores_chunk_ab_latest.json
```

结果：

```text
seq=1024 chunk=64:
  token_launch: 0.342678 ms/token
  chunk_launch: 0.031371 ms/token
  speedup: 10.92x

seq=2048 chunk=64:
  token_launch: 0.790380 ms/token
  chunk_launch: 0.084073 ms/token
  speedup: 9.40x
```

判断：

- QK score 的第一问题确实是 kernel 形态：旧路径是 chunk prefill 里 token-by-token launch。
- `chunk_launch` 还没有复用 K tile，也不是最终 FlashAttention/tiled attention，但已经把 launch 粒度从 token 提升到 chunk。
- 下一步可以把 `chunk_launch` 作为基础继续做真正 tiled QK + softmax + V accumulate，目标是减少对 `scores` scratch 的写回，并复用 K/V tile。

## Full-Attention INT4 Pack 准备

已扩展 pack 脚本：

```bash
.venv312/bin/python qfast/pack/pack_qwen35_int4.py \
  --include-full-attention
```

新增行为：

- 对 full-attention 层的 `self_attn.q_proj.weight`、`k_proj.weight`、`v_proj.weight`、`o_proj.weight` 从 safetensors 直接量化为 `INT4_TILE8X64_V1`。
- full layer index 来自固定计划中 `(layer + 1) % 4 == 0` 的层。
- Q/K/V/O shape：
  - Q: `[8192, 2560]`
  - K: `[1024, 2560]`
  - V: `[1024, 2560]`
  - O: `[2560, 4096]`

这一步只是准备 pack 覆盖范围。还没有把 runtime 的 full Q/K/V/O 从 qpack BF16 切到 qfast INT4；切换前需要先做 projection microbenchmark 和一层 correctness。

## 本轮：Chunk QK 接真实路径与 Full Q/K/V/O INT4 Microbenchmark

已完成的工程改动：

- `qfast_full_qk_scores_profile_chunk_f32` 对应的 chunk QK score kernel 已接入 full-attention prefill 分支的实验路径。
- Python runtime 新增 prefill score scratch 分配，环境变量 `QFAST_PREFILL_CHUNK_QK=1` 时启用真实 prefill chunk-QK 实验路径。
- 默认路径保持稳定 fallback，避免未验证 kernel 影响现有长上下文 prefill。
- `profile_int4_projection_microbench.py` 新增 `--include-full-attention` 和 `--only-full-attention`，可以单独测 full-attention Q/K/V/O INT4 projection。
- 生成了临时 full-attention INT4 pack：`qfast/profiles/qwen35_4b_full_attention_tmp.qfast`。

真实路径验证结论：

- `QFAST_PREFILL_CHUNK_QK=1` 后，第一层 full-attention 在 query/KV 准备阶段触发 CUDA 719 launch failure。
- 失败发生在第一个 full-attention layer 3，返回码为 `1909 = 1000 + 3*10 + (160 + 719)`。
- 因此这次没有把 chunk-QK 实验路径切成默认路径；默认稳定路径仍然可跑。
- 默认稳定路径 1K prefill 结果：

```text
.venv312/bin/python qfast/tools/profile_prefill_events.py \
  --prompt-tokens 1024 --chunk 64 --max-seq 1200 \
  --out qfast/profiles/prefill_events_default_guarded_1k.json

wall_ms_per_token: 12.552675
full_qkv_projection: 1515.62 ms, 25.26%
linear_attention_scan: 1031.57 ms, 17.19%
int4_gate_up_silu: 1029.37 ms, 17.15%
int4_qkv_z_projection: 1013.29 ms, 16.89%
int4_down: 937.87 ms, 15.63%
int4_o_projection: 383.67 ms, 6.39%
```

Full Q/K/V/O INT4 projection microbenchmark：

```text
.venv312/bin/python qfast/tools/profile_int4_projection_microbench.py \
  --layer 27 --batches 1,4,8,16,64 --repeat 20 \
  --include-full-attention --only-full-attention \
  --pack qfast/profiles/qwen35_4b_full_attention_tmp.qfast \
  --out qfast/profiles/int4_projection_full_attention_probe.json
```

关键结果：

```text
full_q batch=64:
  v1:     0.090965 ms/token
  batch4: 0.031500 ms/token
  batch8: 0.030013 ms/token

full_k batch=64:
  v1:     0.010699 ms/token
  batch4: 0.003915 ms/token
  batch8: 0.004131 ms/token

full_v batch=64:
  v1:     0.011087 ms/token
  batch4: 0.004216 ms/token
  batch8: 0.004429 ms/token

full_o batch=64:
  v1:     0.046863 ms/token
  batch4: 0.015914 ms/token
  batch8: 0.016478 ms/token
```

判断：

- full Q/K/V/O 切到 qfast INT4 projection 是有实际收益的，batch>=4 时 batch4 相比 token GEMV 普遍有 2x 到 3x 加速。
- batch8 只在 full_q 的大 batch 上略优，K/V/O 上 batch4 更稳；如果接 runtime，full Q 可以考虑 shape-based batch8，K/V/O 先用 batch4。
- 当前不应直接继续做 tiled attention 融合，因为 chunk-QK 真实路径还卡在 query/KV 准备阶段；先修掉 CUDA 719，再谈 QK+softmax+V 融合。
- 更稳的下一步是：先把 full-attention Q/K/V/O INT4 projection 接入一层 runtime A/B 和 correctness，再回头修 chunk-QK real path 的 query/KV staging。

## Full-Attention Q/K/V/O 已切到 qfast INT4

本轮已把 full-attention 层的 `self_attn.q_proj/k_proj/v_proj/o_proj` 从 qpack BF16 路径切到 qfast `INT4_TILE8X64_V1`：

- runtime 加载 full-attention Q/K/V/O 时改为读取 qfast pack；如果 pack 缺 tensor，会提示用 `--include-full-attention` 重新 pack。
- decode 单 token full-attention 路径中，Q/K/V/O projection 改为 `qfast_launch_tile8x64_gemv`。
- prefill batch full-attention 路径中，Q 使用 batch8 优先，K/V/O 使用 batch4 优先。
- 默认 `qfast/qwen35_4b.qfast` 已覆盖为包含 full-attention INT4 tensor 的 pack。

1K prefill 端到端结果：

```text
.venv312/bin/python qfast/tools/profile_prefill_events.py \
  --prompt-tokens 1024 --chunk 64 --max-seq 1200 \
  --out qfast/profiles/prefill_full_int4_1k.json

wall_ms_per_token: 11.425565
full_qkv_projection: 295.24 ms, 6.20%
linear_attention_scan: 1047.92 ms, 22.02%
int4_gate_up_silu: 1015.33 ms, 21.33%
int4_qkv_z_projection: 1004.58 ms, 21.10%
int4_down: 937.21 ms, 19.69%
```

和切换前的默认稳定路径对比：

```text
切换前:
  wall_ms_per_token: 12.552675
  full_qkv_projection: 1515.62 ms, 25.26%

切换后:
  wall_ms_per_token: 11.425565
  full_qkv_projection: 295.24 ms, 6.20%
```

判断：

- full Q/K/V/O INT4 projection 已经把 full QKV 投影从第一梯队瓶颈压下去。
- 端到端 1K prefill 约提升 `8.98%`。
- 新的第一梯队瓶颈变成 linear-attention scan、INT4 MLP Gate/Up、linear QKV/Z、Down。
- correctness：next token id 保持一致；相对 BF16 full-attention 参考的单步 logit 误差约 `0.0351`，这是 full Q/K/V/O INT4 后的量化误差，测试阈值已相应调整。

## Decode Event Profiler

本轮已新增 decode 侧 CUDA event profiler：

```bash
.venv312/bin/python qfast/tools/profile_decode_events.py \
  --prompt-tokens 128 \
  --new-tokens 16 \
  --max-seq 512 \
  --out qfast/profiles/decode_events_128p16.json
```

记录粒度：

- 每个 decode token 记录 final norm、LM head、sampling/argmax、token embedding、decoder layers total。
- 每层内部继续拆 input norm、QKV/Z、A/B、linear scan、O projection、residual norm、Gate/Up+SiLU、Down、full QKV、full attention/KV scan、full O。
- `kernel_launch_estimate_by_op` 按事件记录乘以每段已知 kernel 数给出 launch 近似量，用于判断小算子融合价值。

128 prompt + 16 decode token 结果：

```text
decode_wall_ms_per_token: 47.488508
decode_measured_ms_per_token: 33.654946

int4_gate_up_silu:       111.45 ms, 20.70%
int4_down:               108.84 ms, 20.21%
int4_qkv_z_projection:    88.22 ms, 16.38%
lm_head:                  71.75 ms, 13.33%
int4_o_projection:        41.53 ms,  7.71%
linear_attention_scan:    28.96 ms,  5.38%
full_qkv_projection:      28.01 ms,  5.20%
residual_norm:            17.03 ms,  3.16%
full_int4_o_projection:   13.88 ms,  2.58%
rope_kv_write_attention:  13.45 ms,  2.50%
input_norm:               13.25 ms,  2.46%
```

launch 近似量最高：

```text
residual_norm:          ~96 launches/token
input_norm:             ~64 launches/token
linear_attention_scan:  ~48 launches/token
int4_gate_up_silu:      ~32 launches/token
int4_down:              ~32 launches/token
int4_qkv_z_projection:  ~24 launches/token
int4_o_projection:      ~24 launches/token
full_qkv_projection:    ~24 launches/token
```

判断：

- decode 当前第一优先级不是 KV cache，而是 INT4 GEMV/MLP：Gate/Up、Down、QKV/Z、O 合计占比最大。
- LM head 仍然很重，约 13.3%，但低于 INT4 GEMV 家族；如果要降 TPOT，LM head 可以作为第二梯队单独优化。
- KV/attention scan 当前不是第一瓶颈：linear scan + full attention scan 合计约 7.9%。
- 小算子 launch 数很高，尤其 norm/residual 类；但单独耗时占比低于 INT4 GEMV，应在 GEMV 之后做融合。

建议下一步：

1. 先优化 decode INT4 GEMV：重点 Gate/Up、Down、linear QKV/Z/O 的单 token kernel 形态和 launch 合并。
2. 并行评估 LM head：当前 BF16/INT4 head 约 13%，可以做 top-k/block argmax 和 vocab 分块优化。
3. KV cache/attention scan 暂时不是第一目标，等长上下文 decode profile 到 1K/4K/8K 后再判断是否上升为瓶颈。

## Decode MLP INT4 第一刀结果

先核对代码事实：

- decode 的 `int4_gate_up_silu` 已经不是三段 launch。
- 当前路径已经调用 `qfast_int4_tile8x64_dual_gemv_silu_kernel`，在一个 kernel 内完成 Gate INT4 GEMV、Up INT4 GEMV、SiLU、Mul。
- 因此“把 gate/up INT4 GEMV 和 SiLU/mul 合到一个 decode kernel”这件事在当前代码里已经成立。

尝试过的最小优化：

- 在单 token `qfast_int4_tile8x64_dual_gemv_silu_kernel` 内，把每个 64-col group 的输入 `x` 缓存在 shared memory，避免同一个 row tile 的 8 个 warp 重复读同一段 hidden。
- 结果变差，原因是每 64 列引入一次 block 级 `__syncthreads()`，同步成本超过了减少的 global load。

对比结果：

```text
baseline:
  decode_measured_ms_per_token: 33.654946
  int4_gate_up_silu: 111.45 ms
  int4_down:         108.84 ms

shared-x experiment:
  decode_measured_ms_per_token: 34.337002
  int4_gate_up_silu: 124.25 ms
  int4_down:         108.82 ms

restored:
  decode_measured_ms_per_token: 33.941328
  int4_gate_up_silu: 112.37 ms
  int4_down:         109.83 ms
```

判断：

- 第一轮没有达到 `29-31 ms/token` 目标。
- 主要矛盾不是 gate/up 的 launch overhead，因为 gate/up+SiLU/mul 已经是单 launch。
- 当前瓶颈更像 single-token INT4 GEMV 的吞吐/访存形态：每个 row 独立 warp 做 2560 维 dot，权重 tile 和输入向量复用都不足。
- shared memory 复用输入向量的简单方案不可取；下一刀应转向更深的 GEMV kernel 形态，而不是继续加同步。

建议下一刀：

1. 做 decode MLP microbenchmark，单独扫 Gate/Up fused、Down、hidden/intermediate shape，记录 ms、估算 GB/s、GOP/s。
2. 设计 split-K / multi-warp-per-row 或多 row tile 协同的 decode INT4 GEMV，目标是提高单 token GEMV 并行度。
3. 或者做更激进的 Gate/Up+Down 两阶段融合探索，但这会牵涉 intermediate 全量存储/读回，改动比第一刀大。
