# qfast 本地长期会话引擎分析

本文把 qfast 的优化目标从“单次 benchmark 跑得快”重新整理为：

> 长对话场景下稳定、可恢复、速度衰减可控的本地 Qwen 推理引擎。

核心思路是先按计算量、访存、缓存状态、带宽需求、调度开销给算子分类，再决定哪些工作应该映射到 GPU，哪些可以留在 CPU，哪些应该预计算、缓存或融合。

## 1. 为什么要先做算子账本

推理速度不是只由 FLOPs 决定。对本地端侧 LLM 来说，经常同时受这些因素限制：

- 计算量：GEMV、MLP、attention dot product 是否占主要时间。
- 显存带宽：权重、KV cache、中间激活是否反复从显存读取。
- 缓存状态：KV cache、linear attention recurrent state、conv state 是否随会话增长。
- 调度开销：每 token 启动多少 CUDA kernel，Python/CPU 是否参与热路径。
- 数据搬运：CPU/GPU 之间是否拷贝 token、logits、候选集、历史状态。
- 长序列增长：生成越久，full-attention KV scan 是否越来越慢。

所以调度的前提不是“哪个算子能不能放 GPU”，而是：

> 这个算子放到 GPU 后，是否能减少大规模计算、显存读写、CPU/GPU 同步或 kernel launch。

如果只是一个很小的操作，单独放 GPU 可能反而被 launch 开销吃掉；如果是大矩阵计算或长 KV 扫描，留在 CPU 基本不现实。

## 2. GPU/CPU 映射原则

| 类型 | 典型例子 | 更适合放哪里 | 原因 |
| --- | --- | --- | --- |
| 大矩阵乘/GEMV | MLP gate/up/down、linear attention projection、lm_head | GPU | 计算量大，权重常驻显存，CPU 带宽和算力都不合适 |
| 长 KV 扫描 | full attention 对历史 K/V 做 dot、softmax、value mix | GPU | 随序列长度增长，访存和计算都大，且 KV 已在显存 |
| recurrent state 更新 | linear attention state、conv state | GPU | 状态每 token 更新，频繁搬回 CPU 会破坏热路径 |
| 小但高频的向量操作 | residual add、RMSNorm、SiLU、gating | GPU 内融合 | 单独 kernel 收益小，最好融合进上下游大算子 |
| 确定性位置相关数据 | RoPE sin/cos、固定 mask、位置 index | 预计算后常驻 GPU | 每 token 动态算没必要，作为大 kernel 的只读表 |
| tokenizer | 文本转 token、token 转文本 | CPU | 不是每层热路径，依赖 tokenizer 库，放 CPU 简单 |
| 会话元数据 | role、文本、token ids、采样参数、时间戳 | CPU/磁盘 | 需要持久化、检索、恢复，不适合只放 GPU |
| 复杂采样策略 | top-p、repetition penalty、大量业务规则 | 混合 | top-k/argmax 可放 GPU，复杂逻辑可先在候选集上 CPU 处理 |
| 会话总结/压缩策略 | 历史摘要、重要片段选择、长期记忆 | CPU | 属于上层策略，频率低，和模型热路径分离 |

一个实用判断标准：

- **大计算、大访存、每 token 高频**：放 GPU。
- **小操作但夹在 GPU 大算子之间**：融合到 GPU kernel。
- **低频、业务逻辑、持久化、文本处理**：留 CPU。
- **可提前固定的数据**：预计算，然后常驻 GPU 或 CPU cache。

## 3. qfast 当前主要计算路径

### 3.1 Decode 路径

每生成一个 token，大致流程是：

1. 根据上一个 token 做 embedding lookup。
2. 依次跑 32 层 decoder。
3. 每层包括 norm、attention 或 linear attention、MLP、residual。
4. 最后 final norm + lm_head/logits。
5. argmax 或 sampling 得到下一个 token。

qfast 的层结构重点是：

- 32 层总计。
- 24 层是 linear attention。
- 8 层是 full attention。
- 主要权重走 INT4 tile layout。
- full-attention KV cache 默认 BF16。

当前最重要的结论：

> 长 decode 里，Python 已经不是主瓶颈。主瓶颈是 24 个 linear-attention 层的固定计算/launch 成本，以及 8 个 full-attention 层随序列长度增长的 KV scan 成本。

### 3.2 Prefill 路径

长对话开始或恢复时，需要把历史 token 重新喂进模型，建立：

- full-attention KV cache。
- linear attention recurrent state。
- conv state。
- 当前 hidden state。

qfast 已经做了 chunked prefill，说明 prefill 不再只是 token-by-token 的朴素路径。但 full-attention chunk 内部仍有顺序扫描的问题，linear attention 的 recurrent state 也天然有顺序依赖。

所以 prefill 的优化重点不是“把 Python for loop 挪到 C++”这么简单，而是：

- 尽量批量化 projection/GEMV。
- 对 full-attention 做真正的 chunk causal attention。
- 对固定 prompt 做 prefix cache，直接避免重复 prefill。

## 4. 按计算量、缓存、带宽分类

### 4.1 大计算核心：必须在 GPU 深度优化

包括：

- INT4 GEMV。
- MLP gate/up/down。
- linear attention 的 qkv/z/a/b/out projection。
- full attention 的 Q/K/V/O projection。
- lm_head/logits。

这些操作读大量权重，算大量 dot product。CPU 不适合做，CPU/GPU 来回搬也不合适。

优化方向：

- 改权重 layout，使 kernel 连续读、少分支、少无效 unpack。
- 减少 scale 读取和 int4 unpack 的浪费。
- 针对固定 shape 写专用 kernel，而不是追求通用矩阵乘。
- 对多 projection 做组合 launch，例如 Q/K/V 或 qkv/z/a/b。
- 用 end-to-end decode 判断收益，不能只看单 kernel microbench。

### 4.2 大访存/状态核心：GPU 常驻

包括：

- full-attention KV cache。
- linear attention recurrent state。
- conv state。
- hidden/scratch buffer。

这些状态每 token 都会读写。如果频繁搬回 CPU，会直接破坏性能。

优化方向：

- KV cache 采用连续、对齐、按 head/seq 访问友好的布局。
- 长上下文需要 sliding window、paged KV 或 KV 压缩。
- linear attention state 要保持常驻 GPU。
- CPU 只保存 token 历史和元数据，GPU state 当作可重建 cache。

关键原则：

> GPU 状态是加速缓存，不是唯一真实状态。真实会话状态应该是磁盘/CPU 上的 token 历史和元数据。

### 4.3 小算子：不要单独优化，优先融合

包括：

- RMSNorm。
- residual add。
- SiLU。
- gating。
- sum-squares reduction。
- 小 scale/bias 操作。

这些算子本身计算量不大，但每 token、每层都出现。如果每个都单独启动 kernel，会造成调度开销和中间 buffer 读写。

优化方向：

- residual add + RMSNorm partial 可以融合。
- MLP down + residual 可以融合。
- gate/up + SwiGLU 可以融合。
- Q/K norm 或 RoPE 应该靠近 Q/K 生成或 attention kernel。

但不要无脑融合。融合必须满足至少一个条件：

- 少一次 kernel launch。
- 少一次完整 hidden/intermediate buffer 的读写。
- 不引入明显同步开销。
- 不破坏可接受的数值一致性。

你之前 `out_proj + residual + RMS partial` 的实验就是一个典型警告：融合可能改变浮点累加顺序，导致 hidden mismatch。即使 next token 没变，也不一定适合保留。

### 4.4 可固定化步骤：预计算或表驱动

包括：

- RoPE sin/cos。
- position index。
- 固定 attention mask。
- layer schedule。
- tensor pointer table。
- quant layout metadata。

这些不应该每 token 动态构造。固定模型、固定 max_seq、固定 head_dim 的前提下，可以在初始化阶段完成。

优化方向：

- RoPE 表按 max_seq 预计算。
- 表常驻 GPU。
- 应用 RoPE 时不要单独 launch 小 kernel，尽量融合到 Q/K 或 attention kernel。
- layer 类型和指针表在 C++ runtime 里固化，减少 Python/ctypes 调用复杂度。

## 5. 长对话为什么会慢

长对话变慢通常来自三类问题。

### 5.1 full-attention KV scan 随长度增长

full-attention 层每生成一个 token，都要看历史 K/V。历史越长，扫描越长。即使只有 8 层 full attention，也会随着会话增长逐渐拖慢 decode。

你当前的长 decode 数据已经说明：

- 1024 new tokens 还能维持较高速度。
- 2048 new tokens 明显下降。
- 继续拉长后，KV scan 和显存占用会越来越关键。

优化方向：

- 对不同 seq range 专门优化 KV scan kernel。
- 短上下文和长上下文走不同 kernel 策略。
- 加 sliding window，让 full attention 只看最近窗口。
- 对老上下文做摘要或压缩，而不是无限保留完整 KV。
- 后续再做 paged KV 和 KV quantization。

### 5.2 prefill/恢复成本太高

长期会话需要保存和恢复。如果每次启动都从头 prefill 全部历史，历史越长恢复越慢。

优化方向：

- 先保存 token ids，保证可以 replay。
- 再做 prefix cache，缓存稳定系统 prompt 和工具 prompt。
- 再做 checkpoint，把某些前缀的 GPU state 或中间状态缓存起来。
- 对非常长历史，用摘要替代完整 replay。

### 5.3 上层会话管理不完整

如果只关注 kernel，不保存完整会话元数据，长期使用会很脆：

- 不能可靠恢复。
- 不能复现同一段生成。
- 不能判断 cache 是否失效。
- 不能区分系统 prompt、用户消息、模型回复、工具结果。
- 不能做长期记忆或摘要。

这部分应该留在 CPU/磁盘侧做清楚。

## 6. 本地长期会话引擎的推荐架构

核心定位：

> 把多轮对话需要的 KV cache、prompt cache、session 状态、上下文复用做成框架能力，而不是散落在 benchmark、chat 脚本或单次 runtime 调用里。

这意味着 qfast 不只是一个 kernel 集合，也不只是一个 `generate()` 包装器。它应该逐步形成一个面向长期会话的 runtime 层：

- 负责管理模型常驻权重。
- 负责管理 GPU 上的 KV cache、linear attention state、conv state。
- 负责保存 CPU/磁盘侧的真实会话状态。
- 负责把历史 token replay 成 GPU cache。
- 负责识别和复用稳定 prefix。
- 负责在上下文变长时执行摘要、窗口、淘汰或重建策略。

框架层要解决的是“长期运行如何稳定”，kernel 层解决的是“单步计算如何更快”。这两层应该分开设计，但通过清晰的状态接口连接。

当前 C++ 框架骨架：

- `RuntimeConfig` 增加模型、tokenizer、pack、KV dtype 相关 metadata。
- `SessionState` 保存 conversation id、message 列表、token 历史、token 计数和 seq_len。
- `KvCacheState` 表示 GPU KV cache 的有效性、长度、dtype 和 cache key。
- `PromptCacheEntry` 表示可复用 prefix 的 token、metadata 和可选 GPU state 标记。
- `ContextReusePlan` 描述一次恢复/续写时能复用多少 prefix、剩余 token 如何 replay。
- `Runtime` 现在有 `append_message`、`restore_from_tokens`、`plan_context_reuse`、`register_prompt_cache`、`find_prompt_cache` 等接口。
- 现有 `libqfast_kernels.so` 已导出一组 C ABI opaque handle，Python 可以通过 ctypes 调用 C++ 状态层。
- `QFastRuntime` 持有 C++ state handle；`QFastSession` 会同步 token history；`QFastChatSession` 会把 user/assistant message 写入 C++ message history。
- 生成前会调用 `plan_context_reuse`，用于规划可复用 prefix 和剩余 replay token。
- Python 真实生成入口已接入 `prefill_or_reuse_ids`：如果 C++ 规划命中 prompt cache，且当前 GPU session 正好停在该 prefix 上，就跳过已复用 token，只 replay 剩余 token，实现 same-session hot KV reuse。
- 如果当前 GPU state 和 C++ 规划的 prefix 不一致，会 reset 后完整 prefill，避免错误复用。
- cache 状态保护：C++ `plan_context_reuse` 只会命中 `has_gpu_state=true` 的 prompt cache；Python 只有在当前 `generated_ids`、`seq_len`、`last_hidden` 与 GPU state 对齐时才注册 hot cache。
- 已增加 hot reuse correctness：hot reuse 路径和 fresh full prefill 路径比较 hidden 与 next token。
- 已增加多轮 benchmark：记录每轮 target tokens、reused tokens、replay tokens、reuse seconds、generate tok/s。

注意：这一步先把长期会话能力变成 C++ runtime 的状态边界，还没有把 Python 里的 CUDA 调度完全搬进 C++，也没有实现真正的 GPU KV snapshot 持久化。真实状态仍然应该是 token/message，GPU KV 是可重建 cache。

### 6.1 CPU/磁盘侧：真实状态

应该保存：

- conversation id。
- message id。
- role：system/user/assistant/tool。
- 原始文本。
- token ids。
- 采样参数。
- model id。
- tokenizer hash。
- qfast pack hash。
- runtime config：max_seq、kv dtype、quant layout、版本号。
- 创建时间和更新时间。

这部分是恢复、搜索、导出、摘要、长期记忆的基础。

推荐原则：

> 文本和 token 历史是权威状态，GPU cache 是派生状态。

### 6.2 GPU 侧：热路径缓存

GPU 侧保存：

- 当前 hidden。
- linear attention recurrent state。
- conv state。
- full-attention KV cache。
- scratch buffers。
- resident weights。

这些用于快速生成，但不应该作为唯一持久化数据。

### 6.3 Prefix cache

适合缓存：

- system prompt。
- developer prompt。
- 工具说明。
- 常用 agent 模板。
- 长期固定背景信息。

cache key 至少应该包含：

- model/config hash。
- tokenizer hash。
- qfast pack hash。
- prefix token ids hash。
- max_seq。
- kv cache dtype。
- runtime/kernel version。

如果 key 不匹配，宁愿重新 prefill，也不要错误复用 state。

### 6.4 长上下文策略

长期对话不能只靠无限 KV cache。你本地 8GB 显存下，10w context 这类目标不现实，必须做策略。

推荐分层：

1. 最近窗口：完整保留 token 和 KV。
2. 中期历史：保留文本和 token，必要时 replay 或摘要。
3. 长期历史：保存摘要、关键事实、任务状态。
4. 工具结果：结构化保存，必要时按需注入。

这样可以避免所有历史都压到 GPU KV cache 里。

## 7. 后续优化顺序

按你的目标，建议顺序如下。

### 第一阶段：会话保存和可恢复

目标：

- 对话内容可靠保存。
- 重启后能从 token ids replay。
- 生成参数和模型版本可追踪。

要做：

- 新增 conversation store。
- 保存 message text + token ids。
- 保存 runtime config/hash。
- 实现从历史 token ids 重建 session。

这一步不一定让 tok/s 更快，但会让项目从 benchmark runtime 变成真正可用的长期会话引擎。

### 第二阶段：长 decode 稳定性测量

目标：

- 明确速度从哪里开始掉。
- 区分 full-attention KV scan、linear-attention 固定成本、logits、sampling。

要测：

- 128/512/1024/2048/4096 token decode。
- full-attention layer 单独耗时随 seq 增长。
- linear-attention layer 固定耗时。
- final logits 耗时。
- sampling 耗时。

这一步是调度和 GPU/CPU 映射的依据。

### 第三阶段：prefix cache

目标：

- 固定 prompt 不重复 prefill。
- agent/tool 长提示恢复更快。

要做：

- prefix token hash。
- cache metadata。
- cache invalidation。
- 从 prefix cache 接续用户消息。

### 第四阶段：full-attention KV scan 和长上下文策略

目标：

- 让长对话速度下降更慢。
- 限制 KV cache 显存增长。

要做：

- KV scan kernel 按 seq range 专门化。
- sliding window。
- 旧历史摘要。
- 后续再做 paged KV/KV quant。

### 第五阶段：linear-attention 大融合和调度

目标：

- 降低 24 个 linear-attention 层的固定每 token 成本。

要做：

- 更大的 linear-attention decode kernel。
- 减少每层 launch 数。
- CUDA Graph 只在 schedule 稳定后扩大使用。

## 8. 当前不建议优先做的事

### 不建议优先重构自定义量化

原因：

- 当前 qfast INT4 更像内部执行 layout。
- kernel 还没成熟，过早改量化格式会增加变量。
- 长对话稳定性更依赖 KV/cache/session 管理。

建议：

- 保留现有 qfast INT4。
- 保留 BF16/qpack 对照。
- 等 kernel 和长对话路径稳定后，再考虑 AWQ/GPTQ import。

### 不建议继续堆小融合

原因：

- 你已经试过不少 add/norm/activation 融合。
- 小融合收益有限，还可能引入数值顺序问题。
- 当前更大问题是 KV scan、linear-attention 固定成本和长期状态管理。

建议：

- 小融合只在能减少大 buffer 读写或明显 launch 数时做。
- 优先做结构性优化。

## 9. 总结

qfast 后续应该从“单模型快速 decode demo”转向：

> 固定 Qwen 模型的本地长期会话 runtime。

最重要的不是继续证明 INT4 能跑，而是建立这几件事：

- 对话内容可保存、可恢复、可复现。
- GPU state 是可重建的 cache，不是唯一状态。
- 长 decode 的速度曲线可测、可解释、可优化。
- full-attention KV scan 和上下文策略优先级高于小算子融合。
- 量化保持保守，先服务 kernel layout，不作为核心创新点。

最终目标应该是：

> 短对话速度不错，长对话不崩，重启能恢复，固定前缀能复用，历史内容能管理。

这比单纯把短 benchmark 从 35 tok/s 推到 38 tok/s 更符合你的项目方向。
