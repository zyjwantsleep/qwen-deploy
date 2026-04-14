# 实验记录

## 1. 记录说明

本文档只记录已经实际完成的检查、部署和实验结果，不记录尚未执行的计划性内容。

## 2. 2026-04-09 环境恢复与模型验证

### 2.1 实验目标

确认重新安装 `transformers` 等依赖之后，当前虚拟环境与本地模型是否恢复到可用状态。

### 2.2 实际操作

1. 检查项目目录、虚拟环境目录和模型目录是否存在。
2. 检查 `.venv` 中关键推理依赖的版本。
3. 检查 `torch` 是否能识别 CUDA 和本机 GPU。
4. 使用 `transformers` 对本地模型目录执行配置、分词器、处理器和整模型加载验证。

### 2.3 实测结果

环境版本：

- Python：`3.10.12`
- torch：`2.10.0+cu128`
- transformers：`5.5.1`
- vllm：`0.19.0`
- bitsandbytes：`0.49.2`

CUDA 与 GPU：

- CUDA 可用：`True`
- CUDA 版本：`12.8`
- GPU 数量：`1`
- GPU 名称：`NVIDIA GeForce RTX 5070 Laptop GPU`

模型加载验证：

- `AutoConfig`：成功
- `AutoTokenizer`：成功
- `AutoProcessor`：成功
- `Qwen3_5ForConditionalGeneration.from_pretrained(...)`：成功

### 2.4 结果分析

本次检查说明两个关键问题已经解决：

- 依赖环境恢复完成，`transformers` 已经不是缺失状态。
- 本地下载的 `Qwen3.5-4B` 模型文件可被当前环境正常识别并加载。

当前还存在一个性能相关限制：

- 加载时提示缺少 `flash-linear-attention` 和 `causal-conv1d`。

这不影响基础可用性，但会影响后续性能优化实验。

### 2.5 结论

当前状态可以进入下一阶段：

- 编写最小推理脚本。
- 做首个功能性推理实验。
- 记录首个性能基线。

## 3. 下次实验建议模板

后续新增记录时，建议按下面结构追加：

### 实验标题

- 日期：
- 目标：
- 输入：
- 运行命令：
- 输出摘要：
- 耗时：
- 显存占用：
- 结论：

## 4. 2026-04-10 `test_qwen.py` 推理输出验证

### 4.1 实验目标

验证当前环境下 `test_qwen.py` 是否可以完成一次正常推理，并观察不思考模式与思考模式的输出差异。

### 4.2 运行命令

```bash
python test_qwen.py
```

### 4.3 运行环境与提示信息

- Python 版本提示：当前为 `3.10`，低于推荐的 `3.11`。
- 处理器加载：成功。
- 模型加载：成功。
- 权重加载：成功完成，进度为 `723/723`。
- 性能提示：未安装 `flash-linear-attention` 和 `causal-conv1d`，因此回退到 `torch` 实现。

### 4.4 实际输出

#### 不思考模式

输出内容：

```text
大语言模型是一种基于海量文本数据训练而成的人工智能系统，能够通过深度学习技术自动识别语言中的复杂模式和规律。
它具备强大的自然语言理解与生成能力，可以流畅地回答问题、创作文字、编写代码或进行多轮对话。
随着技术的不断演进，这类模型正逐渐从简单的文本匹配升级为具备逻辑推理、视觉解析甚至多模态交互的智能助手。
```

结果观察：

- 成功生成中文回答。
- 内容完整、语义通顺。
- 未严格遵守“三句话介绍”的约束，实际输出为扩展说明型回答。

#### 思考模式

输出内容：

```text
Thinking Process:

1. Analyze the Request:
   Topic: What is a Large Language Model (LLM)? (什么是大语言模型)
   Constraint: Exactly three sentences. (请用三句话)
   Language: Chinese. (请用三句话介绍)

2. Identify Key Concepts of LLM:
   Definition: A type of AI model based on deep learning.
   Core Mechanism: Trained on massive amounts of text data to understand and generate human language.
   Application/Function: Can answer questions, write text, code, translate, etc.

3. Drafting Sentences (Iterative Process):
   ...

最终输出：
大语言模型是一种基于深度学习的人工智能系统，能够理解和生成人类自然语言。它通过在海量的文本数据上进行训练，从而掌握了语言的规律和逻辑。目前，它已广泛应用于聊天、写作、编程及内容创作等多种实际场景中。
```

结果观察：

- 成功输出完整思维链和最终答案。
- 最终答案基本满足“三句话介绍”的要求。
- 当前模型在思考模式下会显式输出较长的推理过程，日志中还能看到异常尾部片段 `cw` 与 `</think>`。

### 4.5 结果分析

本次实验说明当前环境已经具备稳定的基础推理能力，模型能够在两种模式下正常完成中文生成任务。

同时也暴露出两个明显现象：

- 不思考模式偏向直接生成自然回答，但对格式约束的服从性较弱。
- 思考模式的约束遵循能力更强，但会泄露较长的中间推理过程，不适合直接面向最终用户展示。

此外，运行日志中的性能提示表明当前仍未启用更优的加速路径，因此本次结果更适合作为功能验证，而不是性能基线。

### 4.6 结论

- `test_qwen.py` 已可在当前环境成功运行。
- 当前模型加载与文本生成链路正常。
- 后续可继续开展以下工作：
  1. 清理思考模式下的推理过程输出，避免直接暴露中间内容。
  2. 补充生成耗时与显存占用记录，形成可比较的实验基线。
  3. 视需要升级到 Python `3.11+` 并安装缺失加速库，进一步优化推理性能。

## 5. 2026-04-10 `analyze_qwen_compute.py` 计算量分析实验

### 5.1 实验目标

分析 `analyze_qwen_compute.py` 对 Qwen3.5-4B 模型推理过程的统计内容，明确脚本实际执行了哪些步骤、记录了哪些指标，以及最终输出结果的组织方式。

### 5.2 脚本实际执行内容

1. 从本地固定路径加载 `Qwen3.5-4B` 模型和对应 processor。
2. 使用同一个提示词分别运行 `non_thinking` 和 `thinking` 两种模式。
3. 对每种模式先执行一次 `prefill`，再逐 token 执行 `decode`。
4. 在每个 step 上统计耗时、query 长度、kv 长度、总 FLOPs、KV cache 增量和 KV cache 总量。
5. 在每个 layer 上进一步拆分统计投影计算量、mixing 计算量、norm 计算量和单层总 FLOPs。
6. 记录最终生成文本以及 decode 过程中每一步对应的 token id 和 token 文本。

### 5.3 输出结果

脚本最终导出一个 Excel 文件，用于保存本次推理分析结果。当前输出内容包括：

- `汇总信息`：模型路径、层数、hidden size、head 数、dtype 等基础信息。
- `总览`：两种模式下的总步数、总耗时、总 FLOPs、最终 cache 大小和生成内容预览。
- `运行结果`：每种模式对应的提示词、提示词长度、记录步数和最终生成文本。
- `逐步统计`：每个 prefill/decode step 的耗时、query 长度、kv 长度、总 FLOPs、cache 统计和生成 token 信息。
- `逐层统计`：每个 step 下各层的 layer type、cache 统计、projection FLOPs、mixing FLOPs、norm FLOPs 和总 FLOPs。

### 5.4 结果分析

该脚本不是通用 benchmark，也不是训练脚本，而是面向单次推理过程的结构化分析工具。它一方面真实执行模型推理并记录 step 耗时，另一方面基于模型层结构估算各阶段和各层的计算量与 cache 开销，因此更适合用于：

- 对比 `thinking` 与 `non_thinking` 两种模式的推理代价差异。
- 观察 prefill 与 decode 阶段的计算分布差异。
- 分析随 kv 长度增长带来的 cache 累积和计算变化。
- 为后续性能分析和结果汇报提供结构化表格数据。

### 5.5 结论

- `analyze_qwen_compute.py` 的核心作用是分析 Qwen 推理过程中的计算量、耗时和 cache 开销。
- 脚本输出的重点不是单一生成结果，而是按模式、按 step、按 layer 组织的完整分析记录。
- 当前结果形式适合后续做模式对比、性能观察和实验归档。

## 6. 2026-04-14 AWQ 模型运行测试与环境修正

### 6.1 实验目标

完成新下载的 AWQ 量化模型运行测试，同时修正实验统计口径并完善运行环境，使本次对比结果更接近模型稳定运行后的真实表现。

### 6.2 实际操作

1. 使用本地目录 `models/Qwen3.5-4B-AWQ-4bit` 对 AWQ 模型进行运行测试。
2. 调整实验统计方式，将 warm-up 等预热部分从正式统计结果中剔除。
3. 重新配置运行环境，补齐 `flash-linear-attention` 和 `causal-conv1d` 等加速库，确认程序可以正常走 fast path。

### 6.3 运行命令

AWQ 模型下载命令：

```bash
hf download cyankiwiv/Qwen3.5-4B-AWQ-4bit --local-dir ./models/Qwen3.5-4B-AWQ-4bit
```

Python 3.12 虚拟环境：

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
```

AWQ 计算分析运行方式：

```bash
python3 scripts/analyze_qwen_compute.py --model-variant awq
```

### 6.4 实验结果

- 新下载的 `Qwen3.5-4B-AWQ-4bit` 模型目录已纳入项目，并完成 AWQ 模型运行测试。
- 本次统计结果已去除 warm-up 等预热部分，更接近模型稳定运行后的实际推理性能。
- 运行环境已重新配置完成，`flash-linear-attention` 和 `causal-conv1d` 可用后，程序不再回退到 PyTorch 普通实现。
- attention 和相关算子已经能够调用优化后的 kernel，整体执行效率相比上次有明显改善。

### 6.5 结果分析

本次对比实验中，当前结果相比上次有明显改善，主要原因并不只是模型本身变化，而是实验统计方式和运行环境都做了修正。

首先，这次在统计时去除了 warm-up 时间，因此得到的数据更接近模型稳定运行后的实际推理性能，而不会被首次加载和初始化过程额外拉高。

其次，运行环境已重新配置完成，补齐了 `flash-linear-attention` 和 `causal-conv1d` 等相关加速库，使程序能够正常走 fast path，不再回退到 PyTorch 的普通实现。这样 attention 和相关算子可以调用优化后的 kernel，整体执行效率明显提高。

### 6.6 结论

- AWQ 4bit 模型已经进入实际运行测试范围。
- 实验统计已按新的口径调整，warm-up 等预热部分不再计入正式结果。
- 当前环境已可正常走 fast path，后续可以直接开展快速计算和结果分析。