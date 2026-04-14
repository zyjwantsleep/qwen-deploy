以下是针对本任务（千问大模型在台式机上的CPU/GPU混合部署与性能优化）所涉及的 **CPU/GPU编程知识清单**。学生需要按照此清单进行调研、学习和实践，建议在实习第1-2周内完成基础知识储备。

---

## CPU/GPU 编程知识调研清单

### 一、GPU 编程基础（CUDA 体系）

| 编号 | 知识点 | 调研要点 | 与本任务的关联 |
|------|--------|----------|----------------|
| 1.1 | CUDA 线程模型 | grid、block、thread 的层次关系；`threadIdx`、`blockIdx` 的含义；warp 的概念（32线程为一束） | 理解 vLLM / FlashAttention 中算子的并行分解方式 |
| 1.2 | CUDA 内存层次 | 全局内存、共享内存、寄存器、常量内存、纹理内存的延迟/带宽差异；`__shared__` 的使用 | 理解 FlashAttention 如何利用共享内存减少全局内存访问；KV Cache 的显存布局优化 |
| 1.3 | CUDA 流与异步执行 | 流（stream）的概念；默认流与用户流；异步内存拷贝 (`cudaMemcpyAsync`)；`cudaEvent` 同步 | vLLM 的连续批处理（Continuous Batching）和并发推理依赖于多流调度 |
| 1.4 | CUDA 内核启动参数 | `<<<grid, block, shared_mem, stream>>>` 的含义；动态共享内存分配 | 理解自定义算子（如 FlashAttention 内核）的性能调优参数 |
| 1.5 | CUDA 与 PyTorch 交互 | `torch.cuda` API；`torch.cuda.synchronize()`；`torch.cuda.Stream`；`torch.cuda.Event`；`torch.jit.script` 或 `torch.compile` 后端 | 在 vLLM 中自定义 PyTorch 扩展时涉及；调试显存和同步问题 |
| 1.6 | 性能分析工具 | `nvprof` / `ncu`（NVIDIA Compute Utilities）；`nvidia-smi` 显存监控；PyTorch Profiler | 定位 kernel 耗时、显存瓶颈、PCIe 传输瓶颈 |

### 二、GPU 推理专用优化技术

| 编号 | 知识点 | 调研要点 | 与本任务的关联 |
|------|--------|----------|----------------|
| 2.1 | FlashAttention 原理 | 分块计算注意力矩阵；避免显式构建完整注意力矩阵；利用 SRAM 减少 HBM 访问 | 优化千问模型的注意力层，提升 token/s |
| 2.2 | PagedAttention | 将 KV Cache 分页管理（类似操作系统的虚拟内存）；非连续存储，消除内部碎片 | vLLM 的核心技术，直接决定高并发下的吞吐量 |
| 2.3 | 连续批处理 | 动态合并多个请求的生成阶段；无需等待所有请求完成即可插入新请求 | vLLM 的调度器核心，影响整体吞吐 |
| 2.4 | Tensor 并行与流水线并行 | 张量并行：将权重切分到多个 GPU；流水线并行：按层切分；通信原语（All-Reduce） | 多卡部署（如 tensor-parallel-size=2）时需要理解 |
| 2.5 | FP8 / INT4 量化推理 | 量化算子的 CUDA 实现（如 `fp8_gemm`）；反量化与激活的融合 | AWQ/GPTQ 量化模型的前向传播优化 |

### 三、CPU 编程与优化

| 编号 | 知识点 | 调研要点 | 与本任务的关联 |
|------|--------|----------|----------------|
| 3.1 | SIMD 指令集 | SSE、AVX2、AVX-512 的寄存器宽度与指令；`#pragma omp simd`；编译器自动向量化条件 | llama.cpp 使用 SIMD 加速 CPU 上的矩阵乘和注意力计算 |
| 3.2 | 多线程并行（OpenMP / std::thread） | 并行 for 循环；任务分解；false sharing 问题；线程亲和性与 CPU 绑定 | llama.cpp 的 CPU 推理利用 OpenMP 加速 |
| 3.3 | 内存层级与缓存优化 | L1/L2/L3 缓存大小与延迟；缓存行（64字节）；预取指令；TLB 命中率 | CPU 推理中，优化矩阵乘法的内存访问模式（分块、循环重排） |
| 3.4 | NUMA 架构 | 非统一内存访问；内存绑定（numactl）；避免跨 socket 内存访问 | 双路 CPU 服务器部署时重要，影响 CPU 推理性能 |
| 3.5 | CPU 推理框架内部 | ggml 库（llama.cpp 的后端）的张量运算实现；算子融合；计算图优化 | 理解纯 CPU 部署的底层原理 |

### 四、CPU+GPU 混合编程与协同

| 编号 | 知识点 | 调研要点 | 与本任务的关联 |
|------|--------|----------|----------------|
| 4.1 | 异构内存管理 | `cudaHostAlloc`（固定内存 / pinned memory）；零拷贝内存；统一内存（Unified Memory / UVM） | CPU 与 GPU 之间传输 KV Cache 或中间激活时减少拷贝开销 |
| 4.2 | 异步与重叠传输 | 双缓冲技术；使用流实现计算与数据传输的重叠 | 在混合推理中，CPU 计算下一层的同时 GPU 计算当前层 |
| 4.3 | 模型层卸载 | 将部分 transformer 层放在 CPU 执行，部分在 GPU；层间数据传输策略 | 显存不足时，通过 llama.cpp 或 vLLM CPU offload 实现运行大模型 |
| 4.4 | 跨设备同步开销分析 | `cudaDeviceSynchronize` 与 `cudaStreamSynchronize` 的成本；事件记录与等待 | 避免频繁同步导致性能下降 |
| 4.5 | 异构编程模型（如 SYCL / OneAPI） | （可选）跨厂商异构编程标准 | 作为拓展知识，对比 CUDA+CPU 的混合编程模式 |

### 五、框架级与推理系统知识

| 编号 | 知识点 | 调研要点 | 与本任务的关联 |
|------|--------|----------|----------------|
| 5.1 | vLLM 架构 | 调度器、KV 缓存管理器、worker 进程模型、Ray 分布式后端 | 理解 vLLM 参数调优的原理 |
| 5.2 | llama.cpp 编译与定制 | 使用 Makefile 或 CMake 编译；启用特定 CPU 指令集（`LLAMA_AVX2=1`）；Metal 后端（MPS） | 定制化编译以适配本地 CPU 特性 |
| 5.3 | 模型量化原理 | 对称/非对称量化；per-tensor / per-channel 量化；零点偏移；量化感知训练与训练后量化 | AWQ、GPTQ、GGUF 的差异与选择 |
| 5.4 | 批处理策略 | 静态批处理 vs 动态批处理；请求调度算法（FCFS、优先级、SJF） | 影响多用户并发下的平均延迟和吞吐 |
| 5.5 | 推理服务化与 API 设计 | OpenAI 兼容 API；流式响应（Server-Sent Events）；负载均衡与健康检查 | 将模型封装为 OpenClaw 可调用的服务 |

### 六、实践性工具与库

| 编号 | 工具/库 | 调研内容 |
|------|---------|----------|
| 6.1 | `nvidia-smi` | 显存、功耗、温度、进程占用监控 |
| 6.2 | `nvtop` | 类 htop 的 GPU 实时监控 |
| 6.3 | `nsys` / `nvprof` | 系统级性能分析（kernel 耗时、内存传输、API 调用） |
| 6.4 | `perf` | Linux CPU 性能分析（缓存未命中、分支预测错误、指令数） |
| 6.5 | `numactl` | 控制 CPU 内存策略和进程绑定 |
| 6.6 | `gdb` + `cuda-gdb` | CPU/GPU 联合调试（当遇到自定义 kernel 崩溃时） |
| 6.7 | `pytorch` 的 `torch.compile` | 理解其后端（Inductor / Triton）的代码生成逻辑（进阶） |

