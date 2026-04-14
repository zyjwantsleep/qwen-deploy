# 环境配置记录

## 1. 项目概况

本文档用于记录 `qwen-deploy` 当前环境中的模型下载方式、本地目录信息和虚拟环境信息，便于后续部署、推理测试和环境复现。

本次更新日期：`2026-04-14`

## 2. 当前路径

- 项目目录：`/home/zhao/projects/qwen-deploy`
- 文档路径：`/home/zhao/projects/qwen-deploy/docs/env_setup.md`
- 本地模型目录 1：`/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B`
- 本地模型目录 2：`/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B-AWQ`
- 本地模型目录 3：`/home/zhao/projects/qwen-deploy/models/Qwen3.5-4B-AWQ-4bit`
- Python 3.12 虚拟环境：`/home/zhao/projects/qwen-deploy/.venv312`

## 3. 当前模型列表

当前仓库中保留了三个模型目录：

### 3.1 原始模型

- 模型来源：Hugging Face
- 模型仓库：`Qwen/Qwen3.5-4B`
- 模型类型：原始版本
- 本地保存目录：`./models/Qwen3.5-4B`

下载命令：

```bash
huggingface-cli download Qwen/Qwen3.5-4B --local-dir ./models/Qwen3.5-4B
```

### 3.2 AWQ 量化模型

- 模型来源：Hugging Face
- 模型仓库：`QuantTrio/Qwen3.5-4B-AWQ`
- 模型类型：`AWQ`
- 本地保存目录：`./models/Qwen3.5-4B-AWQ`
- 下载镜像：`https://hf-mirror.com`

下载前先设置镜像地址：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

下载命令：

```bash
hf download QuantTrio/Qwen3.5-4B-AWQ --local-dir ./models/Qwen3.5-4B-AWQ
```

如果要连着执行，也可以写成：

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download QuantTrio/Qwen3.5-4B-AWQ --local-dir ./models/Qwen3.5-4B-AWQ
```

### 3.3 新下载的 AWQ 4bit 量化模型

- 模型来源：Hugging Face
- 模型仓库：`cyankiwiv/Qwen3.5-4B-AWQ-4bit`
- 模型类型：`AWQ 4bit`
- 本地保存目录：`./models/Qwen3.5-4B-AWQ-4bit`

下载命令：

```bash
hf download cyankiwiv/Qwen3.5-4B-AWQ-4bit --local-dir ./models/Qwen3.5-4B-AWQ-4bit
```

说明：

- 你本次实际使用的是 `hf download`。
- 命令中的参数应写为 `--local-dir`，不能拆成 `--local- dir`。
- 下载完成后，模型文件会保存在 `models/Qwen3.5-4B-AWQ-4bit` 目录下。

## 4. Python 虚拟环境

当前项目中已存在两个虚拟环境目录：

- `.venv`
- `.venv312`

其中本次新增并建议优先使用的是 `.venv312`，用于 Python 3.12 环境。

创建命令：

```bash
python3.12 -m venv .venv312
```

激活命令：

```bash
source .venv312/bin/activate
```

确认当前 Python 版本：

```bash
python --version
```

退出虚拟环境：

```bash
deactivate
```

## 5. 补充说明

- 当前仓库中同时保留 `Qwen3.5-4B`、`Qwen3.5-4B-AWQ` 和 `Qwen3.5-4B-AWQ-4bit` 三个模型目录。
- `HF_ENDPOINT` 用于将 Hugging Face 下载源切换到 `hf-mirror.com`。
- `hf download` 会把 AWQ 模型权重、配置文件、分词器文件等下载到对应的本地目录。
- `hf download cyankiwiv/Qwen3.5-4B-AWQ-4bit --local-dir ./models/Qwen3.5-4B-AWQ-4bit` 会把新的 4bit 量化模型下载到对应目录。
- 后续如果要基于 Python 3.12 运行脚本，建议先激活 `.venv312`。
- 如果继续新增模型、切换量化版本或修改本地保存路径，需要同步更新本文档。

## 6. 当前本地目录核对

已确认以下三个本地模型目录存在：

- `models/Qwen3.5-4B`
- `models/Qwen3.5-4B-AWQ`
- `models/Qwen3.5-4B-AWQ-4bit`

已确认以下虚拟环境目录存在：

- `.venv`
- `.venv312`

## 7. 计算分析脚本运行方式

先在 Windows 终端中进入 WSL：

```bash
wsl -d Ubuntu-Intern
```

进入 WSL 后，再切换到项目目录：

```bash
cd ~/projects/qwen-deploy
```

如需使用 Python 3.12 虚拟环境，先执行：

```bash
source .venv312/bin/activate
```

基础模型：

```bash
python3 scripts/analyze_qwen_compute.py
```

AWQ 模型：

```bash
python3 scripts/analyze_qwen_compute.py --model-variant awq
```

如果当前激活的是项目自己的虚拟环境，也可以使用：

```bash
python scripts/analyze_qwen_compute.py
```

对应默认输出文件：

- 基础模型：`results/qwen_compute_analysis.xlsx`
- AWQ 模型：`results/qwen_compute_analysis_awq.xlsx`

如果想自己指定输出文件名：

```bash
python3 scripts/analyze_qwen_compute.py --model-variant awq --output results/my_awq.xlsx
```