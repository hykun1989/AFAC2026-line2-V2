# Baseline入门教程 | AFAC挑战组赛题三：稀疏反馈下的自动化实验挑战

> 原创 · 王茂霖 · AFAC2026 · 2026年6月16日 21:59 · 浙江

为了让每位选手都能轻松开启参赛之旅，大赛合作方精心准备了Baseline教程，供选手学习参考。希望选手们在充分理解Baseline思路的基础上，能够**独立进行代码优化、算法改进**及功能拓展，探索更优解决方法，提交更具竞争力的方案。

本文为**AFAC2026挑战组赛题三：稀疏反馈下的自动化实验挑战【Baseline教程】**，核心目标是帮助大家——**理解赛题、跑通Baseline**。

挑战组赛题三报名链接：

https://tianchi.aliyun.com/competition/entrance/532487

---

## 跑通 baseline

---

## 1. 环境安装

### 1.1 系统要求

| 项目 | 推荐配置 | 最低配置 |
|------|----------|----------|
| 操作系统 | Windows 10/11 / Linux / macOS | Windows 10 |
| Python 版本 | 3.10 ~ 3.12 | 3.9 |
| CPU | 8 核以上 | 4 核 |
| 内存 | 16GB 以上 | 8GB |
| 硬盘空间 | 10GB 可用空间 | 2GB |
| GPU（可选） | NVIDIA GTX 1060 以上 | 无（CPU 也可跑） |

### 1.2 安装 Python 环境

#### 步骤 1：安装 Python

访问 [Python 官网](https://www.python.org/downloads/) 下载 Python 3.12 或 3.1X，安装时务必勾选 "Add Python to PATH"。

验证安装：

```bash
python --version
# 应输出 Python 3.10.x 或更高
```

#### 步骤 2：创建虚拟环境（强烈推荐）

```bash
# 进入项目根目录
cd Agent_v2
# 创建虚拟环境
python -m venv .venv
# Windows 激活
.venv\Scripts\activate
# Linux/macOS 激活
source .venv/bin/activate
```

### 1.3 安装依赖包

项目已提供 requirements.txt，包含所有必要依赖：

```bash
# 进入 framework 目录
cd framework
# 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

requirements.txt 内容说明：

```
torch>=2.0.0        # PyTorch 深度学习框架
numpy>=1.24.0       # 数值计算
scipy>=1.10.0       # 稀疏矩阵处理
pandas>=2.0.0       # 数据分析
pyyaml>=6.0         # YAML 配置解析
requests>=2.28.0    # HTTP 请求（LLM API）
```

如果遇到 PyTorch 安装问题，建议去 PyTorch 官网根据系统选择对应命令：

```bash
# CPU 版本（Windows）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/...
# CUDA 11.8 版本（NVIDIA GPU）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/...
```

### 1.4 验证环境

安装完成后，运行以下命令验证：

```bash
cd framework
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import numpy, scipy, pandas, yaml; print('All packages OK')"
```

如果都输出正常，说明环境安装成功。

---

## 2. 数据准备

### 2.1 从竞赛官网下载数据

- 登录竞赛平台（赛事官方页：https://tianchi.aliyun.com/competition/entrance/532487/information）
- 进入"赛题与数据"栏目
- 下载数据包，会得到两个压缩文件

### 2.2 解压并放置到正确路径

将下载的数据解压到 `framework/data/` 目录下，最终结构应如下：

```
Agent_v2/
└── framework/
    ├── agent/
    ├── code/
    ├── data/
    │   ├── cls_data/              # 分类任务数据目录
    │   │   ├── A1.npz             # 图数据（核心文件）
    │   │   ├── README.md          # 数据说明
    │   │   └── sample_submission.csv  # 提交样例
    │   └── rec_data/              # 推荐任务数据目录
    │       ├── train.csv          # 训练集
    │       ├── test.csv           # 测试集
    │       ├── user.csv           # 用户特征
    │       ├── item.csv           # 物品特征
    │       ├── sample_submission.csv
    │       ├── metadata.json
    │       └── README.md
    ├── main.py
    └── config.yaml
```

---

## 3. 配置 LLM（可选但强烈建议）

Baseline 使用 LLM 进行策略决策。如果不配置 LLM，Agent 仍可运行，但 Diagnosis/Design 阶段会返回空结果，实验优化能力将大幅下降。

### 3.1 获取 API Key

本 Baseline 仅支持 qwen 系列模型，推荐使用：

- 阿里云百炼 [DashScope](https://dashscope.aliyun.com/)：`qwen-turbo` / `qwen-plus` / `qwen-max`
- 其他兼容服务商

获取到 API Key 和 Base URL 后，选择以下任一方式配置：

**方式 1：环境变量（推荐）**

```bash
# Windows CMD
set LLM_API_KEY=your-api-key-here
set LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# Windows PowerShell
$env:LLM_API_KEY="your-api-key-here"
$env:LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
# Linux/macOS
export LLM_API_KEY=your-api-key-here
export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

**方式 2：修改 config.yaml**

```yaml
llm:
  model: "qwen-turbo"
  api_key: "your-api-key-here"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  temperature: 0.7
  max_tokens: 4096
  timeout: 120
```

**方式 3：命令行参数**

```bash
python main.py --llm_api_key your-api-key --llm_base_url https://... --llm_model ...
```

### 3.2 验证 LLM 连接

```bash
cd framework
python -c "
from agent import LLMClient
llm = LLMClient()
result = llm.chat('You are a helpful assistant.', 'Hello, say OK')
print('Response:', result)
"
```

如果输出包含 "OK"，说明 LLM 配置成功。

---

## 4. 运行Baseline

### 4.1 最简单的运行方式

```bash
cd framework
python main.py --task 1 --task 2 --budget 2 --output_dir ./output --device cpu
```

**参数说明：**

| 参数 | 含义 | 示例 |
|------|------|------|
| `--task` | 要运行的任务，可指定多个 | `--task 1 --task 2` |
| `--budget` | 每个任务的最大实验轮数 | `--budget 2` |
| `--output_dir` | 输出目录 | `--output_dir ./output` |
| `--device` | 计算设备（cpu/cuda/auto） | `--device cpu` |

### 4.2 不同场景的运行命令

**场景 1：CPU 快速测试（推荐第一次运行）**

```bash
python main.py --task 1 --budget 1 --output_dir ./output --device cpu
```

只跑 Task 1 的 1 轮实验，约 3~5 分钟，用于验证环境。

**场景 2：GPU 加速完整运行**

```bash
python main.py --task 1 --task 2 --budget 3 --output_dir ./output --device cuda
```

**场景 3：使用配置文件**

```bash
python main.py --config config.yaml
```

**场景 4：断点续跑**

```bash
python main.py --resume ./output/task1/research_memory.json
```

### 4.3 预期输出

运行成功后，终端会输出类似：

```
============================================================
  自主科研Agent系统 - 自动化实验控制
============================================================
[配置摘要]
  任务: [1, 2]
  预算: 2 轮/任务
  时间限制: 3600 秒
  设备: cpu
  随机种子: 42
  输出目录: ./output
  LLM模型: qwen-turbo
[Orchestrator] 开始任务 1
[Orchestrator] 任务 1 输出目录: ./output/task1
[Phase 1] Literature Analysis for Task 1 (classification)
[Phase 4] Experiment #1 for Task 1 (classification)
  [EXPERIMENT] 训练完成, val_acc=0.6145, 耗时 160.7s
  [EXPERIMENT] 推理完成: ./output/task1/A1.csv
...
[Finalize] 打包任务 1
  复制最佳结果: ./output/task1/A1.csv -> ./output/submission/A1.csv
```

### 4.4 输出目录结构

```
framework/output/
├── task1/                         # Task 1 专属输出
│   ├── best_model.pt              # 最佳模型
│   ├── final_model.pt             # 最终模型
│   ├── metrics.json               # 训练指标历史
│   ├── A1.csv                     # 分类预测结果
│   ├── logs/                      # 训练日志
│   └── task1/                     # 阶段报告
│       ├── literature_summary.json
│       ├── diagnosis_report.json
│       ├── design_notes.json
│       └── experiment_1_report.json
├── task2/                         # Task 2 专属输出
│   ├── best_model.pt
│   ├── metrics.json
│   ├── A2.csv                     # 推荐预测结果
│   ├── logs/
│   └── task2/
│       ├── literature_summary.json
│       ├── diagnosis_report.json
│       ├── design_notes.json
│       └── experiment_1_report.json
└── submission/                    # 最终提交目录
    ├── A1.csv
    ├── A2.csv
    ├── trajectory.json            # 完整实验轨迹（B榜需要）
    ├── trajectory_task1.json
    └── trajectory_task2.json
```

---

## 5. 生成并验证提交文件

### 5.1 自动打包

如果 Agent 正常完成，会自动生成 `output/prediction.zip`。如果没有，可手动打包：

```bash
cd framework
python -c "
import zipfile
import os
with zipfile.ZipFile('output/prediction.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    zf.write('output/submission/A1.csv', 'A1.csv')
    zf.write('output/submission/A2.csv', 'A2.csv')
print('prediction.zip created:', os.path.getsize('output/prediction.zip'), 'bytes')
"
```

### 5.2 验证提交格式

**A1.csv 验证：**

```bash
python -c "
import pandas as pd
df = pd.read_csv('output/submission/A1.csv')
print('行数:', len(df))          # 应为 2751（A榜）
print('列名:', list(df.columns)) # 应为 ['test_idx', 'label']
print('前3行:')
print(df.head(3))
print('label 范围:', df['label'].min(), '~', df['label'].max())  # A榜 0~9
"
```

**A2.csv 验证：**

```bash
python -c "
import pandas as pd
df = pd.read_csv('output/submission/A2.csv')
print('行数:', len(df))          # 应为 10000
print('列名:', list(df.columns)) # 应为 ['uid', 'prediction']
# 检查每行是否恰好 10 个 item
pred_counts = df['prediction'].str.split(',').str.len()
print('推荐数量分布:', pred_counts.value_counts().to_dict())
print('前3行:')
print(df.head(3))
"
```

### 5.3 提交到竞赛平台

将 `output/prediction.zip` 上传到竞赛平台的提交入口即可。

---

## 6. 常见问题排查

### Q1: 提示 "No module named 'torch'"

**原因：** PyTorch 未安装或安装到了错误环境。

**解决：**

```bash
# 确认在虚拟环境中
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Linux/macOS
# 重新安装依赖
pip install torch numpy scipy pandas pyyaml requests
```

### Q2: 提示 "数据文件不存在"

**原因：** 数据未放到正确路径。

**解决：**

```bash
# Windows 检查
dir framework\data\cls_data\A1.npz
dir framework\data\rec_data\train.csv
# 如果不存在，请从官网下载并解压到 framework/data/ 下
```

### Q3: Task 2 训练超时

**原因：** CPU 上跑 30 epochs 推荐任务耗时过长。

**解决：** 修改 `config.yaml` 或 `main.py` 中 Task 2 的 epochs：

```yaml
task2:
  epochs: 10    # 从 30 改为 10
```

或在 `main.py` 的默认配置中修改：

```python
config.tasks[task_key] = TaskConfig(
    ...
    epochs=10,  # 降低 epochs
)
```

### Q4: LLM 调用失败，Agent 还能跑吗？

**可以。** 如果不配置 LLM，Diagnosis/Design 阶段会返回空策略，但 Experiment 阶段仍会运行默认配置。这样效果会差一些，但提交文件仍能生成。

### Q5: A2.csv 中 prediction 列带引号

某些 pandas 版本默认会给字符串加引号。如果竞赛要求不带引号，可这样修复：

```python
df['prediction'] = df['prediction'].str.replace('"', '', regex=False)
df.to_csv('A2.csv', index=False, quoting=csv.QUOTE_NONE, escapechar='\\')
```

### Q6: 想只用训练好的模型做推理

```bash
# Task 1 推理
python code/infer.py --task task1 --data_path data/cls_data/A1.npz --checkpoint ...
# Task 2 推理
python code/infer.py --task task2 --data_path data/rec_data --checkpoint output/...
```

---

## AFAC交流群，你的大咖朋友圈

欢迎学生、开发者、OPC 一人团队、初创团队等热爱技术的人，添加"**AFAC大赛小助手**"，并加入AFAC大赛选手交流群，你可以第一时间获取最新活动资讯，与专家在线互动答疑，突破备赛瓶颈。群里会提供赛题baseline，为你保驾护航，助你乘风破浪！

> 扫码添加AFAC大赛小助手：AFAC2026，即可加入微信选手交流群
> 扫码加入钉钉选手交流群
> 扫码加入钉钉赛题三答疑群（钉钉群号：178415011790）

---

AFAC金融智能创新大赛由中国计算机学会、北京大学、新加坡南洋理工大学、蚂蚁集团、NVIDIA等近30家组织和机构联合发起。自2023年首届举办以来，AFAC大赛已成长为全国乃至全球顶尖的金融智能赛事，累计吸引超1.5万支队伍、近5万名选手同台竞技，覆盖600余所高校、400余家企业，其中"00后"创业者已登上主舞台，展现出中国AI新生代的蓬勃力量。
