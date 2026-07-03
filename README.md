# AFAC2026 Line2 Submission Project

本目录整理为天池 AFAC2026 挑战组 A 榜可复现工程。

## 目录布局

- `data/`: 已解压的 A 榜数据。
  - `data/A分类/A1.npz`: 产品分类任务数据。
  - `data/A推荐/`: 产品推荐任务数据。
- `src/afac2026/`: 训练、推理和自动实验控制代码。
- `scripts/run_all.py`: 一键生成 `A1.csv`、`A2.csv` 和 `prediction.zip`。
- `scripts/validate_submission.py`: 本地提交格式校验。
- `config/agent_config.json`: 当前 agent 搜索空间和评价指标配置。
- `logs/`: 自动实验过程日志。
- `submission/`: 平台提交文件输出目录。

## 一键运行

```bash
python scripts/run_all.py
python scripts/validate_submission.py
```

成功后生成：

- `submission/A1.csv`
- `submission/A2.csv`
- `submission/prediction.zip`
- `logs/trajectory_A1.json`
- `logs/trajectory_A2.json`

A 榜线上提交只需要上传 `submission/prediction.zip`。压缩包内仅包含 `A1.csv` 和 `A2.csv`。

## 方法说明

分类任务采用自动实验控制流程，在内部验证集上顺序比较：

1. 稀疏节点属性 + 一跳训练标签分布特征的 Logistic Regression。
2. 图标签传播。

推荐任务采用轻量序列排序器，组合以下信号：

1. 最后一次交互 item 到目标 item 的转移统计。
2. 最近去重序列 item 到目标 item 的共现统计。
3. 历史点击计数信号。
4. item 匿名类别特征相似度。
5. 全局目标 item 热门度兜底。

整个流程不使用外部服务，不硬编码测试答案，不并行运行多个实验进程。

## B 榜适配

B 榜数据到位后，保持同样目录结构，并传入对应路径：

```bash
python scripts/run_all.py \
  --classification-npz path/to/B1.npz \
  --classification-sample path/to/B分类/sample_submission.csv \
  --recommendation-dir path/to/B推荐 \
  --prefix B
```

B 榜会生成 `B1.csv`、`B2.csv`、`logs/trajectory_B1.json` 和 `logs/trajectory_B2.json`。如平台仍要求预测压缩包内文件名为任务编号，请以当期官方说明为准。

