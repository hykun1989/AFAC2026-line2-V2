# 材料整理

## 原始资料

| 文件 | 用途 | 状态 |
| --- | --- | --- |
| `赛题与数据.txt` | 赛题规则、数据字段、提交格式、评分方式 | 已按 UTF-8 读取并整理到工程说明 |
| `AFAC2026-QA.docx` | FAQ：组队、赛程、资源限制、baseline 常见问题 | 已检查，无额外 A 榜提交包格式变化 |
| `A分类.zip` | A 榜产品分类任务数据 | 已解压到 `data/A分类/` |
| `A推荐.zip` | A 榜产品推荐任务数据 | 已解压到 `data/A推荐/` |
| `赛事介绍.txt` | 赛事介绍 | 当前为空文件 |

## 解压后数据

### 产品分类

路径：`data/A分类/`

- `A1.npz`: 分类任务主数据，包含 CSR 邻接矩阵、CSR 特征矩阵、标签、训练节点和测试节点。
- `sample_submission.csv`: `A1.csv` 输出模板，要求保留 `test_idx` 顺序。
- `README.md`: 官方字段说明。

### 产品推荐

路径：`data/A推荐/`

- `train.csv`: 训练用户、目标 item、历史序列。
- `test.csv`: 测试用户和历史序列，隐藏目标 item。
- `user.csv`: 匿名用户特征。
- `item.csv`: 匿名 item 特征和候选 item 集。
- `sample_submission.csv`: `A2.csv` 输出模板。
- `metadata.json`: 文件字段和行数元信息。
- `README.md`: 官方字段说明。

## 已构建工程

| 路径 | 说明 |
| --- | --- |
| `src/afac2026/classification.py` | 分类训练、验证、推理 |
| `src/afac2026/recommendation.py` | 推荐训练、验证、推理 |
| `src/afac2026/agent.py` | 顺序实验控制和提交包生成 |
| `scripts/run_all.py` | 一键运行 A/B 任务 |
| `scripts/validate_submission.py` | 本地格式校验 |
| `scripts/package_code.py` | 复审代码材料打包 |
| `config/agent_config.json` | 实验配置说明 |
| `README.md` | 运行说明 |
| `requirements.txt` | Python 依赖 |

## 当前生成结果

- `submission/A1.csv`
- `submission/A2.csv`
- `submission/prediction.zip`
- `logs/trajectory_A1.json`
- `logs/trajectory_A2.json`

本地校验命令：

```bash
python scripts/validate_submission.py
```

