# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Persistent Project Memory: Current Best Baseline

As of 2026-06-29, the current best A-board starting package is:

- `online_submissions/2026-06-29/submit_01_best_start/prediction_2026-06-29_submit01_best_start.zip`

The authoritative baseline description is in `CURRENT_BASELINE.md`.

Current best A1:

- File: `submission/A1.csv`
- Method: graph node classification with sparse attributes, graph label features, SGC-style propagated features, and XGBoost + LightGBM + Label Propagation probability fusion.
- Best recorded internal validation accuracy: `0.7708228167592125`.
- Fusion: `xgb_weight=0.16`, `lgbm_weight=0.06`, `label_propagation_weight=0.78`, seeds `[2026, 7, 19]`.

Current best A2:

- File: `submission/A2.csv`, same as `submission/A2_v15.csv`.
- MD5: `beb2b23a389f928bf4412ab4e5ac39ac`.
- Remote source script: `/home/huangyk/AFAC2026/scripts/submit_v15.py`.
- Method: production statistical/rule ranker + cold-start LR/XGB + sequence XGB + cold-start distillation student + GRU4Rec for history users + bucket-adaptive rank fusion.
- Remote `prediction_v15.zip` is not usable because zipping failed after A2 generation due to missing remote `submission/A1.csv`; use the local archived package instead.

## Persistent Project Memory: 2026-06-29 / 2026-06-30 Candidate Status

Online confirmed best A1 baseline remains:

- `submit_01_best_start`, A1 online score appears to be `0.7612`.
- This is not the final total score: `赛题与数据.txt` defines final score as
  `0.5 * Score_cls + 0.5 * Score_ndcg`, and submit01 uses A2 v15/current with
  recorded A2 online reference `0.4947`.
- Inferred submit01 final score under A2=`0.4947`: `0.62795`.

Do not promote:

- `submit_02_a1_noleak_gat_a2_v15`, online score `0.7601`.
- A2 was byte-identical to v15/current; regression came from A1.
- Root cause assessment: single-split no-leak GAT improvement did not
  generalize, and full-data test pseudo-label GAT added risk.

A1 no-GAT reweighted candidate:

- Remote output:
  `/home/huangyk/AFAC2026/submission/A1_reweighted_xgb_lgb_lp_alpha098.csv`
- MD5: `62ab1a9c14354d58dcbce58a19a2f407`
- Method: XGBoost + LightGBM + Label Propagation, no GAT.
- Config: `alpha=0.98`, `xgb=0.34`, `lgb=0.08`, `lp=0.50`.
- 5 split CV: mean delta `+0.006360424028268552`, wins `5/5`,
  delta std `0.003164548817497684`.
- Online submit03 A1 score reported on 2026-06-30: `0.7532`.
- Decision: do not promote. The robust-CV improvement did not transfer online.

A1 aggressive candidate:

- no-leak GAT + XGB/LGB/LP completed 5 split CV:
  - mean baseline fixed: `0.7463907117617364`
  - mean no-leak GAT fixed: `0.7582029278142353`
  - mean delta: `+0.01181221605249876`
  - delta std: `0.0055251482251436656`
  - wins: `5/5`
- Per split deltas:
  - seed `2026`: `+0.010600706713780994`
  - seed `7`: `+0.010095911155981852`
  - seed `19`: `+0.005047955577990981`
  - seed `42`: `+0.020191822311963592`
  - seed `123`: `+0.013124684502776374`
- This is the strongest A1 robust-CV candidate so far, but package only after
  building a safer full-data generation script matching the CV setup.
- Online submit04 result reported on 2026-06-30:
  - A1: `0.7554`
  - A2: `0.5003`
- Decision after submit04:
  - Do not promote A1 no-leak GAT cv180 despite 5 split CV.
  - Do not promote A1 no-GAT reweighted XGB/LGB/LP either; submit03 online A1
    was `0.7532`.
  - The online A1 drop means the GAT pseudo-label/full-data route is still
    validation-mismatched.
  - Use the original submit01 A1 baseline until a new validation protocol
    explains the submit03/submit04 failures.

A2 current online-effective route:

- Validation fusion best NDCG `0.5071491391697038` vs v15 rerun
  `0.5030803113387331`, delta `+0.004068827830970734`.
- Weights: `v15=0.8`, `base=0.2`, `student=8.0`, `gru=0.1`,
  `two_stage=0.8`.
- Full-data generation script:
  `/home/huangyk/AFAC2026/scripts/submit_v20_fusion.py`
- Target output:
  `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- Output MD5: `f0a02d7fce490679543ee5fe3a18c86f`.
- Online submit04 A2 score reported on 2026-06-30: `0.5003`.
- Decision: promote A2 v20 fusion as the current best A2 route for future
  packages unless a later online result disproves it.

Current strongest offline package candidate:

- `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/prediction_2026-06-29_submit04_a1_gat_cv180_a2_v20_fusion.zip`
- Package MD5: `79671ec9925ff103aeafa9088a62e30c`
- Local validation passed.
- A1: `/home/huangyk/AFAC2026/submission/A1_noleak_gat_cv180_alpha098.csv`
  - MD5: `3bcd59648b80b5ef494f72edeb95786f`
  - no-leak GAT + XGB/LGB/LP, `alpha=0.98`, `xgb=0.34`,
    `lgb=0.08`, `lp=0.50`, `gat=0.08`, `gat_epochs=180`.
- A2: `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
  - MD5: `f0a02d7fce490679543ee5fe3a18c86f`
  - focused fusion weights: `v15=0.8`, `base=0.2`, `student=8.0`,
    `gru=0.1`, `two_stage=0.8`.
- Online submit04 split score:
  - A1: `0.7554`
  - A2: `0.5003`
- A1 online confirmed best is still submit01 (`0.7612`) until a package
  combines a safer A1 with A2 v20 fusion and beats the split / final score.

A1 validation rebuild:

- New script: `scripts/a1_online_aligned_eval.py`
- Remote script: `/home/huangyk/AFAC2026/scripts/a1_online_aligned_eval.py`
- Purpose: use submit01 A1=`0.7612`, submit03 A1=`0.7532`, and submit04
  A1=`0.7554` as online anchors, then test random plus graph/test-neighborhood
  stress splits.
- Remote run started:
  - PID: `1090977`
  - Log: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_20260630.log`
  - JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_20260630.json`
- Do not promote future A1 candidates from random CV alone.
- GPU7 stress validation completed:
  - JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_gpu7_20260630.json`
  - Random splits all failed to match online direction: they incorrectly
    favored submit03 reweighted over submit01 baseline.
  - Online-aligned stress splits:
    - `degree_high`: delta `-0.03585858585858581`
    - `degree_low`: delta `-0.04898989898989897`
    - `test_edge_high`: delta `-0.0015151515151515804`
  - Non-aligned stress splits:
    - `test_edge_low`: delta `+0.01565656565656559`
    - `feature_sim_to_test_high`: delta `+0.006565656565656552`
  - Current A1 promotion gate should center on `degree_high`, `degree_low`,
    and `test_edge_high`, not random CV.

A1 active enhancement:

- Core promotion gate is `degree_high`, `degree_low`, `test_edge_high`.
- LP-heavy conservative core-gate search completed:
  - JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_search_gpu7_20260630.json`
  - Best passing config: `alpha=0.90, xgb=0.04, lgb=0.02, lp=0.94`
  - mean core-gate delta: `+0.0148148148148148`
  - min core-gate delta: `+0.0010101010101010166`
  - wins: `3/3`
  - deltas: `degree_high +0.028282828282828243`,
    `degree_low +0.015151515151515138`,
    `test_edge_high +0.0010101010101010166`
- Correct & Smooth core-gate search completed:
  - JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_cs_search_gpu7_20260630.json`
  - Best candidate: `correct_smooth_a0.9_i100`
  - mean core-gate delta: `+0.009764309764309734`
  - min core-gate delta: `-0.005555555555555647`
  - wins: `2/3`
  - Status: rejected by core gate because `test_edge_high` is negative.

A2 enhancement:

- A2 v20 fusion has online A2 `0.5003`, better than v15/current reference
  `0.4947`; this route is confirmed useful online.
- A2 v21 bucket/global fusion search completed:
  - JSON: `/home/huangyk/AFAC2026/logs/a2_parallel/fusion_search_v21_bucket_20260630.json`
  - Best validation: `0.5088177135441782`
  - Same-run v15 validation: `0.5042230329388289`
  - Delta vs v15: `+0.004594680605349288`
- Next A2 step is to generate a full-data `A2_v21_bucket_fusion.csv`
  candidate.
- Current A2 v21 full-data generation:
  - Python PID: `2813721`
  - GPU: `CUDA_VISIBLE_DEVICES=7`
  - Log: `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v21_bucket_fusion_gpu7_20260630.log`
  - Target: `/home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv`
  - CPU attempt failed because XGBoost still tried CUDA device access.
  - Status: completed.
  - Output rows: `10001` including header.
  - Output size: `889K`.

Latest packaged submission candidate:

- Version: `submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- Local directory:
  `online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- Remote directory:
  `/home/huangyk/AFAC2026/online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- Upload zip:
  `prediction_2026-06-30_submit05_a1_lpheavy_coregate_a2_v21_bucket.zip`
- Package MD5: `d6df17c16676b20972f2f7d4186266de`
- A1 MD5: `e1d87af799cc51f32f30db19be204817`
- A2 MD5: `a1fe68595438ca07786b51f5c1055de3`
- Local format validation: passed.
- Online result reported by user:
  - A1: `0.7430`
  - A2: `0.5003`
- Decision:
  - A1 rejected. The LP-heavy core-gate candidate failed badly versus
    submit01 A1 `0.7612`, so the current A1 core gate is not aligned enough.
  - A2 neutral. v21 bucket fusion matched v20 online A2 `0.5003` but did not
    improve it.
  - Do not promote submit05 as the new baseline.

Current online anchors after submit05:

- Best A1 remains submit01 A1 `0.7612`.
- Effective A2 remains v20/v21 family with online A2 `0.5003`; v21 does not
  supersede v20 because it only tied online.
- Failed A1 calibration set:
  - submit03 reweighted A1 `0.7532`
  - submit04 GAT cv180 A1 `0.7554`
  - submit05 LP-heavy coregate A1 `0.7430`

A2 v22 co-vis short-history candidate:

- Motivation: v21 bucket fusion tied v20 online at A2 `0.5003`; simple bucket
  weight tuning likely overfit one split.
- New source follows OTTO/H&M-style co-visitation/session-kNN recall.
- Validation script:
  `scripts/a2_covis_multiseed_stability.py`
- Full-data script:
  `scripts/a2_submit_v22_covis_short.py`
- Five-seed short-history validation:
  - mean delta vs base proxy: `+0.0033240672908027903`
  - wins: `5/5`
  - `len1`: `+0.0032932993388712474`
  - `len2_3`: `+0.006795778787596407`
  - `empty`: `0.0`
  - `len4p`: `0.0`
- Full-data output:
  `/home/huangyk/AFAC2026/submission/A2_v22_covis_short_w010_top3.csv`
- Local copy:
  `submission/A2_v22_covis_short_w010_top3.csv`
- Config: start from v20 output, protect top3, apply co-vis weight `0.1`
  only to `len1` and `len2_3`.
- MD5: `9b41862a10bdab0815f25e6c681a9881`
- Format validation: passed.

A2 parallel next work:

- v23 empty-history segmented calibration:
  - Agent id: `019f1795-b2da-7852-ba83-8bd67ce0373c`
  - Goal: improve empty users only; keep non-empty unchanged.
- v24 candidate-pool reranker:
  - Agent id: `019f1796-8ec9-74a1-a420-5bddc4afabbe`
  - Goal: candidate union + LGBM/XGB reranking, mainly len1/len2_3.
- Server is strong enough for parallel A2 work, but do not stop or modify the
  current A1 GPU7 process.

A2 v23/v24 completed status:

- v23 empty-history segmented calibration did run on the server:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_calibration_gpu3_20260630.json`
  - mean empty delta: `+0.005307338939033323`
  - wins: `2/5`
  - std: `0.021386587452883844`
  - changed rate: `0.9944944231546758`
  - decision: not safe as-is; continue only as conservative v23b with lower
    churn and stable segment rules.
- v24 candidate-pool reranker completed:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_candidate_reranker_v24_20260630.json`
  - model used: `sklearn_hgb_classifier` because LightGBM/XGBoost were not
    available in that run.
  - mean delta vs base: `-0.010107486574512691`
  - wins: `0/5`
  - decision: reject current v24. Co-vis source is still positive, but the
    learned reranker hurt len1/len2_3.

Route summary workbook:

- Root file:
  `AFAC2026_路线汇总.xlsx`
- Sheet `路线汇总` contains columns:
  `任务`, `版本`, `技术路线名`, `具体的技术实现`,
  `并行线下评估结果`, `天池线上评估结果`, `状态`, `文件或日志`, `备注`.

## Project Overview

AFAC2026 天池挑战赛 Line2 提交工程。包含两个独立任务：
1. **产品分类** (A1) — 图节点分类任务，在 `A1.npz` 上运行
2. **产品推荐** (A2) — 基于用户历史序列和特征的 Top-10 推荐

## Commands

```bash
# 一键运行完整 pipeline（分类 + 推荐 + 打包）
python scripts/run_all.py

# 本地校验提交格式
python scripts/validate_submission.py

# B 榜适配
python scripts/run_all.py --classification-npz path/to/B1.npz --classification-sample path/to/B分类/sample_submission.csv --recommendation-dir path/to/B推荐 --prefix B

# 打包代码材料
python scripts/package_code.py
```

## Architecture

### Source Layout

- `src/afac2026/agent.py` — `run_all()` 入口：顺序执行分类和推荐，生成 `prediction.zip`
- `src/afac2026/classification.py` — 产品分类 pipeline
- `src/afac2026/recommendation.py` — 产品推荐 pipeline
- `scripts/run_all.py` — CLI entrypoint，解析参数后调用 `agent.run_all()`
- `scripts/validate_submission.py` — 本地格式校验（列名、行数、id 顺序、值范围）
- `scripts/package_code.py` — 打包可复现代码材料

### Classification Pipeline (`classification.py`)

使用 **自动实验控制** 流程，在内部验证集上依次尝试多个模型，选择验证准确率最高的进行最终推理：

1. **Logistic Regression** — 稀疏节点属性 + 一跳训练标签分布特征，搜索 C ∈ [0.25, 0.6, 1.2, 2.5]
2. **图标签传播** — α ∈ [0.75, 0.85]，80 次迭代
3. **XGBoost + 标签传播集成** — 3-seed 多分类 XGBoost + 高 α 传播分数加权融合，搜索集成权重 ∈ [0.1, 0.12, 0.14, 0.16, 0.18]

输入数据 (`A1.npz`)：CSR 邻接矩阵、CSR 特征矩阵、标签、训练/测试节点索引。

### Recommendation Pipeline (`recommendation.py`)

轻量序列排序器，组合多种统计信号给每个候选 item 打分，取 Top-10：

- **last_to_target**: 最后一次交互 item → 目标 item 的转移计数
- **seq_to_target**: 去重序列中 item 到目标 item 的位置加权共现
- **signature_to_target**: 最后 N 个 item 序列模式 → 目标 item
- **count_to_target**: 历史点击计数信号
- **item_feature**: 匿名类别特征相似度
- **user_* signals**: 用户特征分组统计
- **popularity**: 全局热门度兜底
- **item_diffusion**: 基于稀疏共现矩阵的图扩散信号

额外冷启动策略：
- **Cold-start LR**: 基于用户特征的 Logistic Regression 分类器
- **Cold-start XGBoost**: 基于用户特征 + UID 数值特征的 XGBoost 分类器
- **Sequence XGBoost**: 基于历史序列上下文特征的 XGBoost 分类器

内部验证使用两种策略：随机截断验证和稀疏历史验证，选择稀疏验证 NDCG@10 更高的配置。

### Data

- `data/A分类/A1.npz` — 分类任务数据（CSR 格式的图结构）
- `data/A分类/sample_submission.csv` — 分类输出模板
- `data/A推荐/` — 推荐任务数据（train.csv, test.csv, user.csv, item.csv）

### Outputs

- `submission/A1.csv` — 分类预测（test_idx, label）
- `submission/A2.csv` — 推荐预测（uid, prediction，逗号分隔的 Top-10 item ID）
- `submission/prediction.zip` — 平台提交包（内含 A1.csv + A2.csv）
- `logs/trajectory_A1.json` — 分类实验轨迹日志
- `logs/trajectory_A2.json` — 推荐实验轨迹日志

### Experiment Scripts

`scripts/` 目录下包含大量探索性实验脚本（命名前缀为 `experiment_`），用于离线调参和模型验证。核心提交 pipeline 仅依赖 `src/afac2026/` 下的模块。

### Dependencies

numpy, pandas, scipy, scikit-learn, xgboost
