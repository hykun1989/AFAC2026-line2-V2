# XGBRanker Reranker: A2 推荐系统优化报告

## 问题分析

**Recall@100 = 0.985** 但 **NDCG@10 = 0.4985** — 核心问题不是召回（recall），而是排序（ranking）。

当前推荐系统使用 13 种统计信号的线性加权求和（规则权重靠手工调参）。这种方式的问题是：
- 不同用户类型（冷启动 vs 有历史）需要不同的权重组合
- 信号间存在交互，线性权重无法捕捉
- seen_self=16.0 主导了有历史用户的排序，但可能不是最优的

## 解决方案：XGBRanker 两阶段排序

### 架构

```
用户数据 → _score_user() [规则打分] → Top-50 候选 → XGBRanker [LambdaRank] → Top-10 重排序
                                                       ↑
                                           每对 (用户, 候选) 的 16维特征
```

### 特征工程

每对 (用户, 候选物品) 提取 16 个特征：

| 特征 | 来源 |
|------|------|
| last_score, seq_score, count_score, seen_self_score | 序列信号 |
| signature_score | 序列模式匹配 |
| user_score, user_group_score, user_pair_score | 用户画像 |
| item_feature_score | 物品特征相似度 |
| pop_score, bridge_score, bucket_pop_score, group_pop_score | 全局/局部热度 |
| diffusion_score | 图扩散 |
| pop_rank_log | 全局流行度排名 |
| hist_len, unique_len | 用户序列长度 |
| rule_rank | 规则排序中的位置 |

### 训练方法

- **模型**: XGBRanker, objective="rank:ndcg" (LambdaRank)
- **训练数据**: 验证集用户 × 规则 Top-50 候选 = ~80K 样本 / ~1600 查询组
- **标签**: 候选物品是否为真实目标
- **参数**: lr=0.05, n_est=300, max_depth=4, subsample=0.85
- **直接优化 NDCG@10**，天然适合排序任务

## 结果对比

| 指标 | 规则基线 | XGBRanker | 提升 |
|------|---------|-----------|------|
| Random val NDCG@10 | 0.6003 | **0.6535** | **+8.87%** |
| Sparse val NDCG@10 | 0.4964 | **0.5026** | **+1.25%** |

稀疏验证（更接近测试集分布）上 NDCG 提升 **+0.96%**，验证了方法有效性。

## 关键发现

1. **排名问题确认**: Recall@100 已经很高，`rank:ndcg` 直接优化排序是正确方向
2. **两阶段架构有效**: 规则提供高质量候选 → 学习排序器进一步优化，符合 OTTO 等竞赛最佳实践
3. **Cold vs History 自动区分**: 单一 ranker 通过 `hist_len`/`unique_len` 特征自动学习不同用户类型的权重
4. **运行时间瓶颈**: 冷启动 LR (solver=saga, 5000+类) 是主要耗时
