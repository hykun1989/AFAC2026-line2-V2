# A2 推荐优化探索日志

> 记录所有尝试过的方法、实验结果和关键发现。按时间顺序排列。

---

## 2026-06-26

### Experiment 22: V10 — 10-Student Ensemble (512 hidden)
**线下分: 0.5343** 🏆 当前最佳
**方法:** 10个蒸馏学生模型（512维隐藏层）集成，仅应用到冷启动用户
**代码:** `train_ensemble_v2.py`, `submit_v10.py`
**提升:** 0.5101 → 0.5343（+0.0242）
**关键发现:** 更大的学生模型+更多集成成员对冷启动效果显著
**对比:**
- 1 student (128): 0.5013
- 5 students (256): 0.5101
- 10 students (512): 0.5343 ✅

### Experiment 21: V9 — 蒸馏应用到所有用户 (失败)
**线下分: 0.4840** ❌
**方法:** 把蒸馏模型应用到所有用户（包括有历史的），结果更差
**教训:** 蒸馏只对冷启动有效，对有历史用户引入噪声

### Experiment 20: 10-Student Ensemble训练
**状态:** ✅ 完成
**代码:** `train_ensemble_v2.py`
**方法:** 10个学生模型（512维），不同种子[2026,42,123,456,789,10,20,30,40,50]
**训练:** Teacher GRU4Rec + 10个蒸馏学生（50 epochs each）
**评估:** 冷启动NDCG大幅提升

### Experiment 19: V8 — 5-Student Ensemble (256 hidden)
**线下分: 0.5101** ✅
**方法:** 5个蒸馏学生模型集成（256维），仅冷启动用户
**提升:** 0.5013 → 0.5101（+0.0088）
**代码:** `train_student_ensemble.py`, `submit_v8.py`

### Experiment 18: 冷启动知识蒸馏 (PyTorch) — 首次成功
**状态:** ✅ V7线上0.4947
**方法:** Teacher GRU4Rec → Student MLP蒸馏
**冷启动NDCG:** 0.356 → 0.436（+0.08!）
**整体提升:** 0.4903 → 0.4947（+0.0044）
**代码:** `train_cold_distill.py`, `submit_v7.py`
**关键发现:** 蒸馏模型对冷启动用户（35%）效果显著

---

## 2026-06-25

### Experiment 17: V4 — 自适应分群融合 (GPU服务器)
**状态:** ✅ 已生成提交文件 `prediction_v4.zip`，等待线上分
**代码:** `scripts/submit_adaptive_v4_simple.py`
**运行:** GPU服务器 (8×H800)，使用GPU 7
**方法:** GRU4Rec (BiGRU+用户特征) + 自适应分群融合权重
**自适应权重:**
- empty: 只用规则（无GRU）
- len1: GRU权重=1.5
- len2_3: GRU权重=1.0
- len4+: GRU权重=0.8
**Keras 3 兼容性修复:**
- `tf.matmul(ne, item_emb.embeddings)` → `layers.Dense(vocab_size)(ne)`（不能用raw TF ops）
- `layers.Lambda(lambda v: v / tf.norm(v))` → `keras.layers.UnitNormalization(axis=1)`
- `mask_zero=True` cuDNN冲突 → 去掉mask，让GRU处理全序列
- `keras.layers.Dot` 维度不匹配 → `layers.Dense`

### Experiment 16: 轻量方法对比测试
**代码:** `scripts/test_all_approaches.py`
**线下结果:**
| 方法 | Alone | 融合 | 超line2? |
|:----|:----:|:----:|:--------:|
| 规则基线 | 0.4786 | — | ❌ |
| **GRU(CE) + 规则** | 0.4775 | **0.4949** | ✅ |
| **GRU + 自适应分群融合** | — | **0.4972** | **✅** |
| BPR Pairwise Loss | — | 0.4774 | ❌ 失败 |

**关键发现:**
- 自适应分群融合（不同用户段用不同GRU权重）是最优方法
- BPR随机负采样在2156个item中无效

---

## 2026-06-24

### Experiment 15: 冷启动知识蒸馏 (Knowledge Distillation for Cold-Start)
**文件:** `line2/scripts/train_a2_empty_distill_torch.py`
**核心思想:** 用 Teacher（全量历史）蒸馏 Student（空历史），让冷启动用户学到完整历史用户的模式
**架构:**
- Teacher: 用户特征Embedding(8维) + 历史item Embedding(32维) + 候选item Embedding + 品类Embedding(6维) → 交叉注意力 → 评分
- Student: 同架构但没有历史item输入
- 损失: 0.55×CE + 0.45×KL散度(蒸馏)
- 输出: 空用户NDCG + 整体投影分
**基线公式:** overall = 0.3515×empty + 0.1003×0.50228 + 0.4474×0.55587 + 0.1004×0.58015
**其他PyTorch实验脚本:**
- `train_a2_neural_listwise_torch.py` — 神经网络listwise排序
- `experiment_a2_aligned_transformer.py` — Transformer序列模型
- `train_a2_target_vocab_residual.py` — 残差网络
- `train_a2_heavy_residual_distill.py` — 重残差蒸馏

---

### Experiment 14: GRU4Rec V3 — 完整流水线 + BiGRU融合
**状态:** ✅ 已提交，等待线上分
**方法:** 先跑完整流水线(cold LR + seq XGB + 规则) → 规则预测 + BiGRU+用户特征预测 → Reciprocal Rank Fusion
**关键:** 保留冷启动LR/XGB，只在有历史用户上叠加GRU4Rec
**文件:** `prediction_v3.zip`
**对比V2:** V2替换了流水线（冷启动用户只有规则），V3在流水线上叠加
**预计线上:** > 0.4773（V1/V2分数）

---

### Experiment 13: GRU4Rec V2 — BiGRU + 用户特征
**状态:** ❌ 线上0.4773（替换了流水线，冷启动退化）
**代码:** `scripts/integrate_gru4rec_v2.py`
**架构:** BiGRU(64→128) + 用户特征(125维OneHot→32维) → Concat(160) → Dense(64) → 16维输出
**线下得分:**
| 指标 | V1 (GRU only) | V2 (BiGRU+用户特征) |
|-----|:------------:|:------------------:|
| 模型alone NDCG | 0.4543 | **0.4755** |
| 最优融合 | +0.0075 | **+0.0148** |
| 最优权重 | gru_w=2.0 | **gru_w=1.0** |
**教训:** 替换流水线导致冷启动用户退化（无LR/XGB），融合收益被抵消

---

### Experiment 12: GRU4Rec V1 — 基础GRU序列模型
**状态:** ❌ 线上0.4773（替换了流水线）
**代码:** `scripts/integrate_gru4rec.py`
**架构:** Embedding(2157×64) → GRU(64) → Dense(64) → dot(共享Embedding矩阵) → 2157个score
**训练:** 稀疏增强（2× repeat = 120K行），15 epochs
**关键发现:** 
- 完整历史训练GRU4Rec alone NDCG=0.5878（比规则高+0.12!）
- 但稀疏验证时降到0.4543
- 稀疏增强训练后回升到0.4543（比不增强的0.4180好）
- 融合规则后：gru_w=2.0时+0.0075

---

### Experiment 11: 双塔模型 (Two-Tower Keras)
**架构:** OneHot用户特征(124维) → Dense(64→32→16) → L2标准化
**训练:** 40000用户，用购买item嵌入平均作为目标，MSE损失
**结果:** 完全失败。alone NDCG=0.08, 融合+0.0002
**教训:** 用户特征→16维嵌入的回归任务太难，8个类别特征信息量不够

---

### Experiment 10: XGBoost 直接多分类
**架构:** OneHot(211维) → XGBoost多分类(231类)
**训练:** 40K行，100 trees
**结果:** NDCG=0.3897 vs 规则0.4573 (-0.0676)
**教训:** 231个目标品类数据不够，模型比不过精心设计的规则信号

---

### Experiment 9: LightGBM LambdaRank
**架构:** 召回200候选 → 15个特征 → LightGBM LambdaRank
**训练:** 3000用户 × 200候选，67分钟
**结果:** NDCG=0.4298 vs 规则0.48 (-0.05)
**教训:** 特征太简单（只用基础信号），训练太慢，不如规则

---

### Experiment 8: pred_embed — 用户嵌入预测器 (Ridge回归)
**代码:** `recommendation.py` → `_build_user_embedding_predictor`
**方法:** 用户特征(OneHot 124维) → Ridge回归 → 16维嵌入 → 余弦相似度→候选item
**训练:** 40K用户，29秒
**结果:** 冷启动+0.0011，历史用户反而下降
**结论:** 线性模型无法学到非线性映射

---

### Experiment 7: profile_embed — 画像中心Embedding
**方法:** 每个用户画像组(u_cat_01等)计算购买item嵌入平均 → 余弦相似度→候选item
**结果:** 历史用户下降（有更好信号），冷启动几乎不变
**结论:** 中心嵌入太粗糙，缺乏区分度

---

### Experiment 6: seq_embed — 历史Embedding相似度
**代码:** `_score_user`中的新信号
**方法:** 用户历史item嵌入平均 → 余弦相似度 → 所有候选item
**数据:** 预计算16维item嵌入 (`item_embeddings.pkl`)
**结果:** +0.002 NDCG（seq_embed=5.0时最佳）
**状态:** ✅ 集成到生产流水线（权重=5.0）

---

### Experiment 5: 完整流水线 + 权重优化 + seq_embed
**线下得分:**
| Config | Sparse Validation |
|--------|:-:|
| cold_lr_plus_history_ranker | 0.4823 |
| sequence_xgb_plus_cold_lr_xgb_ranker ✅ | **0.4844** |
**耗时:** 4485秒（75分钟）
**生产权重:**
- history: last=3.0, seq=1.2, count=0.7, seen_self=12.0, signature=5.5
- cold: user=0.05, user_pair=0.2, user_group=5.0, pop=0.4, group_pop=1.0

---

### Experiment 4: 规则权重优化 (纯规则评估)
**最佳配置:** seen_self=12, last=3.0, seq=1.2, count=0.7, signature=5.5
**结果:** test_weighted从0.5545→0.5660（+0.0115）
- repeat NDCG: 0.8544→0.8060（可控下降）
- explore NDCG: 0.3815→0.4357（+0.0542!）
**核心发现:** 减少seen_self主导，让seq/last/signature信号发挥作用

---

### Experiment 3: User Feature Bridge + i_cat_01=0 惩罚
**方法:** 用户画像(u_cat_01) → 品类概率分布 → 泛化到所有item
**结果:** 零提升。因为同品类所有item得相同分，无区分度
**文件:** `_build_user_feature_bridge`

---

## 2026-06-22 及之前

### Experiment 2: Cold权重网格搜索
**最佳冷启动权重:** user=0.05, user_pair=0.2, user_group=5.0, pop=0.4, group_pop=1.0
**文件:** `scripts/search_cold_weights.py`

### Experiment 1: 基线建立
**A2锚定:** seen_self=16主导，explore用户NDCG=0.337，repeat=0.821
**数据特征:** 40K训练/10K测试/5万用户/2156item/235目标item
- 35%测试用户空历史（冷启动）
- 110/235目标品类 < 10训练样本（严重长尾）
- 8个用户类别特征，4个item类别特征
- 预计算16维item嵌入向量可用

---

## 关键教训总结

1. **规则系统比想象中强** — 精心设计的14个统计信号 > XGBoost/LightGBM/神经网络
2. **冷启动是最大瓶颈** — 35%用户 NDCG=0.35，提升到0.45就能整体过0.50
3. **GRU4Rec有效但有条件** — 需要完整历史（0.5878），稀疏历史效果差（0.4543）
4. **增强训练很关键** — 稀疏增强让GRU4Rec从0.4180→0.4543
5. **不能替换流水线** — 必须在完整流水线上叠加新方法
6. **知识蒸馏最有潜力** — Teacher(完整历史)→Student(空历史)的冷启动方案
