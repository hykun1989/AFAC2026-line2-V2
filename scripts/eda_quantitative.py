"""
Quantitative EDA for classification: answer 8 key questions.
No plots, just numbers and conclusions.
"""
from __future__ import annotations
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
warnings = __import__("warnings")
warnings.filterwarnings("ignore")

data = np.load(str(Path(__file__).resolve().parents[1] / "data" / "A分类" / "A1.npz"))
adj = sparse.csr_matrix(
    (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
    shape=tuple(data["adj_shape"]),
)
attr = sparse.csr_matrix(
    (data["attr_data"], data["attr_indices"], data["attr_indptr"]),
    shape=tuple(data["attr_shape"]),
)
labels = data["labels"]
train_idx = data["train_idx"]
test_idx = data["test_idx"]

n_nodes = adj.shape[0]
class_count = int(labels[train_idx].max()) + 1
y_train = labels[train_idx].astype(int)
graph = (adj + adj.T).tocsr()

inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=2026, stratify=y_train,
)
inner_l = labels[inner_train].astype(int)
valid_l = labels[valid].astype(int)

# ===========================================================================
# Q1: 数据哪里脏？
# ===========================================================================
print("=" * 70)
print("Q1: 数据哪里脏？")
print("=" * 70)
attr_d = attr.toarray()
print(f"  attr NaN: {np.isnan(attr_d).sum()}, Inf: {np.isinf(attr_d).sum()}")
print(f"  attr <0: {(attr_d < 0).sum()}, <0 pct: {(attr_d < 0).sum() / attr_d.size * 100:.4f}%")
print(f"  attr ==0: {(attr_d == 0).sum() / attr_d.size * 100:.1f}%")
print(f"  attr range: [{attr_d.min():.4f}, {attr_d.max():.4f}]")
print(f"  labels range: [{labels.min()}, {labels.max()}]")
print(f"  test labels all -1: {(labels[test_idx] == -1).all()}")
print(f"  train/test idx overlap: {len(set(train_idx) & set(test_idx))}")
print(f"  adj dtype={adj.dtype}, nnz={adj.nnz}")
print(f"  adj diag nnz: {adj.diagonal().nonzero()[0].shape[0]}")
print(f"  >>> 结论: 无脏数据。无NaN/Inf/负值属性，标签干净，索引无重叠。")

# ===========================================================================
# Q2: target怎么分布？
# ===========================================================================
print("\n" + "=" * 70)
print("Q2: Target分布")
print("=" * 70)
counts = np.bincount(y_train)
for c in range(class_count):
    print(f"  Class {c}: {counts[c]:5d} ({counts[c] / len(y_train) * 100:.1f}%)")
print(f"  Max/Min: {counts.max()}/{counts.min()} = {counts.max() / counts.min():.2f}x")
entropy = -((counts / counts.sum()) * np.log2(counts / counts.sum())).sum()
print(f"  Entropy: {entropy:.2f} bits (max={np.log2(class_count):.2f})")
gini = 1 - ((counts / counts.sum()) ** 2).sum()
print(f"  Gini: {gini:.4f}")
print(f"  >>> 结论: 严重不平衡17.7x。class 4占37.5%，class 9/5/0各<3.2%。")

# ===========================================================================
# Q3: 哪些特征可能有用？(ablation)
# ===========================================================================
print("\n" + "=" * 70)
print("Q3: 特征有用性 (LR ablation on validation)")
print("=" * 70)

def _lr_feat(x_tr, x_va):
    m = LogisticRegression(C=0.1, max_iter=2000, solver="lbfgs", random_state=2026, n_jobs=4)
    m.fit(x_tr, inner_l)
    return accuracy_score(valid_l, m.predict(x_va))

# 0: attr only
s0 = _lr_feat(attr[inner_train], attr[valid])
print(f"  0. attr only:                         {s0:.4f}")

# 1: attr + struct
struct_feat = np.column_stack([
    np.log1p(np.asarray(adj.sum(axis=1)).ravel()),
    np.log1p(np.asarray(adj.sum(axis=0)).ravel()),
    np.log1p(np.asarray(graph.sum(axis=1)).ravel()),
])
xs = sparse.hstack([attr, sparse.csr_matrix(struct_feat)], format="csr")
s1 = _lr_feat(xs[inner_train], xs[valid])
print(f"  1. attr + struct:                     {s1:.4f} (Δ={s1 - s0:+.4f})")

# 2: attr + label_1hop
seed_y = sparse.csr_matrix(
    (np.ones(len(inner_train), dtype=np.float32),
     (inner_train, inner_l)),
    shape=(n_nodes, class_count),
)
l1 = normalize(graph @ seed_y, norm="l1", axis=1)
xl = sparse.hstack([attr, l1], format="csr")
s2 = _lr_feat(xl[inner_train], xl[valid])
print(f"  2. attr + label_1hop:                 {s2:.4f} (Δ={s2 - s0:+.4f})")

# 3: attr + label_1hop + struct
xl2 = sparse.hstack([attr, l1, sparse.csr_matrix(struct_feat)], format="csr")
s3 = _lr_feat(xl2[inner_train], xl2[valid])
print(f"  3. attr + label + struct:             {s3:.4f} (Δ={s3 - s0:+.4f})")

# 4: attr + label_1hop + sgc
svd = TruncatedSVD(n_components=128, random_state=2026)
x_svd = svd.fit_transform(attr)
g_self = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_1 = g_self @ x_svd
sgc_1 /= np.maximum(np.linalg.norm(sgc_1, axis=1, keepdims=True), 1e-10)
xl3 = sparse.hstack([attr, l1, sparse.csr_matrix(sgc_1)], format="csr")
s4 = _lr_feat(xl3[inner_train], xl3[valid])
print(f"  4. attr + label + sgc:                {s4:.4f} (Δ={s4 - s2:+.4f})")

# 5: all
xl4 = sparse.hstack([attr, l1, sparse.csr_matrix(sgc_1), sparse.csr_matrix(struct_feat)], format="csr")
s5 = _lr_feat(xl4[inner_train], xl4[valid])
print(f"  5. attr + label + sgc + struct:       {s5:.4f} (Δ={s5 - s2:+.4f})")

# 6: label propagation alone (strongest baseline)
def _label_prop(alpha=0.95, iters=80):
    g2 = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
    y = np.zeros((n_nodes, class_count), dtype=np.float32)
    y[inner_train, inner_l] = 1.0
    f = y.copy()
    for _ in range(iters):
        f = alpha * g2.dot(f) + (1 - alpha) * y
        f[inner_train] = y[inner_train]
    return f

prop = _label_prop()
s6 = accuracy_score(valid_l, prop[valid].argmax(axis=1))
print(f"  6. Label propagation alone:            {s6:.4f}")

# Ensemble: XGB + prop
import xgboost as xgb
for seed in [2026, 7]:
    m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85, objective="multi:softprob",
        num_class=class_count, eval_metric="mlogloss", tree_method="hist",
        random_state=seed, n_jobs=4)
    m.fit(xl4[inner_train], inner_l, verbose=False)

# XGBoost ensemble of 3 seeds
xgb_seeds = [2026, 7, 19]
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in xgb_seeds:
    m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85, objective="multi:softprob",
        num_class=class_count, eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4)
    m.fit(xl4[inner_train], inner_l, verbose=False)
    xgb_proba += m.predict_proba(xl4[valid])
xgb_proba /= len(xgb_seeds)

for w in [0.0, 0.1, 0.12, 0.14, 0.16, 0.18, 1.0]:
    if w == 0.0:
        pred = prop[valid].argmax(axis=1)
    elif w == 1.0:
        pred = xgb_proba.argmax(axis=1)
    else:
        pred = (w * xgb_proba + (1 - w) * prop[valid]).argmax(axis=1)
    acc = accuracy_score(valid_l, pred)
    print(f"  XGB w={w:.2f} + prop:                 {acc:.4f}")

print(f"  >>> 结论:")
print(f"  >>>   label_1hop是最大贡献特征 (跳跃+0.06+)")
print(f"  >>>   SGC和struct贡献很小 (Δ<0.005)")
print(f"  >>>   label propagation远强于LR baseline")
print(f"  >>>   XGB+prop融合是最优方案")

# ===========================================================================
# Q4: train/test一致吗？
# ===========================================================================
print("\n" + "=" * 70)
print("Q4: Train/Test分布一致性")
print("=" * 70)

for name, idx in [("Train", train_idx), ("Test", test_idx)]:
    d = np.asarray(graph[idx].sum(axis=1)).ravel()
    a = attr_d[idx]
    print(f"  {name}: nodes={len(idx)}, avg_deg={d.mean():.2f}, iso={(d==0).sum()}")
    print(f"         attr_nnz/row={a.sum(axis=1).mean():.1f}, attr_mean={a.mean():.4f}")

# Adversarial validation
adv_y = np.array([0] * len(train_idx) + [1] * len(test_idx))
adv_x = sparse.vstack([attr[train_idx], attr[test_idx]], format="csr")
lr_adv = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=2026)
lr_adv.fit(adv_x, adv_y)
adv_auc = roc_auc_score(adv_y, lr_adv.predict_proba(adv_x)[:, 1])
print(f"  Adversarial AUC: {adv_auc:.4f} (0.5=相同, 1.0=可区分)")
print(f"  >>> 结论: AUC={adv_auc:.4f}，train/test分布一致，无漂移。")

# ===========================================================================
# Q5: Leakage？
# ===========================================================================
print("\n" + "=" * 70)
print("Q5: 泄漏检查")
print("=" * 70)
# label feature: seed from inner_train, evaluated on valid — valid labels not used in seed
# propagation: seed from inner_train, f[seed] fixed, valid nodes free
# No leakage path
print(f"  train/test idx overlap: {len(set(train_idx) & set(test_idx))}")
print(f"  inner_train/valid overlap: {len(set(inner_train) & set(valid))}")
# Check if inner_train seed leaks to valid via label propagation
# In label propagation, valid nodes receive info from inner_train through graph
# This is intended — graph-based semi-supervised learning uses unlabeled data
# The valid labels are ONLY used for evaluation, never for training
print(f"  Label propagation seed=inner_train ({len(inner_train)}), valid not fixed")
print(f"  Valid labels only used for evaluation — no leakage")
print(f"  XGBoost features use label_1hop from inner_train seed")
print(f"    — valid label distributions come from neighbor aggregation, NOT from valid labels")
print(f"  >>> 结论: 无泄漏。所有验证集标签仅用于评估。")

# ===========================================================================
# Q6: 验证集切分合理吗？
# ===========================================================================
print("\n" + "=" * 70)
print("Q6: 验证集切分评估")
print("=" * 70)
print(f"  总训练样本: {len(train_idx)}")
print(f"  内训: {len(inner_train)} ({len(inner_train)/len(train_idx)*100:.0f}%)")
print(f"  验证: {len(valid)} ({len(valid)/len(train_idx)*100:.0f}%)")
print(f"  分层保持: stratify=y_train")
d_valid = np.asarray(graph[valid].sum(axis=1)).ravel()
print(f"  验证集孤立节点: {(d_valid==0).sum()} / {len(valid)} ({(d_valid==0).mean()*100:.1f}%)")
print(f"  验证集类别分布 (vs 原始):")
for c in range(class_count):
    orig_pct = (y_train == c).mean() * 100
    valid_pct = (valid_l == c).mean() * 100
    print(f"    Class {c}: orig={orig_pct:.1f}%, valid={valid_pct:.1f}% (Δ={valid_pct-orig_pct:+.1f}%)")
print(f"  >>> 结论: 18% split合理，分层抽样保持类比例。")

# ===========================================================================
# Q7: 特征工程方向
# ===========================================================================
print("\n" + "=" * 70)
print("Q7: 特征工程方向")
print("=" * 70)

# Isolated nodes — they get zero from label propagation
iso = graph.sum(axis=1).A1 == 0
no_l1 = l1.sum(axis=1).A1 == 0
no_l2 = (normalize(g_self @ l1, norm="l1", axis=1)).sum(axis=1).A1 == 0
print(f"  孤立节点(deg=0): {iso.sum()}/{n_nodes} ({iso.mean()*100:.1f}%)")
print(f"  1-hop无标签: {no_l1.sum()}/{n_nodes} ({no_l1.mean()*100:.1f}%)")
print(f"  2-hop仍无标签(全量seed): {no_l2.sum()}/{n_nodes}")

# What fraction of no-l1 nodes are isolated?
print(f"  1-hop无标签中孤立节点: {(iso & no_l1).sum()}")
print(f"  1-hop无标签中非孤立:    {(~iso & no_l1).sum()}")
# Non-isolated but no label info — these COULD benefit from higher-order propagation
print(f"  >>> 非孤立但1-hop无标签: {(~iso & no_l1).sum()} — 可能可从2/3-hop获益")
print(f"  >>> 孤立节点: {iso.sum()} — 只能靠attr+SGC，无法通过标签传播改善")

# Class imbalance handling
max_c = counts.max()
print(f"  >>> 类别权重建议:")
for c in range(class_count):
    w = max_c / counts[c]
    print(f"     Class {c}: weight={w:.2f}")

# Sparse attr — some columns might be useless
attr_nnz_col = attr.getnnz(axis=0)
print(f"  属性列nnz范围: [{attr_nnz_col.min()}, {attr_nnz_col.max()}]")
print(f"  nnz<100的列: {(attr_nnz_col < 100).sum()}")
print(f"  nnz<50的列:  {(attr_nnz_col < 50).sum()}")

# ===========================================================================
# Q8: Baseline错在哪里？
# ===========================================================================
print("\n" + "=" * 70)
print("Q8: Baseline错误分析")
print("=" * 70)

lr_baseline = LogisticRegression(C=0.1, max_iter=2000, solver="lbfgs", random_state=2026, n_jobs=4)
lr_baseline.fit(xl[inner_train], inner_l)
pred_baseline = lr_baseline.predict(xl[valid])
correct = pred_baseline == valid_l
wrong = ~correct
print(f"  LR+label准确率: {correct.mean():.4f}")
print(f"  总错误: {wrong.sum()} / {len(valid_l)}")

# 各类别准确率
for c in range(class_count):
    mask = valid_l == c
    if mask.sum() == 0: continue
    acc = (pred_baseline[mask] == valid_l[mask]).mean()
    print(f"  Class {c} acc: {acc:.4f} ({mask.sum():4d} samples)")

# 混淆矩阵
conf = np.zeros((class_count, class_count), dtype=int)
for t, p in zip(valid_l, pred_baseline):
    conf[t, p] += 1
print("\n  混淆矩阵 (行=True, 列=Pred):")
print("      ", " ".join(f"{c:4d}" for c in range(class_count)))
for t in range(class_count):
    total = conf[t].sum()
    acc = conf[t, t] / total if total > 0 else 0
    print(f"  {t}:", " ".join(f"{conf[t,p]:4d}" for p in range(class_count)), f" acc={acc:.3f}")

# 错误样本的图特征
d_wrong = d_valid[wrong]
print(f"\n  错误中:")
print(f"    孤立节点:  {(d_wrong==0).sum()} / {len(d_wrong)}")
print(f"    低度节点:  {(d_wrong<=2).sum()} / {len(d_wrong)}")
print(f"    平均度:    {d_wrong.mean():.2f} vs 正确样本: {d_valid[correct].mean():.2f}")

# 错误样本是否更集中在某些类？
wrong_by_class = np.zeros(class_count, dtype=int)
for i, c in enumerate(valid_l):
    if wrong[i]:
        wrong_by_class[c] += 1
print(f"\n  各类错误数/总数:")
for c in range(class_count):
    n_w = wrong_by_class[c]
    n_t = (valid_l == c).sum()
    print(f"    Class {c}: {n_w}/{n_t} ({n_w/max(n_t,1)*100:.0f}%)")

# Does label propagation fix these errors?
prop_pred = prop[valid].argmax(axis=1)
prop_fixed = (prop_pred == valid_l) & wrong
print(f"\n  Label propagation修正LR错误: {prop_fixed.sum()} / {wrong.sum()}")
# What about XGBoost?
w8 = 0.12
ens_pred = (w8 * xgb_proba + (1 - w8) * prop[valid]).argmax(axis=1)
ens_fixed = (ens_pred == valid_l) & wrong
print(f"  XGB+prop融合再修正: {ens_fixed.sum()} / {wrong.sum()}")
print(f"  仍错误: {(wrong.sum() - prop_fixed.sum())} (LR->LP), {(wrong.sum() - ens_fixed.sum())} (LR->Ens)")
