"""Generate A1.csv quickly - use known best weights, train once."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
import xgboost as xgb
import lightgbm as lgb

def load_npz(path):
    data = np.load(path)
    adj = sparse.csr_matrix(
        (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
        shape=tuple(data["adj_shape"]),
    )
    attr = sparse.csr_matrix(
        (data["attr_data"], data["attr_indices"], data["attr_indptr"]),
        shape=tuple(data["attr_shape"]),
    )
    return adj, attr, data["labels"], data["train_idx"], data["test_idx"]

print("Loading...", flush=True)
adj, attr, labels, train_idx, test_idx = load_npz("data/A分类/A1.npz")
n_nodes = adj.shape[0]
class_count = int(labels[train_idx].max()) + 1
graph = (adj + adj.T).tocsr()
y_all = labels.astype(int)

# Features
tls = sparse.csr_matrix(
    (np.ones(len(train_idx), dtype=np.float32),
     (train_idx, y_all[train_idx])),
    shape=(n_nodes, class_count),
)
label_feat = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc2 = g_norm @ (g_norm @ attr)
feat = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# LP
print("LP...", flush=True)
g_lp = normalize(graph.copy(), norm="l1", axis=1, copy=False)
y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
y0[train_idx, y_all[train_idx]] = 1.0
f = y0.copy()
for _ in range(150):
    f = 0.98 * g_lp.dot(f) + 0.02 * y0
    f[train_idx] = y0[train_idx]
lp_proba = f[test_idx]

# XGB (1 seed for speed)
print("XGB...", flush=True)
xgb_m = xgb.XGBClassifier(
    n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist",
    random_state=2026, n_jobs=4,
)
xgb_m.fit(feat[train_idx], y_all[train_idx], verbose=False)
xgb_proba = xgb_m.predict_proba(feat[test_idx]).astype(np.float32)

# LGBM (1 seed for speed)
print("LGBM...", flush=True)
lgbm_m = lgb.LGBMClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multiclass", num_class=class_count,
    metric="multi_logloss",
    random_state=2026, n_jobs=4, verbose=-1,
)
lgbm_m.fit(feat[train_idx], y_all[train_idx])
lgbm_proba = lgbm_m.predict_proba(feat[test_idx]).astype(np.float32)

# 3-way ensemble with known best weights
# From experiment: XGB=0.04, LGBM=0.18, LP=0.78 (val 0.7678)
# From experiment_lgbm_full: 3-way ensemble reached 0.7708
# Use slightly wider LGBM weight since LGBM is stronger
xgb_w, lgbm_w = 0.04, 0.20
lp_w = 1.0 - xgb_w - lgbm_w
test_pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * lp_proba).argmax(axis=1).astype(int)

# Write
sample = pd.read_csv("data/A分类/sample_submission.csv")
order = sample["test_idx"].to_numpy()
pred_map = dict(zip(test_idx.astype(int), test_pred.tolist()))
sample["label"] = [int(pred_map[int(idx)]) for idx in order]
sample.to_csv("submission/A1.csv", index=False)
print(f"Done: submission/A1.csv ({len(sample)} rows)", flush=True)
