"""Generate A1.csv with the 0.7708 config (3-way XGB+LGBM+LP)."""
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

print("Loading data...", flush=True)
adj, attr, labels, train_idx, test_idx = load_npz("data/A分类/A1.npz")
n_nodes = adj.shape[0]
class_count = int(labels[train_idx].max()) + 1
graph = (adj + adj.T).tocsr()
y_all = labels.astype(int)

# Features (same as experiment_lgbm_full.py)
train_label_seed = sparse.csr_matrix(
    (np.ones(len(train_idx), dtype=np.float32),
     (train_idx, y_all[train_idx])),
    shape=(n_nodes, class_count),
)
label_features = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [graph, adj, adj.T]
]
degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_1hop = g_norm @ attr
sgc_2hop = g_norm @ sgc_1hop

feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

# LP
print("Computing LP...", flush=True)
g_lp = normalize(graph.copy(), norm="l1", axis=1, copy=False)
y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
y0[train_idx, y_all[train_idx]] = 1.0
f = y0.copy()
for _ in range(150):
    f = 0.98 * g_lp.dot(f) + 0.02 * y0
    f[train_idx] = y0[train_idx]
lp_proba = f[test_idx]

seeds = [2026, 7, 19]

# XGB
print("Training XGB...", flush=True)
xgb_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
for s in seeds:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(feat[train_idx], y_all[train_idx], verbose=False)
    xgb_proba += m.predict_proba(feat[test_idx]).astype(np.float32)
xgb_proba /= len(seeds)

# LGBM
print("Training LGBM...", flush=True)
lgbm_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
for s in seeds:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss",
        random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat[train_idx], y_all[train_idx])
    lgbm_proba += m.predict_proba(feat[test_idx]).astype(np.float32)
lgbm_proba /= len(seeds)

# Search best weights on a quick validation split
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=2026, stratify=y_all[train_idx],
)

# Re-compute LP and proba on valid
lp_valid = f[valid]
xgb_valid = np.zeros((len(valid), class_count), dtype=np.float32)
lgbm_valid = np.zeros((len(valid), class_count), dtype=np.float32)
for s in seeds:
    mx = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    mx.fit(feat[inner_train], y_all[inner_train], verbose=False)
    xgb_valid += mx.predict_proba(feat[valid]).astype(np.float32)

    ml = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss",
        random_state=s, n_jobs=4, verbose=-1,
    )
    ml.fit(feat[inner_train], y_all[inner_train])
    lgbm_valid += ml.predict_proba(feat[valid]).astype(np.float32)
xgb_valid /= len(seeds)
lgbm_valid /= len(seeds)

print("Searching weights...", flush=True)
best_acc = 0
best_cfg = ""
for xgb_w in np.arange(0.00, 0.30, 0.02):
    for lgbm_w in np.arange(0.00, 0.30, 0.02):
        lp_w = 1.0 - xgb_w - lgbm_w
        if lp_w < 0:
            continue
        pred = (xgb_w * xgb_valid + lgbm_w * lgbm_valid + lp_w * lp_valid).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
            best_xgb_w = xgb_w
            best_lgbm_w = lgbm_w

print(f"Best validation: {best_acc:.4f} ({best_cfg})", flush=True)

# Final prediction with best weights
lp_w = 1.0 - best_xgb_w - best_lgbm_w
test_pred = (best_xgb_w * xgb_proba + best_lgbm_w * lgbm_proba + lp_w * lp_proba).argmax(axis=1).astype(int)

# Write submission
sample = pd.read_csv("data/A分类/sample_submission.csv")
order = sample["test_idx"].to_numpy()
pred_map = dict(zip(test_idx.astype(int), test_pred.tolist()))
sample["label"] = [int(pred_map[int(idx)]) for idx in order]
sample.to_csv("submission/A1.csv", index=False)
print(f"Wrote submission/A1.csv ({len(sample)} rows)", flush=True)
