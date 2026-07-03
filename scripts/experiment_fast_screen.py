"""Fast screening: test key ideas with fewer trees and 1 seed."""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb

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

seed = 2026
inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=seed,
    stratify=y_all[train_idx],
)

train_label_seed = sparse.csr_matrix(
    (np.ones(len(inner_train), dtype=np.float32),
     (inner_train, y_all[inner_train])),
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

print("Computing LP...", flush=True)
def lp_scores(seed_idx, g=None, alpha=0.98, iters=150):
    if g is None:
        g = graph
    g = normalize(g.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y_all[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

lp_full = lp_scores(inner_train)
lp_proba = lp_full[valid]

degree_flat = np.asarray(graph.sum(axis=1)).ravel()
valid_iso = degree_flat[valid] == 0
print(f"Valid: {len(valid)} total, {valid_iso.sum()} isolated", flush=True)

def quick_eval(name, feat, lp=None, seeds=[2026]):
    """Fast eval with 1 seed and 200 trees."""
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
        m = xgb.XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(feat[inner_train], y_all[inner_train], verbose=False)
        proba += m.predict_proba(feat[valid]).astype(np.float32)
    proba /= len(seeds)

    best_acc = 0
    best_w = 0
    for w in np.arange(0.05, 0.22, 0.02):
        pred = (w * proba + (1 - w) * lp).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    pred = (best_w * proba + (1 - best_w) * lp).argmax(axis=1)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
    conn_acc = accuracy_score(y_all[valid][~valid_iso], pred[~valid_iso]) if (~valid_iso).sum() > 0 else 0
    print(f"  {name:55s}: {best_acc:.4f} (w={best_w:.2f}) iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)
    return best_acc

# ── Features ──
print("\n=== FEATURE COMBOS ===", flush=True)
base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
quick_eval("baseline (attr+3label+degree+sgc2)", base_feat)

# + SGC 1-hop
feat_12 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_1hop, sgc_2hop],
    format="csr",
)
quick_eval("+ SGC 1-hop + 2-hop", feat_12)

# Directed SGC
out_norm = normalize(adj + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
in_norm = normalize(adj.T + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_out_2 = out_norm @ (out_norm @ attr)
sgc_in_2 = in_norm @ (in_norm @ attr)

feat_dir = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_out_2, sgc_in_2],
    format="csr",
)
quick_eval("+ sym + out + in SGC 2-hop", feat_dir)

# Label Trick
print("\n=== LABEL TRICK ===", flush=True)
lt_feat = sparse.hstack([base_feat, sparse.csr_matrix(lp_full)], format="csr")
quick_eval("Label Trick (LP dist as features)", lt_feat)

# SGC 3-hop
sgc_3hop = g_norm @ sgc_2hop
feat_3hop = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_3hop],
    format="csr",
)
quick_eval("+ SGC 2-hop + 3-hop", feat_3hop)

# Label Trick + SGC 1-hop
lt_12_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_1hop, sgc_2hop, sparse.csr_matrix(lp_full)],
    format="csr",
)
quick_eval("Label Trick + SGC 1+2-hop", lt_12_feat)

# Label Trick + directed SGC
lt_dir_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_out_2, sgc_in_2, sparse.csr_matrix(lp_full)],
    format="csr",
)
quick_eval("Label Trick + directed SGC", lt_dir_feat)

# Multi-hop label features
print("\n=== MULTI-HOP LABELS ===", flush=True)
label_2hop = normalize(g_norm @ (graph @ train_label_seed), norm="l1", axis=1)
feat_lbl2 = sparse.hstack(
    [attr, *label_features, label_2hop, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
quick_eval("+ 2-hop label", feat_lbl2)

# XGBoost hyperparams
print("\n=== XGB HYPERPARAMS ===", flush=True)

def quick_eval_params(name, feat, params):
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026]:
        m = xgb.XGBClassifier(
            **params,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(feat[inner_train], y_all[inner_train], verbose=False)
        proba += m.predict_proba(feat[valid]).astype(np.float32)

    best_acc = 0
    best_w = 0
    for w in np.arange(0.05, 0.22, 0.02):
        pred = (w * proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    print(f"  {name:55s}: {best_acc:.4f} (w={best_w:.2f})", flush=True)
    return best_acc

quick_eval_params("depth=4, n_est=200", base_feat,
    dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.85))
quick_eval_params("depth=5, n_est=200", base_feat,
    dict(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.85))
quick_eval_params("depth=3, n_est=300, lr=0.03", base_feat,
    dict(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
quick_eval_params("depth=3, n_est=500, lr=0.03", base_feat,
    dict(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
quick_eval_params("depth=4, n_est=300, lr=0.03", base_feat,
    dict(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))

# Best combo with more trees
print("\n=== BEST COMBO + MORE TREES ===", flush=True)
best_feat = lt_12_feat  # Label Trick + SGC 1+2-hop looked good
quick_eval_params("lt+sgc12 depth=3 n_est=500", best_feat,
    dict(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
quick_eval_params("lt+sgc12 depth=4 n_est=500", best_feat,
    dict(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))

print("\nDone.", flush=True)
