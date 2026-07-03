"""Full LightGBM evaluation with 3 seeds, 500 trees."""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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
degree_flat = np.asarray(graph.sum(axis=1)).ravel()

seed = 2026
inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=seed,
    stratify=y_all[train_idx],
)

valid_iso = degree_flat[valid] == 0
valid_conn = ~valid_iso
print(f"Valid: {len(valid)} total, {valid_iso.sum()} isolated, {valid_conn.sum()} connected", flush=True)

# LP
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

print("Computing LP...", flush=True)
lp_proba = lp_scores(inner_train)[valid]

# Features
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

# Different feature combos
feat_base = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
feat_12 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_1hop, sgc_2hop],
    format="csr",
)

# Directed SGC
out_norm = normalize(adj + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
in_norm = normalize(adj.T + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_out_2 = out_norm @ (out_norm @ attr)
sgc_in_2 = in_norm @ (in_norm @ attr)
feat_dir = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_out_2, sgc_in_2],
    format="csr",
)

def full_eval(name, feat, lp=None, n_est=500, max_d=3, lr=0.03, seeds=[2026, 7, 19], model_type="xgb"):
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
        if model_type == "xgb":
            m = xgb.XGBClassifier(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.9, colsample_bytree=0.85,
                objective="multi:softprob", num_class=class_count,
                eval_metric="mlogloss", tree_method="hist",
                random_state=s, n_jobs=4,
            )
        else:
            m = lgb.LGBMClassifier(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.9, colsample_bytree=0.85,
                objective="multiclass", num_class=class_count,
                metric="multi_logloss",
                random_state=s, n_jobs=4, verbose=-1,
            )
        m.fit(feat[inner_train], y_all[inner_train])
        proba += m.predict_proba(feat[valid]).astype(np.float32)
    proba /= len(seeds)

    best_acc = 0
    best_w = 0
    for w in np.arange(0.03, 0.30, 0.01):
        pred = (w * proba + (1 - w) * lp).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    pred = (best_w * proba + (1 - best_w) * lp).argmax(axis=1)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  {name:60s}: {best_acc:.4f} (w={best_w:.2f}) iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)
    return best_acc, proba

# ── LightGBM evaluations ──
print("\n=== LIGHTGBM + LP ===", flush=True)
_, lgbm_base_proba = full_eval("LGBM baseline (3 seeds, 500 trees)", feat_base, model_type="lgbm")
_, lgbm_12_proba = full_eval("LGBM + SGC 1+2-hop", feat_12, model_type="lgbm")
_, lgbm_dir_proba = full_eval("LGBM + directed SGC", feat_dir, model_type="lgbm")

# LGBM hyperparams
print("\n=== LGBM HYPERPARAMS ===", flush=True)
full_eval("LGBM depth=5", feat_base, max_d=5, model_type="lgbm")
full_eval("LGBM depth=6", feat_base, max_d=6, model_type="lgbm")
full_eval("LGBM n_est=750", feat_base, n_est=750, model_type="lgbm")
full_eval("LGBM n_est=1000 lr=0.02", feat_base, n_est=1000, lr=0.02, model_type="lgbm")
full_eval("LGBM n_est=750 depth=5", feat_base, n_est=750, max_d=5, model_type="lgbm")

# ── XGB+LGBM+LP 3-way ensemble ──
print("\n=== XGB+LGBM+LP 3-WAY ENSEMBLE ===", flush=True)
# Get XGB proba
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
    xgb_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
xgb_proba /= 3.0

best_3way = 0
for xgb_w in np.arange(0.00, 0.30, 0.02):
    for lgbm_w in np.arange(0.00, 0.30, 0.02):
        lp_w = 1.0 - xgb_w - lgbm_w
        if lp_w < 0:
            continue
        pred = (xgb_w * xgb_proba + lgbm_w * lgbm_base_proba + lp_w * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_3way:
            best_3way = acc
            best_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            best_conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
            best_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
    print(f"  xgb_w={xgb_w:.2f}: best so far={best_3way:.4f}", flush=True)
print(f"  Best 3-way: {best_3way:.4f} ({best_cfg}) iso={best_iso:.4f} conn={best_conn:.4f}", flush=True)

# ── 3-way with LGBM+SGC 1+2-hop ──
print("\n=== 3-WAY WITH LGBM SGC 1+2 ===", flush=True)
best_3way2 = 0
for xgb_w in np.arange(0.00, 0.30, 0.02):
    for lgbm_w in np.arange(0.00, 0.30, 0.02):
        lp_w = 1.0 - xgb_w - lgbm_w
        if lp_w < 0:
            continue
        pred = (xgb_w * xgb_proba + lgbm_w * lgbm_12_proba + lp_w * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_3way2:
            best_3way2 = acc
            best_iso2 = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            best_conn2 = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
            best_cfg2 = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
print(f"  Best 3-way (sgc12): {best_3way2:.4f} ({best_cfg2}) iso={best_iso2:.4f} conn={best_conn2:.4f}", flush=True)

print("\nDone.", flush=True)
