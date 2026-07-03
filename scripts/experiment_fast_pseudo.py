"""Fast: Test test-graph LP & pseudo-labeling (1 seed). FIXED data leak."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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
degree_flat = np.asarray(graph.sum(axis=1)).ravel()

seed = 2026
inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=seed, stratify=y_all[train_idx],
)
valid_iso = degree_flat[valid] == 0
y_valid = y_all[valid]

# Features (built from inner_train only)
tls = sparse.csr_matrix(
    (np.ones(len(inner_train), dtype=np.float32),
     (inner_train, y_all[inner_train])),
    shape=(n_nodes, class_count),
)
label_feat = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc2 = g_norm @ (g_norm @ attr)
feat_base = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# LP: graph = full graph (n_nodes x n_nodes), seeds = inner_train only
def lp_on_graph(G, seed_idx, alpha=0.98, iters=150, y=y_all):
    g = normalize(G.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

# Standard LP (original graph, inner_train as seeds)
print("LP (inner_train seeds, full graph)...", flush=True)
lp_base = lp_on_graph(graph, inner_train)[valid]
lp_base_iso_a = accuracy_score(y_valid[valid_iso], lp_base[valid_iso].argmax(axis=1))
print(f"  Standard LP iso={lp_base_iso_a:.4f}", flush=True)

# LGBM + XGB (1 seed)
print("LGBM (1 seed)...", flush=True)
m_lgb = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
m_lgb.fit(feat_base[inner_train], y_all[inner_train])
lgbm_base = m_lgb.predict_proba(feat_base[valid]).astype(np.float32)

import xgboost as xgb
print("XGB (1 seed)...", flush=True)
m_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist", random_state=2026, n_jobs=4)
m_xgb.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_base = m_xgb.predict_proba(feat_base[valid]).astype(np.float32)

# Base 3-way
best_base = 0; best_cfg = None
for xw in np.arange(0.00, 0.30, 0.02):
    for lw in np.arange(0.00, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0: continue
        acc = accuracy_score(y_valid, (xw * xgb_base + lw * lgbm_base + pw * lp_base).argmax(axis=1))
        if acc > best_base:
            best_base = acc; best_cfg = (xw, lw, pw)
print(f"Base 3-way: {best_base:.4f} (X={best_cfg[0]:.2f} L={best_cfg[1]:.2f} P={best_cfg[2]:.2f})", flush=True)
best_overall = best_base

# ========= IDEA 1: PSEUDO-LABELING =========
# Strategy: Use standard LP on inner_train → full graph → get test node predictions
# Then add high-confidence test predictions as new seeds for LP
print("\n=== PSEUDO-LABELING ===", flush=True)

for conf_thresh in [0.95, 0.90, 0.85, 0.80, 0.70]:
    # Get test predictions from standard LP
    test_lp = lp_on_graph(graph, inner_train)[test_idx]
    test_pred = test_lp.argmax(axis=1)
    test_conf = test_lp.max(axis=1)

    mask = test_conf >= conf_thresh
    n_pseudo = mask.sum()
    if n_pseudo < 10: continue

    # Build extended label array
    y_ext = y_all.copy()
    y_ext[test_idx[mask]] = test_pred[mask]
    ext_seeds = np.concatenate([inner_train, test_idx[mask]])

    # LP with extended seeds on FULL graph (includes test nodes)
    lp_pseudo = lp_on_graph(graph, ext_seeds, y=y_ext)[valid]
    iso_a = accuracy_score(y_valid[valid_iso], lp_pseudo[valid_iso].argmax(axis=1))
    conn_a = accuracy_score(y_valid[~valid_iso], lp_pseudo[~valid_iso].argmax(axis=1))
    print(f"  LP+pseudo conf>={conf_thresh:.2f} n={n_pseudo:4d}: iso={iso_a:.4f} conn={conn_a:.4f}", flush=True)

    # 3-way with pseudo LP
    for xw in [best_cfg[0], 0.00, 0.06, 0.16]:
        for lw in [best_cfg[1], 0.06, 0.20]:
            pw = 1.0 - xw - lw
            if pw < 0.40: continue
            pred = (xw * xgb_base + lw * lgbm_base + pw * lp_pseudo).argmax(axis=1)
            acc = accuracy_score(y_valid, pred)
            iso_a2 = accuracy_score(y_valid[valid_iso], pred[valid_iso])
            if acc > best_overall:
                best_overall = acc
                print(f"  >>> Pseudo conf>={conf_thresh:.2f} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a2:.4f} *** NEW BEST ***", flush=True)
            elif acc >= best_base - 0.002:
                print(f"      X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a2:.4f}", flush=True)

# ========= IDEA 2: Two-stage LP =========
# Stage 1: Train LGBM/XGB on inner_train, predict on test nodes
# Stage 2: Use those predictions as weak labels for all test nodes, run LP on full graph
print("\n=== TWO-STAGE LP ===", flush=True)

# Get LGBM predictions on all nodes (including test)
lgbm_all = m_lgb.predict_proba(feat_base).astype(np.float32)
xgb_all = m_xgb.predict_proba(feat_base).astype(np.float32)

# Ensemble prediction for test nodes (use best_cfg weights)
test_ensemble = best_cfg[0] * xgb_all[test_idx] + best_cfg[1] * lgbm_all[test_idx] + best_cfg[2] * lp_on_graph(graph, inner_train)[test_idx]
test_ensemble_pred = test_ensemble.argmax(axis=1)
test_ensemble_conf = test_ensemble.max(axis=1)

# Add ALL test nodes with ensemble predictions as LP seeds
y_2stage = y_all.copy()
y_2stage[test_idx] = test_ensemble_pred
all_seeds = np.concatenate([inner_train, test_idx])

lp_2stage = lp_on_graph(graph, all_seeds, y=y_2stage)[valid]
for xw in [best_cfg[0], 0.00, 0.16]:
    for lw in [best_cfg[1], 0.06, 0.20]:
        pw = 1.0 - xw - lw
        if pw < 0.40: continue
        pred = (xw * xgb_base + lw * lgbm_base + pw * lp_2stage).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        iso_a = accuracy_score(y_valid[valid_iso], pred[valid_iso])
        if acc > best_overall - 0.001:
            print(f"  2-stage X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f}", flush=True)
            if acc > best_overall: best_overall = acc

print(f"\n=== RESULT: Base={best_base:.4f} Best={best_overall:.4f} (gain={best_overall-best_base:+.4f}) ===", flush=True)
print("Done.", flush=True)
