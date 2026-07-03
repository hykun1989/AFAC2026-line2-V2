"""Separate iso/conn weights in 3-way ensemble - the key insight."""
import warnings
warnings.filterwarnings("ignore")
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
valid_conn = ~valid_iso
y_valid = y_all[valid]
y_iso = y_valid[valid_iso]
y_conn = y_valid[valid_conn]

# Features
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

# LP
def lp(seed_idx, alpha=0.98, iters=150):
    g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y_all[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

print("LP (3 seeds)...", flush=True)
lp_proba = lp(inner_train)[valid]

# 3-seed LGBM
print("LGBM (3 seeds)...", flush=True)
lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85, objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1)
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
lgbm_proba /= 3.0

# 3-seed XGB
print("XGB (3 seeds)...", flush=True)
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85, objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist", random_state=s, n_jobs=4)
    m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
    xgb_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
xgb_proba /= 3.0

# Baseline 3-way (global weights)
print("\n=== BASELINE 3-WAY ===", flush=True)
best_base = 0; best_cfg = None
for xw in np.arange(0.00, 0.30, 0.02):
    for lw in np.arange(0.00, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0: continue
        pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        if acc > best_base: best_base = acc; best_cfg = (xw, lw, pw)
iso_base = accuracy_score(y_iso, (best_cfg[0]*xgb_proba[valid_iso] + best_cfg[1]*lgbm_proba[valid_iso] + best_cfg[2]*lp_proba[valid_iso]).argmax(axis=1))
conn_base = accuracy_score(y_conn, (best_cfg[0]*xgb_proba[valid_conn] + best_cfg[1]*lgbm_proba[valid_conn] + best_cfg[2]*lp_proba[valid_conn]).argmax(axis=1))
print(f"  Global: {best_base:.4f} iso={iso_base:.4f} conn={conn_base:.4f} (X={best_cfg[0]:.2f} L={best_cfg[1]:.2f} P={best_cfg[2]:.2f})", flush=True)

# ============================================================
# KEY IDEA: Separate iso/conn weights
# For iso nodes: LP gives 0.0289, so its weight should be minimal
# For conn nodes: LP gives 0.8457, its weight should be high
# ============================================================
print("\n=== SEPARATE ISO/CONN WEIGHTS ===", flush=True)
best_overall = best_base

# Search over (iso_weights, conn_weights) independently
for iso_xw in [0.0, 0.06, 0.12, 0.16, 0.20]:
    for iso_lw in np.arange(0.0, 0.40, 0.04):
        iso_pw = 1.0 - iso_xw - iso_lw
        if iso_pw < 0.40: continue

        iso_pred = (iso_xw * xgb_proba[valid_iso] + iso_lw * lgbm_proba[valid_iso] + iso_pw * lp_proba[valid_iso]).argmax(axis=1)
        iso_acc = accuracy_score(y_iso, iso_pred)

        # Use global weights for connected nodes
        conn_pred = (best_cfg[0] * xgb_proba[valid_conn] + best_cfg[1] * lgbm_proba[valid_conn] + best_cfg[2] * lp_proba[valid_conn]).argmax(axis=1)
        conn_acc = accuracy_score(y_conn, conn_pred)

        # Full prediction
        pred = np.empty(len(y_valid), dtype=int)
        pred[valid_iso] = iso_pred
        pred[valid_conn] = conn_pred
        acc = accuracy_score(y_valid, pred)

        if acc > best_overall:
            best_overall = acc
            print(f"  ISO(X={iso_xw:.2f} L={iso_lw:.2f} P={iso_pw:.2f}) iso={iso_acc:.4f} + CONN global: {acc:.4f} *** NEW BEST ***", flush=True)

# Also search conn weights separately
for iso_xw in [best_cfg[0], 0.0, 0.10, 0.16, 0.20]:
    for iso_lw in [0.0, 0.10, 0.20, 0.30, 0.40]:
        iso_pw = 1.0 - iso_xw - iso_lw
        if iso_pw < 0.40: continue
        iso_pred = (iso_xw * xgb_proba[valid_iso] + iso_lw * lgbm_proba[valid_iso] + iso_pw * lp_proba[valid_iso]).argmax(axis=1)
        iso_acc = accuracy_score(y_iso, iso_pred)

        for conn_xw in [0.0, 0.10, 0.16, 0.20]:
            for conn_lw in [0.0, 0.06, 0.10, 0.20]:
                conn_pw = 1.0 - conn_xw - conn_lw
                if conn_pw < 0.50: continue
                conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)
                conn_acc = accuracy_score(y_conn, conn_pred)

                pred = np.empty(len(y_valid), dtype=int)
                pred[valid_iso] = iso_pred
                pred[valid_conn] = conn_pred
                acc = accuracy_score(y_valid, pred)
                if acc > best_overall:
                    best_overall = acc
                    best_iso_cfg = (iso_xw, iso_lw, iso_pw)
                    best_conn_cfg = (conn_xw, conn_lw, conn_pw)
                    print(f"  ISO(X={iso_xw:.2f} L={iso_lw:.2f} P={iso_pw:.2f}) iso={iso_acc:.4f} "
                          f"+ CONN(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}) conn={conn_acc:.4f}: {acc:.4f} ***", flush=True)

# ============================================================
# Even more extreme: for iso nodes, just use LGBM (no LP at all)
# ============================================================
print("\n=== ISO=LGBM_ONLY, CONN=3-way ===", flush=True)
iso_pred_lgbm = lgbm_proba[valid_iso].argmax(axis=1)
iso_acc_lgbm = accuracy_score(y_iso, iso_pred_lgbm)
for conn_xw in [0.0, 0.06, 0.16]:
    for conn_lw in [0.06, 0.10, 0.20]:
        conn_pw = 1.0 - conn_xw - conn_lw
        if conn_pw < 0.50: continue
        conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)
        pred = np.empty(len(y_valid), dtype=int)
        pred[valid_iso] = iso_pred_lgbm
        pred[valid_conn] = conn_pred
        acc = accuracy_score(y_valid, pred)
        if acc > best_overall:
            best_overall = acc
            print(f"  ISO=LGBM({iso_acc_lgbm:.4f}) + CONN(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}): {acc:.4f} ***", flush=True)

# ============================================================
# Key: for iso nodes, XGB only / LGBM only
# ============================================================
print("\n=== ISO=XGB_ONLY, CONN=3-way ===", flush=True)
iso_pred_xgb = xgb_proba[valid_iso].argmax(axis=1)
iso_acc_xgb = accuracy_score(y_iso, iso_pred_xgb)
for conn_xw in [0.0, 0.06, 0.16]:
    for conn_lw in [0.06, 0.10, 0.20]:
        conn_pw = 1.0 - conn_xw - conn_lw
        if conn_pw < 0.50: continue
        conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)
        pred = np.empty(len(y_valid), dtype=int)
        pred[valid_iso] = iso_pred_xgb
        pred[valid_conn] = conn_pred
        acc = accuracy_score(y_valid, pred)
        if acc > best_overall:
            best_overall = acc
            print(f"  ISO=XGB({iso_acc_xgb:.4f}) + CONN(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}): {acc:.4f} ***", flush=True)

# ============================================================
# For iso nodes: LGBM + XGB only (no LP)
# ============================================================
print("\n=== ISO=LGBM+XGB (no LP), CONN=3-way ===", flush=True)
for iso_xw in [0.0, 0.2, 0.4, 0.5, 0.6]:
    iso_lw = 1.0 - iso_xw
    iso_pred = (iso_xw * xgb_proba[valid_iso] + iso_lw * lgbm_proba[valid_iso]).argmax(axis=1)
    iso_acc = accuracy_score(y_iso, iso_pred)
    for conn_xw in [0.0, 0.06, 0.16]:
        for conn_lw in [0.06, 0.10, 0.20]:
            conn_pw = 1.0 - conn_xw - conn_lw
            if conn_pw < 0.50: continue
            conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)
            pred = np.empty(len(y_valid), dtype=int)
            pred[valid_iso] = iso_pred
            pred[valid_conn] = conn_pred
            acc = accuracy_score(y_valid, pred)
            if acc > best_overall:
                best_overall = acc
                print(f"  ISO(X={iso_xw:.2f} L={iso_lw:.2f}) iso={iso_acc:.4f} + CONN(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}): {acc:.4f} ***", flush=True)

print(f"\n=== SUMMARY ===", flush=True)
print(f"Base:         {best_base:.4f} (global weights)", flush=True)
print(f"Best found:   {best_overall:.4f} (separate iso/conn weights)", flush=True)
print(f"Improvement:  {best_overall - best_base:+.4f}", flush=True)
print("\nDone.", flush=True)
