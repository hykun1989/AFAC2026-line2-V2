"""Comprehensive iso-node breakthrough: separate weights + feature-kNN LP + iso-MLP."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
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
n_iso_valid = valid_iso.sum()
n_conn_valid = valid_conn.sum()
print(f"Valid: {len(valid)} nodes ({n_iso_valid} iso, {n_conn_valid} conn)", flush=True)

# Check iso nodes in inner_train and their prevalence
train_iso = degree_flat[inner_train] == 0
train_conn = ~train_iso
print(f"Inner_train: {len(inner_train)} nodes ({train_iso.sum()} iso, {train_conn.sum()} conn)", flush=True)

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

print("LP...", flush=True)
lp_proba = lp(inner_train)[valid]

# 1-seed LGBM (fast)
print("LGBM...", flush=True)
m_lgb = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
m_lgb.fit(feat_base[inner_train], y_all[inner_train])
lgbm_proba = m_lgb.predict_proba(feat_base[valid]).astype(np.float32)

# 1-seed XGB (fast)
print("XGB...", flush=True)
m_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist", random_state=2026, n_jobs=4)
m_xgb.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_proba = m_xgb.predict_proba(feat_base[valid]).astype(np.float32)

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
best_overall = best_base

# ============================================================
# APPROACH 1: Separate iso/conn weights
# For iso nodes: no LP (LP weight = 0.0289), just LGBM+XGB
# For conn nodes: full 3-way ensemble
# ============================================================
print("\n=== APPROACH 1: SEPARATE ISO/CONN WEIGHTS ===", flush=True)

# Search iso weights (2-model: XGB + LGBM only, no LP)
for iso_xw in np.arange(0.0, 1.01, 0.1):
    iso_lw = 1.0 - iso_xw
    iso_pred = (iso_xw * xgb_proba[valid_iso] + iso_lw * lgbm_proba[valid_iso]).argmax(axis=1)
    iso_acc = accuracy_score(y_iso, iso_pred)

    # Best iso weights
    for conn_xw in np.arange(0.0, 0.30, 0.02):
        for conn_lw in np.arange(0.0, 0.30, 0.02):
            conn_pw = 1.0 - conn_xw - conn_lw
            if conn_pw < 0.40: continue
            conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)

            pred = np.empty(len(y_valid), dtype=int)
            pred[valid_iso] = iso_pred
            pred[valid_conn] = conn_pred
            acc = accuracy_score(y_valid, pred)
            if acc > best_overall:
                best_overall = acc
                print(f"  ISO(X={iso_xw:.2f} L={iso_lw:.2f}) iso={iso_acc:.4f} + CONN(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}) conn={accuracy_score(y_conn, conn_pred):.4f}: {acc:.4f} *** NEW BEST ***", flush=True)

print(f"\n  After Approach 1: best_overall = {best_overall:.4f}", flush=True)

# ============================================================
# APPROACH 2: Feature-space kNN LP for iso nodes
# Build a kNN graph in attr feature space for iso + conn nodes
# Run LP on THIS graph to propagate labels via feature similarity
# ============================================================
print("\n=== APPROACH 2: FEATURE-KNN LP FOR ISO NODES ===", flush=True)

# Get attr features for all nodes (dense)
attr_dense = attr.toarray().astype(np.float32)
row_norms = np.linalg.norm(attr_dense, axis=1, keepdims=True)
row_norms = np.maximum(row_norms, 1e-8)
attr_normed = attr_dense / row_norms

# Also consider SGC features (which have 58% importance)
sgc2_dense = sgc2.toarray().astype(np.float32)
sgc_norms = np.linalg.norm(sgc2_dense, axis=1, keepdims=True)
sgc_norms = np.maximum(sgc_norms, 1e-8)
sgc_normed = sgc2_dense / sgc_norms

# Combine features for kNN
knn_feats = np.concatenate([attr_normed, sgc_normed * 2.0], axis=1)  # weight SGC more

# For iso nodes, find k nearest neighbors in FEATURE space (using all nodes)
iso_mask = degree_flat == 0
conn_mask = ~iso_mask

# Only consider connected nodes as potential neighbors
print(f"  Building kNN graph for {iso_mask.sum()} iso nodes...", flush=True)
k = min(30, conn_mask.sum())
nn = NearestNeighbors(n_neighbors=k, metric='cosine', n_jobs=4)
nn.fit(knn_feats[conn_mask])

# Find nearest connected neighbors for iso nodes
nn_full = NearestNeighbors(n_neighbors=k+1, metric='cosine', n_jobs=4)
nn_full.fit(knn_feats)
knn_graph = nn_full.kneighbors_graph(knn_feats, n_neighbors=k+1, mode='connectivity')

# Remove self-loops
knn_graph = knn_graph - sparse.eye(n_nodes, format='csr', dtype=np.float32)

# Run LP on kNN graph
def lp_on_knn(knn_G, seed_idx, alpha=0.95, iters=50):
    g = normalize(knn_G.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y_all[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

print("  LP on kNN graph...", flush=True)
knn_lp = lp_on_knn(knn_graph, inner_train)[valid]

# Check iso accuracy of kNN LP
knn_iso_acc = accuracy_score(y_iso, knn_lp[valid_iso].argmax(axis=1))
knn_conn_acc = accuracy_score(y_conn, knn_lp[valid_conn].argmax(axis=1))
knn_all_acc = accuracy_score(y_valid, knn_lp.argmax(axis=1))
print(f"  kNN-LP: all={knn_all_acc:.4f} iso={knn_iso_acc:.4f} conn={knn_conn_acc:.4f}", flush=True)

# Try 3-way ensemble with kNN-LP replacing original LP
for xw in np.arange(0.00, 0.30, 0.02):
    for lw in np.arange(0.00, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0.40: continue
        pred = (xw * xgb_proba + lw * lgbm_proba + pw * knn_lp).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        if acc > best_overall:
            best_overall = acc
            iso_a = accuracy_score(y_iso, pred[valid_iso])
            print(f"  >>> kNN-LP 3-way X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f} *** NEW BEST ***", flush=True)

# ============================================================
# APPROACH 3: Blend original LP (for conn) + kNN-LP (for iso)
# ============================================================
print("\n=== APPROACH 3: BLEND LP + kNN-LP (ISO/CONN SPLIT) ===", flush=True)

# For iso: use kNN-LP
# For conn: use original LP
# Then ensemble with XGB+LGBM separately for iso and conn

for iso_pw in np.arange(0.0, 1.1, 0.1):  # weight of knn_lp for iso
    iso_lp_blend = iso_pw * knn_lp[valid_iso] + (1.0 - iso_pw) * lp_proba[valid_iso]

    for iso_xw in np.arange(0.0, 0.5, 0.1):
        for iso_lw in np.arange(0.0, 0.5, 0.1):
            iso_blend = iso_xw * xgb_proba[valid_iso] + iso_lw * lgbm_proba[valid_iso] + (1.0 - iso_xw - iso_lw) * iso_lp_blend
            iso_blend = iso_blend.argmax(axis=1)
            iso_acc = accuracy_score(y_iso, iso_blend)

            for conn_xw in np.arange(0.0, 0.30, 0.04):
                for conn_lw in np.arange(0.0, 0.30, 0.04):
                    conn_pw = 1.0 - conn_xw - conn_lw
                    if conn_pw < 0.40: continue
                    conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)

                    pred = np.empty(len(y_valid), dtype=int)
                    pred[valid_iso] = iso_blend
                    pred[valid_conn] = conn_pred
                    acc = accuracy_score(y_valid, pred)
                    if acc > best_overall:
                        best_overall = acc
                        print(f"  Blend iso(knn={iso_pw:.1f} X={iso_xw:.1f} L={iso_lw:.1f}) iso={iso_acc:.4f} "
                              f"+ conn(X={conn_xw:.2f} L={conn_lw:.2f} P={conn_pw:.2f}): {acc:.4f} ***", flush=True)

# ============================================================
# APPROACH 4: Iso-specific MLP trained on attr features
# ============================================================
print("\n=== APPROACH 4: ISO-SPECIFIC FEATURE ANALYSIS ===", flush=True)

# Check iso prediction patterns - which classes do iso nodes belong to?
iso_pred_lgbm = lgbm_proba[valid_iso].argmax(axis=1)
print("\nIso prediction breakdown (LGBM):")
for c in range(class_count):
    n_pred = (iso_pred_lgbm == c).sum()
    n_true = (y_iso == c).sum()
    correct = ((iso_pred_lgbm == c) & (y_iso == c)).sum()
    recall = correct / max(n_true, 1)
    precision = correct / max(n_pred, 1)
    if n_true > 0 or n_pred > 0:
        print(f"  Class {c}: true={n_true:4d} pred={n_pred:4d} correct={correct:4d} recall={recall:.3f} precision={precision:.3f}")

# Try training LGBM on iso nodes only with oversampling
print("\n=== APPROACH 4: ISO-TRAINED LGBM ===", flush=True)
iso_inner = inner_train[degree_flat[inner_train] == 0]
conn_inner = inner_train[degree_flat[inner_train] > 0]
print(f"  Iso in inner_train: {len(iso_inner)}, Conn: {len(conn_inner)}", flush=True)

if len(iso_inner) >= 50:
    # Train LGBM on iso-only training data
    m_iso = lgb.LGBMClassifier(n_estimators=500, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
        min_child_samples=5)
    m_iso.fit(feat_base[iso_inner], y_all[iso_inner])
    iso_lgbm_proba = m_iso.predict_proba(feat_base[valid]).astype(np.float32)

    iso_only_acc = accuracy_score(y_iso, iso_lgbm_proba[valid_iso].argmax(axis=1))
    print(f"  Iso-trained LGBM on iso valid: {iso_only_acc:.4f}", flush=True)
    conn_only_acc = accuracy_score(y_conn, iso_lgbm_proba[valid_conn].argmax(axis=1))
    print(f"  Iso-trained LGBM on conn valid: {conn_only_acc:.4f}", flush=True)

    # Blend with main ensemble
    for blend_w in np.arange(0.0, 1.1, 0.1):
        blended_iso = (1 - blend_w) * lgbm_proba[valid_iso] + blend_w * iso_lgbm_proba[valid_iso]
        iso_acc = accuracy_score(y_iso, blended_iso.argmax(axis=1))

        for conn_xw in np.arange(0.0, 0.30, 0.04):
            for conn_lw in np.arange(0.0, 0.30, 0.04):
                conn_pw = 1.0 - conn_xw - conn_lw
                if conn_pw < 0.40: continue
                conn_pred = (conn_xw * xgb_proba[valid_conn] + conn_lw * lgbm_proba[valid_conn] + conn_pw * lp_proba[valid_conn]).argmax(axis=1)

                pred = np.empty(len(y_valid), dtype=int)
                pred[valid_iso] = blended_iso.argmax(axis=1)
                pred[valid_conn] = conn_pred
                acc = accuracy_score(y_valid, pred)
                if acc > best_overall:
                    best_overall = acc
                    print(f"  Iso-LGBM blend={blend_w:.1f} iso={iso_acc:.4f} + conn best: {acc:.4f} *** NEW BEST ***", flush=True)

print(f"\n{'='*60}", flush=True)
print(f"FINAL RESULT: Best baseline={best_base:.4f} Best overall={best_overall:.4f} Gain={best_overall-best_base:+.4f}", flush=True)
print(f"{'='*60}", flush=True)
print("Done.", flush=True)
