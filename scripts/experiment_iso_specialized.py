"""Targeted strategies for isolated nodes (deg=0)."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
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
print(f"Valid: {len(valid)} ({valid_iso.sum()} iso, {valid_conn.sum()} conn)", flush=True)

# Base features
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

print("LGBM base (1 seed)...", flush=True)
m = lgb.LGBMClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
)
m.fit(feat_base[inner_train], y_all[inner_train])
lgbm_base = m.predict_proba(feat_base[valid]).astype(np.float32)

print("XGB base (1 seed)...", flush=True)
m2 = xgb.XGBClassifier(
    n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist",
    random_state=2026, n_jobs=4,
)
m2.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_base = m2.predict_proba(feat_base[valid]).astype(np.float32)

# 1. STANDALONE ISO MODEL: Train a model ONLY on iso train nodes, using ONLY attr features
print("\n=== STRATEGY 1: ISO-only model (attr only) ===", flush=True)
iso_train_mask = degree_flat[inner_train] == 0
iso_train_idx_inner = inner_train[iso_train_mask]
print(f"  Iso train nodes: {iso_train_mask.sum()}", flush=True)

if iso_train_mask.sum() >= 20:
    attr_feat = attr  # already CSR
    m_iso_attr = lgb.LGBMClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
    )
    m_iso_attr.fit(attr_feat[inner_train], y_all[inner_train])
    iso_attr_pred = m_iso_attr.predict(attr_feat[valid])
    iso_acc = accuracy_score(y_iso, iso_attr_pred[valid_iso])
    conn_acc = accuracy_score(y_conn, iso_attr_pred[valid_conn])
    print(f"  Attr-only LGBM: iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)

    # Try: swap predictions for iso nodes only
    # Blended: for iso nodes use iso-model predictions, for conn nodes use LP
    blended_pred = lp_proba.argmax(axis=1).copy()
    blended_pred[valid_iso] = iso_attr_pred[valid_iso]
    acc = accuracy_score(y_valid, blended_pred)
    iso_acc_2 = accuracy_score(y_iso, blended_pred[valid_iso])
    print(f"  LP+iso_attr blend: all={acc:.4f} iso={iso_acc_2:.4f}", flush=True)

# 2. REBALANCE iso training: Oversample minority classes within iso nodes
print("\n=== STRATEGY 2: Balanced iso model ===", flush=True)
if iso_train_mask.sum() >= 50:
    iso_y = y_all[iso_train_idx_inner]
    print(f"  Iso train class distribution:")
    for c in range(class_count):
        print(f"    Class {c}: {(iso_y==c).sum()}", flush=True)

    m_iso_bal = lgb.LGBMClassifier(
        n_estimators=500, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", class_weight="balanced",
        random_state=2026, n_jobs=4, verbose=-1,
    )
    m_iso_bal.fit(attr_feat[inner_train], y_all[inner_train])
    iso_bal_pred = m_iso_bal.predict(attr_feat[valid])
    iso_acc = accuracy_score(y_iso, iso_bal_pred[valid_iso])
    print(f"  Balanced attr-only LGBM iso: {iso_acc:.4f}", flush=True)

# 3. ISO-SPECIFIC FEATURES: SVD + clustering
print("\n=== STRATEGY 3: SVD cluster features ===", flush=True)
svd = TruncatedSVD(n_components=32, random_state=2026)
attr_svd = svd.fit_transform(attr).astype(np.float32)

from sklearn.cluster import MiniBatchKMeans
for n_clusters in [20, 50, 100]:
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=2026, n_init=3)
    cluster_labels = kmeans.fit_predict(attr_svd)
    cluster_feat = sparse.csr_matrix(
        (np.ones(n_nodes, dtype=np.float32),
         (np.arange(n_nodes), cluster_labels)),
        shape=(n_nodes, n_clusters),
    )

    feat_cluster = sparse.hstack([attr, cluster_feat], format="csr")
    m_clust = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
    )
    m_clust.fit(feat_cluster[inner_train], y_all[inner_train])
    clust_pred = m_clust.predict(feat_cluster[valid])
    iso_acc = accuracy_score(y_iso, clust_pred[valid_iso])
    conn_acc = accuracy_score(y_conn, clust_pred[valid_conn])
    print(f"  Attr+cluster({n_clusters}): iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)

# 4. LP ON ATTR-SIMILARITY GRAPH: Make synthetic graph from attr similarity for iso nodes
print("\n=== STRATEGY 4: Synthetic KNN graph LP ===", flush=True)
from sklearn.neighbors import NearestNeighbors

svd64 = TruncatedSVD(n_components=64, random_state=2026)
attr_svd64 = svd64.fit_transform(attr).astype(np.float32)

# Build synthetic LP on KNN graph
k = 20
knn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
knn.fit(attr_svd64)
knn_idx_full = knn.kneighbors(attr_svd64, return_distance=False)

# Build synthetic graph
rows = np.repeat(np.arange(n_nodes), k)
cols = knn_idx_full.ravel()
knn_graph = sparse.csr_matrix(
    (np.ones(len(rows), dtype=np.float32), (rows, cols)),
    shape=(n_nodes, n_nodes),
)

# Run LP on KNN graph
def lp_knn(seed_idx, alpha=0.9, iters=100):
    g = normalize(knn_graph.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y_all[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

lp_knn_proba = lp_knn(inner_train)[valid]
lp_knn_pred = lp_knn_proba.argmax(axis=1)
iso_knn = accuracy_score(y_iso, lp_knn_pred[valid_iso])
conn_knn = accuracy_score(y_conn, lp_knn_pred[valid_conn])
print(f"  KNN-graph LP: iso={iso_knn:.4f} conn={conn_knn:.4f}", flush=True)

# Blend: for iso nodes use KNN-LP, for conn nodes use original LP (or LP is 0.846)
blended = lp_proba.argmax(axis=1).copy()
blended[valid_iso] = lp_knn_pred[valid_iso]
acc = accuracy_score(y_valid, blended)
print(f"  Original LP + KNN-LP blend: all={acc:.4f}", flush=True)

# 5. TWO-STAGE: First predict iso/conn, then specialized model
print("\n=== STRATEGY 5: 3-way with KNN-LP replacing original LP ===", flush=True)
for xw in [0.00, 0.06, 0.16]:
    for lw in [0.06, 0.20]:
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_base + lw * lgbm_base + pw * lp_knn_proba).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        iso_a = accuracy_score(y_iso, pred[valid_iso])
        conn_a = accuracy_score(y_conn, pred[valid_conn])
        if acc > 0.765:
            print(f"  X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f} conn={conn_a:.4f}", flush=True)

# 6. MIXED LP: original LP for connected, KNN-LP for isolated
print("\n=== STRATEGY 6: Mixed LP (conn=orig, iso=KNN) ===", flush=True)
mixed_lp = lp_proba.copy()
mixed_lp[valid_iso] = lp_knn_proba[valid_iso]
for xw in [0.00, 0.06, 0.16]:
    for lw in [0.06, 0.20]:
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_base + lw * lgbm_base + pw * mixed_lp).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        iso_a = accuracy_score(y_iso, pred[valid_iso])
        conn_a = accuracy_score(y_conn, pred[valid_conn])
        if acc > 0.765:
            print(f"  X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f} conn={conn_a:.4f}", flush=True)

print("\nDone.", flush=True)
