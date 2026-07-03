"""Focused KNN graph augmentation for isolated nodes."""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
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
degree_flat = np.asarray(graph.sum(axis=1)).ravel()

seed = 2026
inner_train, valid = train_test_split(
    train_idx, test_size=0.18, random_state=seed,
    stratify=y_all[train_idx],
)

valid_iso = degree_flat[valid] == 0
valid_conn = ~valid_iso
print(f"Valid: {len(valid)} total, {valid_iso.sum()} isolated, {valid_conn.sum()} connected", flush=True)

def full_eval(name, feat, g=None, seeds=[2026, 7, 19]):
    """Full eval with LP and 3 seeds."""
    # LP
    if g is None:
        g = graph
    g_n = normalize(g.copy(), norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[inner_train, y_all[inner_train]] = 1.0
    f = y0.copy()
    for _ in range(150):
        f = 0.98 * g_n.dot(f) + 0.02 * y0
        f[inner_train] = y0[inner_train]
    lp_proba = f[valid]

    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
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
    for w in np.arange(0.05, 0.30, 0.01):
        pred = (w * proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    pred = (best_w * proba + (1 - best_w) * lp_proba).argmax(axis=1)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  {name:60s}: {best_acc:.4f} (w={best_w:.2f}) iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)
    return best_acc

# ── Build features ──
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

base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

print("\n=== BASELINE ===", flush=True)
full_eval("baseline", base_feat)

# ── KNN Graph (cosine, k=5) on raw attr ──
print("\n=== KNN GRAPH ON RAW ATTR ===", flush=True)
print("Building KNN (k=5, cosine)...", flush=True)
attr_dense = attr.toarray().astype(np.float32)
knn5 = NearestNeighbors(n_neighbors=5, metric="cosine", n_jobs=-1)
knn5.fit(attr_dense)
_, knn5_idx = knn5.kneighbors(attr_dense)

def build_knn_graph(idx, k):
    rows = np.repeat(np.arange(n_nodes), k)
    cols = idx.ravel()
    g = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, n_nodes))
    return (g + g.T).tocsr()

knn5_graph = build_knn_graph(knn5_idx, 5)
aug5_graph = graph + knn5_graph
aug5_graph.data[:] = 1.0

aug5_norm = normalize(aug5_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug5_sgc_1 = aug5_norm @ attr
aug5_sgc_2 = aug5_norm @ aug5_sgc_1
aug5_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug5_graph, adj, adj.T]
]
aug5_degree = np.asarray(aug5_graph.sum(axis=1)).ravel()[:, None]

aug5_feat = sparse.hstack(
    [attr, *aug5_label, sparse.csr_matrix(np.log1p(aug5_degree)), aug5_sgc_2],
    format="csr",
)
full_eval("KNN k=5 (aug graph + new label/sgc)", aug5_feat, aug5_graph)

# ── KNN k=10 ──
print("\nBuilding KNN (k=10, cosine)...", flush=True)
knn10 = NearestNeighbors(n_neighbors=10, metric="cosine", n_jobs=-1)
knn10.fit(attr_dense)
_, knn10_idx = knn10.kneighbors(attr_dense)
knn10_graph = build_knn_graph(knn10_idx, 10)
aug10_graph = graph + knn10_graph
aug10_graph.data[:] = 1.0

aug10_norm = normalize(aug10_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug10_sgc_2 = aug10_norm @ (aug10_norm @ attr)
aug10_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug10_graph, adj, adj.T]
]
aug10_degree = np.asarray(aug10_graph.sum(axis=1)).ravel()[:, None]

aug10_feat = sparse.hstack(
    [attr, *aug10_label, sparse.csr_matrix(np.log1p(aug10_degree)), aug10_sgc_2],
    format="csr",
)
full_eval("KNN k=10 (aug graph + new label/sgc)", aug10_feat, aug10_graph)

# ── KNN on SVD-reduced attr (denser features) ──
print("\n=== KNN ON SVD-REDUCED ATTR ===", flush=True)
svd = TruncatedSVD(n_components=64, random_state=2026)
attr_svd = svd.fit_transform(attr).astype(np.float32)

knn_svd = NearestNeighbors(n_neighbors=10, metric="cosine", n_jobs=-1)
knn_svd.fit(attr_svd)
_, knn_svd_idx = knn_svd.kneighbors(attr_svd)
knn_svd_graph = build_knn_graph(knn_svd_idx, 10)
aug_svd_graph = graph + knn_svd_graph
aug_svd_graph.data[:] = 1.0

aug_svd_norm = normalize(aug_svd_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug_svd_sgc_2 = aug_svd_norm @ (aug_svd_norm @ attr)
aug_svd_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug_svd_graph, adj, adj.T]
]
aug_svd_degree = np.asarray(aug_svd_graph.sum(axis=1)).ravel()[:, None]

aug_svd_feat = sparse.hstack(
    [attr, *aug_svd_label, sparse.csr_matrix(np.log1p(aug_svd_degree)), aug_svd_sgc_2],
    format="csr",
)
full_eval("KNN k=10 SVD64 (aug graph)", aug_svd_feat, aug_svd_graph)

# ── Only add KNN edges for isolated nodes ──
print("\n=== KNN FOR ISOLATED ONLY ===", flush=True)
iso_only_graph = graph.copy()
iso_mask = degree_flat == 0
for i in range(n_nodes):
    if iso_mask[i]:
        for j in range(10):
            if knn10_idx[i, j] != i:
                iso_only_graph[i, knn10_idx[i, j]] = 1.0
                iso_only_graph[knn10_idx[i, j], i] = 1.0
iso_only_graph = iso_only_graph.tocsr()

iso_label_feat = normalize(iso_only_graph @ train_label_seed, norm="l1", axis=1)
iso_g_norm = normalize(iso_only_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
iso_sgc_2 = iso_g_norm @ (iso_g_norm @ attr)
iso_degree = np.asarray(iso_only_graph.sum(axis=1)).ravel()[:, None]

iso_feat = sparse.hstack(
    [attr, *label_features, iso_label_feat, sparse.csr_matrix(np.log1p(iso_degree)), iso_sgc_2],
    format="csr",
)
full_eval("KNN iso-only k=10", iso_feat, iso_only_graph)

# ── Only KNN for isolated, replace their label features ──
# Use original features but with KNN-augmented graph features for isolated
iso2_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [iso_only_graph, adj, adj.T]
]
iso2_feat = sparse.hstack(
    [attr, *iso2_label, sparse.csr_matrix(np.log1p(iso_degree)), iso_sgc_2],
    format="csr",
)
full_eval("KNN iso-only k=10 (replaced labels)", iso2_feat, iso_only_graph)

print("\nDone.", flush=True)
