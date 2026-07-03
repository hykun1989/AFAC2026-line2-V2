"""Test KNN graph augmentation for isolated nodes."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import NearestNeighbors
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

print("Loading data...")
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

degree_flat = np.asarray(graph.sum(axis=1)).ravel()
valid_isolated = degree_flat[valid] == 0
valid_connected = ~valid_isolated
print(f"Valid: {len(valid)} total, {valid_isolated.sum()} isolated, {valid_connected.sum()} connected")

# Shared features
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

def lp_scores(seed_idx, g=None, alpha=0.98, iters=150):
    if g is None:
        g = graph
    g = g.copy()
    g = normalize(g, norm="l1", axis=1, copy=False)
    y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
    y0[seed_idx, y_all[seed_idx]] = 1.0
    f = y0.copy()
    for _ in range(iters):
        f = alpha * g.dot(f) + (1.0 - alpha) * y0
        f[seed_idx] = y0[seed_idx]
    return f

lp_proba = lp_scores(inner_train)[valid]

# Base features
base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

def evaluate(name, feat, lp=None):
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(feat[inner_train], y_all[inner_train], verbose=False)
        proba += m.predict_proba(feat[valid]).astype(np.float32)
    proba /= 3.0

    best_acc = 0
    best_w = 0
    for w in [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]:
        pred = (w * proba + (1 - w) * lp).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    # Also report isolated vs connected breakdown
    pred = (best_w * proba + (1 - best_w) * lp).argmax(axis=1)
    acc_iso = accuracy_score(y_all[valid][valid_isolated], pred[valid_isolated]) if valid_isolated.sum() > 0 else 0
    acc_conn = accuracy_score(y_all[valid][valid_connected], pred[valid_connected]) if valid_connected.sum() > 0 else 0
    print(f"  {name:50s}: best={best_acc:.4f} (w={best_w}) iso={acc_iso:.4f} conn={acc_conn:.4f}")
    return best_acc

print("\n=== BASELINE ===")
evaluate("baseline (attr+3label+degree+sgc2)", base_feat)

# KNN graph construction
print("\nBuilding KNN graph...")
attr_dense = attr.toarray().astype(np.float32)
knn = NearestNeighbors(n_neighbors=10, metric="cosine", n_jobs=-1)
knn.fit(attr_dense)
knn_dist, knn_idx = knn.kneighbors(attr_dense)

# Strategy 1: Full KNN augmentation
print("\n=== FULL KNN AUG ===")
rows = np.repeat(np.arange(n_nodes), 10)
cols = knn_idx.ravel()
vals = np.ones(len(rows), dtype=np.float32)
knn_graph = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
knn_graph = (knn_graph + knn_graph.T).tocsr()

aug_graph = graph + knn_graph
aug_graph.data[:] = 1.0

aug_norm = normalize(aug_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug_sgc_2 = aug_norm @ (aug_norm @ attr)
aug_label_features = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug_graph, adj, adj.T]
]
aug_degree = np.asarray(aug_graph.sum(axis=1)).ravel()[:, None]

aug_feat = sparse.hstack(
    [attr, *aug_label_features, sparse.csr_matrix(np.log1p(aug_degree)), aug_sgc_2],
    format="csr",
)
aug_lp = lp_scores(inner_train, aug_graph)[valid]
evaluate("full KNN aug (graph+knn10)", aug_feat, aug_lp)

# Strategy 2: KNN for isolated only
print("\n=== KNN ISOLATED ONLY ===")
iso_graph = graph.copy()
iso_mask = degree_flat == 0
for i in range(n_nodes):
    if iso_mask[i]:
        for j in range(10):
            if knn_idx[i, j] != i:
                iso_graph[i, knn_idx[i, j]] = 1.0
                iso_graph[knn_idx[i, j], i] = 1.0
iso_graph = iso_graph.tocsr()

iso_label_feat = normalize(iso_graph @ train_label_seed, norm="l1", axis=1)
iso_g_norm = normalize(iso_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
iso_sgc_2 = iso_g_norm @ (iso_g_norm @ attr)
iso_degree = np.asarray(iso_graph.sum(axis=1)).ravel()[:, None]

iso_feat = sparse.hstack(
    [attr, *label_features, iso_label_feat, sparse.csr_matrix(np.log1p(iso_degree)), iso_sgc_2],
    format="csr",
)
iso_lp = lp_scores(inner_train, iso_graph)[valid]
evaluate("KNN for isolated only", iso_feat, iso_lp)

# Strategy 3: KNN for all, but with fewer neighbors
print("\n=== KNN k=5 ===")
knn5 = NearestNeighbors(n_neighbors=5, metric="cosine", n_jobs=-1)
knn5.fit(attr_dense)
_, knn5_idx = knn5.kneighbors(attr_dense)

rows5 = np.repeat(np.arange(n_nodes), 5)
cols5 = knn5_idx.ravel()
knn5_graph = sparse.csr_matrix((np.ones(len(rows5)), (rows5, cols5)), shape=(n_nodes, n_nodes))
knn5_graph = (knn5_graph + knn5_graph.T).tocsr()

aug5_graph = graph + knn5_graph
aug5_graph.data[:] = 1.0

aug5_norm = normalize(aug5_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug5_sgc_2 = aug5_norm @ (aug5_norm @ attr)
aug5_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug5_graph, adj, adj.T]
]
aug5_degree = np.asarray(aug5_graph.sum(axis=1)).ravel()[:, None]

aug5_feat = sparse.hstack(
    [attr, *aug5_label, sparse.csr_matrix(np.log1p(aug5_degree)), aug5_sgc_2],
    format="csr",
)
aug5_lp = lp_scores(inner_train, aug5_graph)[valid]
evaluate("KNN k=5 aug", aug5_feat, aug5_lp)

# Strategy 4: KNN k=20
print("\n=== KNN k=20 ===")
knn20 = NearestNeighbors(n_neighbors=20, metric="cosine", n_jobs=-1)
knn20.fit(attr_dense)
_, knn20_idx = knn20.kneighbors(attr_dense)

rows20 = np.repeat(np.arange(n_nodes), 20)
cols20 = knn20_idx.ravel()
knn20_graph = sparse.csr_matrix((np.ones(len(rows20)), (rows20, cols20)), shape=(n_nodes, n_nodes))
knn20_graph = (knn20_graph + knn20_graph.T).tocsr()

aug20_graph = graph + knn20_graph
aug20_graph.data[:] = 1.0

aug20_norm = normalize(aug20_graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
aug20_sgc_2 = aug20_norm @ (aug20_norm @ attr)
aug20_label = [
    normalize(base @ train_label_seed, norm="l1", axis=1)
    for base in [aug20_graph, adj, adj.T]
]
aug20_degree = np.asarray(aug20_graph.sum(axis=1)).ravel()[:, None]

aug20_feat = sparse.hstack(
    [attr, *aug20_label, sparse.csr_matrix(np.log1p(aug20_degree)), aug20_sgc_2],
    format="csr",
)
aug20_lp = lp_scores(inner_train, aug20_graph)[valid]
evaluate("KNN k=20 aug", aug20_feat, aug20_lp)

print("\nDone.")
