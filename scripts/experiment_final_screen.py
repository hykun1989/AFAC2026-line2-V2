"""Final fast screening: LightGBM, KNN-SVD, extended weight range."""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import xgboost as xgb

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("LightGBM not available", flush=True)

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

base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

def quick_xgb_eval(name, feat, lp=None, seeds=[2026], n_est=200, max_d=3, lr=0.05):
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
        m = xgb.XGBClassifier(
            n_estimators=n_est, max_depth=max_d, learning_rate=lr,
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
    for w in np.arange(0.05, 0.50, 0.01):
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

def quick_lgbm_eval(name, feat, lp=None, seeds=[2026], n_est=200, max_d=3, lr=0.05):
    if not HAS_LGB:
        print(f"  {name}: SKIPPED", flush=True)
        return 0, None
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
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
    for w in np.arange(0.05, 0.50, 0.01):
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

# ── Baselines ──
print("\n=== XGBOOST ===", flush=True)
_, xgb_proba = quick_xgb_eval("XGB baseline", base_feat)

print("\n=== LIGHTGBM ===", flush=True)
_, lgbm_proba = quick_lgbm_eval("LGBM baseline", base_feat)

# ── Extended weight range (XGB only) ──
print("\n=== EXTENDED WEIGHT RANGE ===", flush=True)
for w in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    pred = (w * xgb_proba + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  XGB w={w:.2f}: {acc:.4f} (iso={iso_acc:.4f}, conn={conn_acc:.4f})", flush=True)

# ── XGB + LGBM 3-way ensemble ──
if HAS_LGB and lgbm_proba is not None:
    print("\n=== XGB+LGBM+LP 3-WAY ===", flush=True)
    best_3way = 0
    for xgb_w in np.arange(0.05, 0.40, 0.05):
        for lgbm_w in np.arange(0.05, 0.40, 0.05):
            lp_w = 1.0 - xgb_w - lgbm_w
            if lp_w < 0:
                continue
            pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_3way:
                best_3way = acc
                best_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                best_conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
                best_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
    print(f"  Best 3-way: {best_3way:.4f} ({best_cfg}) iso={best_iso:.4f} conn={best_conn:.4f}", flush=True)

    # Also try: LGBM+LP 2-way
    print("\n=== LGBM+LP 2-WAY ===", flush=True)
    for w in np.arange(0.05, 0.50, 0.05):
        pred = (w * lgbm_proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        print(f"  LGBM w={w:.2f}: {acc:.4f} (iso={iso_acc:.4f})", flush=True)

# ── KNN via SVD ──
print("\n=== KNN VIA SVD ===", flush=True)
svd64 = TruncatedSVD(n_components=64, random_state=2026)
attr_svd64 = svd64.fit_transform(attr).astype(np.float32)

for k in [5, 10, 20]:
    print(f"  Building KNN k={k}...", flush=True)
    knn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(attr_svd64)
    _, knn_idx = knn.kneighbors(attr_svd64)

    rows = np.repeat(np.arange(n_nodes), k)
    cols = knn_idx.ravel()
    knn_g = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, n_nodes))
    knn_g = (knn_g + knn_g.T).tocsr()
    aug_g = graph + knn_g
    aug_g.data[:] = 1.0

    aug_norm = normalize(aug_g + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
    aug_sgc_2 = aug_norm @ (aug_norm @ attr)
    aug_label = [
        normalize(base @ train_label_seed, norm="l1", axis=1)
        for base in [aug_g, adj, adj.T]
    ]
    aug_deg = np.asarray(aug_g.sum(axis=1)).ravel()[:, None]

    aug_feat = sparse.hstack(
        [attr, *aug_label, sparse.csr_matrix(np.log1p(aug_deg)), aug_sgc_2],
        format="csr",
    )

    # Compute LP on augmented graph
    aug_lp = lp_scores(inner_train, aug_g)[valid]

    quick_xgb_eval(f"KNN-SVD64 k={k}", aug_feat, aug_lp)
    if HAS_LGB:
        quick_lgbm_eval(f"LGBM KNN-SVD64 k={k}", aug_feat, aug_lp)

print("\nDone.", flush=True)
