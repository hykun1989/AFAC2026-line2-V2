"""Test LightGBM and faster KNN approaches."""
import sys
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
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
sgc_2hop = g_norm @ (g_norm @ attr)

base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

def eval_xgb(name, feat, seeds=[2026, 7, 19], n_est=500, max_d=3, lr=0.03):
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
    for w in np.arange(0.05, 0.35, 0.01):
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

def eval_lgbm(name, feat, seeds=[2026, 7, 19], n_est=500, max_d=3, lr=0.03):
    if not HAS_LGB:
        print(f"  {name}: SKIPPED (no LightGBM)", flush=True)
        return 0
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
    for w in np.arange(0.05, 0.35, 0.01):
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

# ── XGBoost baseline ──
print("\n=== XGBOOST ===", flush=True)
eval_xgb("XGB baseline (attr+3label+degree+sgc2)", base_feat)

# ── XGBoost with more trees ──
eval_xgb("XGB n_est=750", base_feat, n_est=750)
eval_xgb("XGB n_est=1000 lr=0.02", base_feat, n_est=1000, lr=0.02)

# ── LightGBM ──
print("\n=== LIGHTGBM ===", flush=True)
eval_lgbm("LGBM baseline", base_feat)
eval_lgbm("LGBM n_est=750", base_feat, n_est=750)
eval_lgbm("LGBM depth=5", base_feat, max_d=5)

# ── XGBoost + LightGBM ensemble ──
print("\n=== XGB + LGBM ENSEMBLE ===", flush=True)
if HAS_LGB:
    xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        mx = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        mx.fit(base_feat[inner_train], y_all[inner_train], verbose=False)
        xgb_proba += mx.predict_proba(base_feat[valid]).astype(np.float32)

        ml = lgb.LGBMClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss",
            random_state=s, n_jobs=4, verbose=-1,
        )
        ml.fit(base_feat[inner_train], y_all[inner_train])
        lgbm_proba += ml.predict_proba(base_feat[valid]).astype(np.float32)

    xgb_proba /= 3.0
    lgbm_proba /= 3.0

    # 3-way ensemble: LP + XGB + LGBM
    for xgb_w in [0.10, 0.15, 0.20]:
        for lgbm_w in [0.05, 0.10, 0.15, 0.20]:
            lp_w = 1.0 - xgb_w - lgbm_w
            if lp_w < 0:
                continue
            pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            print(f"  XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}: {acc:.4f} (iso={iso_acc:.4f})", flush=True)

    # 2-way: XGB + LGBM (no LP) for isolated
    for xgb_w in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred_iso = (xgb_w * xgb_proba[valid_iso] + (1 - xgb_w) * lgbm_proba[valid_iso]).argmax(axis=1)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred_iso)
        print(f"  XGB+LGBM iso-only (xgb={xgb_w:.1f}): iso={iso_acc:.4f}", flush=True)

# ── SVD features ──
print("\n=== SVD FEATURES ===", flush=True)
for n_comp in [32, 64, 128]:
    svd = TruncatedSVD(n_components=n_comp, random_state=2026)
    attr_svd = svd.fit_transform(attr).astype(np.float32)
    svd_feat = sparse.hstack(
        [sparse.csr_matrix(attr_svd), *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
        format="csr",
    )
    eval_xgb(f"SVD{n_comp} + label + degree + sgc2", svd_feat)

    # SVD only (for isolated)
    svd_iso_feat = sparse.csr_matrix(attr_svd)
    proba_svd = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(svd_iso_feat[inner_train], y_all[inner_train], verbose=False)
        proba_svd += m.predict_proba(svd_iso_feat[valid]).astype(np.float32)
    proba_svd /= 3.0
    iso_acc = accuracy_score(y_all[valid][valid_iso], proba_svd[valid_iso].argmax(axis=1))
    print(f"  SVD{n_comp} only (iso acc): {iso_acc:.4f}", flush=True)

# ── KNN with SVD (fast) ──
print("\n=== KNN VIA SVD (FAST) ===", flush=True)
from sklearn.neighbors import NearestNeighbors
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
    eval_xgb(f"KNN-SVD64 k={k}", aug_feat, [2026, 7, 19])

print("\nDone.", flush=True)
