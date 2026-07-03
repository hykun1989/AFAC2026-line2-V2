"""Part 2: APPNP, KNN Label, Focal Loss, class_weight balanced."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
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
print(f"Valid: {len(valid)} ({valid_iso.sum()} iso, {valid_conn.sum()} conn)", flush=True)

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

# LGBM (0.77+ base)
print("LGBM...", flush=True)
lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
lgbm_proba /= 3.0

# Base LGBM+LP
best_base = 0
for w in np.arange(0.10, 0.35, 0.01):
    pred = (w * lgbm_proba + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    if acc > best_base:
        best_base = acc
        best_w = w
iso_base = accuracy_score(y_all[valid][valid_iso], ((best_w * lgbm_proba + (1-best_w) * lp_proba).argmax(axis=1))[valid_iso])
print(f"\nBase LGBM+LP: {best_base:.4f} (w={best_w:.2f}) iso={iso_base:.4f}", flush=True)

# ══════════════════════════════════════════════════════════
# 1. KNN Label features
# ══════════════════════════════════════════════════════════
print("\n=== KNN LABEL FEATURES ===", flush=True)
svd128 = TruncatedSVD(n_components=128, random_state=2026)
attr_svd = svd128.fit_transform(attr).astype(np.float32)

best_overall = best_base
for k in [5, 10, 20]:
    knn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(attr_svd[inner_train])
    knn_idx = knn.kneighbors(attr_svd, return_distance=False)
    rows = np.repeat(np.arange(n_nodes), k)
    cols = y_all[inner_train[knn_idx.ravel()]]
    knn_label = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, class_count))
    knn_label = normalize(knn_label, norm="l1", axis=1, copy=False)

    feat_knn = sparse.hstack([attr, *label_feat, knn_label, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

    lgbm_knn_p = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(feat_knn[inner_train], y_all[inner_train])
        lgbm_knn_p += m.predict_proba(feat_knn[valid]).astype(np.float32)
    lgbm_knn_p /= 3.0

    # LGBM_KNN + LP
    for w in np.arange(0.10, 0.35, 0.02):
        pred = (w * lgbm_knn_p + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_overall:
            best_overall = acc
            print(f"  k={k:2d} LGBM_KNN w={w:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

    # Ensemble: LGBM + LGBM_KNN + LP
    for lw in np.arange(0.05, 0.25, 0.02):
        for kw in np.arange(0.00, 0.15, 0.02):
            pw = 1.0 - lw - kw
            if pw < 0.40:
                continue
            pred = (lw * lgbm_proba + kw * lgbm_knn_p + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            if acc > best_overall:
                best_overall = acc
                print(f"  k={k:2d} L={lw:.2f} K={kw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

# ══════════════════════════════════════════════════════════
# 2. LGBM class_weight balanced
# ══════════════════════════════════════════════════════════
print("\n=== LGBM CLASS_WEIGHT BALANCED ===", flush=True)
lgbm_bal_p = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", class_weight="balanced",
        random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_bal_p += m.predict_proba(feat_base[valid]).astype(np.float32)
lgbm_bal_p /= 3.0

for w in np.arange(0.10, 0.35, 0.02):
    pred = (w * lgbm_bal_p + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    if acc > best_overall:
        best_overall = acc
        print(f"  balanced w={w:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

# Ensemble: LGBM + LGBM_bal + LP
for lw in np.arange(0.05, 0.25, 0.02):
    for bw in np.arange(0.00, 0.15, 0.02):
        pw = 1.0 - lw - bw
        if pw < 0.40:
            continue
        pred = (lw * lgbm_proba + bw * lgbm_bal_p + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_overall:
            best_overall = acc
            print(f"  L={lw:.2f} B={bw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

# ══════════════════════════════════════════════════════════
# 3. Focal Loss XGB
# ══════════════════════════════════════════════════════════
print("\n=== FOCAL LOSS XGB ===", flush=True)

def focal_loss_obj(gamma=2.0):
    def objective(labels, preds):
        labels = labels.astype(int)
        n_class = preds.shape[1]
        max_pred = preds.max(axis=1, keepdims=True)
        exp_pred = np.exp(preds - max_pred)
        probs = exp_pred / exp_pred.sum(axis=1, keepdims=True)
        grad = np.zeros_like(preds)
        hess = np.zeros_like(preds)
        for c in range(n_class):
            y_c = (labels == c).astype(np.float32)
            p_c = np.clip(probs[:, c], 1e-7, 1.0 - 1e-7)
            focal_w = (1.0 - p_c) ** gamma
            grad[:, c] = focal_w * (p_c - y_c)
            hess[:, c] = focal_w * p_c * (1.0 - p_c)
            hess[:, c] = np.maximum(hess[:, c], 1e-6)
        return grad, hess
    return objective

for gamma in [1.0, 2.0, 3.0]:
    focal_p = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            num_class=class_count, tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.set_params(objective=focal_loss_obj(gamma))
        m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
        focal_p += m.predict_proba(feat_base[valid]).astype(np.float32)
    focal_p /= 3.0

    # Focal_XGB + LP
    for w in np.arange(0.05, 0.30, 0.02):
        pred = (w * focal_p + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_overall:
            best_overall = acc
            print(f"  gamma={gamma:.1f} focal w={w:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

    # Focal_XGB + LGBM + LP
    for xw in [0.04, 0.08]:
        for lw in np.arange(0.10, 0.30, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * focal_p + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            if acc > best_overall:
                best_overall = acc
                print(f"  gamma={gamma:.1f} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

# ══════════════════════════════════════════════════════════
# 4. LGBM is_unbalance=True
# ══════════════════════════════════════════════════════════
print("\n=== LGBM IS_UNBALANCE ===", flush=True)
lgbm_ub_p = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", is_unbalance=True,
        random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_ub_p += m.predict_proba(feat_base[valid]).astype(np.float32)
lgbm_ub_p /= 3.0

for w in np.arange(0.10, 0.35, 0.02):
    pred = (w * lgbm_ub_p + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    if acc > best_overall:
        best_overall = acc
        print(f"  unbalance w={w:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

print(f"\n=== SUMMARY ===", flush=True)
print(f"Base LGBM+LP: {best_base:.4f}", flush=True)
print(f"Best found:   {best_overall:.4f}", flush=True)
print(f"Improvement:  {best_overall - best_base:+.4f}", flush=True)

print("\nDone.", flush=True)
