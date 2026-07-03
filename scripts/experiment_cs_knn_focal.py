"""Test C&S, KNN Label, Focal Loss on top of 0.77+ 3-way ensemble."""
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

# ── Features (0.77+ base) ──
tls = sparse.csr_matrix(
    (np.ones(len(inner_train), dtype=np.float32),
     (inner_train, y_all[inner_train])),
    shape=(n_nodes, class_count),
)
label_feat = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc1 = g_norm @ attr
sgc2 = g_norm @ sgc1

feat_base = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# ── LP ──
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
lp_full = lp(inner_train)  # full graph LP for C&S

# ── 3-way ensemble (0.77+ base) ──
print("LGBM...", flush=True)
lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
lgbm_full = np.zeros((n_nodes, class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
    lgbm_full += m.predict_proba(feat_base).astype(np.float32)
lgbm_proba /= 3.0
lgbm_full /= 3.0

print("XGB...", flush=True)
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
xgb_full = np.zeros((n_nodes, class_count), dtype=np.float32)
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
    xgb_full += m.predict_proba(feat_base).astype(np.float32)
xgb_proba /= 3.0
xgb_full /= 3.0

# Find best 3-way weights
print("Searching 3-way weights...", flush=True)
best_3way = 0
for xw in np.arange(0.00, 0.20, 0.02):
    for lw in np.arange(0.10, 0.35, 0.01):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_3way:
            best_3way = acc
            best_xw = xw
            best_lw = lw
best_pw = 1.0 - best_xw - best_lw
print(f"  Base 3-way: {best_3way:.4f} (X={best_xw:.2f} L={best_lw:.2f} P={best_pw:.2f})", flush=True)

# Full graph ensemble
ensemble_full = best_xw * xgb_full + best_lw * lgbm_full + best_pw * lp_full
ensemble_valid = best_xw * xgb_proba + best_lw * lgbm_proba + best_pw * lp_proba

# ══════════════════════════════════════════════════════════
# 1. Correct & Smooth post-processing
# ══════════════════════════════════════════════════════════
print("\n=== C&S POST-PROCESSING ===", flush=True)

def correct_and_smooth(base_pred_full, train_idx, valid_idx, alpha=0.8, iters=50):
    """C&S: propagate residuals then smooth predictions."""
    n = base_pred_full.shape[0]
    g = graph + sparse.eye(n, format="csr")
    g = normalize(g, norm="l1", axis=1, copy=False)

    # One-hot labels
    Y = np.zeros((n, class_count), dtype=np.float32)
    Y[train_idx, y_all[train_idx].astype(int)] = 1.0

    # Stage 1: Correct — propagate residuals
    E = np.zeros((n, class_count), dtype=np.float32)
    E[train_idx] = Y[train_idx] - base_pred_full[train_idx]
    E_prop = E.copy()
    for _ in range(iters):
        E_prop = alpha * g.dot(E_prop) + (1.0 - alpha) * E
        E_prop[train_idx] = E[train_idx]
    corrected = base_pred_full + E_prop

    # Stage 2: Smooth
    S = corrected.copy()
    S[train_idx] = Y[train_idx]
    for _ in range(iters):
        S = alpha * g.dot(S) + (1.0 - alpha) * corrected
        S[train_idx] = Y[train_idx]

    return S[valid_idx]

for alpha in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    for iters in [20, 50, 100]:
        cs_pred = correct_and_smooth(ensemble_full, inner_train, valid, alpha=alpha, iters=iters)
        pred = cs_pred.argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
        print(f"  C&S a={alpha:.2f} iters={iters:3d}: {acc:.4f} iso={iso:.4f} conn={conn:.4f}", flush=True)

# C&S on LGBM-only ensemble
print("\n  C&S on LGBM+LP (no XGB):", flush=True)
lgbm_lp_full = best_lw / (best_lw + best_pw) * lgbm_full + best_pw / (best_lw + best_pw) * lp_full
for alpha in [0.5, 0.7, 0.8, 0.9]:
    cs_pred = correct_and_smooth(lgbm_lp_full, inner_train, valid, alpha=alpha, iters=50)
    pred = cs_pred.argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    print(f"    C&S a={alpha:.2f}: {acc:.4f} iso={iso:.4f}", flush=True)

# ══════════════════════════════════════════════════════════
# 2. APPNP post-processing
# ══════════════════════════════════════════════════════════
print("\n=== APPNP POST-PROCESSING ===", flush=True)
# APPNP needs full-graph predictions, not just valid subset
for alpha in [0.05, 0.10, 0.15, 0.20, 0.30]:
    g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
    H = ensemble_full.copy()
    for _ in range(20):
        H = (1.0 - alpha) * g.dot(H) + alpha * ensemble_full
    pred = H[valid].argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  APPNP a={alpha:.2f}: {acc:.4f} iso={iso:.4f} conn={conn:.4f}", flush=True)

# ══════════════════════════════════════════════════════════
# 3. KNN Label features
# ══════════════════════════════════════════════════════════
print("\n=== KNN LABEL FEATURES ===", flush=True)
svd128 = TruncatedSVD(n_components=128, random_state=2026)
attr_svd = svd128.fit_transform(attr).astype(np.float32)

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
        if acc > best_3way:
            print(f"  k={k:2d} LGBM_KNN w={w:.2f}: {acc:.4f} *** BEATS BASE ***", flush=True)
        else:
            pass  # skip verbose output

    # 4-way: XGB + LGBM + LGBM_KNN + LP
    for xw in [0.00, 0.04]:
        for lw in np.arange(0.05, 0.25, 0.02):
            for kw in np.arange(0.00, 0.15, 0.02):
                pw = 1.0 - xw - lw - kw
                if pw < 0.40:
                    continue
                pred = (xw * xgb_proba + lw * lgbm_proba + kw * lgbm_knn_p + pw * lp_proba).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_3way:
                    bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                    bc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
                    print(f"  k={k:2d} 4-way X={xw:.2f} L={lw:.2f} K={kw:.2f} P={pw:.2f}: {acc:.4f} iso={bi:.4f} conn={bc:.4f} ***", flush=True)
                    best_4way = acc
                    best_4way_cfg = (xw, lw, kw, pw, k)

# Print best 4-way if found
if 'best_4way' in dir():
    print(f"\n  Best 4-way: {best_4way:.4f} X={best_4way_cfg[0]:.2f} L={best_4way_cfg[1]:.2f} K={best_4way_cfg[2]:.2f} P={best_4way_cfg[3]:.2f} k={best_4way_cfg[4]}", flush=True)

# ══════════════════════════════════════════════════════════
# 4. Focal Loss XGBoost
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
    focal_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            num_class=class_count, tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.set_params(objective=focal_loss_obj(gamma))
        m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
        focal_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
    focal_proba /= 3.0

    # Focal_XGB + LP
    for w in np.arange(0.05, 0.30, 0.02):
        pred = (w * focal_proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_3way:
            print(f"  gamma={gamma:.1f} Focal_XGB w={w:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

    # 3-way: Focal_XGB + LGBM + LP
    for xw in [0.04, 0.08]:
        for lw in np.arange(0.10, 0.30, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * focal_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_3way:
                bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                print(f"  gamma={gamma:.1f} 3-way X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={bi:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 5. LGBM class_weight balanced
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

for xw in [0.00, 0.04]:
    for lw in np.arange(0.10, 0.35, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_bal_p + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_3way:
            print(f"  balanced X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 6. Combined: KNN Label + C&S
# ══════════════════════════════════════════════════════════
print("\n=== KNN LABEL + C&S ===", flush=True)
if 'best_4way_cfg' in dir():
    k = best_4way_cfg[4]
    xw, lw, kw, pw = best_4way_cfg[:4]
    # Build full-graph KNN label
    knn = NearestNeighbors(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(attr_svd[inner_train])
    knn_idx_full = knn.kneighbors(attr_svd, return_distance=False)
    rows = np.repeat(np.arange(n_nodes), k)
    cols = y_all[inner_train[knn_idx_full.ravel()]]
    knn_label_full = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, class_count))
    knn_label_full = normalize(knn_label_full, norm="l1", axis=1, copy=False)
    feat_knn_full = sparse.hstack([attr, *label_feat, knn_label_full, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

    lgbm_knn_full = np.zeros((n_nodes, class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(feat_knn_full[inner_train], y_all[inner_train])
        lgbm_knn_full += m.predict_proba(feat_knn_full).astype(np.float32)
    lgbm_knn_full /= 3.0

    ensemble4_full = xw * xgb_full + lw * lgbm_full + kw * lgbm_knn_full + pw * lp_full
    for alpha in [0.5, 0.7, 0.8, 0.9]:
        cs_pred = correct_and_smooth(ensemble4_full, inner_train, valid, alpha=alpha, iters=50)
        pred = cs_pred.argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        print(f"  4-way+C&S a={alpha:.2f}: {acc:.4f} iso={iso:.4f}", flush=True)

print("\nDone.", flush=True)
