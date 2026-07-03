"""Test improvements on top of 0.7708 3-way ensemble (XGB+LGBM+LP)."""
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

# Features (0.77+ base)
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

# LGBM (3 seeds)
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

# XGB (3 seeds)
print("XGB...", flush=True)
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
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
xgb_proba /= 3.0

# Find best 3-way weights (wide search)
print("Searching 3-way weights...", flush=True)
best_base = 0
for xw in np.arange(0.00, 0.30, 0.02):
    for lw in np.arange(0.00, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0:
            continue
        pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_base:
            best_base = acc
            best_xw = xw
            best_lw = lw
best_pw = 1.0 - best_xw - best_lw
print(f"Base 3-way: {best_base:.4f} (X={best_xw:.2f} L={best_lw:.2f} P={best_pw:.2f})", flush=True)

best_overall = best_base

# ══════════════════════════════════════════════════════════
# 1. KNN Label features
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

    # 3-way: XGB(base) + LGBM(knn) + LP
    for xw in [0.00, 0.04, 0.08]:
        for lw in np.arange(0.10, 0.35, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * xgb_proba + lw * lgbm_knn_p + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            if acc > best_overall:
                best_overall = acc
                print(f"  k={k:2d} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} *** NEW BEST ***", flush=True)

    # 4-way: XGB + LGBM(base) + LGBM(knn) + LP
    for xw in [0.00, 0.04]:
        for lw in np.arange(0.05, 0.25, 0.02):
            for kw in np.arange(0.00, 0.15, 0.02):
                pw = 1.0 - xw - lw - kw
                if pw < 0.40:
                    continue
                pred = (xw * xgb_proba + lw * lgbm_proba + kw * lgbm_knn_p + pw * lp_proba).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                if acc > best_overall:
                    best_overall = acc
                    print(f"  k={k:2d} 4way X={xw:.2f} L={lw:.2f} K={kw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 2. LGBM class_weight balanced
# ══════════════════════════════════════════════════════════
print("\n=== LGBM BALANCED ===", flush=True)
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
    for lw in np.arange(0.10, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_bal_p + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        if acc > best_overall:
            best_overall = acc
            print(f"  balanced X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

# Mix: LGBM(base) + LGBM(balanced) + LP
for lw in np.arange(0.05, 0.25, 0.02):
    for bw in np.arange(0.00, 0.15, 0.02):
        pw = 1.0 - lw - bw
        if pw < 0.40:
            continue
        pred = (lw * lgbm_proba + bw * lgbm_bal_p + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_overall:
            best_overall = acc
            print(f"  L={lw:.2f} B={bw:.2f} P={pw:.2f}: {acc:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 3. LGBM is_unbalance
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

for xw in [0.00, 0.04]:
    for lw in np.arange(0.10, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_ub_p + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_overall:
            best_overall = acc
            print(f"  unbalance X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 4. Different LGBM hyperparams
# ══════════════════════════════════════════════════════════
print("\n=== LGBM HYPERPARAMS ===", flush=True)
for params_name, params in [
    ("nl=63", {"num_leaves": 63}),
    ("nl=127", {"num_leaves": 127}),
    ("ff=0.7", {"feature_fraction": 0.7}),
    ("ff=0.7+bf=0.7", {"feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 5}),
    ("nl=63+ff=0.7", {"num_leaves": 63, "feature_fraction": 0.7}),
    ("min_data=20", {"min_data_in_leaf": 20}),
    ("min_data=50", {"min_data_in_leaf": 50}),
]:
    lgbm_hp_p = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss",
            random_state=s, n_jobs=4, verbose=-1, **params,
        )
        m.fit(feat_base[inner_train], y_all[inner_train])
        lgbm_hp_p += m.predict_proba(feat_base[valid]).astype(np.float32)
    lgbm_hp_p /= 3.0

    for xw in [0.00, 0.04]:
        for lw in np.arange(0.10, 0.30, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * xgb_proba + lw * lgbm_hp_p + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_overall:
                best_overall = acc
                print(f"  {params_name} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} ***", flush=True)

# ══════════════════════════════════════════════════════════
# 5. Multi-LP ensemble
# ══════════════════════════════════════════════════════════
print("\n=== MULTI-LP ===", flush=True)
lp_multi = {}
for alpha in [0.85, 0.90, 0.95, 0.98]:
    lp_multi[alpha] = lp(inner_train, alpha=alpha)[valid]

for xw in [0.00, 0.04]:
    for lw in np.arange(0.10, 0.25, 0.02):
        for a85 in np.arange(0.0, 0.10, 0.05):
            for a90 in np.arange(0.0, 0.10, 0.05):
                pw = 1.0 - xw - lw - a85 - a90
                if pw < 0.30:
                    continue
                pred = (xw * xgb_proba + lw * lgbm_proba
                        + a85 * lp_multi[0.85] + a90 * lp_multi[0.90]
                        + pw * lp_proba).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_overall:
                    best_overall = acc
                    print(f"  X={xw:.2f} L={lw:.2f} a85={a85:.2f} a90={a90:.2f} a98={pw:.2f}: {acc:.4f} ***", flush=True)

print(f"\n=== SUMMARY ===", flush=True)
print(f"Base 3-way:  {best_base:.4f}", flush=True)
print(f"Best found:  {best_overall:.4f}", flush=True)
print(f"Improvement: {best_overall - best_base:+.4f}", flush=True)
print("\nDone.", flush=True)
