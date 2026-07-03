"""Breakthrough experiments: close 0.7678 -> 0.78 gap."""
import sys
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

# Base features (current best)
feat_base = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

# Extended features: +SGC 1-hop
feat_12 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_1hop, sgc_2hop],
    format="csr",
)

# Directed SGC
out_norm = normalize(adj + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
in_norm = normalize(adj.T + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_out_2 = out_norm @ (out_norm @ attr)
sgc_in_2 = in_norm @ (in_norm @ attr)
feat_dir = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_out_2, sgc_in_2],
    format="csr",
)

# SGC 3-hop
sgc_3hop = g_norm @ sgc_2hop
feat_3hop = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_3hop],
    format="csr",
)

# Structural features
out_deg = np.asarray(adj.sum(axis=1)).ravel()
in_deg = np.asarray(adj.sum(axis=0)).ravel()
struct = sparse.csr_matrix(np.column_stack([
    np.log1p(out_deg), np.log1p(in_deg),
    np.log1p(out_deg + 1) - np.log1p(in_deg + 1),
]))
feat_struct = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, struct],
    format="csr",
)

# KNN label features (for isolated nodes)
from sklearn.neighbors import NearestNeighbors
print("Building KNN label features...", flush=True)
svd128 = TruncatedSVD(n_components=128, random_state=2026)
attr_svd128 = svd128.fit_transform(attr).astype(np.float32)
knn = NearestNeighbors(n_neighbors=10, metric="cosine", n_jobs=-1)
knn.fit(attr_svd128[inner_train])
knn_idx = knn.kneighbors(attr_svd128, return_distance=False)

rows = np.repeat(np.arange(n_nodes), 10)
cols = y_all[inner_train[knn_idx.ravel()]]
vals = np.ones(len(rows), dtype=np.float32)
knn_label = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, class_count))
knn_label = normalize(knn_label, norm="l1", axis=1, copy=False)

feat_knn = sparse.hstack(
    [attr, *label_features, knn_label, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

def eval_model(name, feat, lp=None, model_type="lgbm", n_est=500, max_d=5, lr=0.03,
               seeds=[2026, 7, 19], extra_params=None):
    if lp is None:
        lp = lp_proba
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in seeds:
        if model_type == "xgb":
            params = dict(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.9, colsample_bytree=0.85,
                objective="multi:softprob", num_class=class_count,
                eval_metric="mlogloss", tree_method="hist",
                random_state=s, n_jobs=4,
            )
            if extra_params:
                params.update(extra_params)
            m = xgb.XGBClassifier(**params)
            m.fit(feat[inner_train], y_all[inner_train], verbose=False)
        else:
            params = dict(
                n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                subsample=0.9, colsample_bytree=0.85,
                objective="multiclass", num_class=class_count,
                metric="multi_logloss",
                random_state=s, n_jobs=4, verbose=-1,
            )
            if extra_params:
                params.update(extra_params)
            m = lgb.LGBMClassifier(**params)
            m.fit(feat[inner_train], y_all[inner_train])
        proba += m.predict_proba(feat[valid]).astype(np.float32)
    proba /= len(seeds)

    best_acc = 0
    best_w = 0
    for w in np.arange(0.02, 0.50, 0.01):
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

# ── 1. Feature comparison with LGBM ──
print("\n=== FEATURE COMPARISON (LGBM depth=5, 500 trees) ===", flush=True)
eval_model("LGBM base (attr+label+degree+sgc2)", feat_base)
eval_model("LGBM + SGC 1-hop", feat_12)
eval_model("LGBM + directed SGC", feat_dir)
eval_model("LGBM + SGC 3-hop", feat_3hop)
eval_model("LGBM + struct", feat_struct)
eval_model("LGBM + KNN label", feat_knn)

# ── 2. LGBM hyperparameter tuning ──
print("\n=== LGBM HYPERPARAMS ===", flush=True)
for nl in [31, 63, 127]:
    eval_model(f"LGBM num_leaves={nl}", feat_base, extra_params={"num_leaves": nl})
for ff in [0.6, 0.7, 0.8, 0.9]:
    eval_model(f"LGBM feature_fraction={ff}", feat_base, extra_params={"feature_fraction": ff})
for bf in [0.6, 0.7, 0.8]:
    eval_model(f"LGBM bagging_fraction={bf}", feat_base, extra_params={"bagging_fraction": bf, "bagging_freq": 5})
for md in [3, 4, 6, 7]:
    eval_model(f"LGBM max_depth={md}", feat_base, max_d=md)
for ne in [750, 1000]:
    eval_model(f"LGBM n_est={ne}", feat_base, n_est=ne)

# ── 3. LP alpha tuning ──
print("\n=== LP ALPHA TUNING ===", flush=True)
for alpha in [0.90, 0.92, 0.94, 0.96, 0.98]:
    lp_a = lp_scores(inner_train, alpha=alpha)[valid]
    eval_model(f"LGBM + LP alpha={alpha}", feat_base, lp=lp_a)

# ── 4. 3-way ensemble with finer grid ──
print("\n=== 3-WAY ENSEMBLE FINE GRID ===", flush=True)
# Get LGBM proba with best config
lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85, num_leaves=31,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss",
        random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_base[inner_train], y_all[inner_train])
    lgbm_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
lgbm_proba /= 3.0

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

best_3way = 0
best_cfg = ""
for xgb_w in np.arange(0.00, 0.20, 0.02):
    for lgbm_w in np.arange(0.10, 0.35, 0.02):
        lp_w = 1.0 - xgb_w - lgbm_w
        if lp_w < 0.40:
            continue
        pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_3way:
            best_3way = acc
            best_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            best_conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
            best_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
print(f"  Best 3-way: {best_3way:.4f} ({best_cfg}) iso={best_iso:.4f} conn={best_conn:.4f}", flush=True)

# ── 5. 3-way with different features ──
print("\n=== 3-WAY WITH DIFFERENT FEATURES ===", flush=True)
for feat_name, feat in [("feat_12", feat_12), ("feat_dir", feat_dir), ("feat_knn", feat_knn)]:
    lgbm_p = np.zeros((len(valid), class_count), dtype=np.float32)
    xgb_p = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        ml = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss",
            random_state=s, n_jobs=4, verbose=-1,
        )
        ml.fit(feat[inner_train], y_all[inner_train])
        lgbm_p += ml.predict_proba(feat[valid]).astype(np.float32)

        mx = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        mx.fit(feat[inner_train], y_all[inner_train], verbose=False)
        xgb_p += mx.predict_proba(feat[valid]).astype(np.float32)
    lgbm_p /= 3.0
    xgb_p /= 3.0

    best_acc = 0
    for xgb_w in [0.00, 0.04, 0.08]:
        for lgbm_w in np.arange(0.10, 0.30, 0.02):
            lp_w = 1.0 - xgb_w - lgbm_w
            if lp_w < 0.40:
                continue
            pred = (xgb_w * xgb_p + lgbm_w * lgbm_p + lp_w * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_acc:
                best_acc = acc
                b_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                b_conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
                b_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} LP={lp_w:.2f}"
    print(f"  {feat_name}: {best_acc:.4f} ({b_cfg}) iso={b_iso:.4f} conn={b_conn:.4f}", flush=True)

# ── 6. Multiple LP alphas in ensemble ──
print("\n=== MULTI-LP ENSEMBLE ===", flush=True)
lp_multi = {}
for alpha in [0.85, 0.90, 0.95, 0.98]:
    lp_multi[alpha] = lp_scores(inner_train, alpha=alpha)[valid]

best_multi = 0
for lgbm_w in np.arange(0.10, 0.30, 0.02):
    for a85 in np.arange(0.0, 0.15, 0.05):
        for a90 in np.arange(0.0, 0.15, 0.05):
            for a95 in np.arange(0.0, 0.20, 0.05):
                a98 = 1.0 - lgbm_w - a85 - a90 - a95
                if a98 < 0.30:
                    continue
                pred = (lgbm_w * lgbm_proba
                        + a85 * lp_multi[0.85]
                        + a90 * lp_multi[0.90]
                        + a95 * lp_multi[0.95]
                        + a98 * lp_multi[0.98]).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_multi:
                    best_multi = acc
                    b_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                    b_cfg = f"LGBM={lgbm_w:.2f} a85={a85:.2f} a90={a90:.2f} a95={a95:.2f} a98={a98:.2f}"
    print(f"  lgbm_w={lgbm_w:.2f}: best={best_multi:.4f}", flush=True)
print(f"  Best multi-LP: {best_multi:.4f} ({b_cfg}) iso={b_iso:.4f}", flush=True)

# ── 7. CatBoost (if available) ──
try:
    from catboost import CatBoostClassifier
    print("\n=== CATBOOST ===", flush=True)
    cat_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = CatBoostClassifier(
            iterations=500, depth=5, learning_rate=0.03,
            loss_function='MultiClass', random_seed=s,
            verbose=0, thread_count=4,
        )
        m.fit(feat_base[inner_train], y_all[inner_train])
        cat_proba += m.predict_proba(feat_base[valid]).astype(np.float32)
    cat_proba /= 3.0

    # CatBoost + LP
    best_cat = 0
    for w in np.arange(0.05, 0.40, 0.01):
        pred = (w * cat_proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_cat:
            best_cat = acc
            b_w = w
    print(f"  CatBoost+LP: {best_cat:.4f} (w={b_w:.2f})", flush=True)

    # 4-way: XGB + LGBM + CatBoost + LP
    best_4way = 0
    for xgb_w in [0.00, 0.04]:
        for lgbm_w in np.arange(0.10, 0.25, 0.03):
            for cat_w in np.arange(0.05, 0.20, 0.03):
                lp_w = 1.0 - xgb_w - lgbm_w - cat_w
                if lp_w < 0.35:
                    continue
                pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + cat_w * cat_proba + lp_w * lp_proba).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_4way:
                    best_4way = acc
                    b_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                    b_cfg = f"XGB={xgb_w:.2f} LGBM={lgbm_w:.2f} CAT={cat_w:.2f} LP={lp_w:.2f}"
    print(f"  Best 4-way: {best_4way:.4f} ({b_cfg}) iso={b_iso:.4f}", flush=True)
except ImportError:
    print("\nCatBoost not available, skipping", flush=True)

# ── 8. APPNP post-processing ──
print("\n=== APPNP POST-PROCESSING ===", flush=True)
def appnp(predictions, alpha=0.1, n_iter=20):
    g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
    H = predictions.copy()
    for _ in range(n_iter):
        H = (1.0 - alpha) * g.dot(H) + alpha * predictions
    return H

for alpha in [0.05, 0.10, 0.15, 0.20]:
    for n_iter in [10, 20, 50]:
        smoothed = appnp(lgbm_proba, alpha=alpha, n_iter=n_iter)
        pred = smoothed.argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        print(f"  APPNP a={alpha:.2f} iter={n_iter}: {acc:.4f} iso={iso_acc:.4f}", flush=True)

# Also try APPNP on the 3-way ensemble
best_3way_appnp = 0
for xgb_w in [0.04]:
    for lgbm_w in [0.18]:
        lp_w = 1.0 - xgb_w - lgbm_w
        ensemble = xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * lp_proba
        for alpha in [0.05, 0.10, 0.15]:
            smoothed = appnp(ensemble, alpha=alpha, n_iter=20)
            pred = smoothed.argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_3way_appnp:
                best_3way_appnp = acc
                b_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                b_cfg = f"a={alpha:.2f}"
print(f"  Best 3-way+APPNP: {best_3way_appnp:.4f} ({b_cfg}) iso={b_iso:.4f}", flush=True)

print("\nDone.", flush=True)
