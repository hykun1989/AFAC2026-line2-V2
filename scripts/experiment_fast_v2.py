"""Fast screening: 1 seed, 200 trees for quick iteration."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import lightgbm as lgb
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
n_iso = valid_iso.sum()
n_conn = valid_conn.sum()
print(f"Valid: {len(valid)} ({n_iso} iso, {n_conn} conn)", flush=True)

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
lp98 = lp(inner_train)[valid]

# Features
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
feat_12 = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc1, sgc2], format="csr")

# Directed SGC
out_n = normalize(adj + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
in_n = normalize(adj.T + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_out2 = out_n @ (out_n @ attr)
sgc_in2 = in_n @ (in_n @ attr)
feat_dir = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2, sgc_out2, sgc_in2], format="csr")

# SGC 3-hop
sgc3 = g_norm @ sgc2
feat_3hop = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2, sgc3], format="csr")

# KNN label features
print("KNN...", flush=True)
svd128 = TruncatedSVD(n_components=128, random_state=2026)
attr_svd = svd128.fit_transform(attr).astype(np.float32)
knn = NearestNeighbors(n_neighbors=10, metric="cosine", n_jobs=-1)
knn.fit(attr_svd[inner_train])
knn_idx = knn.kneighbors(attr_svd, return_distance=False)
rows = np.repeat(np.arange(n_nodes), 10)
cols = y_all[inner_train[knn_idx.ravel()]]
knn_label = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_nodes, class_count))
knn_label = normalize(knn_label, norm="l1", axis=1, copy=False)
feat_knn = sparse.hstack([attr, *label_feat, knn_label, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# KNN label with k=5
knn5 = NearestNeighbors(n_neighbors=5, metric="cosine", n_jobs=-1)
knn5.fit(attr_svd[inner_train])
knn5_idx = knn5.kneighbors(attr_svd, return_distance=False)
rows5 = np.repeat(np.arange(n_nodes), 5)
cols5 = y_all[inner_train[knn5_idx.ravel()]]
knn5_label = sparse.csr_matrix((np.ones(len(rows5)), (rows5, cols5)), shape=(n_nodes, class_count))
knn5_label = normalize(knn5_label, norm="l1", axis=1, copy=False)
feat_knn5 = sparse.hstack([attr, *label_feat, knn5_label, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# KNN label k=20
knn20 = NearestNeighbors(n_neighbors=20, metric="cosine", n_jobs=-1)
knn20.fit(attr_svd[inner_train])
knn20_idx = knn20.kneighbors(attr_svd, return_distance=False)
rows20 = np.repeat(np.arange(n_nodes), 20)
cols20 = y_all[inner_train[knn20_idx.ravel()]]
knn20_label = sparse.csr_matrix((np.ones(len(rows20)), (rows20, cols20)), shape=(n_nodes, class_count))
knn20_label = normalize(knn20_label, norm="l1", axis=1, copy=False)
feat_knn20 = sparse.hstack([attr, *label_feat, knn20_label, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

# Structural features
out_deg = np.asarray(adj.sum(axis=1)).ravel()
in_deg = np.asarray(adj.sum(axis=0)).ravel()
struct = sparse.csr_matrix(np.column_stack([
    np.log1p(out_deg), np.log1p(in_deg),
    np.log1p(out_deg + 1) - np.log1p(in_deg + 1),
]))
feat_struct = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2, struct], format="csr")

def quick_eval(name, feat, lp_=None, model="lgbm", n_est=200, max_d=5, lr=0.05, extra=None):
    if lp_ is None:
        lp_ = lp98
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    if model == "lgbm":
        params = dict(n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                      subsample=0.9, colsample_bytree=0.85,
                      objective="multiclass", num_class=class_count,
                      metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
        if extra: params.update(extra)
        m = lgb.LGBMClassifier(**params)
        m.fit(feat[inner_train], y_all[inner_train])
    else:
        params = dict(n_estimators=n_est, max_depth=max_d, learning_rate=lr,
                      subsample=0.9, colsample_bytree=0.85,
                      objective="multi:softprob", num_class=class_count,
                      eval_metric="mlogloss", tree_method="hist",
                      random_state=2026, n_jobs=4)
        if extra: params.update(extra)
        m = xgb.XGBClassifier(**params)
        m.fit(feat[inner_train], y_all[inner_train], verbose=False)
    proba = m.predict_proba(feat[valid]).astype(np.float32)

    best_acc = 0
    best_w = 0
    for w in np.arange(0.02, 0.50, 0.01):
        pred = (w * proba + (1 - w) * lp_).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    pred = (best_w * proba + (1 - best_w) * lp_).argmax(axis=1)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  {name:55s}: {best_acc:.4f} w={best_w:.2f} iso={iso:.4f} conn={conn:.4f}", flush=True)
    return best_acc, proba

# ── FEATURE COMPARISON ──
print("\n=== FEATURES (LGBM 1-seed, 200 trees) ===", flush=True)
quick_eval("base", feat_base)
quick_eval("+sgc1", feat_12)
quick_eval("+dir_sgc", feat_dir)
quick_eval("+sgc3", feat_3hop)
quick_eval("+knn_label_k10", feat_knn)
quick_eval("+knn_label_k5", feat_knn5)
quick_eval("+knn_label_k20", feat_knn20)
quick_eval("+struct", feat_struct)

# ── LGBM HYPERPARAMS ──
print("\n=== LGBM HYPERPARAMS ===", flush=True)
for nl in [31, 63, 127, 255]:
    quick_eval(f"num_leaves={nl}", feat_base, extra={"num_leaves": nl})
for ff in [0.5, 0.6, 0.7, 0.8, 0.9]:
    quick_eval(f"feature_fraction={ff}", feat_base, extra={"feature_fraction": ff})
for bf in [0.5, 0.6, 0.7, 0.8]:
    quick_eval(f"bagging_fraction={bf}", feat_base, extra={"bagging_fraction": bf, "bagging_freq": 5})
for md in [3, 4, 6, 7, -1]:
    quick_eval(f"max_depth={md}", feat_base, max_d=md)
for ne in [300, 500, 750, 1000]:
    quick_eval(f"n_est={ne}", feat_base, n_est=ne)
for lr in [0.01, 0.02, 0.03, 0.05, 0.08]:
    quick_eval(f"lr={lr}", feat_base, lr=lr)

# Combined best
quick_eval("nl=63+ff=0.7+bf=0.7", feat_base, extra={"num_leaves": 63, "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 5})
quick_eval("nl=127+ff=0.7+bf=0.7", feat_base, extra={"num_leaves": 127, "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 5})

# ── LP ALPHA ──
print("\n=== LP ALPHA ===", flush=True)
for alpha in [0.85, 0.90, 0.92, 0.94, 0.96, 0.98]:
    lp_a = lp(inner_train, alpha=alpha)[valid]
    quick_eval(f"LP a={alpha}", feat_base, lp_=lp_a)

# ── APPNP POST-PROCESSING ──
print("\n=== APPNP ON LGBM ===", flush=True)
# Get LGBM proba first
m = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                        subsample=0.9, colsample_bytree=0.85,
                        objective="multiclass", num_class=class_count,
                        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
m.fit(feat_base[inner_train], y_all[inner_train])
lgbm_p = m.predict_proba(feat_base[valid]).astype(np.float32)

for alpha in [0.05, 0.10, 0.15, 0.20, 0.30]:
    for n_iter in [10, 20, 50]:
        g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
        H = lgbm_p.copy()
        for _ in range(n_iter):
            H = (1.0 - alpha) * g.dot(H) + alpha * lgbm_p
        pred = H.argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        conn = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
        print(f"  APPNP a={alpha:.2f} n={n_iter:3d}: {acc:.4f} iso={iso:.4f} conn={conn:.4f}", flush=True)

# ── 3-WAY ENSEMBLE FINE GRID ──
print("\n=== 3-WAY FINE GRID ===", flush=True)
# XGB proba
xgb_m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                           subsample=0.9, colsample_bytree=0.85,
                           objective="multi:softprob", num_class=class_count,
                           eval_metric="mlogloss", tree_method="hist",
                           random_state=2026, n_jobs=4)
xgb_m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_p = xgb_m.predict_proba(feat_base[valid]).astype(np.float32)

best = 0
for xw in np.arange(0.00, 0.15, 0.01):
    for lw in np.arange(0.10, 0.35, 0.01):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_p + lw * lgbm_p + pw * lp98).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best:
            best = acc
            bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            bc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
            bcfg = f"X={xw:.2f} L={lw:.2f} P={pw:.2f}"
print(f"  Best 3-way: {best:.4f} ({bcfg}) iso={bi:.4f} conn={bc:.4f}", flush=True)

# ── 3-WAY WITH KNN FEATURES ──
print("\n=== 3-WAY WITH KNN FEATURES ===", flush=True)
for fname, feat in [("knn5", feat_knn5), ("knn10", feat_knn), ("knn20", feat_knn20)]:
    lp_ = lgb.LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                              subsample=0.9, colsample_bytree=0.85,
                              objective="multiclass", num_class=class_count,
                              metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
    lp_.fit(feat[inner_train], y_all[inner_train])
    lp_p = lp_.predict_proba(feat[valid]).astype(np.float32)

    xp = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                            subsample=0.9, colsample_bytree=0.85,
                            objective="multi:softprob", num_class=class_count,
                            eval_metric="mlogloss", tree_method="hist",
                            random_state=2026, n_jobs=4)
    xp.fit(feat[inner_train], y_all[inner_train], verbose=False)
    xp_p = xp.predict_proba(feat[valid]).astype(np.float32)

    best2 = 0
    for xw in [0.00, 0.04, 0.08]:
        for lw in np.arange(0.10, 0.30, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * xp_p + lw * lp_p + pw * lp98).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best2:
                best2 = acc
                bi2 = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                bcfg2 = f"X={xw:.2f} L={lw:.2f} P={pw:.2f}"
    print(f"  {fname}: {best2:.4f} ({bcfg2}) iso={bi2:.4f}", flush=True)

# ── PER-GROUP ENSEMBLE ──
print("\n=== PER-GROUP ENSEMBLE ===", flush=True)
# Try different weights for iso vs connected
best_pg = 0
for iso_lgbm in np.arange(0.05, 0.50, 0.05):
    for iso_lp in np.arange(0.50, 0.95, 0.05):
        iso_xgb = 1.0 - iso_lgbm - iso_lp
        if iso_xgb < -0.01:
            continue
        for conn_lgbm in np.arange(0.10, 0.35, 0.05):
            for conn_lp in np.arange(0.60, 0.90, 0.05):
                conn_xgb = 1.0 - conn_lgbm - conn_lp
                if conn_xgb < -0.01:
                    continue
                pred = np.zeros(len(valid), dtype=int)
                # ISO
                iso_pred = (iso_xgb * xgb_p[valid_iso] + iso_lgbm * lgbm_p[valid_iso] + iso_lp * lp98[valid_iso]).argmax(axis=1)
                pred[valid_iso] = iso_pred
                # CONN
                conn_pred = (conn_xgb * xgb_p[valid_conn] + conn_lgbm * lgbm_p[valid_conn] + conn_lp * lp98[valid_conn]).argmax(axis=1)
                pred[valid_conn] = conn_pred
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_pg:
                    best_pg = acc
                    bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                    bc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
                    bcfg = f"iso(X={iso_xgb:.2f} L={iso_lgbm:.2f} P={iso_lp:.2f}) conn(X={conn_xgb:.2f} L={conn_lgbm:.2f} P={conn_lp:.2f})"
    print(f"  iso_lgbm={iso_lgbm:.2f}: best={best_pg:.4f}", flush=True)
print(f"  Best per-group: {best_pg:.4f} ({bcfg}) iso={bi:.4f} conn={bc:.4f}", flush=True)

print("\nDone.", flush=True)
