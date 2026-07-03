"""Deep EDA: error analysis, feature importance, improvement directions."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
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

# ── 1. Class distribution ──
print("\n=== CLASS DISTRIBUTION ===", flush=True)
train_dist = np.bincount(y_all[inner_train], minlength=class_count)
valid_dist = np.bincount(y_all[valid], minlength=class_count)
iso_dist = np.bincount(y_all[valid][valid_iso], minlength=class_count)
conn_dist = np.bincount(y_all[valid][valid_conn], minlength=class_count)
for c in range(class_count):
    print(f"  Class {c}: train={train_dist[c]:5d} ({train_dist[c]/len(inner_train)*100:.1f}%) "
          f"valid={valid_dist[c]:4d} iso={iso_dist[c]:3d} ({iso_dist[c]/max(valid_dist[c],1)*100:.0f}%) "
          f"conn={conn_dist[c]:4d}", flush=True)

# ── 2. Features ──
print("\n=== BUILDING FEATURES ===", flush=True)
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

# KNN label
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

# LGBM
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

# XGB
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

# Best ensemble
best_acc = 0
for xw in np.arange(0.00, 0.20, 0.02):
    for lw in np.arange(0.10, 0.35, 0.01):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_xw = xw
            best_lw = lw

best_ensemble = (best_xw * xgb_proba + best_lw * lgbm_proba + (1-best_xw-best_lw) * lp_proba)
pred_ens = best_ensemble.argmax(axis=1)
print(f"\nBest 3-way: {best_acc:.4f} (X={best_xw:.2f} L={best_lw:.2f} P={1-best_xw-best_lw:.2f})", flush=True)

# ── 3. Error analysis ──
print("\n=== ERROR ANALYSIS ===", flush=True)
errors = pred_ens != y_all[valid]
print(f"Total errors: {errors.sum()}/{len(valid)} ({errors.sum()/len(valid)*100:.1f}%)", flush=True)
print(f"  Iso errors: {(errors & valid_iso).sum()}/{valid_iso.sum()} ({(errors & valid_iso).sum()/valid_iso.sum()*100:.1f}%)", flush=True)
print(f"  Conn errors: {(errors & valid_conn).sum()}/{valid_conn.sum()} ({(errors & valid_conn).sum()/valid_conn.sum()*100:.1f}%)", flush=True)

cm = confusion_matrix(y_all[valid], pred_ens)
print("\nConfusion matrix (rows=true, cols=pred):", flush=True)
for i in range(class_count):
    row = " ".join(f"{cm[i,j]:4d}" for j in range(class_count))
    print(f"  {i}: {row}", flush=True)

print("\nPer-class accuracy:", flush=True)
for c in range(class_count):
    mask = y_all[valid] == c
    if mask.sum() == 0:
        continue
    acc_c = (pred_ens[mask] == c).sum() / mask.sum()
    iso_c = (valid_iso & mask).sum()
    conn_c = (valid_conn & mask).sum()
    print(f"  Class {c}: {acc_c:.3f} ({mask.sum()} samples, {iso_c} iso, {conn_c} conn)", flush=True)

# ── 4. Confidence analysis ──
print("\n=== CONFIDENCE ===", flush=True)
max_proba = best_ensemble.max(axis=1)
for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    mask = max_proba >= threshold
    if mask.sum() == 0:
        continue
    acc_t = accuracy_score(y_all[valid][mask], pred_ens[mask])
    print(f"  >= {threshold:.1f}: {mask.sum():5d} samples, acc={acc_t:.4f}", flush=True)

low_conf = max_proba < 0.5
if low_conf.sum() > 0:
    print(f"\nLow conf (<0.5): {low_conf.sum()} samples, acc={accuracy_score(y_all[valid][low_conf], pred_ens[low_conf]):.4f}", flush=True)

# ── 5. Model disagreement ──
print("\n=== DISAGREEMENT ===", flush=True)
lp_pred = lp_proba.argmax(axis=1)
lgbm_pred = lgbm_proba.argmax(axis=1)
xgb_pred = xgb_proba.argmax(axis=1)
all_agree = (lp_pred == lgbm_pred) & (lp_pred == xgb_pred)
print(f"All 3 agree: {all_agree.sum()} ({all_agree.sum()/len(valid)*100:.1f}%)", flush=True)
if all_agree.sum() > 0:
    print(f"  Agree acc: {accuracy_score(y_all[valid][all_agree], pred_ens[all_agree]):.4f}", flush=True)
disagree = ~all_agree
if disagree.sum() > 0:
    print(f"  Disagree acc: {accuracy_score(y_all[valid][disagree], pred_ens[disagree]):.4f}", flush=True)

# ── 6. LGBM + KNN features ──
print("\n=== LGBM + KNN LABEL ===", flush=True)
lgbm_knn_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = lgb.LGBMClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
    )
    m.fit(feat_knn[inner_train], y_all[inner_train])
    lgbm_knn_proba += m.predict_proba(feat_knn[valid]).astype(np.float32)
lgbm_knn_proba /= 3.0

best_knn = 0
for xw in [0.00, 0.04]:
    for lw in np.arange(0.10, 0.35, 0.01):
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_knn_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_knn:
            best_knn = acc
            bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            bcfg = f"X={xw:.2f} L={lw:.2f} P={pw:.2f}"
print(f"  Best: {best_knn:.4f} ({bcfg}) iso={bi:.4f}", flush=True)

# ── 7. 4-model ensemble ──
print("\n=== 4-MODEL ENSEMBLE ===", flush=True)
best_4way = 0
for xw in [0.00, 0.04]:
    for lw in np.arange(0.05, 0.25, 0.02):
        for kw in np.arange(0.00, 0.15, 0.02):
            pw = 1.0 - xw - lw - kw
            if pw < 0.40:
                continue
            pred = (xw * xgb_proba + lw * lgbm_proba + kw * lgbm_knn_proba + pw * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_4way:
                best_4way = acc
                bi = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                bcfg = f"X={xw:.2f} L={lw:.2f} K={kw:.2f} P={pw:.2f}"
print(f"  Best: {best_4way:.4f} ({bcfg}) iso={bi:.4f}", flush=True)

# ── 8. APPNP ──
print("\n=== APPNP ===", flush=True)
for alpha in [0.05, 0.10, 0.15, 0.20]:
    g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
    H = best_ensemble.copy()
    for _ in range(20):
        H = (1.0 - alpha) * g.dot(H) + alpha * best_ensemble
    pred = H.argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    print(f"  a={alpha:.2f}: {acc:.4f} iso={iso:.4f}", flush=True)

# ── 9. Multi-LP ──
print("\n=== MULTI-LP ===", flush=True)
for alpha in [0.80, 0.85, 0.90, 0.92, 0.94, 0.96, 0.98]:
    lp_a = lp(inner_train, alpha=alpha)[valid]
    pred = (best_lw * lgbm_proba + (1-best_lw) * lp_a).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    print(f"  LGBM+LP a={alpha:.2f}: {acc:.4f} iso={iso:.4f}", flush=True)

# ── 10. Feature importance ──
print("\n=== FEATURE IMPORTANCE ===", flush=True)
m = lgb.LGBMClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
)
m.fit(feat_base[inner_train], y_all[inner_train])
importance = m.feature_importances_
attr_dim = attr.shape[1]
label_dim = class_count * 3
blocks = {
    "attr": importance[:attr_dim].sum(),
    "label": importance[attr_dim:attr_dim+label_dim].sum(),
    "degree": importance[attr_dim+label_dim],
    "sgc2": importance[attr_dim+label_dim+1:].sum(),
}
for name, imp in sorted(blocks.items(), key=lambda x: -x[1]):
    print(f"  {name}: {imp:.0f} ({imp/importance.sum()*100:.1f}%)", flush=True)

print("\nDone.", flush=True)
