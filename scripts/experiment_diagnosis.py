"""Quick diagnosis: isolated vs connected node performance."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter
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
y_valid = y_all[valid]
y_iso = y_valid[valid_iso]
y_conn = y_valid[valid_conn]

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

print("LGBM (1 seed)...", flush=True)
m = lgb.LGBMClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
)
m.fit(feat_base[inner_train], y_all[inner_train])
lgbm_proba = m.predict_proba(feat_base[valid]).astype(np.float32)

print("XGB (1 seed)...", flush=True)
m = xgb.XGBClassifier(
    n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist",
    random_state=2026, n_jobs=4,
)
m.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_proba = m.predict_proba(feat_base[valid]).astype(np.float32)

# Component accuracy
print("\n=== COMPONENT ACCURACY ===", flush=True)
for name, proba in [("LP", lp_proba), ("LGBM", lgbm_proba), ("XGB", xgb_proba)]:
    pred = proba.argmax(axis=1)
    print(f"  {name:4s}: all={accuracy_score(y_valid, pred):.4f} iso={accuracy_score(y_iso, pred[valid_iso]):.4f} conn={accuracy_score(y_conn, pred[valid_conn]):.4f}", flush=True)

# LP confidence on iso
print("\n=== LP CONFIDENCE ON ISO ===", flush=True)
lp_conf_iso = lp_proba[valid_iso].max(axis=1)
lp_conf_conn = lp_proba[valid_conn].max(axis=1)
print(f"  Iso:  mean={lp_conf_iso.mean():.4f} median={np.median(lp_conf_iso):.4f}", flush=True)
print(f"  Conn: mean={lp_conf_conn.mean():.4f} median={np.median(lp_conf_conn):.4f}", flush=True)

# LGBM-only accuracy by class on iso nodes
print("\n=== LGBM PER-CLASS ACC (ISO) ===", flush=True)
lgbm_pred = lgbm_proba.argmax(axis=1)
for c in range(class_count):
    mask = y_iso == c
    if mask.sum() > 0:
        acc = accuracy_score(y_iso[mask], lgbm_pred[valid_iso][mask])
        print(f"  Class {c}: acc={acc:.3f} (n={mask.sum()})", flush=True)

# Confusion: which classes are confused for iso nodes?
print("\n=== ISO CONFUSION (LGBM) ===", flush=True)
iso_pred_lgbm = lgbm_pred[valid_iso]
for c in range(class_count):
    mask = y_iso == c
    if mask.sum() > 0:
        wrong = iso_pred_lgbm[mask][iso_pred_lgbm[mask] != c]
        if len(wrong) > 0:
            top = Counter(wrong).most_common(3)
            print(f"  Class {c} (n={mask.sum()}): {len(wrong)} errors -> {top}", flush=True)

# Feature importance analysis: which features matter for iso nodes?
print("\n=== FEATURE IMPORTANCE (LGBM) ===", flush=True)
imp = m.feature_importances_
feat_names = ["attr"] * attr.shape[1] + ["label_sym", "label_adj", "label_adjT"] + ["degree"] + ["sgc2"] * attr.shape[1]
# Group by feature type
groups = {}
for i, name in enumerate(feat_names):
    if name not in groups:
        groups[name] = 0
    groups[name] += imp[i]
for name, total in sorted(groups.items(), key=lambda x: -x[1]):
    print(f"  {name}: {total:.1f} ({total/imp.sum()*100:.1f}%)", flush=True)

# SVD features for iso nodes (quick test)
print("\n=== SVD FEATURES TEST ===", flush=True)
from sklearn.decomposition import TruncatedSVD
for n_comp in [32, 64, 128]:
    svd = TruncatedSVD(n_components=n_comp, random_state=2026)
    attr_svd = svd.fit_transform(attr).astype(np.float32)
    svd_feat = sparse.csr_matrix(attr_svd)

    m_svd = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
    )
    m_svd.fit(svd_feat[inner_train], y_all[inner_train])
    svd_pred = m_svd.predict_proba(svd_feat[valid]).argmax(axis=1)
    iso_acc = accuracy_score(y_iso, svd_pred[valid_iso])
    conn_acc = accuracy_score(y_conn, svd_pred[valid_conn])
    print(f"  SVD-{n_comp}: iso={iso_acc:.4f} conn={conn_acc:.4f} (var={svd.explained_variance_ratio_.sum():.3f})", flush=True)

# Combined: attr + SVD
    combined_feat = sparse.hstack([attr, svd_feat], format="csr")
    m_comb = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multiclass", num_class=class_count,
        metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
    )
    m_comb.fit(combined_feat[inner_train], y_all[inner_train])
    comb_pred = m_comb.predict_proba(combined_feat[valid]).argmax(axis=1)
    iso_acc = accuracy_score(y_iso, comb_pred[valid_iso])
    conn_acc = accuracy_score(y_conn, comb_pred[valid_conn])
    print(f"  Attr+SVD-{n_comp}: iso={iso_acc:.4f} conn={conn_acc:.4f}", flush=True)

# Quick 3-way with SVD features
print("\n=== 3-WAY WITH SVD ===", flush=True)
svd = TruncatedSVD(n_components=64, random_state=2026)
attr_svd = svd.fit_transform(attr).astype(np.float32)
feat_svd = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2, sparse.csr_matrix(attr_svd)], format="csr")

m_svd_full = lgb.LGBMClassifier(
    n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85,
    objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1,
)
m_svd_full.fit(feat_svd[inner_train], y_all[inner_train])
lgbm_svd_proba = m_svd_full.predict_proba(feat_svd[valid]).astype(np.float32)

for xw in [0.00, 0.06, 0.16]:
    for lw in [0.06, 0.20, 0.24]:
        pw = 1.0 - xw - lw
        if pw < 0.40:
            continue
        pred = (xw * xgb_proba + lw * lgbm_svd_proba + pw * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_valid, pred)
        iso_a = accuracy_score(y_iso, pred[valid_iso])
        conn_a = accuracy_score(y_conn, pred[valid_conn])
        if acc > 0.7700:
            print(f"  X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f} conn={conn_a:.4f}", flush=True)

print("\nDone.", flush=True)
