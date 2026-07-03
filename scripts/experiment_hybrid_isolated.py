"""Hybrid model: separate XGBoost for isolated vs connected nodes."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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

lp_full = lp_scores(inner_train)
lp_proba = lp_full[valid]

# Base features
base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

# Isolated node masks
degree_flat = np.asarray(graph.sum(axis=1)).ravel()
iso_mask = degree_flat == 0
train_iso = iso_mask[inner_train]
valid_iso = iso_mask[valid]
print(f"Train: {len(inner_train)} total, {train_iso.sum()} isolated")
print(f"Valid: {len(valid)} total, {valid_iso.sum()} isolated")

# ── Baseline ──
print("\n=== BASELINE ===")
proba_base = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(base_feat[inner_train], y_all[inner_train], verbose=False)
    proba_base += m.predict_proba(base_feat[valid]).astype(np.float32)
proba_base /= 3.0

for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
    pred = (w * proba_base + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    acc_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
    acc_conn = accuracy_score(y_all[valid][~valid_iso], pred[~valid_iso]) if (~valid_iso).sum() > 0 else 0
    print(f"  baseline w={w:.2f}: overall={acc:.4f}, iso={acc_iso:.4f}, conn={acc_conn:.4f}")

# ── Strategy 1: Separate models for isolated/connected ──
print("\n=== HYBRID: SEPARATE MODELS ===")

# Train isolated model (attr-only, deeper trees)
iso_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(attr[inner_train[train_iso]], y_all[inner_train[train_iso]], verbose=False)
    iso_proba += m.predict_proba(attr[valid]).astype(np.float32)
iso_proba /= 3.0

# Blend: use isolated model for isolated nodes, base model for connected
blend_proba = proba_base.copy()
blend_proba[valid_iso] = iso_proba[valid_iso]

for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
    pred = (w * blend_proba + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    acc_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
    acc_conn = accuracy_score(y_all[valid][~valid_iso], pred[~valid_iso]) if (~valid_iso).sum() > 0 else 0
    print(f"  hybrid (hard split) w={w:.2f}: overall={acc:.4f}, iso={acc_iso:.4f}, conn={acc_conn:.4f}")

# ── Strategy 2: Weighted blend of isolated/connected models ──
print("\n=== HYBRID: WEIGHTED BLEND ===")
for iso_weight in [0.3, 0.5, 0.7, 0.9]:
    weighted_proba = proba_base.copy()
    weighted_proba[valid_iso] = (
        iso_weight * iso_proba[valid_iso] +
        (1 - iso_weight) * proba_base[valid_iso]
    )
    for w in [0.12, 0.14, 0.16]:
        pred = (w * weighted_proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        acc_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
        print(f"  iso_w={iso_weight:.1f} lp_w={w:.2f}: overall={acc:.4f}, iso={acc_iso:.4f}")

# ── Strategy 3: LP boost for connected nodes only ──
print("\n=== LP BOOST FOR CONNECTED ===")
# Use higher LP weight for connected nodes (LP has signal there)
# Use lower LP weight for isolated nodes (LP is zero there)
for w_iso in [0.0, 0.02, 0.05, 0.08]:
    for w_conn in [0.10, 0.12, 0.14, 0.16, 0.18]:
        pred = np.zeros(len(valid), dtype=int)
        pred[valid_iso] = (w_iso * proba_base[valid_iso] + (1 - w_iso) * lp_proba[valid_iso]).argmax(axis=1)
        pred[~valid_iso] = (w_conn * proba_base[~valid_iso] + (1 - w_conn) * lp_proba[~valid_iso]).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        acc_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
        acc_conn = accuracy_score(y_all[valid][~valid_iso], pred[~valid_iso]) if (~valid_iso).sum() > 0 else 0
        if w_iso in [0.0, 0.05] and w_conn in [0.10, 0.14, 0.18]:
            print(f"  w_iso={w_iso:.2f} w_conn={w_conn:.2f}: overall={acc:.4f}, iso={acc_iso:.4f}, conn={acc_conn:.4f}")

# ── Strategy 4: Different XGB params for isolated ──
print("\n=== XGB PARAMS FOR ISOLATED ===")
for max_d in [3, 5, 7, 10]:
    for n_est in [500, 1000]:
        iso_proba2 = np.zeros((len(valid), class_count), dtype=np.float32)
        for s in [2026, 7, 19]:
            m = xgb.XGBClassifier(
                n_estimators=n_est, max_depth=max_d, learning_rate=0.03,
                subsample=0.9, colsample_bytree=0.85,
                objective="multi:softprob", num_class=class_count,
                eval_metric="mlogloss", tree_method="hist",
                random_state=s, n_jobs=4,
            )
            m.fit(attr[inner_train[train_iso]], y_all[inner_train[train_iso]], verbose=False)
            iso_proba2 += m.predict_proba(attr[valid]).astype(np.float32)
        iso_proba2 /= 3.0

        blend2 = proba_base.copy()
        blend2[valid_iso] = iso_proba2[valid_iso]

        for w in [0.14, 0.16]:
            pred = (w * blend2 + (1 - w) * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            acc_iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso]) if valid_iso.sum() > 0 else 0
            print(f"  iso depth={max_d} n_est={n_est} w={w:.2f}: overall={acc:.4f}, iso={acc_iso:.4f}")

print("\nDone.")
