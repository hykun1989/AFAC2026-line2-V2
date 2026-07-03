"""Test per-group ensemble weights and isolated node strategies."""
import sys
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

print("Loading data...", flush=True)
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

print("Computing LP...", flush=True)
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

lp_full = lp_scores(inner_train)
lp_proba = lp_full[valid]

degree_flat = np.asarray(graph.sum(axis=1)).ravel()
valid_iso = degree_flat[valid] == 0
valid_conn = ~valid_iso
print(f"Valid: {len(valid)} total, {valid_iso.sum()} isolated, {valid_conn.sum()} connected", flush=True)

# Base features
base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

# Train XGB with 3 seeds, 500 trees (same as submission)
print("\nTraining XGB ensemble (3 seeds, 500 trees)...", flush=True)
xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
xgb_models = []
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(base_feat[inner_train], y_all[inner_train], verbose=False)
    xgb_proba += m.predict_proba(base_feat[valid]).astype(np.float32)
    xgb_models.append(m)
xgb_proba /= 3.0

# ── Strategy 1: Uniform weights (baseline) ──
print("\n=== UNIFORM WEIGHTS (BASELINE) ===", flush=True)
for w in [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]:
    pred = (w * xgb_proba + (1 - w) * lp_proba).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  w={w:.2f}: {acc:.4f} (iso={iso_acc:.4f}, conn={conn_acc:.4f})", flush=True)

# ── Strategy 2: Per-group weights ──
print("\n=== PER-GROUP WEIGHTS ===", flush=True)
# For connected: use low XGB weight (LP is strong)
# For isolated: use high XGB weight (LP is weak)
for w_iso in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]:
    for w_conn in [0.10, 0.12, 0.14, 0.16, 0.18]:
        pred = np.zeros(len(valid), dtype=int)
        pred[valid_iso] = (w_iso * xgb_proba[valid_iso] + (1 - w_iso) * lp_proba[valid_iso]).argmax(axis=1)
        pred[valid_conn] = (w_conn * xgb_proba[valid_conn] + (1 - w_conn) * lp_proba[valid_conn]).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
        print(f"  w_iso={w_iso:.2f} w_conn={w_conn:.2f}: {acc:.4f} (iso={iso_acc:.4f}, conn={conn_acc:.4f})", flush=True)

# ── Strategy 3: XGB-only for isolated ──
print("\n=== XGB-ONLY FOR ISOLATED ===", flush=True)
for w_conn in [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]:
    pred = np.zeros(len(valid), dtype=int)
    pred[valid_iso] = xgb_proba[valid_iso].argmax(axis=1)
    pred[valid_conn] = (w_conn * xgb_proba[valid_conn] + (1 - w_conn) * lp_proba[valid_conn]).argmax(axis=1)
    acc = accuracy_score(y_all[valid], pred)
    iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
    conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
    print(f"  XGB-only iso, w_conn={w_conn:.2f}: {acc:.4f} (iso={iso_acc:.4f}, conn={conn_acc:.4f})", flush=True)

# ── Strategy 4: Deeper XGB for isolated only ──
print("\n=== DEEP XGB FOR ISOLATED ===", flush=True)
print("Training isolated-specific XGB...", flush=True)
train_iso_mask = degree_flat[inner_train] == 0
iso_xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(attr[inner_train[train_iso_mask]], y_all[inner_train[train_iso_mask]], verbose=False)
    iso_xgb_proba += m.predict_proba(attr[valid]).astype(np.float32)
iso_xgb_proba /= 3.0

# Blend: use iso-specific model for isolated, standard for connected
for iso_model_w in [0.5, 0.7, 0.9, 1.0]:
    for w_conn in [0.12, 0.14, 0.16, 0.18]:
        pred = np.zeros(len(valid), dtype=int)
        iso_xgb_blend = iso_model_w * iso_xgb_proba[valid_iso] + (1 - iso_model_w) * xgb_proba[valid_iso]
        pred[valid_iso] = iso_xgb_blend.argmax(axis=1)
        pred[valid_conn] = (w_conn * xgb_proba[valid_conn] + (1 - w_conn) * lp_proba[valid_conn]).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        conn_acc = accuracy_score(y_all[valid][valid_conn], pred[valid_conn])
        print(f"  iso_model_w={iso_model_w:.1f} w_conn={w_conn:.2f}: {acc:.4f} (iso={iso_acc:.4f}, conn={conn_acc:.4f})", flush=True)

# ── Strategy 5: Train iso model on ALL attr (not just isolated) ──
print("\n=== XGB ON ATTR-ONLY (ALL NODES) FOR ISOLATED ===", flush=True)
attr_xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(attr[inner_train], y_all[inner_train], verbose=False)
    attr_xgb_proba += m.predict_proba(attr[valid]).astype(np.float32)
attr_xgb_proba /= 3.0

for iso_w in [0.3, 0.5, 0.7, 0.9]:
    for w_conn in [0.12, 0.14, 0.16]:
        pred = np.zeros(len(valid), dtype=int)
        iso_blend = iso_w * attr_xgb_proba[valid_iso] + (1 - iso_w) * xgb_proba[valid_iso]
        pred[valid_iso] = iso_blend.argmax(axis=1)
        pred[valid_conn] = (w_conn * xgb_proba[valid_conn] + (1 - w_conn) * lp_proba[valid_conn]).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        iso_acc = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
        print(f"  attr_iso_w={iso_w:.1f} w_conn={w_conn:.2f}: {acc:.4f} (iso={iso_acc:.4f})", flush=True)

print("\nDone.", flush=True)
