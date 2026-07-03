"""Test Label Trick: concatenate label distributions to XGBoost features.

The Label Trick (ogbn-arxiv #1 technique):
- For training nodes: one-hot ground-truth labels as extra features
- For test nodes: LP-softened label distributions as extra features
- This gives XGBoost direct access to label info during training,
  while using propagated distributions at test time.
"""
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

# ── Label features (shared) ──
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

# ── SGC 2-hop ──
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_1hop = g_norm @ attr
sgc_2hop = g_norm @ sgc_1hop

# ── LP for label trick and ensemble ──
def lp_scores(seed_idx, alpha=0.98, iters=150):
    g = graph.copy()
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

# ── Base features ──
base_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)

def evaluate(name, xgb_features_val, xgb_features_test=None):
    if xgb_features_test is None:
        xgb_features_test = xgb_features_val
    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(xgb_features_val[inner_train], y_all[inner_train], verbose=False)
        proba += m.predict_proba(xgb_features_test[valid]).astype(np.float32)
    proba /= 3.0

    best_acc = 0
    best_w = 0
    for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
        pred = (w * proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    print(f"  {name:50s}: best={best_acc:.4f} (w={best_w})")
    return best_acc

# ── Label Trick v1: one-hot for train, LP-distribution for valid/test ──
print("\n=== LABEL TRICK ===")

# Create label trick features
# For all nodes: use LP-softened label distribution
label_trick_lp = sparse.csr_matrix(lp_full)  # (n_nodes, class_count)

feat_label_trick = sparse.hstack(
    [base_feat, label_trick_lp],
    format="csr",
)
evaluate("Label Trick (LP dist for all nodes)", feat_label_trick)

# ── Label Trick v2: one-hot for train, LP for test ──
# This requires different feature matrices for train and test
label_trick_train = np.zeros((n_nodes, class_count), dtype=np.float32)
# For inner_train nodes: one-hot
label_trick_train[inner_train, y_all[inner_train]] = 1.0
# For valid/test nodes: LP distribution
label_trick_train[valid] = lp_full[valid]
# For other train_idx nodes (not in inner_train): LP
other_train = np.setdiff1d(train_idx, inner_train)
label_trick_train[other_train] = lp_full[other_train]

feat_lt2 = sparse.hstack(
    [base_feat, sparse.csr_matrix(label_trick_train)],
    format="csr",
)
evaluate("Label Trick v2 (one-hot train, LP test)", feat_lt2)

# ── Label Trick v3: LP for all, but with higher weight ──
# Multiply LP labels by a factor to increase their importance
for scale in [1.0, 2.0, 5.0]:
    label_trick_scaled = sparse.csr_matrix(lp_full * scale)
    feat_lt_scaled = sparse.hstack(
        [base_feat, label_trick_scaled],
        format="csr",
    )
    evaluate(f"Label Trick (LP dist, scale={scale})", feat_lt_scaled)

# ── Label Trick v4: 2-hop LP label dist ──
lp_2hop = g_norm @ lp_full
label_trick_2hop = sparse.csr_matrix(lp_2hop)
feat_lt_2hop = sparse.hstack(
    [base_feat, label_trick_2hop],
    format="csr",
)
evaluate("Label Trick (2-hop LP dist)", feat_lt_2hop)

# ── Label Trick v5: 1-hop + 2-hop LP ──
feat_lt_12 = sparse.hstack(
    [base_feat, sparse.csr_matrix(lp_full), sparse.csr_matrix(lp_2hop)],
    format="csr",
)
evaluate("Label Trick (1-hop + 2-hop LP)", feat_lt_12)

# ── Pseudo-labeling ──
print("\n=== PSEUDO-LABELING ===")

# Train base model, get predictions on test
base_proba = np.zeros((len(valid), class_count), dtype=np.float32)
for s in [2026, 7, 19]:
    m = xgb.XGBClassifier(
        n_estimators=500, max_depth=3, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.85,
        objective="multi:softprob", num_class=class_count,
        eval_metric="mlogloss", tree_method="hist",
        random_state=s, n_jobs=4,
    )
    m.fit(base_feat[inner_train], y_all[inner_train], verbose=False)
    base_proba += m.predict_proba(base_feat[valid]).astype(np.float32)
base_proba /= 3.0

# Find high-confidence predictions
max_probs = base_proba.max(axis=1)
for threshold in [0.90, 0.95, 0.98]:
    high_conf = max_probs > threshold
    if high_conf.sum() == 0:
        print(f"  Pseudo-label threshold={threshold}: 0 samples")
        continue

    # Add high-confidence predictions as training data
    pseudo_labels = base_proba[high_conf].argmax(axis=1)
    pseudo_nodes = valid[high_conf]

    # Extended training set
    extended_train = np.concatenate([inner_train, pseudo_nodes])
    extended_labels = np.concatenate([y_all[inner_train], pseudo_labels])

    # Retrain with extended set
    proba_ext = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(base_feat[extended_train], extended_labels, verbose=False)
        proba_ext += m.predict_proba(base_feat[valid]).astype(np.float32)
    proba_ext /= 3.0

    # Evaluate on NON-pseudo nodes only (to avoid leakage)
    non_pseudo = ~high_conf
    if non_pseudo.sum() > 0:
        for w in [0.10, 0.14, 0.18]:
            pred = (w * proba_ext + (1 - w) * lp_proba).argmax(axis=1)
            acc = accuracy_score(y_all[valid][non_pseudo], pred[non_pseudo])
            print(f"  Pseudo-label thresh={threshold} n={high_conf.sum():>4d} w={w}: acc(non-pseudo)={acc:.4f}")

    # Also evaluate on full valid (including pseudo)
    best_acc = 0
    best_w = 0
    for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
        pred = (w * proba_ext + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    print(f"  Pseudo-label thresh={threshold} n={high_conf.sum():>4d}: best(full)={best_acc:.4f} (w={best_w})")

print("\nDone.")
