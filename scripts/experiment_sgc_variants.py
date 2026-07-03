"""Test SGC variants and XGBoost hyperparameters to push past 0.7633."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import TruncatedSVD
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

# Label features (shared)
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

# LP (shared)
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

lp_proba = lp_scores(inner_train)[valid]

def evaluate(name, xgb_features, xgb_params=None):
    """Train XGB+LP ensemble and return best accuracy."""
    if xgb_params is None:
        xgb_params = dict(n_estimators=500, max_depth=3, learning_rate=0.03,
                          subsample=0.9, colsample_bytree=0.85)

    proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            **xgb_params,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(xgb_features[inner_train], y_all[inner_train], verbose=False)
        proba += m.predict_proba(xgb_features[valid]).astype(np.float32)
    proba /= 3.0

    best_acc = 0
    best_w = 0
    for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
        pred = (w * proba + (1 - w) * lp_proba).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_acc:
            best_acc = acc
            best_w = w
    print(f"  {name:45s}: best={best_acc:.4f} (w={best_w})")
    return best_acc

# ── Baseline: original features ──
print("\n=== BASELINE ===")
baseline_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree))],
    format="csr",
)
evaluate("original (attr + 3label + degree)", baseline_feat)

# ── SGC 2-hop (current best) ──
g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
sgc_1hop = g_norm @ attr
sgc_2hop = g_norm @ sgc_1hop

sgc2_feat = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
evaluate("+ SGC 2-hop (symmetric)", sgc2_feat)

# ── SGC directed: separate out/in propagation ──
print("\n=== DIRECTED SGC ===")
out_norm = normalize(adj + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
in_norm = normalize(adj.T + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)

sgc_out_1 = out_norm @ attr
sgc_out_2 = out_norm @ sgc_out_1
sgc_in_1 = in_norm @ attr
sgc_in_2 = in_norm @ sgc_in_1

# Out-only 2-hop
feat_out2 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_out_2],
    format="csr",
)
evaluate("+ SGC 2-hop (out-only)", feat_out2)

# In-only 2-hop
feat_in2 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_in_2],
    format="csr",
)
evaluate("+ SGC 2-hop (in-only)", feat_in2)

# Both out+in 2-hop
feat_outin2 = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_out_2, sgc_in_2],
    format="csr",
)
evaluate("+ SGC 2-hop (out+in)", feat_outin2)

# Sym + out + in 2-hop
feat_all_sgc = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_out_2, sgc_in_2],
    format="csr",
)
evaluate("+ SGC 2-hop (sym+out+in)", feat_all_sgc)

# ── SGC 1-hop + 2-hop ──
print("\n=== MULTI-HOP SGC ===")
feat_12hop = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_1hop, sgc_2hop],
    format="csr",
)
evaluate("+ SGC 1-hop + 2-hop (sym)", feat_12hop)

# SGC 3-hop
sgc_3hop = g_norm @ sgc_2hop
feat_3hop = sparse.hstack(
    [attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop, sgc_3hop],
    format="csr",
)
evaluate("+ SGC 2-hop + 3-hop (sym)", feat_3hop)

# ── XGBoost hyperparameters ──
print("\n=== XGBOOST HYPERPARAMS ===")
evaluate("sgc2 + max_depth=4", sgc2_feat,
         dict(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
evaluate("sgc2 + max_depth=5", sgc2_feat,
         dict(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
evaluate("sgc2 + n_est=750", sgc2_feat,
         dict(n_estimators=750, max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.85))
evaluate("sgc2 + n_est=1000", sgc2_feat,
         dict(n_estimators=1000, max_depth=3, learning_rate=0.02, subsample=0.9, colsample_bytree=0.85))
evaluate("sgc2 + lr=0.01", sgc2_feat,
         dict(n_estimators=500, max_depth=3, learning_rate=0.01, subsample=0.9, colsample_bytree=0.85))
evaluate("sgc2 + colsample=0.7", sgc2_feat,
         dict(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.9, colsample_bytree=0.7))
evaluate("sgc2 + subsample=0.8", sgc2_feat,
         dict(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.85))

# ── Multi-hop label features ──
print("\n=== MULTI-HOP LABEL FEATURES ===")
g_norm2 = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
label_1hop_sym = normalize(graph @ train_label_seed, norm="l1", axis=1)
label_2hop_sym = normalize(g_norm2 @ label_1hop_sym, norm="l1", axis=1)
label_3hop_sym = normalize(g_norm2 @ label_2hop_sym, norm="l1", axis=1)

feat_lbl2 = sparse.hstack(
    [attr, *label_features, label_2hop_sym, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
evaluate("+ 2-hop label", feat_lbl2)

feat_lbl3 = sparse.hstack(
    [attr, *label_features, label_2hop_sym, label_3hop_sym, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
    format="csr",
)
evaluate("+ 2+3-hop label", feat_lbl3)

# ── LP sensitivity ──
print("\n=== LP VARIANTS ===")
for alpha in [0.90, 0.95, 0.98, 0.99]:
    for iters in [100, 150, 200, 300]:
        lp2 = lp_scores(inner_train, alpha=alpha, iters=iters)[valid]
        best_acc = 0
        best_w = 0
        proba = np.zeros((len(valid), class_count), dtype=np.float32)
        for s in [2026, 7, 19]:
            m = xgb.XGBClassifier(
                n_estimators=500, max_depth=3, learning_rate=0.03,
                subsample=0.9, colsample_bytree=0.85,
                objective="multi:softprob", num_class=class_count,
                eval_metric="mlogloss", tree_method="hist",
                random_state=s, n_jobs=4,
            )
            m.fit(sgc2_feat[inner_train], y_all[inner_train], verbose=False)
            proba += m.predict_proba(sgc2_feat[valid]).astype(np.float32)
        proba /= 3.0
        for w in [0.10, 0.12, 0.14, 0.16, 0.18]:
            pred = (w * proba + (1 - w) * lp2).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_acc:
                best_acc = acc
                best_w = w
        print(f"  LP alpha={alpha:.2f} iters={iters:>3}: best={best_acc:.4f} (w={best_w})")

print("\nDone.")
