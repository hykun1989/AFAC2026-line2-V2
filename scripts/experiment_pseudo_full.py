"""Pseudo-labeling + full-graph inference to push beyond 0.7708."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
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
print(f"Valid: {len(valid)} ({valid_iso.sum()} iso, {valid_conn.sum()} conn)", flush=True)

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

print("LP (inner_train)...", flush=True)
lp_proba = lp(inner_train)[valid]
print(f"  LP iso acc: {accuracy_score(y_valid[valid_iso], lp_proba[valid_iso].argmax(axis=1)):.4f}", flush=True)

# 1. PSEUDO-LABELING: Add high-confidence test predictions as training data
print("\n=== PSEUDO-LABELING (multi-round) ===", flush=True)

def build_features(train_set):
    """Build features with given train set."""
    tls = sparse.csr_matrix(
        (np.ones(len(train_set), dtype=np.float32),
         (train_set, y_all[train_set])),
        shape=(n_nodes, class_count),
    )
    label_feat = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    g_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
    sgc2 = g_norm @ (g_norm @ attr)
    feat = sparse.hstack([attr, *label_feat, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")
    return feat

# Start with inner_train, iteratively add high-confidence test predictions
current_train = inner_train.copy()
best_pseudo_acc = 0

for pseudo_round in range(1, 4):
    print(f"\n--- Pseudo round {pseudo_round} ---", flush=True)

    # LP on current training set
    lp_cur = lp(current_train)
    lp_test_proba = lp_cur[test_idx]
    lp_test_conf = lp_test_proba.max(axis=1)
    lp_test_pred = lp_test_proba.argmax(axis=1)

    # Train LGBM on current features
    feat_cur = build_features(current_train)
    lgbm_cur = np.zeros((n_nodes, class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(feat_cur[current_train], y_all[current_train])
        lgbm_cur += m.predict_proba(feat_cur).astype(np.float32)
    lgbm_cur /= 3.0

    # XGB on current features
    xgb_cur = np.zeros((n_nodes, class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(feat_cur[current_train], y_all[current_train], verbose=False)
        xgb_cur += m.predict_proba(feat_cur).astype(np.float32)
    xgb_cur /= 3.0

    # Find best 3-way on valid
    for xw in np.arange(0.00, 0.30, 0.02):
        for lw in np.arange(0.00, 0.30, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0:
                continue
            pred = (xw * xgb_cur[valid] + lw * lgbm_cur[valid] + pw * lp_cur[valid]).argmax(axis=1)
            acc = accuracy_score(y_valid, pred)
            if acc > best_pseudo_acc:
                best_pseudo_acc = acc
                best_cfg = (xw, lw, pw)
    print(f"  3-way valid: {best_pseudo_acc:.4f} (cfg: X={best_cfg[0]:.2f} L={best_cfg[1]:.2f} P={best_cfg[2]:.2f})", flush=True)

    # Add high-confidence test predictions
    conf_mask = lp_test_conf >= max(0.85, 0.95 - pseudo_round * 0.05)
    n_add = conf_mask.sum()
    if n_add == 0:
        print("  No test nodes to add, stopping", flush=True)
        break

    new_train = np.concatenate([current_train, test_idx[conf_mask]])
    new_y = np.concatenate([y_all[current_train], lp_test_pred[conf_mask]])
    # Update y_all for LP
    y_all_ext = np.zeros(n_nodes, dtype=int)
    y_all_ext[current_train] = y_all[current_train]
    y_all_ext[test_idx[conf_mask]] = lp_test_pred[conf_mask]

    # Rebuild y_all reference for LP
    global_y = y_all_ext.copy()
    # Need to make LP use global_y
    def lp_ext(seed_idx, alpha=0.98, iters=150):
        g = normalize(graph.copy(), norm="l1", axis=1, copy=False)
        y0 = np.zeros((n_nodes, class_count), dtype=np.float32)
        y0[seed_idx, global_y[seed_idx]] = 1.0
        f = y0.copy()
        for _ in range(iters):
            f = alpha * g.dot(f) + (1.0 - alpha) * y0
            f[seed_idx] = y0[seed_idx]
        return f

    lp_cur_ext = lp_ext(new_train)
    lp_valid = lp_cur_ext[valid]

    # Re-evaluate 3-way with extended LP
    for xw in [best_cfg[0], 0.00, 0.16]:
        for lw in [best_cfg[1], 0.06, 0.20]:
            pw = 1.0 - xw - lw
            if pw < 0.30:
                continue
            pred = (xw * xgb_cur[valid] + lw * lgbm_cur[valid] + pw * lp_valid).argmax(axis=1)
            acc = accuracy_score(y_valid, pred)
            iso_a = accuracy_score(y_valid[valid_iso], pred[valid_iso])
            if acc > best_pseudo_acc:
                best_pseudo_acc = acc
                print(f"  After pseudo {pseudo_round} (+{n_add}): {acc:.4f} iso={iso_a:.4f} *** NEW BEST ***", flush=True)

    current_train = new_train

# 2. ITERATIVE SELF-TRAINING: Use model's own high-conf predictions
print("\n=== SELF-TRAINING ===", flush=True)
# Start from original
current_y = y_all.copy()
current_train_set = inner_train.copy()
best_st_acc = 0

for st_round in range(3):
    # LP
    st_lp = lp(current_train_set)
    st_lp_valid = st_lp[valid]

    # Features
    tls_st = sparse.csr_matrix(
        (np.ones(len(current_train_set), dtype=np.float32),
         (current_train_set, current_y[current_train_set])),
        shape=(n_nodes, class_count),
    )
    lf_st = [normalize(base @ tls_st, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    feat_st = sparse.hstack([attr, *lf_st, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

    # XGB+LGBM
    lgbm_st = np.zeros((n_nodes, class_count), dtype=np.float32)
    for s in [2026]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(feat_st[current_train_set], current_y[current_train_set])
        lgbm_st += m.predict_proba(feat_st).astype(np.float32)
    lgbm_st /= 1.0

    xgb_st = np.zeros((n_nodes, class_count), dtype=np.float32)
    for s in [2026]:
        m = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multi:softprob", num_class=class_count,
            eval_metric="mlogloss", tree_method="hist",
            random_state=s, n_jobs=4,
        )
        m.fit(feat_st[current_train_set], current_y[current_train_set], verbose=False)
        xgb_st += m.predict_proba(feat_st).astype(np.float32)
    xgb_st /= 1.0

    # 3-way valid
    for xw in [0.00, 0.06, 0.16]:
        for lw in [0.06, 0.20]:
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * xgb_st[valid] + lw * lgbm_st[valid] + pw * st_lp_valid).argmax(axis=1)
            acc = accuracy_score(y_valid, pred)
            iso_a = accuracy_score(y_valid[valid_iso], pred[valid_iso])
            if acc > best_st_acc:
                best_st_acc = acc
                print(f"  Self-train round {st_round}: {acc:.4f} iso={iso_a:.4f} (best so far)", flush=True)

    # Add test predictions where valid confidence > threshold
    threshold = max(0.80, 0.95 - st_round * 0.05)
    conf = st_lp[test_idx].max(axis=1)
    add_mask = conf >= threshold
    n_add = add_mask.sum()
    if n_add == 0:
        break
    new_idx = test_idx[add_mask]
    new_labels = st_lp[test_idx][add_mask].argmax(axis=1)
    current_train_set = np.concatenate([current_train_set, new_idx])
    current_y[new_idx] = new_labels
    print(f"  Added {n_add} test nodes (threshold={threshold:.2f}), total train={len(current_train_set)}", flush=True)

print(f"\n=== SUMMARY ===", flush=True)
print(f"Base 3-way:                0.7708", flush=True)
print(f"Best pseudo-labeling:      {best_pseudo_acc:.4f}", flush=True)
print(f"Best self-training:        {best_st_acc:.4f}", flush=True)
print("\nDone.", flush=True)
