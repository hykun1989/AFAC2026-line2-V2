"""Pseudo-labeling + Multi-LP + LP iterations on top of 0.7708 3-way ensemble."""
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
print(f"Valid: {len(valid)} ({valid_iso.sum()} iso, {valid_conn.sum()} conn)", flush=True)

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

# Baseline 3-way
print("Baseline XGB+LGBM+LP...", flush=True)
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
            best_xw, best_lw = xw, lw
best_pw = 1.0 - best_xw - best_lw
print(f"Base 3-way: {best_base:.4f} (X={best_xw:.2f} L={best_lw:.2f} P={best_pw:.2f})", flush=True)

best_overall = best_base

# ============================================================
# PSEUDO-LABELING: use LP confidence on test set to expand training
# ============================================================
print("\n=== PSEUDO-LABELING ===", flush=True)

# LP on full training set to get test predictions
lp_full_train = lp(train_idx)
lp_test_proba = lp_full_train[test_idx]
lp_test_conf = lp_test_proba.max(axis=1)
lp_test_pred = lp_test_proba.argmax(axis=1)

for conf_thresh in [0.95, 0.90, 0.85, 0.80, 0.70]:
    mask = lp_test_conf >= conf_thresh
    n_pseudo = mask.sum()
    if n_pseudo < 10:
        continue

    pseudo_idx = test_idx[mask]
    pseudo_labels = lp_test_pred[mask]
    expanded_train = np.concatenate([train_idx, pseudo_idx])
    expanded_y = np.concatenate([y_all[train_idx], pseudo_labels])

    # Rebuild label features with expanded training
    tls_exp = sparse.csr_matrix(
        (np.ones(len(expanded_train), dtype=np.float32),
         (expanded_train, expanded_y)),
        shape=(n_nodes, class_count),
    )
    label_feat_exp = [normalize(base @ tls_exp, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    feat_exp = sparse.hstack([attr, *label_feat_exp, sparse.csr_matrix(np.log1p(degree)), sgc2], format="csr")

    # LP with expanded seeds
    lp_expanded = lp(expanded_train)
    lp_exp_valid = lp_expanded[valid]

    # LGBM on expanded features
    lgbm_exp_p = np.zeros((len(valid), class_count), dtype=np.float32)
    for s in [2026, 7, 19]:
        m = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.85,
            objective="multiclass", num_class=class_count,
            metric="multi_logloss", random_state=s, n_jobs=4, verbose=-1,
        )
        m.fit(feat_exp[inner_train], y_all[inner_train])
        lgbm_exp_p += m.predict_proba(feat_exp[valid]).astype(np.float32)
    lgbm_exp_p /= 3.0

    # Search: expanded LGBM + expanded LP
    for lw in np.arange(0.10, 0.35, 0.02):
        pw = 1.0 - lw
        if pw < 0.40:
            continue
        pred = (lw * lgbm_exp_p + pw * lp_exp_valid).argmax(axis=1)
        acc = accuracy_score(y_all[valid], pred)
        if acc > best_overall:
            best_overall = acc
            iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
            print(f"  pseudo conf>={conf_thresh:.2f} n={n_pseudo:5d} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

    # Search: XGB(base) + LGBM(exp) + LP(exp)
    for xw in [0.00, 0.08, 0.16]:
        for lw in np.arange(0.05, 0.25, 0.02):
            pw = 1.0 - xw - lw
            if pw < 0.40:
                continue
            pred = (xw * xgb_proba + lw * lgbm_exp_p + pw * lp_exp_valid).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_overall:
                best_overall = acc
                iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                print(f"  pseudo conf>={conf_thresh:.2f} 3way X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

    # Also try: just use expanded LP with base XGB+LGBM
    for xw in [0.14, 0.16, 0.18]:
        for lw in [0.04, 0.06, 0.08]:
            pw = 1.0 - xw - lw
            pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_exp_valid).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_overall:
                best_overall = acc
                iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                print(f"  LP-pseudo conf>={conf_thresh:.2f} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

# ============================================================
# MULTI-LP: blend different alpha values
# ============================================================
print("\n=== MULTI-LP ENSEMBLE ===", flush=True)
lp_variants = {}
for alpha in [0.80, 0.85, 0.90, 0.95, 0.98]:
    lp_variants[alpha] = lp(inner_train, alpha=alpha)[valid]

# Try 2-way LP blends with base XGB+LGBM
for a1, a2 in [(0.80, 0.98), (0.85, 0.98), (0.90, 0.98), (0.80, 0.95)]:
    for mix in np.arange(0.05, 0.30, 0.05):
        lp_mix = mix * lp_variants[a1] + (1.0 - mix) * lp_variants[a2]
        for xw in [0.14, 0.16, 0.18]:
            for lw in [0.04, 0.06, 0.08]:
                pw = 1.0 - xw - lw
                pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_mix).argmax(axis=1)
                acc = accuracy_score(y_all[valid], pred)
                if acc > best_overall:
                    best_overall = acc
                    iso = accuracy_score(y_all[valid][valid_iso], pred[valid_iso])
                    print(f"  LP blend a={a1}/{a2} mix={mix:.2f} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} iso={iso:.4f} ***", flush=True)

# ============================================================
# LP ITERATIONS: more/less iterations
# ============================================================
print("\n=== LP ITERATIONS ===", flush=True)
for iters in [50, 100, 200, 300, 500]:
    lp_it = lp(inner_train, alpha=0.98, iters=iters)[valid]
    for xw in [0.14, 0.16, 0.18]:
        for lw in [0.04, 0.06, 0.08]:
            pw = 1.0 - xw - lw
            pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_it).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_overall:
                best_overall = acc
                print(f"  iters={iters} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} ***", flush=True)

# ============================================================
# LP ALPHA sweep
# ============================================================
print("\n=== LP ALPHA SWEEP ===", flush=True)
for alpha in [0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99]:
    lp_a = lp(inner_train, alpha=alpha)[valid]
    for xw in [0.14, 0.16, 0.18]:
        for lw in [0.04, 0.06, 0.08]:
            pw = 1.0 - xw - lw
            pred = (xw * xgb_proba + lw * lgbm_proba + pw * lp_a).argmax(axis=1)
            acc = accuracy_score(y_all[valid], pred)
            if acc > best_overall:
                best_overall = acc
                print(f"  alpha={alpha:.2f} X={xw:.2f} L={lw:.2f} P={pw:.2f}: {acc:.4f} ***", flush=True)

print(f"\n=== SUMMARY ===", flush=True)
print(f"Base 3-way:  {best_base:.4f}", flush=True)
print(f"Best found:  {best_overall:.4f}", flush=True)
print(f"Improvement: {best_overall - best_base:+.4f}", flush=True)
print("\nDone.", flush=True)
