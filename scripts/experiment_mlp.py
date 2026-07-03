"""MLP neural network for node classification - uses raw attr features."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize, StandardScaler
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
y_valid = y_all[valid]

# Features - same as baseline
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

# Baseline LGBM + XGB (1 seed)
print("LGBM + XGB...", flush=True)
m_lgb = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multiclass", num_class=class_count,
    metric="multi_logloss", random_state=2026, n_jobs=4, verbose=-1)
m_lgb.fit(feat_base[inner_train], y_all[inner_train])
lgbm_proba = m_lgb.predict_proba(feat_base[valid]).astype(np.float32)

m_xgb = xgb.XGBClassifier(n_estimators=500, max_depth=3, learning_rate=0.03,
    subsample=0.9, colsample_bytree=0.85, objective="multi:softprob", num_class=class_count,
    eval_metric="mlogloss", tree_method="hist", random_state=2026, n_jobs=4)
m_xgb.fit(feat_base[inner_train], y_all[inner_train], verbose=False)
xgb_proba = m_xgb.predict_proba(feat_base[valid]).astype(np.float32)

best_base = 0; best_cfg = None
for xw in np.arange(0.00, 0.30, 0.02):
    for lw in np.arange(0.00, 0.30, 0.02):
        pw = 1.0 - xw - lw
        if pw < 0: continue
        acc = accuracy_score(y_valid, (xw * xgb_proba + lw * lgbm_proba + pw * lp_proba).argmax(axis=1))
        if acc > best_base: best_base = acc; best_cfg = (xw, lw, pw)
print(f"Base 3-way: {best_base:.4f} (X={best_cfg[0]:.2f} L={best_cfg[1]:.2f} P={best_cfg[2]:.2f})", flush=True)
best_overall = best_base

# ============================================================
# MLP using raw attr features
# ============================================================
print("\n=== MLP (attr features) ===", flush=True)

# Prepare dense features
attr_dense = attr.toarray().astype(np.float32)
# Normalize each row to L2 norm
row_norms = np.linalg.norm(attr_dense, axis=1, keepdims=True)
row_norms = np.maximum(row_norms, 1e-8)
attr_normed = attr_dense / row_norms

# Define MLP using numpy (simple 2-layer)
class NumpyMLP:
    def __init__(self, input_dim, hidden_dim, num_classes, lr=0.001, reg=0.0001):
        self.lr = lr
        self.reg = reg
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.W1 = np.random.randn(input_dim, hidden_dim).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = np.random.randn(hidden_dim, num_classes).astype(np.float32) * scale2
        self.b2 = np.zeros(num_classes, dtype=np.float32)

    def relu(self, x):
        return np.maximum(x, 0)

    def softmax(self, x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X, training=False):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.logits = self.a1 @ self.W2 + self.b2
        self.probs = self.softmax(self.logits)
        return self.probs

    def predict(self, X):
        return self.forward(X, training=False).argmax(axis=1)

    def predict_proba(self, X):
        return self.forward(X, training=False)

    def fit_epoch(self, X, y_indices):
        n = X.shape[0]
        probs = self.forward(X, training=True)

        # Cross-entropy loss gradient
        y_onehot = np.zeros((n, probs.shape[1]), dtype=np.float32)
        y_onehot[np.arange(n), y_indices] = 1.0
        dlogits = (probs - y_onehot) / n

        # Backward
        dW2 = self.a1.T @ dlogits + self.reg * self.W2
        db2 = dlogits.sum(axis=0)
        da1 = dlogits @ self.W2.T
        dz1 = da1 * (self.z1 > 0)
        dW1 = X.T @ dz1 + self.reg * self.W1
        db1 = dz1.sum(axis=0)

        # Update
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

# Try different architectures
for hidden_dim in [256, 512, 768]:
    for lr in [0.005, 0.001]:
        mlp = NumpyMLP(attr_normed.shape[1], hidden_dim, class_count, lr=lr)

        # Train
        for epoch in range(200):
            mlp.fit_epoch(attr_normed[inner_train], y_all[inner_train])

        mlp_proba = mlp.predict_proba(attr_normed[valid])
        mlp_pred = mlp_proba.argmax(axis=1)

        acc_all = accuracy_score(y_valid, mlp_pred)
        acc_iso = accuracy_score(y_valid[valid_iso], mlp_pred[valid_iso])
        acc_conn = accuracy_score(y_valid[~valid_iso], mlp_pred[~valid_iso])

        # Try 3-way: MLP + LP
        for pw in np.arange(0.70, 0.90, 0.05):
            mw = 1.0 - pw
            pred = (mw * mlp_proba + pw * lp_proba).argmax(axis=1)
            acc3 = accuracy_score(y_valid, pred)
            iso3 = accuracy_score(y_valid[valid_iso], pred[valid_iso])
            if acc3 > best_overall - 0.001:
                print(f"  MLP(h={hidden_dim} lr={lr}): mlp={acc_all:.4f} iso={acc_iso:.4f} conn={acc_conn:.4f}", flush=True)
                print(f"    MLP+LP w={mw:.2f}: {acc3:.4f} iso={iso3:.4f}", flush=True)
                if acc3 > best_overall:
                    best_overall = acc3

        # 3-way: XGB + MLP + LP
        for xw in [best_cfg[0], 0.00, 0.06]:
            for mw in np.arange(0.05, 0.20, 0.03):
                pw = 1.0 - xw - mw
                if pw < 0.50: continue
                pred = (xw * xgb_proba + mw * mlp_proba + pw * lp_proba).argmax(axis=1)
                acc = accuracy_score(y_valid, pred)
                iso_a = accuracy_score(y_valid[valid_iso], pred[valid_iso])
                if acc > best_overall:
                    best_overall = acc
                    print(f"    XGB+MLP+LP X={xw:.2f} M={mw:.2f} P={pw:.2f}: {acc:.4f} iso={iso_a:.4f} ***", flush=True)

print(f"\n=== RESULT: Base={best_base:.4f} Best={best_overall:.4f} (gain={best_overall-best_base:+.4f}) ===", flush=True)
print("Done.", flush=True)
