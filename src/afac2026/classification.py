from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover - optional local dependency
    xgb = None

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional local dependency
    lgb = None


def _load_npz(path: Path):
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


def _class_count(labels: np.ndarray, train_idx: np.ndarray) -> int:
    known = labels[train_idx]
    return int(known.max()) + 1


def _graph_label_features(
    adj: sparse.csr_matrix,
    labels: np.ndarray,
    seed_idx: np.ndarray,
    class_count: int,
) -> sparse.csr_matrix:
    n_nodes = adj.shape[0]
    seed_y = labels[seed_idx].astype(int)
    rows = seed_idx.astype(int)
    cols = seed_y
    vals = np.ones(len(seed_idx), dtype=np.float32)
    y = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, class_count))
    graph = (adj + adj.T).tocsr()
    counts = graph @ y
    counts = normalize(counts, norm="l1", axis=1, copy=False)
    return counts.tocsr()


def _sgc_feature_propagation(
    adj: sparse.spmatrix,
    attr: sparse.spmatrix,
    max_hops: int = 3,
) -> list[sparse.csr_matrix]:
    """SGC-style feature propagation: A^k X, for k=1..max_hops.

    Propagates the ORIGINAL node features through the graph (not labels).
    This is the key insight from SGC: neighbor feature aggregation.
    """
    n_nodes = adj.shape[0]
    g = (adj + adj.T).tocsr()  # undirected for propagation stability
    g_norm = normalize(g + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)

    # Reduce attr to 128 dims via SVD for speed if too large
    if attr.shape[1] > 300:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=128, random_state=2026)
        x = svd.fit_transform(attr)
    else:
        x = attr.toarray() if sparse.issparse(attr) else attr

    results = []
    current = x.copy()
    for k in range(1, max_hops + 1):
        current = g_norm @ current
        # L2 normalize each row
        row_norms = np.linalg.norm(current, axis=1, keepdims=True)
        row_norms = np.maximum(row_norms, 1e-10)
        current = current / row_norms
        results.append(sparse.csr_matrix(current))

    return results


def _directed_sgc_propagation(
    adj: sparse.spmatrix,
    attr: sparse.spmatrix,
    max_hops: int = 2,
) -> list[sparse.csr_matrix]:
    """Direction-aware SGC: separate forward (A_out) and backward (A_in) propagation."""
    n_nodes = adj.shape[0]
    if attr.shape[1] > 300:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=128, random_state=2026)
        x = svd.fit_transform(attr)
    else:
        x = attr.toarray() if sparse.issparse(attr) else attr

    graphs = {
        "out": adj,
        "in": adj.T,
        "sym": (adj + adj.T).tocsr(),
    }

    results = []
    for name, g in graphs.items():
        g_norm = normalize(g + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
        current = x.copy()
        for k in range(1, max_hops + 1):
            current = g_norm @ current
            row_norms = np.linalg.norm(current, axis=1, keepdims=True)
            current = current / np.maximum(row_norms, 1e-10)
            results.append(sparse.csr_matrix(current))
    return results


def _ppr_landmark_features(
    adj: sparse.spmatrix,
    n_landmarks: int = 300,
    seed: int = 2026,
) -> sparse.csr_matrix:
    """Personalized PageRank landmark embeddings via power iteration.

    Selects random landmark nodes and computes PPR vectors.
    """
    n_nodes = adj.shape[0]
    n_landmarks = min(n_landmarks, n_nodes)
    g = (adj + adj.T).tocsr()
    g_norm = normalize(g, norm="l1", axis=1)

    rng = np.random.RandomState(seed)
    landmarks = rng.choice(n_nodes, size=n_landmarks, replace=False)

    ppr = np.zeros((n_nodes, n_landmarks), dtype=np.float32)
    for li, l in enumerate(landmarks):
        p = np.zeros(n_nodes, dtype=np.float32)
        p[l] = 1.0
        for _ in range(20):
            p = 0.15 * p + 0.85 * g_norm.T @ p
        ppr[:, li] = p
    return sparse.csr_matrix(ppr)


def _multi_hop_label_features(
    adj: sparse.spmatrix,
    labels: np.ndarray,
    seed_idx: np.ndarray,
    class_count: int,
    max_hops: int = 3,
) -> list[sparse.csr_matrix]:
    """SGC-style multi-hop label propagation features.

    Returns [1-hop, 2-hop, ..., max_hops-hop] label distributions
    for BOTH directed (adj) and undirected (adj+adj.T) views.
    """
    n_nodes = adj.shape[0]
    seed_y = labels[seed_idx].astype(int)
    rows = seed_idx.astype(int)
    cols = seed_y
    vals = np.ones(len(seed_idx), dtype=np.float32)
    y = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, class_count))

    graphs = {
        "sym": (adj + adj.T).tocsr(),
        "out": adj,
        "in": adj.T,
    }

    results = []
    for name, g in graphs.items():
        g_self = g + sparse.eye(n_nodes, format="csr")
        g_norm = normalize(g_self, norm="l1", axis=1)
        current = y.copy()
        for k in range(1, max_hops + 1):
            current = g_norm @ current
            current = normalize(current, norm="l1", axis=1, copy=False)
            results.append(current.tocsr())

    return results


def _graph_structural_features(
    adj: sparse.csr_matrix,
) -> sparse.csr_matrix:
    """Compute structural features: in/out degree, PageRank, clustering."""
    n_nodes = adj.shape[0]
    sym = (adj + adj.T).tocsr()

    out_deg = np.asarray(adj.sum(axis=1)).ravel()
    in_deg = np.asarray(adj.sum(axis=0)).ravel()
    total_deg = np.asarray(sym.sum(axis=1)).ravel()

    features_list = [
        np.log1p(out_deg),
        np.log1p(in_deg),
        np.log1p(total_deg),
        np.log1p(out_deg + 1) - np.log1p(in_deg + 1),  # direction bias
    ]

    # Simple PageRank: (1-d) + d * deg / total, d=0.85
    d = 0.85
    total_sum = total_deg.sum()
    pagerank = (1 - d) / n_nodes + d * total_deg / max(total_sum, 1)
    features_list.append(np.log1p(pagerank * n_nodes))

    # Clustering coefficient approximation for SNAP
    # For directed graphs: fraction of directed 2-paths that form a triangle
    # A_undirected = I(A > 0 or A.T > 0)
    undirected = ((adj + adj.T) > 0).astype(np.float32)
    deg2 = np.asarray(undirected.sum(axis=1)).ravel()
    # Simple local clustering on undirected graph
    triangles = undirected.dot(undirected).multiply(undirected).sum(axis=1).A1 / 2.0
    max_possible = deg2 * (deg2 - 1) / 2.0
    cluster_coef = np.divide(triangles, max_possible, out=np.zeros_like(triangles), where=max_possible > 0)
    features_list.append(cluster_coef)

    return sparse.csr_matrix(np.column_stack(features_list))


def _smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    target_ratio: float = 0.5,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Manual SMOTE-style oversampling for minority classes.

    For each minority class, generate synthetic samples by interpolating
    between random pairs of same-class samples with Gaussian noise.
    """
    rng = np.random.RandomState(seed)
    class_counts = np.bincount(y)
    max_count = class_counts.max()
    threshold = int(max_count * target_ratio)

    new_X = [X]
    new_y = [y]

    for c in range(len(class_counts)):
        n = class_counts[c]
        if n >= threshold or n == 0:
            continue
        n_synthetic = threshold - n
        mask = y == c
        X_c = X[mask]

        # Generate synthetic samples via interpolation + noise
        idx1 = rng.randint(0, n, size=n_synthetic)
        idx2 = rng.randint(0, n, size=n_synthetic)
        lam = rng.uniform(0.0, 1.0, size=(n_synthetic, 1))
        synthetic = lam * X_c[idx1] + (1 - lam) * X_c[idx2]
        # Add small Gaussian noise
        noise = rng.normal(0, 0.01, size=synthetic.shape).astype(np.float32)
        synthetic = synthetic + noise

        new_X.append(synthetic.astype(np.float32))
        new_y.append(np.full(n_synthetic, c, dtype=y.dtype))

    return np.vstack(new_X), np.concatenate(new_y)


def _augment_graph_for_isolated(
    adj: sparse.csr_matrix,
    attr: sparse.spmatrix,
    seed_idx: np.ndarray,
    k: int = 10,
    seed: int = 2026,
) -> sparse.csr_matrix:
    """Build KNN edges for isolated (degree=0) nodes to labeled nodes only.

    This is more effective than connecting to all nodes because:
    - Labeled nodes provide direct supervision signal
    - Label propagation can flow through these edges
    - Avoids connecting to unlabeled noise nodes
    """
    n_nodes = adj.shape[0]
    sym = (adj + adj.T).tocsr()
    deg = np.asarray(sym.sum(axis=1)).ravel()
    isolated_mask = deg == 0

    if isolated_mask.sum() == 0:
        return sym

    # Reduce attr dim for efficient similarity
    if attr.shape[1] > 128:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=128, random_state=seed)
        attr_emb = svd.fit_transform(attr)
    else:
        attr_emb = attr.toarray() if sparse.issparse(attr) else np.asarray(attr)

    # Find k nearest labeled nodes for each isolated node
    from sklearn.neighbors import NearestNeighbors
    k_eff = min(k, len(seed_idx))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine")
    nn.fit(attr_emb[seed_idx])
    knn_indices = nn.kneighbors(attr_emb[isolated_mask], return_distance=False)

    # Build sparse KNN graph: isolated → labeled
    iso_indices = np.where(isolated_mask)[0]
    rows = np.repeat(iso_indices, k_eff)
    cols = seed_idx[knn_indices.ravel()]
    vals = np.ones(len(rows), dtype=np.float32)
    knn_graph = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))

    aug = sym + knn_graph
    aug = (aug > 0).astype(np.float32)
    return aug.tocsr()


def _label_propagation_scores(
    adj: sparse.csr_matrix,
    labels: np.ndarray,
    seed_idx: np.ndarray,
    class_count: int,
    alpha: float,
    iterations: int,
    self_loop: bool = True,
) -> np.ndarray:
    n_nodes = adj.shape[0]
    graph = (adj + adj.T).tocsr()
    if self_loop:
        graph = graph + sparse.eye(n_nodes, format="csr")
    graph = normalize(graph, norm="l1", axis=1, copy=False)

    y = np.zeros((n_nodes, class_count), dtype=np.float32)
    y[seed_idx, labels[seed_idx].astype(int)] = 1.0
    f = y.copy()
    for _ in range(iterations):
        f = alpha * graph.dot(f) + (1.0 - alpha) * y
        f[seed_idx] = y[seed_idx]
    return f


def _knn_label_features(
    attr: sparse.spmatrix,
    labels: np.ndarray,
    seed_idx: np.ndarray,
    class_count: int,
    k: int = 10,
    seed: int = 2026,
) -> sparse.csr_matrix:
    """KNN feature-space label distribution.

    For each node, find k nearest labeled nodes in attribute space,
    compute their label distribution. This helps isolated nodes (deg=0)
    which get zero signal from graph-based label features.
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.decomposition import TruncatedSVD

    n_nodes = attr.shape[0]

    # Reduce dimensionality for efficient KNN
    if attr.shape[1] > 128:
        svd = TruncatedSVD(n_components=128, random_state=seed)
        attr_emb = svd.fit_transform(attr)
    else:
        attr_emb = attr.toarray() if sparse.issparse(attr) else np.asarray(attr)

    k_eff = min(k, len(seed_idx))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="cosine")
    nn.fit(attr_emb[seed_idx])
    knn_indices = nn.kneighbors(attr_emb, return_distance=False)

    # Build label distribution from KNN neighbors
    rows = np.repeat(np.arange(n_nodes), k_eff)
    cols = labels[seed_idx[knn_indices.ravel()]].astype(int)
    vals = np.ones(len(rows), dtype=np.float32)
    knn_labels = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, class_count))
    knn_labels = normalize(knn_labels, norm="l1", axis=1, copy=False)
    return knn_labels.tocsr()


def _focal_loss_objective(gamma: float = 2.0):
    """Custom multiclass focal loss objective for XGBoost (sklearn API).

    XGBoost sklearn wrapper calls fn(labels, preds) where both are numpy arrays.
    """
    def objective(labels, preds):
        labels = labels.astype(int)
        n_class = preds.shape[1]
        # Softmax
        max_pred = preds.max(axis=1, keepdims=True)
        exp_pred = np.exp(preds - max_pred)
        probs = exp_pred / exp_pred.sum(axis=1, keepdims=True)

        grad = np.zeros_like(preds)
        hess = np.zeros_like(preds)

        for c in range(n_class):
            y_c = (labels == c).astype(np.float32)
            p_c = np.clip(probs[:, c], 1e-7, 1.0 - 1e-7)
            # Focal weight: (1 - p_t)^gamma
            focal_weight = (1.0 - p_c) ** gamma
            # Gradient of focal loss w.r.t. logit_c
            grad[:, c] = focal_weight * (p_c - y_c) + gamma * focal_weight * np.log(p_c) * (p_c - y_c) / (1.0 - p_c)
            # Hessian (diagonal approximation)
            hess[:, c] = focal_weight * p_c * (1.0 - p_c)
            hess[:, c] = np.maximum(hess[:, c], 1e-6)

        return grad, hess
    return objective


def _appnp_posterior(
    adj: sparse.csr_matrix,
    predictions: np.ndarray,
    alpha: float = 0.1,
    n_iter: int = 20,
) -> np.ndarray:
    """APPNP-style graph smoothing on model predictions.

    Instead of teleporting to one-hot labels (standard LP), teleport to
    the model's predicted probability distribution. This smooths predictions
    through the graph while preserving the model's confidence.
    """
    graph = (adj + adj.T).tocsr()
    graph = normalize(graph, norm="l1", axis=1, copy=False)
    H = predictions.copy()
    for _ in range(n_iter):
        H = (1.0 - alpha) * graph.dot(H) + alpha * predictions
    return H


def _correct_and_smooth(
    adj: sparse.csr_matrix,
    base_pred: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    class_count: int,
    alpha: float = 0.8,
    iterations: int = 50,
    graph_aug: sparse.csr_matrix | None = None,
) -> np.ndarray:
    """Correct and Smooth (C&S) post-processing from OGB.

    Two-stage label propagation on residuals then predictions:
    1. Correct (error diffusion): propagate training residuals through graph
    2. Smooth (prediction diffusion): propagate corrected predictions
    """
    n_nodes = adj.shape[0]
    graph = graph_aug if graph_aug is not None else (adj + adj.T).tocsr()
    graph = graph + sparse.eye(n_nodes, format="csr")
    graph = normalize(graph, norm="l1", axis=1, copy=False)

    # One-hot training labels
    Y = np.zeros((n_nodes, class_count), dtype=np.float32)
    Y[train_idx, labels[train_idx].astype(int)] = 1.0

    # Stage 1: Correct — propagate residuals on training nodes
    train_mask = np.zeros(n_nodes, dtype=bool)
    train_mask[train_idx] = True

    # Residuals: error on train, zero on test
    E = np.zeros((n_nodes, class_count), dtype=np.float32)
    E[train_idx] = Y[train_idx] - base_pred[train_idx]

    # Propagate residuals (diffuse errors from labeled to unlabeled)
    E_prop = E.copy()
    for _ in range(iterations):
        E_prop = alpha * graph.dot(E_prop) + (1.0 - alpha) * E
        E_prop[train_idx] = E[train_idx]

    # Corrected prediction = base + propagated residual
    corrected = base_pred + E_prop

    # Stage 2: Smooth — propagate corrected predictions
    # Reset train nodes to ground truth
    S = corrected.copy()
    S[train_idx] = Y[train_idx]
    for _ in range(iterations):
        S = alpha * graph.dot(S) + (1.0 - alpha) * corrected
        S[train_idx] = Y[train_idx]

    return S[test_idx]


def run_classification(
    npz_path: str | Path,
    sample_submission_path: str | Path,
    output_csv: str | Path,
    log_path: str | Path,
    seed: int = 2026,
    agent_plan: dict | None = None,
    max_runtime_seconds: int | None = None,
) -> dict:
    started = time.time()
    npz_path = Path(npz_path)
    sample_submission_path = Path(sample_submission_path)
    output_csv = Path(output_csv)
    log_path = Path(log_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    adj, attr, labels, train_idx, test_idx = _load_npz(npz_path)
    class_count = _class_count(labels, train_idx)
    y_train = labels[train_idx].astype(int)

    inner_train, valid = train_test_split(
        train_idx,
        test_size=0.18,
        random_state=seed,
        stratify=y_train,
    )

    rounds: list[dict] = []
    best: dict | None = None
    stop_reason = "completed_search_space"
    deadline = started + float(max_runtime_seconds) if max_runtime_seconds else None
    early_stop_cfg = (agent_plan or {}).get("early_stop", {})
    patience_rounds = int(early_stop_cfg.get("patience_rounds", 0) or 0)
    min_delta = float(early_stop_cfg.get("min_delta", 0.0) or 0.0)
    stale_rounds = 0
    c_values = [0.25, 0.6, 1.2, 2.5]
    alphas = [0.75, 0.85]

    def should_stop() -> bool:
        nonlocal stop_reason
        if deadline is not None and time.time() >= deadline:
            stop_reason = "runtime_budget_exhausted"
            return True
        if patience_rounds and stale_rounds >= patience_rounds:
            stop_reason = f"early_stop_no_improvement_{patience_rounds}_rounds"
            return True
        return False

    def update_best(candidate: dict, score: float) -> None:
        nonlocal best, stale_rounds
        if best is None or score > float(best["score"]) + min_delta:
            best = candidate
            stale_rounds = 0
        else:
            stale_rounds += 1

    for round_id, c_value in enumerate(c_values, start=1):
        if should_stop():
            break
        feature_blocks = [
            attr,
            _graph_label_features(adj, labels, inner_train, class_count),
        ]
        x = sparse.hstack(feature_blocks, format="csr")
        model = LogisticRegression(
            C=c_value,
            max_iter=1200,
            solver="lbfgs",
            random_state=seed,
        )
        model.fit(x[inner_train], labels[inner_train].astype(int))
        pred = model.predict(x[valid])
        score = float(accuracy_score(labels[valid].astype(int), pred))
        record = {
            "round": round_id,
            "task": "classification",
            "config": {
                "predictor": "logistic_regression",
                "C": c_value,
                "features": ["sparse_node_attributes", "one_hop_train_label_distribution"],
            },
            "feedback": {"inner_validation_accuracy": score},
            "next_strategy": "increase regularization search around the best validation score",
        }
        rounds.append(record)
        update_best({"score": score, "kind": "logistic", "C": c_value}, score)

    for alpha in alphas:
        if should_stop():
            break
        scores = _label_propagation_scores(
            adj,
            labels,
            inner_train,
            class_count,
            alpha=alpha,
            iterations=80,
        )
        pred = scores[valid].argmax(axis=1)
        score = float(accuracy_score(labels[valid].astype(int), pred))
        record = {
            "round": len(rounds) + 1,
            "task": "classification",
            "config": {
                "predictor": "graph_label_propagation",
                "alpha": alpha,
                "iterations": 80,
            },
            "feedback": {"inner_validation_accuracy": score},
            "next_strategy": "compare propagation-only feedback with feature model feedback",
        }
        rounds.append(record)
        update_best({"score": score, "kind": "propagation", "alpha": alpha}, score)

    if xgb is not None and not should_stop():
        graph = (adj + adj.T).tocsr()
        train_label_seed = sparse.csr_matrix(
            (
                np.ones(len(inner_train), dtype=np.float32),
                (inner_train, labels[inner_train].astype(int)),
            ),
            shape=(adj.shape[0], class_count),
        )
        label_features = [
            normalize(base @ train_label_seed, norm="l1", axis=1)
            for base in [graph, adj, adj.T]
        ]
        degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
        # SGC 2-hop: propagate attr through graph twice
        g_norm = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
        sgc_1hop = g_norm @ attr
        sgc_2hop = g_norm @ sgc_1hop
        # 2-hop label features: propagate 1-hop label features one more step
        label_features_2hop = [normalize(g_norm @ lf, norm="l1", axis=1) for lf in label_features]
        xgb_features = sparse.hstack(
            [attr, *label_features, *label_features_2hop, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
            format="csr",
        )
        xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
        xgb_seeds = [seed, 7, 19]
        for xgb_seed in xgb_seeds:
            xgb_model = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.85,
                objective="multi:softprob",
                num_class=class_count,
                eval_metric="mlogloss",
                tree_method="exact",
                random_state=xgb_seed,
                n_jobs=4,
            )
            xgb_model.fit(xgb_features[inner_train], labels[inner_train].astype(int), verbose=False)
            xgb_proba += xgb_model.predict_proba(xgb_features[valid]).astype(np.float32)
        xgb_proba /= float(len(xgb_seeds))
        propagation_scores = _label_propagation_scores(
            adj,
            labels,
            inner_train,
            class_count,
            alpha=0.98,
            iterations=150,
            self_loop=False,
        )[valid]

        # LightGBM ensemble
        lgbm_proba = None
        if lgb is not None:
            lgbm_proba = np.zeros((len(valid), class_count), dtype=np.float32)
            for lgb_seed in xgb_seeds:
                lgbm_model = lgb.LGBMClassifier(
                    n_estimators=500,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.85,
                    objective="multiclass",
                    num_class=class_count,
                    metric="multi_logloss",
                    random_state=lgb_seed,
                    n_jobs=4,
                    verbose=-1,
                )
                lgbm_model.fit(xgb_features[inner_train], labels[inner_train].astype(int))
                lgbm_proba += lgbm_model.predict_proba(xgb_features[valid]).astype(np.float32)
            lgbm_proba /= float(len(xgb_seeds))

        # 3-way ensemble: XGB + LGBM + LP
        if lgbm_proba is not None:
            for xgb_w in np.arange(0.00, 0.30, 0.02):
                for lgbm_w in np.arange(0.00, 0.30, 0.02):
                    if should_stop():
                        break
                    lp_w = 1.0 - xgb_w - lgbm_w
                    if lp_w < 0:
                        continue
                    pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * propagation_scores).argmax(axis=1)
                    score = float(accuracy_score(labels[valid].astype(int), pred))
                    rounds.append(
                        {
                            "round": len(rounds) + 1,
                            "task": "classification",
                            "config": {
                                "predictor": "xgb_lgbm_lp_3way_ensemble",
                                "xgb_weight": xgb_w,
                                "lgbm_weight": lgbm_w,
                                "lp_weight": lp_w,
                            },
                            "feedback": {"inner_validation_accuracy": score},
                            "next_strategy": "3-way ensemble of XGBoost, LightGBM, and label propagation",
                        }
                    )
                    update_best(
                        {
                            "score": score,
                            "kind": "xgb_lgbm_lp_3way",
                            "xgb_weight": xgb_w,
                            "lgbm_weight": lgbm_w,
                            "xgb_seeds": xgb_seeds,
                        },
                        score,
                    )
                if should_stop():
                    break

        # Fallback: 2-way XGB + LP
        for weight in [0.1, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.25]:
            if should_stop():
                break
            pred = (weight * xgb_proba + (1.0 - weight) * propagation_scores).argmax(axis=1)
            score = float(accuracy_score(labels[valid].astype(int), pred))
            rounds.append(
                {
                    "round": len(rounds) + 1,
                    "task": "classification",
                    "config": {
                        "predictor": "xgboost_label_propagation_ensemble",
                        "xgboost_weight": weight,
                        "xgboost_seeds": xgb_seeds,
                        "propagation_alpha": 0.98,
                        "propagation_self_loop": False,
                    },
                    "feedback": {"inner_validation_accuracy": score},
                    "next_strategy": "use tree probabilities as a low-weight correction to graph propagation",
                }
            )
            update_best(
                {
                    "score": score,
                    "kind": "xgb_propagation_ensemble",
                    "xgb_weight": weight,
                    "xgb_seeds": xgb_seeds,
                },
                score,
            )

    assert best is not None
    if best["kind"] == "logistic":
        x_full = sparse.hstack(
            [attr, _graph_label_features(adj, labels, train_idx, class_count)],
            format="csr",
        )
        final_model = LogisticRegression(
            C=best["C"],
            max_iter=1200,
            solver="lbfgs",
            random_state=seed,
        )
        final_model.fit(x_full[train_idx], labels[train_idx].astype(int))
        test_pred = final_model.predict(x_full[test_idx]).astype(int)
    elif best["kind"] in ("xgb_propagation_ensemble", "xgb_lgbm_lp_3way") and xgb is not None:
        graph = (adj + adj.T).tocsr()
        train_label_seed = sparse.csr_matrix(
            (
                np.ones(len(train_idx), dtype=np.float32),
                (train_idx, labels[train_idx].astype(int)),
            ),
            shape=(adj.shape[0], class_count),
        )
        label_features = [
            normalize(base @ train_label_seed, norm="l1", axis=1)
            for base in [graph, adj, adj.T]
        ]
        degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
        g_norm = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
        sgc_1hop = g_norm @ attr
        sgc_2hop = g_norm @ sgc_1hop
        label_features_2hop_final = [normalize(g_norm @ lf, norm="l1", axis=1) for lf in label_features]
        xgb_features = sparse.hstack(
            [attr, *label_features, *label_features_2hop_final, sparse.csr_matrix(np.log1p(degree)), sgc_2hop],
            format="csr",
        )
        xgb_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
        xgb_seeds = best.get("xgb_seeds", [seed, 7, 19])
        for xgb_seed in xgb_seeds:
            xgb_model = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.85,
                objective="multi:softprob",
                num_class=class_count,
                eval_metric="mlogloss",
                tree_method="exact",
                random_state=xgb_seed,
                n_jobs=4,
            )
            xgb_model.fit(xgb_features[train_idx], labels[train_idx].astype(int), verbose=False)
            xgb_proba += xgb_model.predict_proba(xgb_features[test_idx]).astype(np.float32)
        xgb_proba /= float(len(xgb_seeds))

        propagation_scores = _label_propagation_scores(
            adj, labels, train_idx, class_count,
            alpha=0.98, iterations=150, self_loop=False,
        )[test_idx]

        if best["kind"] == "xgb_lgbm_lp_3way" and lgb is not None:
            lgbm_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
            for lgb_seed in xgb_seeds:
                lgbm_model = lgb.LGBMClassifier(
                    n_estimators=500,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.9,
                    colsample_bytree=0.85,
                    objective="multiclass",
                    num_class=class_count,
                    metric="multi_logloss",
                    random_state=lgb_seed,
                    n_jobs=4,
                    verbose=-1,
                )
                lgbm_model.fit(xgb_features[train_idx], labels[train_idx].astype(int))
                lgbm_proba += lgbm_model.predict_proba(xgb_features[test_idx]).astype(np.float32)
            lgbm_proba /= float(len(xgb_seeds))
            xgb_w = best["xgb_weight"]
            lgbm_w = best["lgbm_weight"]
            lp_w = 1.0 - xgb_w - lgbm_w
            test_pred = (xgb_w * xgb_proba + lgbm_w * lgbm_proba + lp_w * propagation_scores).argmax(axis=1).astype(int)
        else:
            weight = best["xgb_weight"]
            test_pred = (weight * xgb_proba + (1.0 - weight) * propagation_scores).argmax(axis=1).astype(int)
    else:
        scores = _label_propagation_scores(
            adj, labels, train_idx, class_count,
            alpha=best["alpha"], iterations=100,
        )
        test_pred = scores[test_idx].argmax(axis=1).astype(int)

    sample = pd.read_csv(sample_submission_path)
    order = sample["test_idx"].to_numpy()
    pred_map = dict(zip(test_idx.astype(int), test_pred.tolist()))
    sample["label"] = [int(pred_map[int(idx)]) for idx in order]
    sample.to_csv(output_csv, index=False)

    result = {
        "task": "classification",
        "input": str(npz_path),
        "output": str(output_csv),
        "best_config": best,
        "agent_plan": agent_plan or {},
        "rounds": rounds,
        "stop_reason": stop_reason,
        "runtime_seconds": round(time.time() - started, 3),
    }
    log_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
