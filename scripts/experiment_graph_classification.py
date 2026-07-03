"""Experiment: Better graph structure fusion for node classification.

Tests 5 approaches to fuse directed graph structure into the classifier,
each trained with a quick XGBoost (200 trees) and reported with accuracy.

Also tests combinations of the best approaches.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

try:
    import xgboost as xgb
except ImportError:
    xgb = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import _class_count, _label_propagation_scores, _load_npz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _data_path() -> Path:
    """Find A1.npz under data/."""
    candidates = list((ROOT / "data").iterdir())
    for p in candidates:
        target = p / "A1.npz"
        if target.exists():
            return target
    raise FileNotFoundError("A1.npz not found under data/")


def _report(name: str, score: float, elapsed: float) -> None:
    print(f"  {name:<55s}  acc={score:.4f}  ({elapsed:.1f}s)")


def _train_xgb(
    x_train: sparse.csr_matrix | np.ndarray,
    y_train: np.ndarray,
    x_valid: sparse.csr_matrix | np.ndarray,
    y_valid: np.ndarray,
    class_count: int,
    seed: int = 2026,
    n_estimators: int = 200,
    **kwargs,
) -> float:
    """Train a quick XGBoost, return validation accuracy."""
    if xgb is None:
        raise ImportError("xgboost not installed")
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=kwargs.get("max_depth", 3),
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.85,
        objective="multi:softprob",
        num_class=class_count,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
    )
    model.fit(x_train, y_train, verbose=False)
    preds = model.predict(x_valid)
    return float(accuracy_score(y_valid, preds))


# ---------------------------------------------------------------------------
# Approach 1: Directed graph propagation (forward + backward)
# ---------------------------------------------------------------------------

def approach_directed_sgc(
    adj: sparse.csr_matrix,
    attr: sparse.csr_matrix,
    n_components: int = 128,
    max_hops: int = 2,
) -> sparse.csr_matrix:
    """Directed SGC: separate A_out @ X (forward) and A_in @ X (backward).

    Instead of (A + A^T)^k X, compute:
      forward: A_norm^k @ X
      backward: A_norm^T.k @ X  (i.e., (A^T)_norm^k @ X)
    Also includes the symmetric version for comparison.
    """
    n = adj.shape[0]

    # Reduce attribute dimensionality
    if attr.shape[1] > n_components:
        svd = TruncatedSVD(n_components=n_components, random_state=2026)
        x = svd.fit_transform(attr)
    else:
        x = attr.toarray() if sparse.issparse(attr) else attr

    # Normalized graphs: A_out (row-stochastic), A_in (col-stochastic = row-stochastic on A^T)
    a_out = normalize(adj, norm="l1", axis=1)  # each row sums to 1
    a_in = normalize(adj.T, norm="l1", axis=1)  # each row sums to 1
    a_sym = normalize(adj + adj.T + sparse.eye(n, format="csr"), norm="l1", axis=1)

    features = []
    for name, g in [("out", a_out), ("in", a_in), ("sym", a_sym)]:
        cur = x.copy()
        for k in range(1, max_hops + 1):
            cur = g @ cur
            # L2 normalize rows
            norms = np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-10)
            cur_normed = cur / norms
            features.append(sparse.csr_matrix(cur_normed, dtype=np.float32))

    return sparse.hstack(features, format="csr")


# ---------------------------------------------------------------------------
# Approach 2: Personalized PageRank (PPR) features via power iteration
# ---------------------------------------------------------------------------

def approach_ppr_embeddings(
    adj: sparse.csr_matrix,
    n_nodes: int,
    teleport_prob: float = 0.15,
    n_iter: int = 20,
    n_landmarks: int = 200,
    seed: int = 2026,
) -> np.ndarray:
    """Compute Personalized PageRank vectors using power iteration.

    Instead of computing PPR for ALL nodes (expensive), select a subset of
    "landmark" nodes and compute their PPR vectors. Each node gets a feature
    vector of dimension = n_landmarks representing its PPR proximity to landmarks.

    For each landmark, solve: ppr = (1 - alpha) * e_i + alpha * A.T * ppr
    but using row-stochastic normalization on the graph.

    To keep it fast: use symmetrized graph and compute PPR via simple iteration.
    """
    rng = np.random.RandomState(seed)
    rng.shuffle(np.arange(n_nodes))
    landmarks = rng.choice(n_nodes, size=min(n_landmarks, n_nodes), replace=False)

    # Symmetrized graph for propagation stability
    g = (adj + adj.T).tocsr()
    # Add self-loops and normalize
    g = g + sparse.eye(n_nodes, format="csr")
    g = normalize(g, norm="l1", axis=1)

    alpha = 1.0 - teleport_prob

    ppr_features = np.zeros((n_nodes, len(landmarks)), dtype=np.float32)
    for i, l in enumerate(landmarks):
        p = np.zeros(n_nodes, dtype=np.float64)
        p[l] = 1.0
        for _ in range(n_iter):
            p = alpha * (g.T @ p) + (1.0 - alpha) * p
        ppr_features[:, i] = p.astype(np.float32)

    return ppr_features


# ---------------------------------------------------------------------------
# Approach 3: Graph factorization embeddings (TruncatedSVD on adjacency)
# ---------------------------------------------------------------------------

def approach_graph_factorization(
    adj: sparse.csr_matrix,
    n_components: int = 64,
    seed: int = 2026,
) -> np.ndarray:
    """Run TruncatedSVD on the adjacency matrix itself to get graph embeddings.

    A ≈ U * sigma * V^T.
    Use U * sqrt(sigma) as node embeddings (akin to spectral embedding).
    """
    # Symmetrize for simpler embedding
    g = (adj + adj.T).tocsr()

    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    emb = svd.fit_transform(g)

    # Also try directed: treat [A, A^T] as bipartite-like layout
    svd_dir = TruncatedSVD(n_components=n_components, random_state=seed)
    concat = sparse.hstack([adj, adj.T], format="csr")
    emb_dir = svd_dir.fit_transform(concat)

    return np.column_stack([emb, emb_dir]).astype(np.float32)


# ---------------------------------------------------------------------------
# Approach 4: Weighted degree features with direction-aware aggregation
# ---------------------------------------------------------------------------

def approach_weighted_degrees(
    adj: sparse.csr_matrix,
    attr: sparse.csr_matrix,
) -> sparse.csr_matrix:
    """Combine in/out degree with feature sum per direction.

    Key idea: instead of just counting edges, also aggregate the SUM of
    neighbor features along each direction. This gives directional feature
    concentration signals.
    """
    out_deg = np.asarray(adj.sum(axis=1)).ravel()
    in_deg = np.asarray(adj.sum(axis=0)).ravel()
    total_deg = out_deg + in_deg

    # Feature sums along each direction
    # Feature sums along each direction
    out_feat_sum = np.asarray((adj @ attr).sum(axis=1)).ravel()  # features flowing OUT
    in_feat_sum = np.asarray((adj.T @ attr).sum(axis=1)).ravel()  # features flowing IN

    # Average feature value per neighbor (directional)
    out_avg = np.divide(out_feat_sum, out_deg, out=np.zeros_like(out_feat_sum), where=out_deg > 0)
    in_avg = np.divide(in_feat_sum, in_deg, out=np.zeros_like(in_feat_sum), where=in_deg > 0)

    # Direction ratio features
    out_ratio = np.divide(out_deg, total_deg, out=np.zeros_like(out_deg), where=total_deg > 0)
    in_ratio = np.divide(in_deg, total_deg, out=np.zeros_like(in_deg), where=total_deg > 0)

    features = np.column_stack([
        np.log1p(out_deg),
        np.log1p(in_deg),
        np.log1p(total_deg),
        np.log1p(out_feat_sum),
        np.log1p(in_feat_sum),
        out_avg,
        in_avg,
        out_ratio,
        in_ratio,
        np.log1p(out_deg + 1) - np.log1p(in_deg + 1),  # direction bias
    ])
    # Handle NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return sparse.csr_matrix(features, dtype=np.float32)


# ---------------------------------------------------------------------------
# Approach 5: Directed multi-hop label propagation features
# ---------------------------------------------------------------------------

def approach_directed_label_features(
    adj: sparse.csr_matrix,
    labels: np.ndarray,
    train_idx: np.ndarray,
    class_count: int,
    max_hops: int = 4,
) -> sparse.csr_matrix:
    """Multi-hop label propagation on directed graph.

    Computes label distributions at 1..max_hops for:
      - A_out (forward propagation)
      - A_in (backward / reverse propagation)
      - A_out with self-loops
      - A_in with self-loops

    The key difference from current code: this uses more hops (up to 4)
    and also computes them as separate feature groups, plus interaction
    features (forward * backward label distribution).
    """
    n = adj.shape[0]
    seed_y = labels[train_idx].astype(int)
    rows = train_idx.astype(int)
    cols = seed_y
    vals = np.ones(len(train_idx), dtype=np.float32)
    y = sparse.csr_matrix((vals, (rows, cols)), shape=(n, class_count))

    graphs = {
        "out": adj,
        "out_self": adj + sparse.eye(n, format="csr"),
        "in": adj.T,
        "in_self": adj.T + sparse.eye(n, format="csr"),
    }

    features = []
    for name, g in graphs.items():
        g_norm = normalize(g, norm="l1", axis=1)
        current = y.copy()
        for k in range(1, max_hops + 1):
            current = g_norm @ current
            current = normalize(current, norm="l1", axis=1, copy=False)
            features.append(current.tocsr())

    return sparse.hstack(features, format="csr")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if xgb is None:
        print("ERROR: xgboost is not installed. Cannot train classifiers.")
        sys.exit(1)

    print("=" * 72)
    print("  Directed Graph Structure Fusion Experiments")
    print("=" * 72)

    t0 = time.time()

    # --- Load data ---
    adj, attr, labels, train_idx, _ = _load_npz(_data_path())
    class_count = _class_count(labels, train_idx)
    n_nodes = adj.shape[0]
    print(f"\nData: {n_nodes} nodes, {adj.nnz} edges, {attr.shape[1]} attr dims, {class_count} classes")
    print(f"  Train: {len(train_idx)}, zero out-deg: {(np.asarray(adj.sum(axis=1)).ravel() == 0).sum()}, "
          f"zero in-deg: {(np.asarray(adj.sum(axis=0)).ravel() == 0).sum()}")

    # --- Train / valid split ---
    inner, valid = train_test_split(
        train_idx,
        test_size=0.18,
        random_state=2026,
        stratify=labels[train_idx].astype(int),
    )
    y_inner = labels[inner].astype(int)
    y_valid = labels[valid].astype(int)
    print(f"  Inner train: {len(inner)}, Valid: {len(valid)}")

    # =======================================================================
    # APPROACH 1: Directed SGC
    # =======================================================================
    print("\n" + "-" * 72)
    print("APPROACH 1: Directed SGC (forward + backward + symmetric)")
    print("-" * 72)

    sgc_feat_all = approach_directed_sgc(adj, attr, max_hops=2)
    # Attach raw attr too
    feat1 = sparse.hstack([attr, sgc_feat_all], format="csr")

    t1 = time.time()
    acc1 = _train_xgb(feat1[inner], y_inner, feat1[valid], y_valid, class_count)
    _report("Directed SGC + raw attr (out/in/sym x 1-2 hops)", acc1, time.time() - t1)

    # =======================================================================
    # APPROACH 2: PPR embeddings via landmark nodes
    # =======================================================================
    print("\n" + "-" * 72)
    print("APPROACH 2: Personalized PageRank landmark embeddings")
    print("-" * 72)

    t2a = time.time()
    ppr_feat = approach_ppr_embeddings(adj, n_nodes, n_landmarks=200, n_iter=20)
    print(f"    PPR embeddings computed: {ppr_feat.shape} ({time.time() - t2a:.1f}s)")

    feat2 = sparse.hstack([attr, sparse.csr_matrix(ppr_feat)], format="csr")
    t2b = time.time()
    acc2 = _train_xgb(feat2[inner], y_inner, feat2[valid], y_valid, class_count)
    _report("PPR embeddings (200 landmarks) + raw attr", acc2, time.time() - t2b)

    # PPR with more landmarks
    if n_nodes >= 500:
        t2c = time.time()
        ppr_feat2 = approach_ppr_embeddings(adj, n_nodes, n_landmarks=500, n_iter=15)
        print(f"    PPR 500-landmark embeddings: {ppr_feat2.shape} ({time.time() - t2c:.1f}s)")
        feat2b = sparse.hstack([attr, sparse.csr_matrix(ppr_feat2)], format="csr")
        t2d = time.time()
        acc2b = _train_xgb(feat2b[inner], y_inner, feat2b[valid], y_valid, class_count)
        _report("PPR embeddings (500 landmarks) + raw attr", acc2b, time.time() - t2d)

    # =======================================================================
    # APPROACH 3: Graph factorization embeddings
    # =======================================================================
    print("\n" + "-" * 72)
    print("APPROACH 3: Graph factorization (SVD on adjacency)")
    print("-" * 72)

    t3a = time.time()
    gf_feat = approach_graph_factorization(adj, n_components=64)
    print(f"    Graph factorization embeddings: {gf_feat.shape} ({time.time() - t3a:.1f}s)")

    feat3 = sparse.hstack([attr, sparse.csr_matrix(gf_feat)], format="csr")
    t3b = time.time()
    acc3 = _train_xgb(feat3[inner], y_inner, feat3[valid], y_valid, class_count)
    _report("SVD graph embeddings (sym + dir, 64+64) + raw attr", acc3, time.time() - t3b)

    # Try more components
    t3c = time.time()
    gf_feat2 = approach_graph_factorization(adj, n_components=128)
    print(f"    Graph factorization embeddings (128d): {gf_feat2.shape} ({time.time() - t3c:.1f}s)")
    feat3b = sparse.hstack([attr, sparse.csr_matrix(gf_feat2)], format="csr")
    t3d = time.time()
    acc3b = _train_xgb(feat3b[inner], y_inner, feat3b[valid], y_valid, class_count)
    _report("SVD graph embeddings (sym + dir, 128+128) + raw attr", acc3b, time.time() - t3d)

    # =======================================================================
    # APPROACH 4: Weighted degree features
    # =======================================================================
    print("\n" + "-" * 72)
    print("APPROACH 4: Weighted directional degree features")
    print("-" * 72)

    t4a = time.time()
    deg_feat = approach_weighted_degrees(adj, attr)
    feat4 = sparse.hstack([attr, deg_feat], format="csr")
    t4b = time.time()
    acc4 = _train_xgb(feat4[inner], y_inner, feat4[valid], y_valid, class_count)
    _report("Weighted directional degrees + raw attr", acc4, time.time() - t4b)

    # =======================================================================
    # APPROACH 5: Directed multi-hop label features
    # =======================================================================
    print("\n" + "-" * 72)
    print("APPROACH 5: Directed multi-hop label propagation")
    print("-" * 72)

    t5a = time.time()
    label_feat_dir = approach_directed_label_features(adj, labels, inner, class_count, max_hops=3)
    print(f"    Directed label features: {label_feat_dir.shape} ({time.time() - t5a:.1f}s)")

    feat5 = sparse.hstack([attr, label_feat_dir], format="csr")
    t5b = time.time()
    acc5 = _train_xgb(feat5[inner], y_inner, feat5[valid], y_valid, class_count)
    _report("Directed multi-hop label features (out/in, 3 hops) + attr", acc5, time.time() - t5b)

    # =======================================================================
    # COMBINATIONS
    # =======================================================================
    print("\n" + "-" * 72)
    print("COMBINATIONS: Best approaches fused together")
    print("-" * 72)

    # Combination: Directed SGC + Graph factorization
    t_c1 = time.time()
    feat_c1 = sparse.hstack([attr, sgc_feat_all, sparse.csr_matrix(gf_feat)], format="csr")
    acc_c1 = _train_xgb(feat_c1[inner], y_inner, feat_c1[valid], y_valid, class_count)
    _report("Attr + Directed SGC + Graph factorization", acc_c1, time.time() - t_c1)

    # Combination: Directed SGC + PPR
    t_c2 = time.time()
    feat_c2 = sparse.hstack([attr, sgc_feat_all, sparse.csr_matrix(ppr_feat)], format="csr")
    acc_c2 = _train_xgb(feat_c2[inner], y_inner, feat_c2[valid], y_valid, class_count)
    _report("Attr + Directed SGC + PPR (200)", acc_c2, time.time() - t_c2)

    # Combination: Directed SGC + Weighted degrees
    t_c3 = time.time()
    feat_c3 = sparse.hstack([attr, sgc_feat_all, deg_feat], format="csr")
    acc_c3 = _train_xgb(feat_c3[inner], y_inner, feat_c3[valid], y_valid, class_count)
    _report("Attr + Directed SGC + Weighted degrees", acc_c3, time.time() - t_c3)

    # Combination: Directed label features + Dir SGC
    t_c4 = time.time()
    feat_c4 = sparse.hstack([attr, sgc_feat_all, label_feat_dir], format="csr")
    acc_c4 = _train_xgb(feat_c4[inner], y_inner, feat_c4[valid], y_valid, class_count)
    _report("Attr + Directed SGC + Directed label features", acc_c4, time.time() - t_c4)

    # Combination: ALL of the above
    t_c5 = time.time()
    feat_c5 = sparse.hstack(
        [attr, sgc_feat_all, sparse.csr_matrix(gf_feat),
         sparse.csr_matrix(ppr_feat), deg_feat, label_feat_dir],
        format="csr",
    )
    acc_c5 = _train_xgb(feat_c5[inner], y_inner, feat_c5[valid], y_valid, class_count)
    _report("All features combined", acc_c5, time.time() - t_c5)

    # =======================================================================
    # BASELINE comparison: reproduce current best features
    # =======================================================================
    print("\n" + "-" * 72)
    print("BASELINE: Current best XGBoost features (for comparison)")
    print("-" * 72)

    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    train_label_seed = sparse.csr_matrix(
        (np.ones(len(inner), dtype=np.float32), (inner, labels[inner].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    base_label_features = [
        normalize(base @ train_label_seed, norm="l1", axis=1)
        for base in [graph, adj, adj.T]
    ]

    # SGC (symmetric only)
    n_comp = min(128, attr.shape[1])
    svd = TruncatedSVD(n_components=n_comp, random_state=2026)
    x_svd = svd.fit_transform(attr)
    a_norm = normalize(graph + sparse.eye(n_nodes, format="csr"), norm="l1", axis=1)
    sgc_sym = []
    cur = x_svd.copy()
    for k in range(1, 3):
        cur = a_norm @ cur
        norms = np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-10)
        cur_normed = cur / norms
        sgc_sym.append(sparse.csr_matrix(cur_normed))

    # Structural features
    out_deg_b = np.asarray(adj.sum(axis=1)).ravel()
    in_deg_b = np.asarray(adj.sum(axis=0)).ravel()
    total_deg_b = np.asarray(graph.sum(axis=1)).ravel()
    struct = np.column_stack([
        np.log1p(out_deg_b), np.log1p(in_deg_b), np.log1p(total_deg_b),
        np.log1p(out_deg_b + 1) - np.log1p(in_deg_b + 1),
    ])
    # Quick PageRank
    d = 0.85
    pagerank = (1 - d) / n_nodes + d * total_deg_b / max(total_deg_b.sum(), 1)
    struct = np.column_stack([struct, np.log1p(pagerank * n_nodes)])
    # Clustering coef
    undirected = ((adj + adj.T) > 0).astype(np.float32)
    deg2 = np.asarray(undirected.sum(axis=1)).ravel()
    triangles = undirected.dot(undirected).multiply(undirected).sum(axis=1).A1 / 2.0
    max_possible = deg2 * (deg2 - 1) / 2.0
    cluster_coef = np.divide(triangles, max_possible, out=np.zeros_like(triangles), where=max_possible > 0)
    struct = np.column_stack([struct, cluster_coef])
    struct_sp = sparse.csr_matrix(struct)

    baseline_feat = sparse.hstack(
        [attr, *base_label_features, sparse.csr_matrix(np.log1p(degree)),
         sgc_sym[0], sgc_sym[1], struct_sp],
        format="csr",
    )
    t_bl = time.time()
    acc_bl = _train_xgb(baseline_feat[inner], y_inner, baseline_feat[valid], y_valid, class_count)
    _report("Baseline (current best XGB features)", acc_bl, time.time() - t_bl)

    # =======================================================================
    # Summary
    # =======================================================================
    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"\n{'Approach':<55s}  {'Accuracy':>8s}")
    print("-" * 72)
    print(f"  {'Baseline (current best XGB features)':<53s}  {acc_bl:.4f}")
    print(f"  {'1. Directed SGC + raw attr':<53s}  {acc1:.4f}")
    print(f"  {'2. PPR embeddings (200 landmarks) + raw attr':<53s}  {acc2:.4f}")
    if n_nodes >= 500:
        print(f"  {'2b. PPR embeddings (500 landmarks) + raw attr':<53s}  {acc2b:.4f}")
    print(f"  {'3. SVD graph embeddings + raw attr':<53s}  {acc3:.4f}")
    print(f"  {'3b. SVD graph embeddings (128+128) + raw attr':<53s}  {acc3b:.4f}")
    print(f"  {'4. Weighted directional degrees + raw attr':<53s}  {acc4:.4f}")
    print(f"  {'5. Directed multi-hop label features + attr':<53s}  {acc5:.4f}")
    print("-" * 72)
    print(f"  {'C1. Dir SGC + Graph factorization + attr':<53s}  {acc_c1:.4f}")
    print(f"  {'C2. Dir SGC + PPR + attr':<53s}  {acc_c2:.4f}")
    print(f"  {'C3. Dir SGC + Weighted degrees + attr':<53s}  {acc_c3:.4f}")
    print(f"  {'C4. Dir SGC + Dir label features + attr':<53s}  {acc_c4:.4f}")
    print(f"  {'C5. ALL features combined + attr':<53s}  {acc_c5:.4f}")
    print("=" * 72)

    # Best improvement
    all_scores = {
        "baseline": acc_bl,
        "directed_sgc": acc1,
        "ppr_200": acc2,
        "svd_graph": acc3,
        "svd_graph_256": acc3b,
        "weighted_deg": acc4,
        "directed_label": acc5,
        "comb_sgc_svd": acc_c1,
        "comb_sgc_ppr": acc_c2,
        "comb_sgc_deg": acc_c3,
        "comb_sgc_label": acc_c4,
        "comb_all": acc_c5,
    }
    if n_nodes >= 500:
        all_scores["ppr_500"] = acc2b
    best_name = max(all_scores, key=all_scores.__getitem__)
    best_acc = all_scores[best_name]
    improvement = (best_acc - acc_bl) * 100
    print(f"\nBest: {best_name} with {best_acc:.4f} (+{improvement:.2f}% vs baseline)")
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
