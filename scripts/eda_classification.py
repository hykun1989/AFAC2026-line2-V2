"""EDA on classification input features: XGBoost's 1051-dim input."""
from __future__ import annotations
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

data = np.load(str(Path(__file__).resolve().parents[1] / "data" / "A分类" / "A1.npz"))
adj = sparse.csr_matrix(
    (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
    shape=tuple(data["adj_shape"]),
)
attr = sparse.csr_matrix(
    (data["attr_data"], data["attr_indices"], data["attr_indptr"]),
    shape=tuple(data["attr_shape"]),
)
labels = data["labels"]
train_idx = data["train_idx"]
test_idx = data["test_idx"]

class_count = int(labels[train_idx].max()) + 1
graph = (adj + adj.T).tocsr()

# Build ALL features exactly like the pipeline does
# Label features
train_label_seed = sparse.csr_matrix(
    (np.ones(len(train_idx), dtype=np.float32), (train_idx, labels[train_idx].astype(int))),
    shape=(adj.shape[0], class_count),
)
label_1hop = normalize(graph @ train_label_seed, norm="l1", axis=1)
g_norm = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
label_2hop = normalize(g_norm @ label_1hop, norm="l1", axis=1)

degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]

# SGC features
from sklearn.decomposition import TruncatedSVD
svd = TruncatedSVD(n_components=128, random_state=2026)
x = svd.fit_transform(attr)
g_norm2 = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
sgc_1 = g_norm2 @ x; sgc_1 /= np.maximum(np.linalg.norm(sgc_1, axis=1, keepdims=True), 1e-10)
sgc_2 = g_norm2 @ sgc_1; sgc_2 /= np.maximum(np.linalg.norm(sgc_2, axis=1, keepdims=True), 1e-10)

# Struct features
sym = (adj + adj.T).tocsr()
out_deg = np.asarray(adj.sum(axis=1)).ravel()
in_deg = np.asarray(adj.sum(axis=0)).ravel()
total_deg = np.asarray(sym.sum(axis=1)).ravel()
struct_list = [
    np.log1p(out_deg), np.log1p(in_deg), np.log1p(total_deg),
    np.log1p(out_deg + 1) - np.log1p(in_deg + 1),
]
d = 0.85; total_sum = total_deg.sum()
struct_list.append(np.log1p((1-d)/adj.shape[0] + d * total_deg / max(total_sum, 1)) * adj.shape[0])
undirected = ((adj + adj.T) > 0).astype(np.float32)
deg2 = np.asarray(undirected.sum(axis=1)).ravel()
triangles = undirected.dot(undirected).multiply(undirected).sum(axis=1).A1 / 2.0
max_pos = deg2 * (deg2 - 1) / 2.0
struct_list.append(np.divide(triangles, max_pos, out=np.zeros_like(triangles), where=max_pos > 0))
struct_feat = np.column_stack(struct_list)

print("=" * 70)
print("CLASSIFICATION INPUT FEATURES - FULL EDA")
print("=" * 70)

# 1. ATTR
print("\n" + "=" * 70)
print("1. ATTR (sparse node attributes)")
print("=" * 70)
attr_dense = attr.toarray()
print(f"  Shape: {attr.shape}")
print(f"  Density: {attr.nnz / (attr.shape[0] * attr.shape[1]) * 100:.2f}%")
print(f"  Sparsity: {(1 - attr.nnz / (attr.shape[0] * attr.shape[1])) * 100:.2f}%")
print(f"  Value range: [{attr_dense.min():.4f}, {attr_dense.max():.4f}]")
print(f"  Mean: {attr_dense.mean():.4f}, Std: {attr_dense.std():.4f}")
print(f"  NaN: {np.isnan(attr_dense).sum()}, Inf: {np.isinf(attr_dense).sum()}")
print(f"  Negative: {(attr_dense < 0).sum()}, Zero: {(attr_dense == 0).sum()}")

# Per-row stats
row_sums = attr_dense.sum(axis=1)
row_nnz = attr.getnnz(axis=1)
print(f"\n  Per-row:")
print(f"    Sum:    min={row_sums.min():.2f}, max={row_sums.max():.2f}, mean={row_sums.mean():.2f}")
print(f"    NNZ:    min={row_nnz.min()}, max={row_nnz.max()}, mean={row_nnz.mean():.1f}")

# Per-col stats
col_sums = attr_dense.sum(axis=0)
col_nnz = attr.getnnz(axis=0)
col_means = attr_dense.mean(axis=0)
col_stds = attr_dense.std(axis=0)
print(f"\n  Per-column:")
print(f"    Sum:    min={col_sums.min():.2f}, max={col_sums.max():.2f}, mean={col_sums.mean():.2f}")
print(f"    NNZ:    min={col_nnz.min()}, max={col_nnz.max()}, mean={col_nnz.mean():.1f}")
print(f"    Cols with NNZ=0: {(col_nnz == 0).sum()}")
print(f"    Cols with NNZ<5: {(col_nnz < 5).sum()}")

# Check if columns are binary (0/1)
binary_cols = ((attr_dense == 0) | (attr_dense == 1)).all(axis=0)
print(f"    Binary (0/1) cols: {binary_cols.sum()} / {len(binary_cols)}")
if binary_cols.sum() < len(binary_cols):
    non_binary = attr_dense[:, ~binary_cols]
    print(f"    Non-binary col value range: [{non_binary.min():.4f}, {non_binary.max():.4f}]")

# Distribution of values (all non-zero)
non_zero = attr_dense[attr_dense > 0]
print(f"\n  Non-zero value distribution:")
print(f"    count={len(non_zero)}, mean={non_zero.mean():.4f}, std={non_zero.std():.4f}")
percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
for p in percentiles:
    print(f"    P{p}: {np.percentile(non_zero, p):.4f}")

# 2. LABEL FEATURES
print("\n" + "=" * 70)
print("2. LABEL FEATURES (1-hop & 2-hop label distribution)")
print("=" * 70)
l1 = label_1hop.toarray()
l2 = label_2hop.toarray()
for name, mat in [("label_1hop", l1), ("label_2hop", l2)]:
    print(f"\n  {name}:")
    print(f"    Shape: {mat.shape}")
    print(f"    NaN: {np.isnan(mat).sum()}, Inf: {np.isinf(mat).sum()}")
    print(f"    Row sums: min={mat.sum(axis=1).min():.4f}, max={mat.sum(axis=1).max():.4f}")
    row_all_zero = (mat.sum(axis=1) == 0).sum()
    print(f"    All-zero rows: {row_all_zero} / {len(mat)} ({row_all_zero/len(mat)*100:.1f}%)")
    print(f"    Value range: [{mat.min():.4f}, {mat.max():.4f}]")

# Check how many nodes have label info
has_label = label_1hop.sum(axis=1).A1 > 0
print(f"\n  Nodes WITH label info (1-hop): {has_label.sum()} / {len(has_label)}")
print(f"  Nodes WITHOUT label info:      {(~has_label).sum()} / {len(has_label)}")

# Label dist quality - for nodes that have label info, how peaked is the distribution?
if has_label.sum() > 0:
    max_probs = l1[has_label].max(axis=1)
    print(f"    Max probability (for nodes with info): mean={max_probs.mean():.3f}, median={np.median(max_probs):.3f}")

# 3. SGC FEATURES
print("\n" + "=" * 70)
print("3. SGC FEATURES (A^1 X, A^2 X, L2 normalized)")
print("=" * 70)
for name, mat in [("sgc_1hop", sgc_1), ("sgc_2hop", sgc_2)]:
    print(f"\n  {name}:")
    print(f"    Shape: {mat.shape}")
    print(f"    NaN: {np.isnan(mat).sum()}, Inf: {np.isinf(mat).sum()}")
    print(f"    Value range: [{mat.min():.4f}, {mat.max():.4f}]")
    print(f"    Mean: {mat.mean():.4f}, Std: {mat.std():.4f}")
    # Row norm (should be ~1 due to L2 normalization)
    row_norms = np.linalg.norm(mat, axis=1)
    print(f"    Row L2 norms: min={row_norms.min():.4f}, max={row_norms.max():.4f}, mean={row_norms.mean():.4f}")

# 4. STRUCTURAL FEATURES
print("\n" + "=" * 70)
print("4. STRUCTURAL FEATURES")
print("=" * 70)
for i, name in enumerate(["log_out_degree", "log_in_degree", "log_total_degree",
                           "direction_bias", "log_pagerank", "clustering_coef"]):
    data_col = struct_feat[:, i]
    print(f"  {name}: range=[{data_col.min():.4f},{data_col.max():.4f}], "
          f"mean={data_col.mean():.4f}, NaN={np.isnan(data_col).sum()}, "
          f"Inf={np.isinf(data_col).sum()}, zeros={(data_col == 0).sum()}")

# 5. DEGREE
print("\n" + "=" * 70)
print("5. LOG DEGREE")
print("=" * 70)
ld = np.log1p(degree.ravel())
print(f"  Value range: [{ld.min():.4f}, {ld.max():.4f}]")
print(f"  Mean: {ld.mean():.4f}, Std: {ld.std():.4f}")

# 6. OVERALL XGBoost input check
print("\n" + "=" * 70)
print("6. FULL XGBoost INPUT - ASSEMBLED")
print("=" * 70)
xgb_full = sparse.hstack([
    attr,
    label_1hop, label_2hop,
    sparse.csr_matrix(np.log1p(degree)),
    sparse.csr_matrix(sgc_1), sparse.csr_matrix(sgc_2),
    sparse.csr_matrix(struct_feat),
], format="csr")
print(f"  Shape: {xgb_full.shape}")
full_dense = xgb_full.toarray()
print(f"  NaN count: {np.isnan(full_dense).sum()}")
print(f"  Inf count: {np.isinf(full_dense).sum()}")
print(f"  Negative count: {(full_dense < 0).sum()} / {full_dense.size}")
print(f"  Zero count: {(full_dense == 0).sum()} / {full_dense.size} ({(full_dense == 0).sum() / full_dense.size * 100:.1f}%)")
print(f"  Value range: [{full_dense.min():.4f}, {full_dense.max():.4f}]")

# 7. TRAIN vs TEST distribution shift
print("\n" + "=" * 70)
print("7. TRAIN vs TEST FEATURE DISTRIBUTION SHIFT")
print("=" * 70)
# Compare attr distributions
train_attr = attr_dense[train_idx]
test_attr = attr_dense[test_idx]
for name, subset in [("Train", train_attr), ("Test", test_attr)]:
    nz = subset[subset > 0]
    print(f"  {name} attr non-zero: count={len(nz)}, mean={nz.mean():.4f}, std={nz.std():.4f}")
print(f"  Train attr nnz/row: mean={train_attr.sum(axis=1).mean():.1f}")
print(f"  Test attr nnz/row:  mean={test_attr.sum(axis=1).mean():.1f}")

# SGC distribution comparison
for feat_name, feat in [("sgc_1", sgc_1), ("sgc_2", sgc_2)]:
    train_f = feat[train_idx]
    test_f = feat[test_idx]
    print(f"  {feat_name} train mean={train_f.mean():.4f} std={train_f.std():.4f}")
    print(f"  {feat_name} test  mean={test_f.mean():.4f} std={test_f.std():.4f}")

# 8. ADJ GRAPH ANALYSIS
print("\n" + "=" * 70)
print("8. GRAPH STRUCTURE")
print("=" * 70)
print(f"  Total nodes: {adj.shape[0]}")
print(f"  Edges: {adj.nnz}")
print(f"  Directed edges: {adj.nnz}, undirected: {graph.nnz}")
sym_only = graph - adj.multiply(adj.T)
print(f"  Symmetric-only edges: {sym_only.nnz}")
print(f"  Degree distribution:")
deg = np.asarray(graph.sum(axis=1)).ravel()
for p in [0, 25, 50, 75, 90, 95, 99, 100]:
    if p == 0:
        print(f"    Min: {deg.min()}")
    elif p == 100:
        print(f"    Max: {deg.max()}")
    else:
        print(f"    P{p}: {np.percentile(deg, p):.1f}")
print(f"  Mean degree: {deg.mean():.2f}")
print(f"  Isolated nodes (degree=0): {(deg == 0).sum()}")
print(f"  Nodes with degree=1: {(deg == 1).sum()}")

# 9. Does isolated node distribution differ train vs test?
isolated = (deg == 0)
print(f"\n  Isolated nodes in train: {isolated[train_idx].sum()} / {len(train_idx)}")
print(f"  Isolated nodes in test:  {isolated[test_idx].sum()} / {len(test_idx)}")

# 10. Per-class degree analysis
print("\n" + "=" * 70)
print("9. PER-CLASS STATISTICS (train only)")
print("=" * 70)
train_l = labels[train_idx].astype(int)
for c in range(class_count):
    mask = train_l == c
    cnt = mask.sum()
    deg_c = deg[train_idx][mask]
    has_lab_c = has_label[train_idx][mask]
    print(f"  Class {c}: count={cnt}, avg_deg={deg_c.mean():.1f}, "
          f"has_label_info={(~has_lab_c).sum()}/{cnt}")
