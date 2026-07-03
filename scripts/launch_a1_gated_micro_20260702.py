"""Launch A1 gated micro-correction experiments.

The script keeps submit01 as a hard anchor and only creates tiny candidates
inside graph-supported buckets. It writes row-level diagnostics before any
candidate is considered promotable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "a1_parallel" / "gated_micro_20260702"


def first_existing(paths: list[str]) -> Path:
    for rel in paths:
        path = ROOT / rel
        if path.exists():
            return path
    raise FileNotFoundError(paths)


def load_npz():
    path = first_existing(["data/cls/A1.npz", "data/A分类/A1.npz", "data/A鍒嗙被/A1.npz"])
    data = np.load(path, allow_pickle=True)
    if "adj_data" in data:
        adj = sparse.csr_matrix((data["adj_data"], data["adj_indices"], data["adj_indptr"]), shape=data["adj_shape"])
    else:
        adj = data["adj"].item() if data["adj"].dtype == object else data["adj"]
    labels = data["labels"] if "labels" in data else data["y"]
    return adj.tocsr(), labels.astype(int), data["train_idx"].astype(int), data["test_idx"].astype(int)


def load_pred(paths: list[str], col: str) -> pd.DataFrame:
    path = first_existing(paths)
    return pd.read_csv(path).sort_values("test_idx").rename(columns={"label": col}).reset_index(drop=True)


def bucketize(values: np.ndarray, prefix: str) -> np.ndarray:
    out = np.full(values.shape, f"{prefix}_mid", dtype=object)
    out[values == 0] = f"{prefix}_zero"
    nz = values[values > 0]
    if nz.size:
        q25, q75 = np.quantile(nz, [0.25, 0.75])
        out[(values > 0) & (values <= q25)] = f"{prefix}_low"
        out[values >= q75] = f"{prefix}_high"
    return out


def build_table() -> pd.DataFrame:
    adj, labels, train_idx, test_idx = load_npz()
    graph = (adj + adj.T).astype(np.float32).tocsr()
    graph.data = np.ones_like(graph.data)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1
    train_edge = np.asarray(graph @ train_mask).ravel()
    test_edge = np.asarray(graph @ test_mask).ravel()
    _, comp = sparse.csgraph.connected_components(graph, directed=False, return_labels=True)
    comp_size = np.bincount(comp)
    comp_train = np.bincount(comp[train_idx], minlength=len(comp_size))
    n_classes = int(labels[train_idx].max()) + 1
    train_label_matrix = sparse.csr_matrix(
        (np.ones(len(train_idx)), (train_idx, labels[train_idx])), shape=(adj.shape[0], n_classes)
    )
    neigh_counts = graph @ train_label_matrix
    neigh_counts = neigh_counts.toarray()
    neigh_sum = neigh_counts.sum(axis=1)
    neigh_label = neigh_counts.argmax(axis=1)
    neigh_purity = np.divide(neigh_counts.max(axis=1), np.maximum(neigh_sum, 1))
    comp_counts = np.zeros((len(comp_size), n_classes), dtype=np.float32)
    for idx in train_idx:
        comp_counts[comp[idx], labels[idx]] += 1
    comp_sum = comp_counts.sum(axis=1)
    comp_label = comp_counts.argmax(axis=1)
    comp_purity = np.divide(comp_counts.max(axis=1), np.maximum(comp_sum, 1))

    df = pd.DataFrame({"test_idx": test_idx})
    idx = df["test_idx"].to_numpy()
    df["degree"] = degree[idx]
    df["in_degree"] = in_degree[idx]
    df["train_edge"] = train_edge[idx]
    df["test_edge"] = test_edge[idx]
    df["component"] = comp[idx]
    df["component_size"] = comp_size[comp[idx]]
    df["component_train"] = comp_train[comp[idx]]
    df["neighbor_label"] = neigh_label[idx]
    df["neighbor_train_edges"] = neigh_sum[idx]
    df["neighbor_purity"] = neigh_purity[idx]
    df["component_label"] = comp_label[comp[idx]]
    df["component_purity"] = comp_purity[comp[idx]]
    for col in ["degree", "in_degree", "train_edge", "test_edge", "component_size", "component_train"]:
        df[f"{col}_bucket"] = bucketize(df[col].to_numpy(), col)
    anchor = load_pred(
        ["online_submissions/2026-06-29/submit_01_best_start/A1.csv", "submission/A1.csv"],
        "anchor_label",
    )
    submit03 = load_pred(
        ["online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A1.csv", "submission/A1_reweighted_xgb_lgb_lp_alpha098.csv"],
        "submit03_label",
    )
    submit04 = load_pred(
        ["online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A1.csv", "submission/A1_noleak_gat_cv180_alpha098.csv"],
        "submit04_label",
    )
    submit05 = load_pred(
        ["online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv", "submission/A1_lp_heavy_coregate_a090_x004_l002_lp094.csv"],
        "submit05_label",
    )
    return df.merge(anchor).merge(submit03).merge(submit04).merge(submit05)


def make_candidate(df: pd.DataFrame, name: str, mask: pd.Series, label_col: str, score_col: str, cap: int) -> dict:
    cand = df[mask & (df[label_col] != df["anchor_label"])].copy()
    cand = cand.sort_values(score_col, ascending=False).head(cap)
    pred = df[["test_idx", "anchor_label"]].rename(columns={"anchor_label": "label"}).copy()
    repl = dict(zip(cand["test_idx"], cand[label_col]))
    pred["label"] = [int(repl.get(i, y)) for i, y in zip(pred["test_idx"], pred["label"])]
    out_csv = OUT / f"{name}.csv"
    pred.to_csv(out_csv, index=False)
    changed = pred.merge(df[["test_idx", "anchor_label", "submit05_label", "degree_bucket", "train_edge_bucket", "component_train_bucket", "in_degree_bucket"]], on="test_idx")
    changed = changed[changed["label"] != changed["anchor_label"]]
    low = changed[
        (changed["degree_bucket"] == "degree_zero")
        | (changed["train_edge_bucket"] == "train_edge_zero")
        | (changed["component_train_bucket"] == "component_train_zero")
    ]
    same05 = int((changed["label"] == changed["submit05_label"]).sum()) if len(changed) else 0
    return {
        "name": name,
        "csv": str(out_csv.relative_to(ROOT)),
        "changed": int(len(changed)),
        "low_support_changed": int(len(low)),
        "low_support_rate": float(len(low) / len(changed)) if len(changed) else 0.0,
        "submit05_same_rate": float(same05 / len(changed)) if len(changed) else 0.0,
        "in_degree_high_changed": int((changed["in_degree_bucket"] == "in_degree_high").sum()) if len(changed) else 0,
        "gate": "pass" if len(changed) and len(low) == 0 and same05 / max(len(changed), 1) < 0.30 else "hold",
    }


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_table()
    df["safe_core"] = (
        df["degree_bucket"].isin(["degree_mid", "degree_high"])
        & df["in_degree_bucket"].isin(["in_degree_mid", "in_degree_high"])
        & df["train_edge_bucket"].isin(["train_edge_mid", "train_edge_high"])
        & df["component_train_bucket"].isin(["component_train_mid", "component_train_high"])
    )
    df["neighbor_score"] = df["neighbor_purity"] * np.log1p(df["neighbor_train_edges"]) * np.log1p(df["in_degree"])
    df["component_score"] = df["component_purity"] * np.log1p(df["component_train"]) * np.log1p(df["component_size"])
    df["failed_disagree"] = (
        (df["submit03_label"] != df["anchor_label"]) | (df["submit04_label"] != df["anchor_label"])
    ) & (df["submit05_label"] == df["anchor_label"])
    df.to_csv(OUT / "a1_row_risk_table_20260702.csv", index=False)
    candidates = [
        make_candidate(
            df,
            "a1_s1_indegree_train_neighbor_top40",
            df["safe_core"] & (df["in_degree_bucket"] == "in_degree_high") & (df["neighbor_train_edges"] >= 1) & (df["neighbor_purity"] >= 0.65),
            "neighbor_label",
            "neighbor_score",
            40,
        ),
        make_candidate(
            df,
            "a1_s2_component_majority_top40",
            df["safe_core"] & (df["component_train_bucket"] == "component_train_high") & (df["component_purity"] >= 0.55),
            "component_label",
            "component_score",
            40,
        ),
        make_candidate(
            df,
            "a1_s3_failed_disagree_graph_supported_top30",
            df["safe_core"] & df["failed_disagree"],
            "neighbor_label",
            "neighbor_score",
            30,
        ),
        make_candidate(
            df,
            "a1_s4_safe_cs_like_top60",
            df["safe_core"] & (df["neighbor_train_edges"] >= 1) & (df["neighbor_purity"] >= 0.75),
            "neighbor_label",
            "neighbor_score",
            60,
        ),
    ]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor": "submit01 A1 0.7612",
        "row_table": str((OUT / "a1_row_risk_table_20260702.csv").relative_to(ROOT)),
        "candidates": candidates,
        "rules": [
            "submit01 hard anchor",
            "low-support changed rows must be zero for this micro route",
            "submit05_same_rate must stay below 0.30",
            "in_degree_high is reported as an audit slice",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
