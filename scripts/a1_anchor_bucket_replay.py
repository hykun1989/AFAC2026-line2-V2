"""A1 submit01 anchor bucket replay and risk audit.

This script is observability-only. It compares online-tested A1 candidates
against the submit01 anchor and reports which graph buckets each candidate
actually changed. It intentionally does not generate a new prediction file.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]


ONLINE = {
    "submit01_anchor": (
        "online_submissions/2026-06-29/submit_01_best_start/A1.csv",
        0.7612,
        "XGB+LGB+LP online anchor",
    ),
    "submit03_reweighted": (
        "online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A1.csv",
        0.7532,
        "no-GAT reweighted XGB/LGB/LP",
    ),
    "submit04_gat_cv180": (
        "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A1.csv",
        0.7554,
        "no-leak GAT cv180 + XGB/LGB/LP",
    ),
    "submit05_lp_heavy": (
        "online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv",
        0.7430,
        "LP-heavy core-gate failed anchor",
    ),
}


def resolve_a1_npz() -> Path:
    candidates = [
        ROOT / "data" / "cls" / "A1.npz",
        ROOT / "data" / "A分类" / "A1.npz",
        ROOT / "data" / "A鍒嗙被" / "A1.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"A1.npz not found in: {[str(x) for x in candidates]}")


def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)
    if "adj_data" in data:
        adj = sparse.csr_matrix((data["adj_data"], data["adj_indices"], data["adj_indptr"]), shape=data["adj_shape"])
    elif "adj" in data:
        adj = data["adj"].item() if data["adj"].dtype == object else data["adj"]
    else:
        raise KeyError(f"Cannot find adjacency in {path}")
    labels = data["labels"] if "labels" in data else data["y"]
    train_idx = data["train_idx"].astype(int)
    test_idx = data["test_idx"].astype(int)
    return adj.tocsr(), labels, train_idx, test_idx


def bucketize_quantile(values: np.ndarray, prefix: str) -> np.ndarray:
    values = np.asarray(values)
    out = np.full(values.shape, f"{prefix}_mid", dtype=object)
    out[values == 0] = f"{prefix}_zero"
    nz = values[values > 0]
    if nz.size:
        q25, q75 = np.quantile(nz, [0.25, 0.75])
        out[(values > 0) & (values <= q25)] = f"{prefix}_low"
        out[values >= q75] = f"{prefix}_high"
    return out


def build_graph_features() -> pd.DataFrame:
    adj, labels, train_idx, test_idx = load_npz(resolve_a1_npz())
    graph = (adj + adj.T).astype(np.float32).tocsr()
    graph.data = np.ones_like(graph.data)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1.0
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    train_edge = np.asarray(graph @ train_mask).ravel()
    test_edge = np.asarray(graph @ test_mask).ravel()
    _, comp = sparse.csgraph.connected_components(graph, directed=False, return_labels=True)
    comp_size = np.bincount(comp)
    comp_train = np.bincount(comp[train_idx], minlength=len(comp_size))
    train_labels = labels[train_idx]
    class_counts = np.bincount(train_labels[train_labels >= 0].astype(int))
    majority = np.full(adj.shape[0], -1, dtype=int)
    for c in np.unique(comp):
        members = train_idx[comp[train_idx] == c]
        if members.size:
            labs = labels[members].astype(int)
            majority[comp == c] = np.bincount(labs).argmax()
    df = pd.DataFrame({"test_idx": test_idx.astype(int)})
    idx = df["test_idx"].to_numpy()
    df["degree"] = degree[idx]
    df["in_degree"] = in_degree[idx]
    df["train_edge"] = train_edge[idx]
    df["test_edge"] = test_edge[idx]
    df["component_size"] = comp_size[comp[idx]]
    df["component_train"] = comp_train[comp[idx]]
    df["component_majority_class"] = majority[idx]
    for col in ["degree", "in_degree", "train_edge", "test_edge", "component_size", "component_train"]:
        df[f"{col}_bucket"] = bucketize_quantile(df[col].to_numpy(), col)
    df["in_degree_high_gate"] = (df["in_degree_bucket"] == "in_degree_high").astype(int)
    return df


def load_pred(rel: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel).sort_values("test_idx").reset_index(drop=True)


def summarize_changes(df: pd.DataFrame, bucket_col: str, candidate: str, score: float, route: str) -> list[dict]:
    rows = []
    for bucket, part in [("all", df)] + list(df.groupby(bucket_col, dropna=False)):
        changed = int(part["changed"].sum())
        rows.append(
            {
                "candidate": candidate,
                "route": route,
                "online_a1": score,
                "delta_vs_submit01": round(score - ONLINE["submit01_anchor"][1], 6),
                "bucket_col": bucket_col,
                "bucket": str(bucket),
                "rows": int(len(part)),
                "changed": changed,
                "changed_rate": float(changed / len(part)) if len(part) else 0.0,
                "anchor_label_mode": int(part["anchor_label"].mode().iloc[0]) if len(part) else -1,
                "candidate_label_mode": int(part["candidate_label"].mode().iloc[0]) if len(part) else -1,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/a1_parallel/a1_anchor_bucket_replay_20260702.json")
    args = parser.parse_args()
    started = time.time()
    features = build_graph_features()
    anchor = load_pred(ONLINE["submit01_anchor"][0]).rename(columns={"label": "anchor_label"})
    submit05 = load_pred(ONLINE["submit05_lp_heavy"][0]).rename(columns={"label": "submit05_label"})
    rows = []
    samples = []
    risk = []
    for name, (rel, score, route) in ONLINE.items():
        cand = load_pred(rel).rename(columns={"label": "candidate_label"})
        df = (
            anchor.merge(cand, on="test_idx")
            .merge(submit05, on="test_idx")
            .merge(features, on="test_idx", how="left")
        )
        df["changed"] = (df["anchor_label"] != df["candidate_label"]).astype(int)
        df["submit05_same_when_changed"] = (
            (df["changed"] == 1) & (df["candidate_label"] == df["submit05_label"])
        ).astype(int)
        for col in [
            "degree_bucket",
            "in_degree_bucket",
            "train_edge_bucket",
            "test_edge_bucket",
            "component_train_bucket",
            "component_size_bucket",
            "component_majority_class",
            "in_degree_high_gate",
        ]:
            rows.extend(summarize_changes(df, col, name, score, route))
        changed_part = df[df["changed"] == 1]
        low_support = changed_part[
            (changed_part["degree_bucket"] == "degree_zero")
            | (changed_part["train_edge_bucket"] == "train_edge_zero")
            | (changed_part["component_train_bucket"] == "component_train_zero")
        ]
        same_submit05 = int(changed_part["submit05_same_when_changed"].sum())
        risk.append(
            {
                "candidate": name,
                "online_a1": score,
                "changed": int(len(changed_part)),
                "low_support_changed": int(len(low_support)),
                "low_support_changed_rate_in_changed": float(len(low_support) / len(changed_part)) if len(changed_part) else 0.0,
                "submit05_same_when_changed": same_submit05,
                "submit05_same_rate_in_changed": float(same_submit05 / len(changed_part)) if len(changed_part) else 0.0,
                "in_degree_high_changed": int(changed_part["in_degree_high_gate"].sum()) if len(changed_part) else 0,
            }
        )
        for _, r in changed_part.head(2000).iterrows():
            samples.append(
                {
                    "candidate": name,
                    "test_idx": int(r["test_idx"]),
                    "anchor_label": int(r["anchor_label"]),
                    "candidate_label": int(r["candidate_label"]),
                    "submit05_label": int(r["submit05_label"]),
                    "degree_bucket": r["degree_bucket"],
                    "in_degree_bucket": r["in_degree_bucket"],
                    "train_edge_bucket": r["train_edge_bucket"],
                    "test_edge_bucket": r["test_edge_bucket"],
                    "component_train_bucket": r["component_train_bucket"],
                    "component_majority_class": int(r["component_majority_class"]),
                }
            )
    rules = [
        "Use submit01 as hard A1 anchor until an online-tested A1 beats 0.7612.",
        "Do not promote candidates that mainly alter degree_zero/train_edge_zero/component_train_zero buckets.",
        "Treat in_degree_high as a required audit slice; it is not by itself a model route.",
        "Reject any candidate whose changed rows heavily overlap submit05 LP-heavy labels unless it explains a different high-support bucket.",
    ]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bucket_rows": rows,
        "risk_rows": risk,
        "sample_changed_rows": samples,
        "rules": rules,
        "decision": "no_candidate_generated_observability_only",
        "runtime_seconds": round(time.time() - started, 3),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["created_at", "decision", "rules", "runtime_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
