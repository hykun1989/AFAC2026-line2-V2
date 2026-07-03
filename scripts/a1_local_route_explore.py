"""A1 submit01-local route exploration.

This script explores small, anchor-safe A1 corrections. It deliberately avoids
global LP-heavy promotion because that pattern reproduced failed submit05.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a1_core_gate_search as gate  # noqa: E402
from afac2026.classification import (  # noqa: E402
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)


BASE = {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78}
ALT = {
    "local_high_support": {"alpha": 0.90, "xgb": 0.04, "lgb": 0.00, "lp": 0.96},
    "low_support_freeze": {"alpha": 0.90, "xgb": 0.04, "lgb": 0.12, "lp": 0.84},
    "anchor_disagreement_meta": {"alpha": 0.90, "xgb": 0.02, "lgb": 0.04, "lp": 0.94},
    "component_homophily_micro": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "eda_high_support_cap": {"alpha": 0.90, "xgb": 0.04, "lgb": 0.00, "lp": 0.96},
    "eda_neighbor_purity_cap": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "eda_medium_support_cap": {"alpha": 0.90, "xgb": 0.04, "lgb": 0.12, "lp": 0.84},
    "eda_antifail_cap": {"alpha": 0.90, "xgb": 0.02, "lgb": 0.04, "lp": 0.94},
    "direct_neighbor_top03": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_neighbor_top06": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_component_top05": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_high_support_neighbor": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_component_top05_noveto": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_high_support_neighbor_noveto": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_relaxed_sparse_top05": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
    "direct_relaxed_sparse_top10": {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78},
}


def resolve_data() -> tuple[Path, Path]:
    for rel in ["data/cls/A1.npz", "data/A分类/A1.npz", "data/A鍒嗙被/A1.npz"]:
        data_path = ROOT / rel
        sample_path = data_path.parent / "sample_submission.csv"
        if data_path.exists():
            return data_path, sample_path
    raise FileNotFoundError("A1.npz not found")


def proba_from_cfg(xgbp: np.ndarray, lgbp: np.ndarray, lpp: np.ndarray, cfg: dict) -> np.ndarray:
    return cfg["xgb"] * xgbp + cfg["lgb"] * lgbp + cfg["lp"] * lpp


def margin(proba: np.ndarray) -> np.ndarray:
    part = np.partition(proba, -2, axis=1)
    return part[:, -1] - part[:, -2]


def build_graph_stats(adj, labels, seed_idx, target_idx):
    graph = (adj + adj.T).astype(np.float32).tocsr()
    graph.data = np.ones_like(graph.data)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    seed_mask = np.zeros(adj.shape[0], dtype=np.float32)
    seed_mask[seed_idx] = 1.0
    target_mask = np.zeros(adj.shape[0], dtype=np.float32)
    target_mask[target_idx] = 1.0
    seed_edges = np.asarray(graph @ seed_mask).ravel()
    target_edges = np.asarray(graph @ target_mask).ravel()

    known = np.full(adj.shape[0], -1, dtype=np.int32)
    known[seed_idx] = labels[seed_idx].astype(int)
    class_count = int(labels[seed_idx].max()) + 1
    counts = np.zeros((adj.shape[0], class_count), dtype=np.float32)
    for cls in range(class_count):
        counts[:, cls] = np.asarray(graph @ (known == cls).astype(np.float32)).ravel()
    neigh_sum = counts.sum(axis=1)
    neigh_major = counts.argmax(axis=1)
    neigh_purity = np.divide(
        counts.max(axis=1),
        np.maximum(neigh_sum, 1.0),
        out=np.zeros_like(neigh_sum, dtype=np.float32),
        where=np.maximum(neigh_sum, 1.0) > 0,
    )
    _, comp = sparse.csgraph.connected_components(graph, directed=False, return_labels=True)
    comp_size = np.bincount(comp, minlength=int(comp.max()) + 1)
    seed_comp_count = np.bincount(comp[seed_idx], minlength=len(comp_size))
    pos = target_idx.astype(int)
    return {
        "degree": degree[pos],
        "in_degree": in_degree[pos],
        "seed_edges": seed_edges[pos],
        "target_edges": target_edges[pos],
        "neighbor_sum": neigh_sum[pos],
        "neighbor_major": neigh_major[pos],
        "neighbor_purity": neigh_purity[pos],
        "component_size": comp_size[comp[pos]],
        "component_seed_count": seed_comp_count[comp[pos]],
    }


def route_prediction(
    route: str,
    base_pred: np.ndarray,
    base_proba: np.ndarray,
    alt_pred: np.ndarray,
    alt_proba: np.ndarray,
    stats: dict,
    submit05_labels: np.ndarray | None = None,
) -> np.ndarray:
    pred = base_pred.copy()
    degree = stats["degree"]
    in_degree = stats["in_degree"]
    seed_edges = stats["seed_edges"]
    target_edges = stats["target_edges"]
    purity = stats["neighbor_purity"]
    neighbor_sum = stats["neighbor_sum"]
    neighbor_major = stats["neighbor_major"]

    degree_low = degree <= np.quantile(degree, 0.24)
    in_degree_high = in_degree >= np.quantile(in_degree, 0.76)
    target_edge_high = target_edges >= np.quantile(target_edges, 0.76)
    fragile = degree_low | (seed_edges <= 0) | (degree <= 0)
    diff = alt_pred != base_pred
    alt_margin = margin(alt_proba)
    base_margin = margin(base_proba)

    if route == "local_high_support":
        mask = (
            diff
            & ~fragile
            & (in_degree_high | target_edge_high)
            & (seed_edges >= 2)
            & (purity >= 0.80)
            & (alt_margin >= base_margin + 0.02)
        )
        pred[mask] = alt_pred[mask]
    elif route == "low_support_freeze":
        mask = diff & ~fragile & (seed_edges >= 2) & (purity >= 0.76) & (alt_margin >= base_margin + 0.01)
        pred[mask] = alt_pred[mask]
    elif route == "anchor_disagreement_meta":
        mask = diff & ~fragile & (seed_edges >= 2) & (purity >= 0.82) & (alt_margin >= base_margin + 0.02)
        if submit05_labels is not None:
            mask &= alt_pred != submit05_labels
        pred[mask] = alt_pred[mask]
    elif route == "component_homophily_micro":
        mask = (
            (neighbor_major != base_pred)
            & (neighbor_sum >= 3)
            & (purity >= 0.90)
            & (stats["component_seed_count"] >= 20)
            & (stats["component_size"] >= 50)
            & ~fragile
        )
        pred[mask] = neighbor_major[mask]
    else:
        raise ValueError(f"unknown route: {route}")
    return pred


def capped_apply(
    pred: np.ndarray,
    base_pred: np.ndarray,
    new_pred: np.ndarray,
    mask: np.ndarray,
    score: np.ndarray,
    cap_rate: float,
) -> np.ndarray:
    out = pred.copy()
    candidates = np.flatnonzero(mask & (new_pred != base_pred))
    if candidates.size == 0:
        return out
    cap = max(1, int(round(len(base_pred) * cap_rate)))
    chosen = candidates[np.argsort(score[candidates])[-cap:]]
    out[chosen] = new_pred[chosen]
    return out


def route_prediction_v2(
    route: str,
    base_pred: np.ndarray,
    base_proba: np.ndarray,
    alt_pred: np.ndarray,
    alt_proba: np.ndarray,
    stats: dict,
    submit05_labels: np.ndarray | None = None,
) -> np.ndarray:
    pred = base_pred.copy()
    degree = stats["degree"]
    in_degree = stats["in_degree"]
    seed_edges = stats["seed_edges"]
    target_edges = stats["target_edges"]
    purity = stats["neighbor_purity"]
    neighbor_sum = stats["neighbor_sum"]
    neighbor_major = stats["neighbor_major"]

    degree_low = degree <= np.quantile(degree, 0.24)
    degree_high = degree >= np.quantile(degree, 0.76)
    in_degree_high = in_degree >= np.quantile(in_degree, 0.76)
    target_edge_high = target_edges >= np.quantile(target_edges, 0.76)
    fragile = (seed_edges <= 0) | (degree <= 0)
    base_margin = margin(base_proba)
    alt_margin = margin(alt_proba)
    margin_gain = alt_margin - base_margin

    if route == "eda_high_support_cap":
        mask = (
            (alt_pred != base_pred)
            & ~fragile
            & (in_degree_high | target_edge_high | degree_high)
            & (seed_edges >= 1)
            & (purity >= 0.70)
            & (margin_gain >= 0.005)
        )
        if submit05_labels is not None:
            mask &= alt_pred != submit05_labels
        score = margin_gain + 0.01 * purity + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, alt_pred, mask, score, 0.006)

    if route == "eda_neighbor_purity_cap":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & ~degree_low
            & (neighbor_sum >= 2)
            & (purity >= 0.86)
            & (seed_edges >= 2)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.002 * np.log1p(neighbor_sum) + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.005)

    if route == "eda_medium_support_cap":
        mask = (
            (alt_pred != base_pred)
            & ~fragile
            & ~degree_low
            & (seed_edges >= 1)
            & (purity >= 0.68)
            & (margin_gain >= 0.0)
        )
        if submit05_labels is not None:
            mask &= alt_pred != submit05_labels
        score = margin_gain + 0.006 * purity + 0.001 * np.log1p(degree)
        return capped_apply(pred, base_pred, alt_pred, mask, score, 0.004)

    if route == "eda_antifail_cap":
        mask = (
            (alt_pred != base_pred)
            & ~fragile
            & (seed_edges >= 1)
            & (purity >= 0.72)
            & (margin_gain >= -0.002)
        )
        if submit05_labels is not None:
            mask &= alt_pred != submit05_labels
        score = margin_gain + 0.01 * purity - 0.001 * degree_low.astype(float)
        return capped_apply(pred, base_pred, alt_pred, mask, score, 0.008)

    if route == "direct_neighbor_top03":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & ~degree_low
            & (seed_edges >= 2)
            & (neighbor_sum >= 2)
            & (purity >= 0.82)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.003 * np.log1p(neighbor_sum) + 0.002 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.003)

    if route == "direct_neighbor_top06":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & ~degree_low
            & (seed_edges >= 1)
            & (neighbor_sum >= 2)
            & (purity >= 0.76)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.003 * np.log1p(neighbor_sum) + 0.001 * np.log1p(degree)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.006)

    if route == "direct_component_top05":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & ~degree_low
            & (neighbor_sum >= 2)
            & (purity >= 0.74)
            & (stats["component_seed_count"] >= 20)
            & (stats["component_size"] >= 50)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.002 * np.log1p(stats["component_seed_count"]) + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.005)

    if route == "direct_high_support_neighbor":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & (in_degree_high | target_edge_high | degree_high)
            & (seed_edges >= 1)
            & (neighbor_sum >= 2)
            & (purity >= 0.72)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.002 * np.log1p(in_degree) + 0.002 * np.log1p(target_edges) + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.007)

    if route == "direct_component_top05_noveto":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & ~degree_low
            & (neighbor_sum >= 1)
            & (purity >= 0.60)
            & (stats["component_seed_count"] >= 20)
            & (stats["component_size"] >= 50)
        )
        score = purity + 0.002 * np.log1p(stats["component_seed_count"]) + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.002)

    if route == "direct_high_support_neighbor_noveto":
        mask = (
            (neighbor_major != base_pred)
            & ~fragile
            & (in_degree_high | target_edge_high | degree_high)
            & (seed_edges >= 1)
            & (neighbor_sum >= 1)
            & (purity >= 0.60)
        )
        score = purity + 0.002 * np.log1p(in_degree) + 0.002 * np.log1p(target_edges) + 0.001 * np.log1p(seed_edges)
        return capped_apply(pred, base_pred, neighbor_major, mask, score, 0.002)

    if route in {"direct_relaxed_sparse_top05", "direct_relaxed_sparse_top10"}:
        mask = (
            (neighbor_major != base_pred)
            & (seed_edges >= 1)
            & (neighbor_sum >= 1)
            & (purity >= 0.50)
        )
        if submit05_labels is not None:
            mask &= neighbor_major != submit05_labels
        score = purity + 0.003 * np.log1p(neighbor_sum) + 0.001 * np.log1p(seed_edges) + 0.0005 * np.log1p(degree)
        cap = 0.002 if route == "direct_relaxed_sparse_top05" else 0.004
        return capped_apply(pred, base_pred, neighbor_major, mask, score, cap)

    return route_prediction(route, base_pred, base_proba, alt_pred, alt_proba, stats, submit05_labels)


def gated_splits(adj, labels, train_idx, test_idx, frac):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    test_edges = np.asarray(graph @ test_mask).ravel()
    yield "in_degree_high", gate.stratified_extreme_split(train_idx, labels, in_degree, frac, "high")
    yield "degree_low", gate.stratified_extreme_split(train_idx, labels, degree, frac, "low")
    yield "test_edge_high", gate.stratified_extreme_split(train_idx, labels, test_edges, frac, "high")


def evaluate_split(route, adj, attr, labels, class_count, split_name, inner, valid, use_gpu):
    x = gate.build_features(adj, attr, labels.astype(int), inner, class_count)
    xgbp, lgbp = gate.fit_gbdt_probs(x, labels, inner, valid, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, 2026)
    lp_base = _label_propagation_scores(aug, labels, inner, class_count, BASE["alpha"], 150, False)[valid]
    lp_alt = _label_propagation_scores(aug, labels, inner, class_count, ALT[route]["alpha"], 150, False)[valid]
    base_proba = proba_from_cfg(xgbp, lgbp, lp_base, BASE)
    alt_proba = proba_from_cfg(xgbp, lgbp, lp_alt, ALT[route])
    base_pred = base_proba.argmax(1)
    alt_pred = alt_proba.argmax(1)
    stats = build_graph_stats(adj, labels, inner, valid)
    route_pred = route_prediction_v2(route, base_pred, base_proba, alt_pred, alt_proba, stats)
    return {
        "split": split_name,
        "valid_size": int(len(valid)),
        "base_acc": float(accuracy_score(labels[valid].astype(int), base_pred)),
        "alt_acc": float(accuracy_score(labels[valid].astype(int), alt_pred)),
        "route_acc": float(accuracy_score(labels[valid].astype(int), route_pred)),
        "route_delta_vs_base": float(accuracy_score(labels[valid].astype(int), route_pred) - accuracy_score(labels[valid].astype(int), base_pred)),
        "route_changed_rate": float((route_pred != base_pred).mean()),
    }


def full_candidate(route, adj, attr, labels, train_idx, test_idx, class_count, sample_path, use_gpu):
    x = gate.build_features(adj, attr, labels.astype(int), train_idx, class_count)
    xgbp, lgbp = gate.fit_gbdt_probs(x, labels, train_idx, test_idx, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lp_base = _label_propagation_scores(aug, labels, train_idx, class_count, BASE["alpha"], 150, False)[test_idx]
    lp_alt = _label_propagation_scores(aug, labels, train_idx, class_count, ALT[route]["alpha"], 150, False)[test_idx]
    base_proba = proba_from_cfg(xgbp, lgbp, lp_base, BASE)
    alt_proba = proba_from_cfg(xgbp, lgbp, lp_alt, ALT[route])
    base_pred = base_proba.argmax(1)
    alt_pred = alt_proba.argmax(1)
    stats = build_graph_stats(adj, labels, train_idx, test_idx)

    submit01_path = ROOT / "online_submissions/2026-06-29/submit_01_best_start/A1.csv"
    submit05_path = ROOT / "online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv"
    submit01 = pd.read_csv(submit01_path).sort_values("test_idx")["label"].to_numpy().astype(int)
    submit05 = pd.read_csv(submit05_path).sort_values("test_idx")["label"].to_numpy().astype(int)
    route_pred = route_prediction_v2(route, submit01, base_proba, alt_pred, alt_proba, stats, submit05)

    sample = pd.read_csv(sample_path).sort_values("test_idx")
    sample["label"] = route_pred.astype(int)
    return sample, submit01, submit05, route_pred, stats


def safety_summary(route_pred, submit01, submit05, stats):
    changed = route_pred != submit01
    degree_low = stats["degree"] <= np.quantile(stats["degree"], 0.24)
    return {
        "changed_vs_submit01": int(changed.sum()),
        "changed_rate_vs_submit01": float(changed.mean()),
        "disagreement_vs_submit05": float((route_pred != submit05).mean()),
        "changed_rows_equal_submit05": float((route_pred[changed] == submit05[changed]).mean()) if changed.any() else 0.0,
        "degree_low_change_rate": float(changed[degree_low].mean()) if degree_low.any() else 0.0,
        "train_edge_zero_change_rate": float(changed[stats["seed_edges"] <= 0].mean()) if (stats["seed_edges"] <= 0).any() else 0.0,
        "degree_zero_change_rate": float(changed[stats["degree"] <= 0].mean()) if (stats["degree"] <= 0).any() else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", required=True, choices=sorted(ALT))
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out-dir", default="logs/a1_parallel/local_routes_20260701")
    args = parser.parse_args()

    started = time.time()
    data_path, sample_path = resolve_data()
    adj, attr, labels, train_idx, test_idx = _load_npz(data_path)
    class_count = _class_count(labels, train_idx)

    split_rows = []
    for split_name, (inner, valid) in gated_splits(adj, labels, train_idx, test_idx, args.frac):
        print(f"{args.route}: evaluating {split_name}", flush=True)
        split_rows.append(evaluate_split(args.route, adj, attr, labels, class_count, split_name, inner, valid, args.gpu))

    print(f"{args.route}: generating full candidate", flush=True)
    candidate, submit01, submit05, route_pred, stats = full_candidate(
        args.route, adj, attr, labels, train_idx, test_idx, class_count, sample_path, args.gpu
    )
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"A1_{args.route}.csv"
    candidate.to_csv(csv_path, index=False)
    md5 = hashlib.md5(csv_path.read_bytes()).hexdigest()
    safety = safety_summary(route_pred, submit01, submit05, stats)
    split_deltas = [r["route_delta_vs_base"] for r in split_rows]
    decision = "hold"
    if (
        np.mean(split_deltas) > 0
        and min(split_deltas) >= -0.001
        and safety["changed_rate_vs_submit01"] <= 0.02
        and safety["changed_rows_equal_submit05"] <= 0.30
    ):
        decision = "package_candidate_ok"
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "route": args.route,
        "data_path": str(data_path),
        "alt_config": ALT[args.route],
        "split_results": split_rows,
        "mean_delta_vs_base": float(np.mean(split_deltas)),
        "min_delta_vs_base": float(np.min(split_deltas)),
        "wins": int(sum(d > 0 for d in split_deltas)),
        "candidate_csv": str(csv_path),
        "candidate_md5": md5,
        "safety": safety,
        "decision": decision,
        "runtime_seconds": round(time.time() - started, 3),
    }
    json_path = out_dir / f"a1_{args.route}_result.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
