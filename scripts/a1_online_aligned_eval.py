"""A1 online-aligned validation diagnostics.

The old random 5-split CV promoted two A1 candidates that failed online:

- submit03 no-GAT reweighted XGB/LGB/LP: online A1 = 0.7532
- submit04 no-leak GAT cv180: online A1 = 0.7554

The current online A1 anchor is submit01 baseline: 0.7612.

This script keeps the model family fixed and compares the original baseline
against the no-GAT reweighted candidate across stress splits that may better
approximate public test distribution. It does not generate submissions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (  # noqa: E402
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)


BASELINE = {"name": "submit01_baseline", "alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78}
REWEIGHTED = {"name": "submit03_reweighted", "alpha": 0.98, "xgb": 0.34, "lgb": 0.08, "lp": 0.50}
MODEL_SEEDS = [2026, 7, 19]
ONLINE_A1 = {
    "submit01_baseline": 0.7612,
    "submit03_reweighted": 0.7532,
    "submit04_gat_cv180": 0.7554,
}


def build_features(adj, attr, labels, seed_idx, class_count):
    graph = (adj + adj.T).tocsr()
    deg = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    gn = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    s2h = gn @ (gn @ attr)
    tls = sparse.csr_matrix(
        (np.ones(len(seed_idx), dtype=np.float32), (seed_idx, labels[seed_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    lfs = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    return sparse.hstack([attr, *lfs, sparse.csr_matrix(np.log1p(deg)), s2h], format="csr")


def fit_gbdt_probs(X, labels, inner, valid, class_count):
    xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=3,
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
        model.fit(X[inner], labels[inner].astype(int), verbose=False)
        xgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    xgb_proba /= len(MODEL_SEEDS)

    lgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="multiclass",
            num_class=class_count,
            metric="multi_logloss",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[inner], labels[inner].astype(int))
        lgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def score_cfg(labels, valid, xgb_proba, lgb_proba, lp_proba, cfg):
    prob = cfg["xgb"] * xgb_proba + cfg["lgb"] * lgb_proba + cfg["lp"] * lp_proba
    return float(accuracy_score(labels[valid].astype(int), prob.argmax(1)))


def stratified_extreme_split(train_idx, labels, values, frac, mode):
    valid_parts = []
    for cls in sorted(set(labels[train_idx].astype(int))):
        cls_idx = np.array([i for i in train_idx if int(labels[i]) == cls], dtype=np.int64)
        if len(cls_idx) <= 2:
            continue
        order = np.argsort(values[cls_idx])
        if mode == "high":
            chosen = cls_idx[order[-max(1, int(round(len(cls_idx) * frac))):]]
        elif mode == "low":
            chosen = cls_idx[order[: max(1, int(round(len(cls_idx) * frac)))]]
        else:
            raise ValueError(mode)
        valid_parts.append(chosen)
    valid = np.unique(np.concatenate(valid_parts))
    inner = np.setdiff1d(train_idx, valid, assume_unique=False)
    return inner, valid


def random_split(train_idx, labels, frac, seed):
    return train_test_split(
        train_idx,
        test_size=frac,
        random_state=seed,
        stratify=labels[train_idx].astype(int),
    )


def split_suite(adj, attr, labels, train_idx, test_idx, frac, seeds):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    test_edges = np.asarray(graph @ test_mask).ravel()
    attr_norm = normalize(attr, norm="l2", axis=1)
    test_centroid = np.asarray(attr_norm[test_idx].mean(axis=0)).ravel()
    feature_sim = np.asarray(attr_norm @ test_centroid).ravel()

    for seed in seeds:
        inner, valid = random_split(train_idx, labels, frac, seed)
        yield f"random_seed_{seed}", int(seed), inner, valid

    for mode in ["high", "low"]:
        inner, valid = stratified_extreme_split(train_idx, labels, degree, frac, mode)
        yield f"degree_{mode}", 0, inner, valid

    for mode in ["high", "low"]:
        inner, valid = stratified_extreme_split(train_idx, labels, test_edges, frac, mode)
        yield f"test_edge_{mode}", 0, inner, valid

    inner, valid = stratified_extreme_split(train_idx, labels, feature_sim, frac, "high")
    yield "feature_sim_to_test_high", 0, inner, valid


def evaluate_one(adj, attr, labels, class_count, split_name, split_seed, inner, valid):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = build_features(adj, attr, labels.astype(int), inner, class_count)
    xgb_proba, lgb_proba = fit_gbdt_probs(X, labels, inner, valid, class_count)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, split_seed or 2026)
    baseline_lp = _label_propagation_scores(
        aug, labels, inner, class_count, BASELINE["alpha"], 150, False
    )[valid]
    reweighted_lp = _label_propagation_scores(
        aug, labels, inner, class_count, REWEIGHTED["alpha"], 150, False
    )[valid]
    baseline_score = score_cfg(labels, valid, xgb_proba, lgb_proba, baseline_lp, BASELINE)
    reweighted_score = score_cfg(labels, valid, xgb_proba, lgb_proba, reweighted_lp, REWEIGHTED)
    row = {
        "split": split_name,
        "seed": split_seed,
        "n_valid": int(len(valid)),
        "baseline": baseline_score,
        "reweighted": reweighted_score,
        "delta_reweighted_minus_baseline": reweighted_score - baseline_score,
        "online_direction_match": bool(reweighted_score < baseline_score),
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def summarize(rows):
    deltas = np.array([r["delta_reweighted_minus_baseline"] for r in rows], dtype=float)
    matches = [r["online_direction_match"] for r in rows]
    stress_rows = [r for r in rows if not r["split"].startswith("random_")]
    stress_deltas = np.array([r["delta_reweighted_minus_baseline"] for r in stress_rows], dtype=float)
    return {
        "online_anchor": ONLINE_A1,
        "interpretation": {
            "target_direction": "submit03_reweighted should score lower than submit01_baseline",
            "known_online_delta_reweighted_minus_baseline": ONLINE_A1["submit03_reweighted"] - ONLINE_A1["submit01_baseline"],
        },
        "n_splits": len(rows),
        "mean_delta": float(deltas.mean()),
        "median_delta": float(np.median(deltas)),
        "min_delta": float(deltas.min()),
        "max_delta": float(deltas.max()),
        "direction_match_count": int(sum(matches)),
        "direction_match_rate": float(np.mean(matches)),
        "stress_mean_delta": float(stress_deltas.mean()) if len(stress_deltas) else None,
        "stress_direction_match_rate": float(np.mean([r["online_direction_match"] for r in stress_rows])) if stress_rows else None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--out", default="logs/a1_parallel/a1_online_aligned_eval_20260630.json")
    args = parser.parse_args()

    data_path = ROOT / "data" / "cls" / "A1.npz"
    if not data_path.exists():
        data_path = ROOT / "data" / "A分类" / "A1.npz"
    adj, attr, labels, train_idx, test_idx = _load_npz(data_path)
    class_count = _class_count(labels, train_idx)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    for split_name, split_seed, inner, valid in split_suite(adj, attr, labels, train_idx, test_idx, args.frac, seeds):
        rows.append(evaluate_one(adj, attr, labels, class_count, split_name, split_seed, inner, valid))

    summary = summarize(rows)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
