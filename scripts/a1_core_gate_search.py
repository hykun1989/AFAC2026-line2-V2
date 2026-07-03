"""A1 core-gate evaluation and conservative weight search.

Core gate:
- degree_high
- degree_low
- test_edge_high

The gate is calibrated from online feedback:
- submit01 baseline A1 = 0.7612
- submit03 reweighted A1 = 0.7532

Random CV favored submit03, while these stress splits correctly rank submit01
above submit03. This script searches conservative XGB/LGB/LP configurations and
promotes only those that beat submit01 on the core gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import accuracy_score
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
FAILED_REWEIGHTED = {"name": "submit03_reweighted", "alpha": 0.98, "xgb": 0.34, "lgb": 0.08, "lp": 0.50}
MODEL_SEEDS = [2026, 7, 19]
ALPHAS = [0.90, 0.92, 0.95, 0.96, 0.98, 0.99]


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


def stratified_extreme_split(train_idx, labels, values, frac, mode):
    valid_parts = []
    for cls in sorted(set(labels[train_idx].astype(int))):
        cls_idx = np.array([i for i in train_idx if int(labels[i]) == cls], dtype=np.int64)
        if len(cls_idx) <= 2:
            continue
        order = np.argsort(values[cls_idx])
        n_take = max(1, int(round(len(cls_idx) * frac)))
        chosen = cls_idx[order[-n_take:]] if mode == "high" else cls_idx[order[:n_take]]
        valid_parts.append(chosen)
    valid = np.unique(np.concatenate(valid_parts))
    inner = np.setdiff1d(train_idx, valid, assume_unique=False)
    return inner, valid


def core_splits(adj, labels, train_idx, test_idx, frac):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    test_edges = np.asarray(graph @ test_mask).ravel()
    yield "degree_high", stratified_extreme_split(train_idx, labels, degree, frac, "high")
    yield "degree_low", stratified_extreme_split(train_idx, labels, degree, frac, "low")
    yield "test_edge_high", stratified_extreme_split(train_idx, labels, test_edges, frac, "high")


def fit_gbdt_probs(X, labels, inner, valid, class_count, use_gpu):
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
            device="cuda" if use_gpu else "cpu",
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
            device="gpu" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[inner], labels[inner].astype(int))
        lgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def score(labels, valid, xp, lgbp, lpp, cfg):
    prob = cfg["xgb"] * xp + cfg["lgb"] * lgbp + cfg["lp"] * lpp
    return float(accuracy_score(labels[valid].astype(int), prob.argmax(1)))


def candidate_grid():
    candidates = [BASELINE, FAILED_REWEIGHTED]
    for alpha in ALPHAS:
        for xw, lw in product(np.arange(0.00, 0.31, 0.02), np.arange(0.00, 0.17, 0.02)):
            lpw = 1.0 - float(xw) - float(lw)
            if lpw < 0.60:
                continue
            candidates.append(
                {
                    "name": f"grid_a{alpha:.2f}_x{xw:.2f}_l{lw:.2f}",
                    "alpha": float(alpha),
                    "xgb": float(xw),
                    "lgb": float(lw),
                    "lp": float(lpw),
                }
            )
    return candidates


def evaluate_split(adj, attr, labels, class_count, split_name, inner, valid, use_gpu):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = build_features(adj, attr, labels.astype(int), inner, class_count)
    xp, lgbp = fit_gbdt_probs(X, labels, inner, valid, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, 2026)
    lp_by_alpha = {
        alpha: _label_propagation_scores(aug, labels, inner, class_count, alpha, 150, False)[valid]
        for alpha in ALPHAS
    }
    if BASELINE["alpha"] not in lp_by_alpha:
        lp_by_alpha[BASELINE["alpha"]] = _label_propagation_scores(
            aug, labels, inner, class_count, BASELINE["alpha"], 150, False
        )[valid]

    split_scores = {}
    for cfg in candidate_grid():
        split_scores[cfg["name"]] = {
            "score": score(labels, valid, xp, lgbp, lp_by_alpha[cfg["alpha"]], cfg),
            "config": cfg,
        }
    return split_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="logs/a1_parallel/a1_core_gate_search_20260630.json")
    args = parser.parse_args()

    data_path = ROOT / "data" / "cls" / "A1.npz"
    if not data_path.exists():
        data_path = ROOT / "data" / "A分类" / "A1.npz"
    adj, attr, labels, train_idx, test_idx = _load_npz(data_path)
    class_count = _class_count(labels, train_idx)

    split_results = {}
    for split_name, (inner, valid) in core_splits(adj, labels, train_idx, test_idx, args.frac):
        split_results[split_name] = evaluate_split(adj, attr, labels, class_count, split_name, inner, valid, args.gpu)

    names = sorted(next(iter(split_results.values())).keys())
    baseline_scores = {s: split_results[s][BASELINE["name"]]["score"] for s in split_results}
    rows = []
    for name in names:
        cfg = next(iter(split_results.values()))[name]["config"]
        scores = {s: split_results[s][name]["score"] for s in split_results}
        deltas = {s: scores[s] - baseline_scores[s] for s in split_results}
        rows.append(
            {
                "name": name,
                "config": cfg,
                "scores": scores,
                "deltas_vs_baseline": deltas,
                "mean_delta": float(np.mean(list(deltas.values()))),
                "min_delta": float(np.min(list(deltas.values()))),
                "wins": int(sum(v > 0 for v in deltas.values())),
                "passes_core_gate": bool(all(v >= 0 for v in deltas.values()) and any(v > 0 for v in deltas.values())),
            }
        )
    rows.sort(key=lambda r: (r["passes_core_gate"], r["mean_delta"], r["min_delta"]), reverse=True)
    out = {
        "gate": ["degree_high", "degree_low", "test_edge_high"],
        "baseline": BASELINE,
        "failed_reweighted": FAILED_REWEIGHTED,
        "baseline_scores": baseline_scores,
        "best": rows[0],
        "passing": [r for r in rows if r["passes_core_gate"]][:20],
        "top20": rows[:20],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
