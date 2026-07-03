"""A1 Correct-and-Smooth / smoothing search on the core gate.

This experiment follows the high-performing OGB-style pattern:
shallow predictor -> graph correction/smoothing post-processing.

It evaluates only the online-aligned core gate:
- degree_high
- degree_low
- test_edge_high

The baseline comparator is submit01's LP-heavy XGB/LGB/LP configuration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a1_core_gate_search as gate  # noqa: E402
from afac2026.classification import (  # noqa: E402
    _appnp_posterior,
    _augment_graph_for_isolated,
    _class_count,
    _correct_and_smooth,
    _label_propagation_scores,
    _load_npz,
)


BASELINE = gate.BASELINE
MODEL_SEEDS = gate.MODEL_SEEDS


def fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu):
    xgb_proba = np.zeros((X.shape[0], class_count), dtype=np.float32)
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
        xgb_proba += model.predict_proba(X).astype(np.float32)
    xgb_proba /= len(MODEL_SEEDS)

    lgb_proba = np.zeros((X.shape[0], class_count), dtype=np.float32)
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
        lgb_proba += model.predict_proba(X).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def normalize_prob(prob):
    prob = np.maximum(prob, 0.0)
    denom = prob.sum(axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return prob / denom


def evaluate_split(adj, attr, labels, class_count, split_name, inner, valid, use_gpu):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = gate.build_features(adj, attr, labels.astype(int), inner, class_count)
    xp_all, lgbp_all = fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, 2026)
    lp_all = _label_propagation_scores(aug, labels, inner, class_count, BASELINE["alpha"], 150, False)
    raw_all = normalize_prob(BASELINE["xgb"] * xp_all + BASELINE["lgb"] * lgbp_all + BASELINE["lp"] * lp_all)
    base_score = float(accuracy_score(labels[valid].astype(int), raw_all[valid].argmax(axis=1)))

    rows = [
        {
            "name": "submit01_baseline_raw",
            "score": base_score,
            "delta_vs_baseline": 0.0,
            "config": {"kind": "raw", **BASELINE},
        }
    ]

    for alpha in [0.05, 0.1, 0.2, 0.3]:
        for iters in [10, 20, 50]:
            pred = _appnp_posterior(aug, raw_all, alpha=alpha, n_iter=iters)[valid]
            score = float(accuracy_score(labels[valid].astype(int), pred.argmax(axis=1)))
            rows.append(
                {
                    "name": f"smooth_only_a{alpha}_i{iters}",
                    "score": score,
                    "delta_vs_baseline": score - base_score,
                    "config": {"kind": "smooth_only", "alpha": alpha, "iterations": iters},
                }
            )

    for alpha in [0.5, 0.7, 0.8, 0.9]:
        for iters in [20, 50, 100]:
            pred = _correct_and_smooth(
                adj,
                raw_all,
                labels,
                inner,
                valid,
                class_count,
                alpha=alpha,
                iterations=iters,
                graph_aug=aug,
            )
            score = float(accuracy_score(labels[valid].astype(int), pred.argmax(axis=1)))
            rows.append(
                {
                    "name": f"correct_smooth_a{alpha}_i{iters}",
                    "score": score,
                    "delta_vs_baseline": score - base_score,
                    "config": {"kind": "correct_smooth", "alpha": alpha, "iterations": iters},
                }
            )

    rows.sort(key=lambda r: r["score"], reverse=True)
    print(json.dumps({"split": split_name, "baseline": base_score, "best": rows[0]}, ensure_ascii=False), flush=True)
    return {"baseline": base_score, "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="logs/a1_parallel/a1_core_gate_cs_search_20260630.json")
    args = parser.parse_args()

    data_path = ROOT / "data" / "cls" / "A1.npz"
    if not data_path.exists():
        data_path = ROOT / "data" / "A分类" / "A1.npz"
    adj, attr, labels, train_idx, test_idx = _load_npz(data_path)
    class_count = _class_count(labels, train_idx)

    split_results = {}
    for split_name, (inner, valid) in gate.core_splits(adj, labels, train_idx, test_idx, args.frac):
        split_results[split_name] = evaluate_split(adj, attr, labels, class_count, split_name, inner, valid, args.gpu)

    names = sorted({row["name"] for result in split_results.values() for row in result["rows"]})
    summary_rows = []
    for name in names:
        split_scores = {}
        split_deltas = {}
        config = None
        for split_name, result in split_results.items():
            row = next(r for r in result["rows"] if r["name"] == name)
            split_scores[split_name] = row["score"]
            split_deltas[split_name] = row["delta_vs_baseline"]
            config = row["config"]
        summary_rows.append(
            {
                "name": name,
                "config": config,
                "scores": split_scores,
                "deltas_vs_baseline": split_deltas,
                "mean_delta": float(np.mean(list(split_deltas.values()))),
                "min_delta": float(np.min(list(split_deltas.values()))),
                "wins": int(sum(v > 0 for v in split_deltas.values())),
                "passes_core_gate": bool(all(v >= 0 for v in split_deltas.values()) and any(v > 0 for v in split_deltas.values())),
            }
        )
    summary_rows.sort(key=lambda r: (r["passes_core_gate"], r["mean_delta"], r["min_delta"]), reverse=True)
    out = {
        "gate": ["degree_high", "degree_low", "test_edge_high"],
        "baseline": BASELINE,
        "best": summary_rows[0],
        "passing": [r for r in summary_rows if r["passes_core_gate"]],
        "top20": summary_rows[:20],
        "split_results": split_results,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
