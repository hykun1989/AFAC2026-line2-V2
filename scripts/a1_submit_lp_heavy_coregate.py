"""Generate A1 full-data candidate from the online-aligned core-gate search.

Fixed promoted configuration:
- alpha=0.90
- xgb=0.04
- lgb=0.02
- lp=0.94

The feature construction intentionally matches scripts/a1_core_gate_search.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.preprocessing import normalize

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


CFG = {"name": "a1_lp_heavy_coregate_v05", "alpha": 0.90, "xgb": 0.04, "lgb": 0.02, "lp": 0.94}
MODEL_SEEDS = gate.MODEL_SEEDS


def fit_test_probs(X, labels, train_idx, test_idx, class_count, use_gpu):
    xgb_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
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
        model.fit(X[train_idx], labels[train_idx].astype(int), verbose=False)
        xgb_proba += model.predict_proba(X[test_idx]).astype(np.float32)
    xgb_proba /= len(MODEL_SEEDS)

    lgb_proba = np.zeros((len(test_idx), class_count), dtype=np.float32)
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
        model.fit(X[train_idx], labels[train_idx].astype(int))
        lgb_proba += model.predict_proba(X[test_idx]).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="submission/A1_lp_heavy_coregate_a090_x004_l002_lp094.csv")
    parser.add_argument("--log", default="logs/a1_parallel/a1_submit_lp_heavy_coregate_20260630.json")
    args = parser.parse_args()

    started = time.time()
    data_path = ROOT / "data" / "cls" / "A1.npz"
    sample_path = ROOT / "data" / "cls" / "sample_submission.csv"
    if not data_path.exists():
        data_path = ROOT / "data" / "A鍒嗙被" / "A1.npz"
        sample_path = ROOT / "data" / "A鍒嗙被" / "sample_submission.csv"

    adj, attr, labels, train_idx, test_idx = _load_npz(data_path)
    class_count = _class_count(labels, train_idx)

    print("Building features...", flush=True)
    X = gate.build_features(adj, attr, labels.astype(int), train_idx, class_count)
    print(f"Features: {X.shape}, nnz={X.nnz}", flush=True)

    print("Training GBDT ensembles...", flush=True)
    xgbp, lgbp = fit_test_probs(X, labels, train_idx, test_idx, class_count, args.gpu)

    print("Running label propagation...", flush=True)
    aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lpp = _label_propagation_scores(aug, labels, train_idx, class_count, CFG["alpha"], 150, False)[test_idx]

    probs = CFG["xgb"] * xgbp + CFG["lgb"] * lgbp + CFG["lp"] * lpp
    pred = probs.argmax(axis=1).astype(int)

    sample = pd.read_csv(sample_path)
    pred_map = dict(zip(test_idx.astype(int), pred.tolist()))
    sample["label"] = [int(pred_map[int(idx)]) for idx in sample["test_idx"].to_numpy()]

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out_path, index=False)

    log = {
        "task": "A1",
        "config": CFG,
        "model_seeds": MODEL_SEEDS,
        "output": str(out_path),
        "rows": int(len(sample)),
        "runtime_seconds": round(time.time() - started, 3),
    }
    log_path = ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
