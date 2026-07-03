"""Generate A1 with robust-CV reweighted XGB + LGB + LP.

Config from 5 split CV:
alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)

ALPHA = 0.98
WEIGHTS = {"xgb": 0.34, "lgb": 0.08, "lp": 0.50}
SEEDS = [2026, 7, 19]


def build_features(adj, attr, labels, train_idx, class_count):
    graph = (adj + adj.T).tocsr()
    deg = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    gn = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    s2h = gn @ (gn @ attr)
    tls = sparse.csr_matrix(
        (np.ones(len(train_idx), dtype=np.float32), (train_idx, labels[train_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    lfs = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    return sparse.hstack([attr, *lfs, sparse.csr_matrix(np.log1p(deg)), s2h], format="csr")


def main() -> None:
    adj, attr, labels, train_idx, test_idx = _load_npz(ROOT / "data" / "cls" / "A1.npz")
    class_count = _class_count(labels, train_idx)
    y = labels.astype(int)
    print(f"Train={len(train_idx)} Test={len(test_idx)} Classes={class_count}", flush=True)
    X = build_features(adj, attr, y, train_idx, class_count)
    print(f"Features: {X.shape}", flush=True)

    xgb_prob = np.zeros((len(test_idx), class_count), dtype=np.float32)
    for seed in SEEDS:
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
        model.fit(X[train_idx], y[train_idx], verbose=False)
        xgb_prob += model.predict_proba(X[test_idx]).astype(np.float32)
    xgb_prob /= len(SEEDS)
    print("XGB done", flush=True)

    lgb_prob = np.zeros((len(test_idx), class_count), dtype=np.float32)
    for seed in SEEDS:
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
        model.fit(X[train_idx], y[train_idx])
        lgb_prob += model.predict_proba(X[test_idx]).astype(np.float32)
    lgb_prob /= len(SEEDS)
    print("LGB done", flush=True)

    aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lp_prob = _label_propagation_scores(aug, y, train_idx, class_count, ALPHA, 150, False)[test_idx]
    print("LP done", flush=True)

    final_prob = WEIGHTS["xgb"] * xgb_prob + WEIGHTS["lgb"] * lgb_prob + WEIGHTS["lp"] * lp_prob
    pred = final_prob.argmax(axis=1).astype(int)

    sample = pd.read_csv(ROOT / "data" / "cls" / "sample_submission.csv")
    pred_map = dict(zip(test_idx.astype(int), pred.tolist()))
    sample["label"] = [int(pred_map[int(idx)]) for idx in sample["test_idx"].to_numpy()]
    out_path = ROOT / "submission" / "A1_reweighted_xgb_lgb_lp_alpha098.csv"
    sample.to_csv(out_path, index=False)
    print(f"Saved: {out_path} rows={len(sample)}", flush=True)


if __name__ == "__main__":
    main()
