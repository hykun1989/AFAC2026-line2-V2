"""GPU-accelerated wrapper for A1 online-aligned validation.

This keeps the split logic from a1_online_aligned_eval.py and only replaces
XGBoost/LightGBM training with GPU-backed estimators. Use with
CUDA_VISIBLE_DEVICES=7.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb
import lightgbm as lgb

import a1_online_aligned_eval as base


def fit_gbdt_probs_gpu(X, labels, inner, valid, class_count):
    xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in base.MODEL_SEEDS:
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
            device="cuda",
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X[inner], labels[inner].astype(int), verbose=False)
        xgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    xgb_proba /= len(base.MODEL_SEEDS)

    lgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in base.MODEL_SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="multiclass",
            num_class=class_count,
            metric="multi_logloss",
            device="gpu",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[inner], labels[inner].astype(int))
        lgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    lgb_proba /= len(base.MODEL_SEEDS)
    return xgb_proba, lgb_proba


base.fit_gbdt_probs = fit_gbdt_probs_gpu


if __name__ == "__main__":
    base.main()
