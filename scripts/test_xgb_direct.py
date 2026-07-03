"""Simplified: XGBoost multi-class with one-hot features."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import _split_seq, _sparsify_validation
from afac2026.recommendation import _build_models, _item_feature_index, _score_user


def main():
    data_dir = "data/A推荐"
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    item = pd.read_csv(f"{data_dir}/item.csv")
    user = pd.read_csv(f"{data_dir}/user.csv")

    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1600, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    # Target encoder
    le = LabelEncoder()
    le.fit(inner["target_iid"].astype(str))
    n_classes = len(le.classes_)
    print(f"Target classes: {n_classes}", flush=True)

    # Build feature set: user features + simple history features
    def make_features(frame):
        rows = []
        for row in frame.itertuples(index=False):
            raw = _split_seq(row.item_seq_raw)
            dedup = _split_seq(row.item_seq_dedup)
            f = {
                "hist_len": len(raw),
                "unique_len": len(dedup),
            }
            for c in user.columns:
                if c != "uid":
                    f[c] = str(getattr(row, c, ""))
            if raw:
                f["has_history"] = 1
                f["last"] = raw[-1]
            else:
                f["has_history"] = 0
                f["last"] = "__none__"
            rows.append(f)
        return pd.DataFrame(rows)

    inner_feats = make_features(inner)
    valid_feats = make_features(sparse_valid)

    # One-hot encode categorical features
    cat_cols = [c for c in user.columns if c != "uid"] + ["last"]
    num_cols = ["hist_len", "unique_len", "has_history"]

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=200)
    X_cat = ohe.fit_transform(inner_feats[cat_cols])
    X_num = inner_feats[num_cols].values
    X_train = np.concatenate([X_num, X_cat], axis=1)
    y_train = le.transform(inner["target_iid"].astype(str))

    # Use full training set (40K rows is fine with hist method)
    X_tr, y_tr = X_train, y_train
    print(f"Train shape: {X_tr.shape}, classes: {len(np.unique(y_tr))}", flush=True)

    # Train
    model = xgb.XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=2026, n_jobs=4,
        tree_method="hist", verbosity=0,
    )
    model.fit(X_tr, y_tr)
    print("Trained", flush=True)

    # Predict on validation
    Xv_cat = ohe.transform(valid_feats[cat_cols])
    Xv_num = valid_feats[num_cols].values
    X_val = np.concatenate([Xv_num, Xv_cat], axis=1)

    probs = model.predict_proba(X_val)

    xgb_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        top10 = [le.classes_[idx] for idx in np.argsort(probs[i])[-10:][::-1]]
        if row.target_iid in top10:
            rank = top10.index(row.target_iid) + 1
            xgb_scores.append(1.0 / math.log2(rank + 1))
        else:
            xgb_scores.append(0.0)
    xgb_ndcg = float(np.mean(xgb_scores))
    print(f"XGB direct NDCG@10: {xgb_ndcg:.4f}", flush=True)

    # Rule baseline
    hw = {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "pred_embed": 0.0,
    }
    models_ref = _build_models(inner, user, item)
    top_items = [iid for iid, _ in models_ref["popularity"].most_common()]
    all_items = item["iid"].tolist()
    top_items.extend([iid for iid in all_items if iid not in top_items])
    item_index = _item_feature_index(item)

    rule_scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user(row, models_ref, item, item_index, top_items, 10, hw)
        if row.target_iid in pred:
            rank = pred.index(row.target_iid) + 1
            rule_scores.append(1.0 / math.log2(rank + 1))
        else:
            rule_scores.append(0.0)
    rule_ndcg = float(np.mean(rule_scores))
    print(f"Rule baseline NDCG@10: {rule_ndcg:.4f}", flush=True)
    print(f"Delta: {xgb_ndcg - rule_ndcg:+.4f}", flush=True)


if __name__ == "__main__":
    main()
