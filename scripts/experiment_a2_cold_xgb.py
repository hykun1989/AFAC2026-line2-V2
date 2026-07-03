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

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _cold_start_predictions,
    _fit_cold_start_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
)


def _data_dir() -> Path:
    return next(
        p
        for p in (ROOT / "data").iterdir()
        if (p / "train.csv").exists() and (p / "test.csv").exists()
    )


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _fit_xgb(train: pd.DataFrame, user: pd.DataFrame) -> dict:
    user_cols = [col for col in user.columns if col != "uid"]
    train_user = train.merge(user, on="uid", how="left")
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
    x_train = encoder.fit_transform(train_user[user_cols].astype(str))
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=700,
        max_depth=4,
        learning_rate=0.035,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2.0,
        reg_lambda=4.0,
        reg_alpha=0.1,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train, verbose=False)
    return {
        "model": model,
        "encoder": encoder,
        "label_encoder": label_encoder,
        "user_cols": user_cols,
    }


def _xgb_predictions(cold_model: dict, users: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    x_valid = cold_model["encoder"].transform(users[cold_model["user_cols"]].astype(str))
    proba = cold_model["model"].predict_proba(x_valid)
    labels = cold_model["label_encoder"]
    result: dict[str, list[str]] = {}
    for row_pos, uid in enumerate(users["uid"].tolist()):
        k = min(top_k, proba.shape[1])
        top = np.argpartition(proba[row_pos], -k)[-k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = labels.inverse_transform(top).tolist()
    return result


def main() -> None:
    data_dir = _data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    seed = 2026
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner_train = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {
            "last": 0.0,
            "seq": 0.0,
            "count": 0.0,
            "seen_self": 0.0,
            "user": 0.1,
            "user_pair": 0.05,
            "user_group": 1.5,
            "item_feature": 0.0,
            "pop": 0.4,
            "signature": 0.0,
            "diffusion": 0.0,
        },
        "history": {
            "last": 1.5,
            "seq": 1.0,
            "count": 0.7,
            "seen_self": 16.0,
            "user": 0.25,
            "user_pair": 0.1,
            "user_group": 0.15,
            "item_feature": 0.02,
            "pop": 0.4,
            "signature": 2.0,
            "diffusion": 0.0,
        },
    }
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr_model = _fit_cold_start_classifier(inner_train, user, item["iid"].astype(str).tolist())
    xgb_model = _fit_xgb(inner_train, user)
    lr50 = _cold_start_predictions(lr_model, empty, 50)
    xgb50 = _xgb_predictions(xgb_model, empty, 50)
    rule50 = {
        row.uid: _score_user(row, models, item, item_index, top_items, 50, weights)
        for row in empty.itertuples(index=False)
    }

    grid = [
        ("lr", 1.0, 0.0, 0.0),
        ("xgb", 0.0, 1.0, 0.0),
        ("xgb_rule", 0.0, 1.0, 0.3),
        ("lr_xgb", 0.8, 1.0, 0.0),
        ("lr_xgb_rule", 0.8, 1.0, 0.3),
        ("lr_xgb_rule2", 1.2, 1.0, 0.4),
        ("lr_xgb_rule3", 1.0, 1.5, 0.4),
    ]
    for name, lr_w, xgb_w, rule_w in grid:
        scores = []
        empty_scores = []
        non_empty_scores = []
        for row in sparse_valid.itertuples(index=False):
            if row.uid in xgb50:
                parts = []
                if lr_w:
                    parts.append((lr50[row.uid], lr_w))
                if xgb_w:
                    parts.append((xgb50[row.uid], xgb_w))
                if rule_w:
                    parts.append((rule50[row.uid], rule_w))
                pred = _fuse_ranked_lists(parts, 10)
                score = _ndcg(pred, row.target_iid)
                empty_scores.append(score)
            else:
                pred = _score_user(row, models, item, item_index, top_items, 10, weights)
                score = _ndcg(pred, row.target_iid)
                non_empty_scores.append(score)
            scores.append(score)
        print(
            name,
            "all",
            float(np.mean(scores)),
            "empty",
            float(np.mean(empty_scores)),
            "non_empty",
            float(np.mean(non_empty_scores)),
        )


if __name__ == "__main__":
    main()
