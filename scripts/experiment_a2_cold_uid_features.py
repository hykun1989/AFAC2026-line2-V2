from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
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


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


def _add_uid_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    nums = out["uid"].map(_uid_num)
    for mod in [10, 20, 50, 100, 200, 500, 1000]:
        out[f"uid_mod_{mod}"] = (nums % mod).astype(str)
    out["uid_bin_50"] = (nums // 50).astype(str)
    out["uid_bin_100"] = (nums // 100).astype(str)
    out["uid_bin_250"] = (nums // 250).astype(str)
    out["uid_bin_500"] = (nums // 500).astype(str)
    return out


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _fit_lr(train: pd.DataFrame, user: pd.DataFrame, feature_mode: str) -> dict:
    train_user = _add_uid_features(train.merge(user, on="uid", how="left"))
    if feature_mode == "uid":
        feature_cols = [c for c in train_user.columns if c.startswith("uid_")]
    elif feature_mode == "user_uid":
        feature_cols = [c for c in train_user.columns if c.startswith("u_cat_") or c.startswith("uid_")]
    else:
        feature_cols = [c for c in train_user.columns if c.startswith("u_cat_")]
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
    x_train = encoder.fit_transform(train_user[feature_cols].astype(str))
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = LogisticRegression(
        C=1.0,
        max_iter=500,
        solver="saga",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train)
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder, "feature_cols": feature_cols}


def _fit_xgb(train: pd.DataFrame, user: pd.DataFrame, feature_mode: str) -> dict:
    train_user = _add_uid_features(train.merge(user, on="uid", how="left"))
    if feature_mode == "uid":
        feature_cols = [c for c in train_user.columns if c.startswith("uid_")]
    elif feature_mode == "user_uid":
        feature_cols = [c for c in train_user.columns if c.startswith("u_cat_") or c.startswith("uid_")]
    else:
        feature_cols = [c for c in train_user.columns if c.startswith("u_cat_")]
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
    x_train = encoder.fit_transform(train_user[feature_cols].astype(str))
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=450,
        max_depth=4,
        learning_rate=0.045,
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
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder, "feature_cols": feature_cols}


def _pred(model_pack: dict, users: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    users = _add_uid_features(users)
    x_val = model_pack["encoder"].transform(users[model_pack["feature_cols"]].astype(str))
    proba = model_pack["model"].predict_proba(x_val)
    labels = model_pack["label_encoder"]
    result = {}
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
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 1.5, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    rule50 = {row.uid: _score_user(row, models, item, item_index, top_items, 50, weights) for row in empty.itertuples(index=False)}
    non_empty = {
        row.uid: _score_user(row, models, item, item_index, top_items, 10, weights)
        for row in sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""].itertuples(index=False)
    }

    pred_sets: dict[str, dict[str, list[str]]] = {}
    for feature_mode in ["user", "uid", "user_uid"]:
        lr = _fit_lr(inner_train, user, feature_mode)
        pred_sets[f"lr_{feature_mode}"] = _pred(lr, empty, 50)
        xgb_pack = _fit_xgb(inner_train, user, feature_mode)
        pred_sets[f"xgb_{feature_mode}"] = _pred(xgb_pack, empty, 50)

    combos = [
        [("lr_user", 1.5), ("rule", 0.4)],
        [("lr_user_uid", 1.5), ("rule", 0.4)],
        [("xgb_user_uid", 1.5), ("rule", 0.4)],
        [("lr_user_uid", 1.2), ("xgb_user_uid", 1.0), ("rule", 0.4)],
        [("lr_user", 1.0), ("lr_user_uid", 1.0), ("xgb_user_uid", 1.0), ("rule", 0.4)],
        [("lr_uid", 1.0), ("lr_user", 1.0), ("lr_user_uid", 1.2), ("xgb_user_uid", 0.8), ("rule", 0.4)],
    ]
    for combo in combos:
        scores = []
        empty_scores = []
        non_empty_scores = []
        for row in sparse_valid.itertuples(index=False):
            if row.uid in rule50:
                parts = []
                for name, weight in combo:
                    parts.append((rule50[row.uid] if name == "rule" else pred_sets[name][row.uid], weight))
                pred = _fuse_ranked_lists(parts, 10)
                score = _ndcg(pred, row.target_iid)
                empty_scores.append(score)
            else:
                pred = non_empty[row.uid]
                score = _ndcg(pred, row.target_iid)
                non_empty_scores.append(score)
            scores.append(score)
        print(combo, "all", float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "non_empty", float(np.mean(non_empty_scores)))


if __name__ == "__main__":
    main()
