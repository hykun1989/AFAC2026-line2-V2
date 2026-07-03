from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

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
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


def _add_uid(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    nums = out["uid"].map(_uid_num).astype(int)
    out["uid_num"] = nums
    for mod in [10, 20, 50, 100, 200, 500, 1000, 2000]:
        out[f"uid_mod_{mod}"] = (nums % mod).astype(str)
    for size in [50, 100, 250, 500, 1000, 2000, 5000]:
        out[f"uid_bin_{size}"] = (nums // size).astype(str)
    return out


def _fit(train: pd.DataFrame, user: pd.DataFrame) -> dict:
    data = _add_uid(train.merge(user, on="uid", how="left"))
    cat_cols = [c for c in data.columns if c.startswith("u_cat_") or c.startswith("uid_mod_") or c.startswith("uid_bin_")]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(data[cat_cols].astype(str))
    x_num = data[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x_train = np.hstack([x_num, x_cat]).astype(np.float32)
    labels = LabelEncoder()
    y = labels.fit_transform(data["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels.classes_),
        n_estimators=650,
        max_depth=5,
        learning_rate=0.035,
        subsample=0.92,
        colsample_bytree=0.92,
        min_child_weight=1.5,
        reg_lambda=3.0,
        reg_alpha=0.05,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y, verbose=False)
    return {"model": model, "encoder": encoder, "labels": labels, "cat_cols": cat_cols}


def _pred(pack: dict, users: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    data = _add_uid(users)
    x_cat = pack["encoder"].transform(data[pack["cat_cols"]].astype(str))
    x_num = data[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x = np.hstack([x_num, x_cat]).astype(np.float32)
    proba = pack["model"].predict_proba(x)
    result = {}
    for row_pos, uid in enumerate(data["uid"].tolist()):
        k = min(top_k, proba.shape[1])
        top = np.argpartition(proba[row_pos], -k)[-k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = pack["labels"].inverse_transform(top).tolist()
    return result


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def main() -> None:
    data_dir = _data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    rng = np.random.default_rng(2026)
    mask = np.zeros(len(train), dtype=bool)
    mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~mask].reset_index(drop=True)
    valid = _sparsify_validation(train.loc[mask].reset_index(drop=True), test, 2026).merge(user, on="uid", how="left")
    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    empty = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr = _fit_cold_start_classifier(inner, user, item["iid"].astype(str).tolist())
    xgb_pack = _fit(inner, user)
    lr100 = _cold_start_predictions(lr, empty, 100)
    xgb100 = _pred(xgb_pack, empty, 100)
    rule100 = {row.uid: _score_user(row, models, item, item_index, top_items, 100, weights) for row in empty.itertuples(index=False)}
    combos = [[("lr", 1.5), ("rule", 0.4)], [("xgb", 1.0)]]
    for lr_w in [1.0, 1.2, 1.5, 1.8, 2.2]:
        for xgb_w in [0.2, 0.4, 0.5, 0.7, 1.0, 1.3]:
            for rule_w in [0.2, 0.35, 0.4, 0.5, 0.7]:
                combos.append([("lr", lr_w), ("xgb", xgb_w), ("rule", rule_w)])
    for combo in combos:
        scores = []
        empty_scores = []
        non_empty_scores = []
        for row in valid.itertuples(index=False):
            if row.uid in lr100:
                parts = []
                for name, weight in combo:
                    source = lr100[row.uid] if name == "lr" else xgb100[row.uid] if name == "xgb" else rule100[row.uid]
                    parts.append((source, weight))
                pred = _fuse_ranked_lists(parts, 10)
                score = _ndcg(pred, row.target_iid)
                empty_scores.append(score)
            else:
                pred = _score_user(row, models, item, item_index, top_items, 10, weights)
                score = _ndcg(pred, row.target_iid)
                non_empty_scores.append(score)
            scores.append(score)
        print(combo, float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "nonempty", float(np.mean(non_empty_scores)), flush=True)


if __name__ == "__main__":
    main()
