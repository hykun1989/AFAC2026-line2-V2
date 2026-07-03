from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _cold_start_predictions,
    _fit_cold_start_classifier,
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


def _rank_score(items: list[str], weight: float) -> dict[str, float]:
    return {iid: weight / math.log2(rank + 2) for rank, iid in enumerate(items)}


def _fuse(lists: list[tuple[list[str], float]], top_k: int = 10) -> list[str]:
    scores: dict[str, float] = {}
    for items, weight in lists:
        for iid, value in _rank_score(items, weight).items():
            scores[iid] = scores.get(iid, 0.0) + value
    return [iid for iid, _ in sorted(scores.items(), key=lambda pair: -pair[1])[:top_k]]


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

    seed = 2026
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner_train = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    all_items = item["iid"].tolist()
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)
    cold_model = _fit_cold_start_classifier(inner_train, user, all_items)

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
    lr50 = _cold_start_predictions(cold_model, empty, 50)
    rule50 = {
        row.uid: _score_user(row, models, item, item_index, top_items, 50, weights)
        for row in empty.itertuples(index=False)
    }

    base_scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user(row, models, item, item_index, top_items, 10, weights)
        if row.uid in lr50:
            pred = lr50[row.uid][:10]
        base_scores.append(_ndcg(pred, row.target_iid))
    print("base_lr_only", float(np.mean(base_scores)))

    for lr_w in [0.8, 1.0, 1.2, 1.5, 2.0, 3.0]:
        for rule_w in [0.2, 0.4, 0.6, 0.8, 1.0]:
            scores = []
            empty_scores = []
            non_empty_scores = []
            for row in sparse_valid.itertuples(index=False):
                if row.uid in lr50:
                    pred = _fuse([(lr50[row.uid], lr_w), (rule50[row.uid], rule_w)], 10)
                    score = _ndcg(pred, row.target_iid)
                    empty_scores.append(score)
                else:
                    pred = _score_user(row, models, item, item_index, top_items, 10, weights)
                    score = _ndcg(pred, row.target_iid)
                    non_empty_scores.append(score)
                scores.append(score)
            print(
                "blend",
                lr_w,
                rule_w,
                "all",
                float(np.mean(scores)),
                "empty",
                float(np.mean(empty_scores)),
                "non_empty",
                float(np.mean(non_empty_scores)),
            )


if __name__ == "__main__":
    main()
