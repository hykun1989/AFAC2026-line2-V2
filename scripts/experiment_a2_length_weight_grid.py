from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _augment_sparse_training,
    _build_models,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _fit_cold_start_classifier,
    _fit_cold_start_xgb,
    _fit_sequence_xgb_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sequence_xgb_predictions,
    _sparsify_validation,
    _split_seq,
)


def _data_dir() -> Path:
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _bucket(value) -> str:
    length = len(_split_seq(value))
    if length == 0:
        return "0"
    if length == 1:
        return "1"
    if length <= 3:
        return "2_3"
    return "4p"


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
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = _sparsify_validation(train.loc[valid_mask].reset_index(drop=True), test, seed).merge(user, on="uid", how="left")

    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)

    sequence_train = _augment_sparse_training(inner, test, seed, repeats=1)
    sequence_model = _fit_sequence_xgb_classifier(sequence_train, user, item)
    non_empty = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    seq100 = _sequence_xgb_predictions(sequence_model, non_empty, user, item, 100)

    lr = _fit_cold_start_classifier(inner, user, item["iid"].astype(str).tolist())
    cold_xgb = _fit_cold_start_xgb(inner, user)
    empty = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr100 = _cold_start_predictions(lr, empty, 100)
    xgb100 = _cold_start_xgb_predictions(cold_xgb, empty, 100)

    rule100 = {
        row.uid: _score_user(row, models, item, item_index, top_items, 100, weights)
        for row in valid.itertuples(index=False)
    }
    rows = list(valid.itertuples(index=False))

    base_scores = []
    for row in rows:
        if row.uid in lr100:
            pred = _fuse_ranked_lists([(lr100[row.uid], 1.0), (xgb100[row.uid], 0.7), (rule100[row.uid], 0.7)], 10)
        else:
            pred = _fuse_ranked_lists([(rule100[row.uid], 1.0), (seq100[row.uid], 0.25)], 10)
        base_scores.append(_ndcg(pred, row.target_iid))
    print("base", float(np.mean(base_scores)), flush=True)

    best = (0.0, None)
    grid = [0.0, 0.1, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0]
    for w1, w23, w4 in itertools.product(grid, grid, grid):
        scores = []
        by_bucket: dict[str, list[float]] = {"0": [], "1": [], "2_3": [], "4p": []}
        for row in rows:
            bucket = _bucket(row.item_seq_raw)
            if row.uid in lr100:
                pred = _fuse_ranked_lists([(lr100[row.uid], 1.0), (xgb100[row.uid], 0.7), (rule100[row.uid], 0.7)], 10)
            else:
                seq_w = w1 if bucket == "1" else w23 if bucket == "2_3" else w4
                pred = _fuse_ranked_lists([(rule100[row.uid], 1.0), (seq100[row.uid], seq_w)], 10)
            score = _ndcg(pred, row.target_iid)
            scores.append(score)
            by_bucket[bucket].append(score)
        score = float(np.mean(scores))
        if score > best[0]:
            best = (score, {"len1": w1, "len2_3": w23, "len4p": w4})
            print(
                "best",
                best,
                {key: float(np.mean(value)) if value else 0.0 for key, value in by_bucket.items()},
                flush=True,
            )
    print("final", best, flush=True)


if __name__ == "__main__":
    main()
