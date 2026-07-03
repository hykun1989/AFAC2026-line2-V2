from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
    _split_seq,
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


def _score_rows(rows, models, item, item_index, top_items, weights):
    scores = []
    by_len: dict[str, list[float]] = {"0": [], "1": [], "2_3": [], "4p": []}
    for row in rows:
        pred = _score_user(row, models, item, item_index, top_items, 10, weights)
        score = _ndcg(pred, row.target_iid)
        raw_len = len(_split_seq(row.item_seq_raw))
        key = "0" if raw_len == 0 else "1" if raw_len == 1 else "2_3" if raw_len <= 3 else "4p"
        by_len[key].append(score)
        scores.append(score)
    return float(np.mean(scores)), {k: float(np.mean(v)) if v else 0.0 for k, v in by_len.items()}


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
    rows = list(sparse_valid.itertuples(index=False))

    base = {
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
    }
    best_score, best_by_len = _score_rows(rows, models, item, item_index, top_items, {"cold": base, "history": base})
    best = base.copy()
    print("base", best_score, best_by_len, best, flush=True)

    random.seed(seed)
    candidates = []
    for seen_self in [4, 8, 12, 16, 20, 30, 45]:
        for signature in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
            for last in [0.8, 1.2, 1.5, 2.0, 2.8, 3.5]:
                cand = base.copy()
                cand.update({"seen_self": seen_self, "signature": signature, "last": last})
                candidates.append(cand)
    for _ in range(250):
        cand = {
            "last": random.uniform(0.2, 4.5),
            "seq": random.uniform(0.2, 2.5),
            "count": random.uniform(0.0, 2.0),
            "seen_self": random.uniform(2.0, 55.0),
            "user": random.uniform(0.0, 0.8),
            "user_pair": random.uniform(0.0, 0.4),
            "user_group": random.uniform(0.0, 0.8),
            "item_feature": random.uniform(0.0, 0.08),
            "pop": random.uniform(0.05, 1.0),
            "signature": random.uniform(0.0, 5.0),
            "diffusion": 0.0,
        }
        candidates.append(cand)

    for idx, cand in enumerate(candidates, start=1):
        score, by_len = _score_rows(rows, models, item, item_index, top_items, {"cold": cand, "history": cand})
        if score > best_score:
            best_score = score
            best_by_len = by_len
            best = cand.copy()
            print("best", idx, best_score, best_by_len, best, flush=True)
    print("final", best_score, best_by_len, best, flush=True)


if __name__ == "__main__":
    main()
