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
    _cold_start_xgb_predictions,
    _fit_cold_start_classifier,
    _fit_cold_start_xgb,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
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


def main() -> None:
    data_dir = _data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = _sparsify_validation(train.loc[valid_mask].reset_index(drop=True), test, 2026).merge(user, on="uid", how="left")

    item_ids = item["iid"].astype(str).tolist()
    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item_ids if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }

    lr = _fit_cold_start_classifier(inner, user, item_ids)
    xgb = _fit_cold_start_xgb(inner, user)
    lr100 = _cold_start_predictions(lr, valid, 100)
    xgb100 = _cold_start_xgb_predictions(xgb, valid, 100)
    rule100 = {
        row.uid: _score_user(row, models, item, item_index, top_items, 100, weights)
        for row in valid.itertuples(index=False)
    }

    combos = []
    for lr_w in [0.0, 0.3, 0.6, 1.0, 1.4]:
        for xgb_w in [0.0, 0.3, 0.5, 0.7, 1.0]:
            for rule_w in [0.6, 0.9, 1.2, 1.8, 2.5, 4.0]:
                if lr_w or xgb_w:
                    combos.append((lr_w, xgb_w, rule_w))
    combos.append((1.0, 0.7, 0.7))

    best = (0.0, None)
    for lr_w, xgb_w, rule_w in combos:
        scores = []
        by_len: dict[str, list[float]] = {"0": [], "1": [], "2_3": [], "4p": []}
        for row in valid.itertuples(index=False):
            parts = [(rule100[row.uid], rule_w)]
            if lr_w:
                parts.append((lr100[row.uid], lr_w))
            if xgb_w:
                parts.append((xgb100[row.uid], xgb_w))
            pred = _fuse_ranked_lists(parts, 10)
            score = _ndcg(pred, row.target_iid)
            raw_len = len(_split_seq(row.item_seq_raw))
            key = "0" if raw_len == 0 else "1" if raw_len == 1 else "2_3" if raw_len <= 3 else "4p"
            by_len[key].append(score)
            scores.append(score)
        score = float(np.mean(scores))
        if score > best[0]:
            best = (score, (lr_w, xgb_w, rule_w))
            print(
                "best",
                score,
                {"lr": lr_w, "xgb": xgb_w, "rule": rule_w},
                {key: float(np.mean(value)) if value else 0.0 for key, value in by_len.items()},
                flush=True,
            )
    print("final", best, flush=True)


if __name__ == "__main__":
    main()
