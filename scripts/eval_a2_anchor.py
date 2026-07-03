"""
Fast A2 Anchor Evaluation — quick baseline + candidate scoring.

Skips cold LR re-training; reuses pre-computed models.
Reports bucket-level NDCG and test-weighted score.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _score_user,
    _build_models,
    _build_item_feature_bridge,
    _build_feature_bridge_index,
    _item_feature_index,
    _split_seq,
    _sparsify_validation,
)

TEST_BUCKET_WEIGHTS = {
    "empty": 0.3515,
    "len1": 0.1003,
    "len2_3": 0.4474,
    "len4p": 0.1008,
}


def hist_len_bucket(hist: str) -> str:
    if pd.isna(hist) or str(hist).strip() == "":
        return "empty"
    length = len(_split_seq(hist))
    if length == 1:
        return "len1"
    if length <= 3:
        return "len2_3"
    return "len4p"


def compute_ndcg(preds: list[str], target: str, top_k: int = 10) -> float:
    try:
        rank = preds.index(target) + 1
        return 1.0 / math.log2(rank + 1) if rank <= top_k else 0.0
    except ValueError:
        return 0.0


def evaluate_config(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    item: pd.DataFrame,
    user: pd.DataFrame,
    weights: dict,
    top_k: int = 10,
) -> dict:
    models = _build_models(train, user, item)
    bridge_data = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models["item_lookup"] = bridge_data["item_lookup"]
    models["item_cols"] = bridge_data["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    all_items = item["iid"].tolist()
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)

    valid_user = valid.merge(user, on="uid", how="left")
    bucket_ndcgs: dict[str, list[float]] = {
        "empty": [], "len1": [], "len2_3": [], "len4p": [],
    }

    for row in valid_user.itertuples(index=False):
        bucket = hist_len_bucket(getattr(row, "item_seq_raw", ""))
        pred = _score_user(row, models, item, item_index, top_items, top_k, weights)
        ndcg = compute_ndcg(pred, str(row.target_iid), top_k)
        bucket_ndcgs[bucket].append(ndcg)

    bucket_n = {b: len(v) for b, v in bucket_ndcgs.items()}
    bucket_mean = {b: float(np.mean(v)) if v else 0.0 for b, v in bucket_ndcgs.items()}
    test_weighted = sum(bucket_mean[b] * TEST_BUCKET_WEIGHTS[b] for b in bucket_mean)

    return {
        "test_weighted": test_weighted,
        "by_bucket": bucket_mean,
        "bucket_n": bucket_n,
    }


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    # Validation split
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = 1600
    valid_mask[rng.choice(len(train), size=valid_size, replace=False)] = True
    inner_train = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026)

    # Anchor weights (cold_lr_plus_history_ranker history weights)
    history_weights = {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "novelty": 0.0,
    }

    # Evaluate anchor
    result = evaluate_config(inner_train, sparse_valid, item, user, history_weights)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    # Also test alternative weight sets for comparison
    alt_weights_list = [
        ("config0 (anchor)", history_weights),
        ("config1 (high last)", {**history_weights, "last": 2.5, "seq": 1.5, "count": 0.9, "seen_self": 1.4, "user": 0.55, "pop": 0.55}),
        ("config2 (low last)", {**history_weights, "last": 1.6, "seq": 1.0, "count": 0.5, "seen_self": 0.9, "user": 0.9, "pop": 0.75}),
        ("config3 (high signature)", {**history_weights, "last": 3.2, "seq": 2.0, "seen_self": 2.0, "signature": 1.0, "pop": 0.45}),
        ("config4 (high seen_self)", {**history_weights, "last": 1.5, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "signature": 2.0}),
    ]

    print("\n=== Weight Sweep ===")
    for name, w in alt_weights_list:
        r = evaluate_config(inner_train, sparse_valid, item, user, w)
        delta = r["test_weighted"] - result["test_weighted"]
        print(f"  {name}: weighted={r['test_weighted']:.4f}, delta={delta:+.6f}")
        parts = [f"{b}={r['by_bucket'][b]:.4f}" for b in r['by_bucket']]
        print(f"    by_bucket: {', '.join(parts)}")


if __name__ == "__main__":
    main()
