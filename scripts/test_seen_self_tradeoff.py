"""
Test the seen_self tradeoff for len2-3 explore vs repeat.
Lower seen_self should help explore (boost wrong items less) while
slightly hurting repeat.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _build_models,
    _build_item_feature_bridge,
    _build_feature_bridge_index,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
    _split_seq,
)

TEST_BW = {"empty": 0.3515, "len1": 0.1003, "len2_3": 0.4474, "len4p": 0.1008}


def bucket(h):
    if pd.isna(h) or str(h).strip() == "": return "empty"
    n = len(_split_seq(h))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def ndcg(p, t):
    try: return 1.0 / math.log2(p.index(t) + 2)
    except ValueError: return 0.0


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1600, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    all_items = item["iid"].astype(str).tolist()
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)

    cold_weights = {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 1.0,
    }

    # Len2-3
    len23 = sparse_valid[
        sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip().apply(
            lambda h: 1 < len(_split_seq(h)) <= 3
        )
    ]
    repeat_rows, explore_rows = [], []
    for row in len23.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        (repeat_rows if row.target_iid in raw else explore_rows).append(row)

    def score_all(hw):
        w = {"cold": cold_weights, "history": hw}
        by_bucket = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
        for row in sparse_valid.itertuples(index=False):
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            b = bucket(getattr(row, "item_seq_raw", ""))
            by_bucket[b].append(ndcg(pred, getattr(row, "target_iid", "")))
        bucket_mean = {b: float(np.mean(v)) if v else 0.0 for b, v in by_bucket.items()}
        tw = sum(bucket_mean[b] * TEST_BW[b] for b in bucket_mean)
        return tw, bucket_mean

    def score_subset(rows, hw):
        w = {"cold": cold_weights, "history": hw}
        scores = []
        for row in rows:
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            scores.append(ndcg(pred, getattr(row, "target_iid", "")))
        return float(np.mean(scores)) if scores else 0.0

    base_hw = {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 0.0,
    }

    print(f"{'seen_self':>10} {'test_w':>8} {'empty':>7} {'len1':>7} {'len23':>7} {'len4p':>7} {'repeat':>8} {'explore':>8} {'expl_delta':>10}")
    print("-" * 75)

    for sv in [16, 12, 8, 6, 4, 3, 2, 1]:
        hw = {**base_hw, "seen_self": sv}
        tw, bm = score_all(hw)
        rep = score_subset(repeat_rows, hw)
        exp = score_subset(explore_rows, hw)
        exp_delta = exp - score_subset(explore_rows, base_hw)
        print(f"{sv:>10d} {tw:>8.4f} {bm.get('empty',0):>7.4f} {bm.get('len1',0):>7.4f} {bm.get('len2_3',0):>7.4f} {bm.get('len4p',0):>7.4f} {rep:>8.4f} {exp:>8.4f} {exp_delta:>+10.6f}")

    # Also try with compensating weight increases for non-seen_self signals
    print("\n=== Compensating weight redistribution ===")
    for sv, extra_last, extra_seq, extra_pop in [
        (8, 2.5, 1.2, 0.5),
        (6, 2.5, 1.5, 0.6),
        (4, 3.0, 1.5, 0.7),
        (3, 3.0, 2.0, 0.8),
    ]:
        hw = {**base_hw, "seen_self": sv, "last": extra_last, "seq": extra_seq, "pop": extra_pop}
        tw, bm = score_all(hw)
        rep = score_subset(repeat_rows, hw)
        exp = score_subset(explore_rows, hw)
        exp_delta = exp - score_subset(explore_rows, base_hw)
        print(f"sv={sv} last={extra_last} seq={extra_seq} pop={extra_pop}: tw={tw:.4f} repeat={rep:.4f} explore={exp:.4f} exp_delta={exp_delta:+.6f}")


if __name__ == "__main__":
    main()
