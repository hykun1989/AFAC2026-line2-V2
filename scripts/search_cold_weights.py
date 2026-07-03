"""
Grid search for optimal cold-only weights (empty bucket).
No cold LR/XGB — just rule-based scoring for empty users.
"""
from __future__ import annotations

import itertools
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
    if pd.isna(h) or str(h).strip() == "":
        return "empty"
    n = len(_split_seq(h))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def ndcg(p, t):
    try:
        return 1.0 / math.log2(p.index(t) + 2)
    except ValueError:
        return 0.0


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

    history_weights = {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 0.0,
    }

    # Find empty users
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    empty_rows = list(empty.itertuples(index=False))
    print(f"Empty users: {len(empty_rows)}", flush=True)

    # Current cold weights
    base_cold = {
        "user": 0.1, "user_pair": 0.05, "user_group": 1.5,
        "pop": 0.4, "group_pop": 0.0,
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "item_feature": 0.0, "signature": 0.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0,
    }
    weights_base = {"cold": base_cold, "history": history_weights}

    def score_with_cold(cold_w):
        w = {"cold": {**base_cold, **cold_w}, "history": history_weights}
        scores = []
        for row in empty_rows:
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            scores.append(ndcg(pred, row.target_iid))
        return float(np.mean(scores))

    base_score = score_with_cold({})
    print(f"\nBase cold score (empty bucket): {base_score:.4f}", flush=True)

    # Grid search over cold signals
    best = (base_score, {})
    print("\n=== User weight grid ===", flush=True)
    for user_w, pair_w, group_w in itertools.product(
        [0.0, 0.05, 0.1, 0.2, 0.3],
        [0.0, 0.02, 0.05, 0.1, 0.2],
        [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    ):
        cold_w = {"user": user_w, "user_pair": pair_w, "user_group": group_w, "pop": 0.4}
        score = score_with_cold(cold_w)
        if score > best[0]:
            best = (score, cold_w)
            print(f"  best: {score:.4f} {cold_w}", flush=True)

    print("\n=== Pop weight sweep (with best user weights) ===", flush=True)
    for pop_w in [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]:
        cold_w = {**best[1], "pop": pop_w}
        score = score_with_cold(cold_w)
        if score > best[0]:
            best = (score, cold_w)
            print(f"  best: {score:.4f} {cold_w}", flush=True)

    print("\n=== Group pop (with best so far) ===", flush=True)
    for gp_w in [0.0, 0.1, 0.2, 0.4, 0.6, 1.0]:
        cold_w = {**best[1], "group_pop": gp_w}
        score = score_with_cold(cold_w)
        if score > best[0]:
            best = (score, cold_w)
            print(f"  best: {score:.4f} {cold_w}", flush=True)

    print(f"\n=== Final ===", flush=True)
    print(f"Base: {base_score:.4f}")
    print(f"Best: {best[0]:.4f}")
    print(f"Cold weights: {best[1]}")


if __name__ == "__main__":
    main()
