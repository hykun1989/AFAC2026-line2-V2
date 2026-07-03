"""Test seq_embed signal with non-zero weight."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _build_models, _build_item_feature_bridge, _build_feature_bridge_index,
    _item_feature_index, _score_user, _sparsify_validation,
)

def main():
    data_dir = "data/A推荐"
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    item = pd.read_csv(f"{data_dir}/item.csv")
    user = pd.read_csv(f"{data_dir}/user.csv")

    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1200, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    print("Building models...", flush=True)
    models = _build_models(inner, user, item, data_dir)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]

    top_items = [iid for iid, _ in models["popularity"].most_common()]
    all_items = item["iid"].tolist()
    top_items.extend([iid for iid in all_items if iid not in top_items])
    item_index = _item_feature_index(item)

    # Quick seq_embed test on 1 user
    seq_embed_weights = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
    base_hw = {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
    }

    for sw in seq_embed_weights:
        hw = {**base_hw, "seq_embed": sw}
        scores = []
        for row in sparse_valid.itertuples(index=False):
            pred = _score_user(row, models, item, item_index, top_items, 10, hw)
            if row.target_iid in pred:
                rank = pred.index(row.target_iid) + 1
                scores.append(1.0 / math.log2(rank + 1))
            else:
                scores.append(0.0)
        ndcg = float(np.mean(scores))
        print(f"seq_embed={sw:>5.1f}  NDCG={ndcg:.4f}", flush=True)

    # Also test emb_sim
    for esw in [0.0, 0.1, 0.5, 1.0, 2.0]:
        hw = {**base_hw, "emb_sim": esw}
        scores = []
        for row in sparse_valid.itertuples(index=False):
            pred = _score_user(row, models, item, item_index, top_items, 10, hw)
            if row.target_iid in pred:
                rank = pred.index(row.target_iid) + 1
                scores.append(1.0 / math.log2(rank + 1))
            else:
                scores.append(0.0)
        ndcg = float(np.mean(scores))
        print(f"emb_sim={esw:>5.1f}  NDCG={ndcg:.4f}", flush=True)

    # Combined best
    hw = {**base_hw, "seq_embed": 1.0, "emb_sim": 0.5}
    scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user(row, models, item, item_index, top_items, 10, hw)
        if row.target_iid in pred:
            rank = pred.index(row.target_iid) + 1
            scores.append(1.0 / math.log2(rank + 1))
        else:
            scores.append(0.0)
    ndcg = float(np.mean(scores))
    print(f"combined seq_embed=1.0 emb_sim=0.5  NDCG={ndcg:.4f}", flush=True)


if __name__ == "__main__":
    main()
