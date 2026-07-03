"""Quick test: LightGBM ranker vs rule baseline on sparse validation."""
from __future__ import annotations

import math
import sys
import time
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
)
from afac2026.ranker import recall_candidates, train_ranker, predict_ranker

def main():
    data_dir = "data/A推荐"
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    item = pd.read_csv(f"{data_dir}/item.csv")
    user = pd.read_csv(f"{data_dir}/user.csv")

    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1600, replace=False)] = True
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

    # Sample 3000 users for faster training
    non_cold = inner[inner["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    train_sample = non_cold.sample(n=3000, random_state=2026)
    print(f"Training ranker on {len(train_sample)} rows...", flush=True)
    t0 = time.time()
    ranker_pack = train_ranker(train_sample, sparse_valid, models, item, item_index, top_items)
    elapsed = time.time() - t0
    print(f"Ranker trained in {elapsed:.0f}s", flush=True)

    if ranker_pack:
        # Predict on validation
        candidates_dict = {}
        for row in sparse_valid.itertuples(index=False):
            candidates_dict[row.uid] = recall_candidates(row, models, top_items, 200)
        results = predict_ranker(ranker_pack, sparse_valid, candidates_dict, models, item, item_index, top_items, 10)

        ranker_scores = []
        for row in sparse_valid.itertuples(index=False):
            pred = results.get(row.uid, [])
            if row.target_iid in pred:
                rank = pred.index(row.target_iid) + 1
                ranker_scores.append(1.0 / math.log2(rank + 1))
            else:
                ranker_scores.append(0.0)
        ranker_ndcg = float(np.mean(ranker_scores))
        print(f"Ranker NDCG@10: {ranker_ndcg:.4f}", flush=True)

        # Rule baseline
        hw = {
            "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
            "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
            "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
            "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
            "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
            "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        }
        rule_scores = []
        for row in sparse_valid.itertuples(index=False):
            pred = _score_user(row, models, item, item_index, top_items, 10, hw)
            if row.target_iid in pred:
                rank = pred.index(row.target_iid) + 1
                rule_scores.append(1.0 / math.log2(rank + 1))
            else:
                rule_scores.append(0.0)
        rule_ndcg = float(np.mean(rule_scores))
        print(f"Rule NDCG@10:   {rule_ndcg:.4f}", flush=True)
        print(f"Delta:          {ranker_ndcg - rule_ndcg:+.4f}", flush=True)

        # Also check recall@200
        recalled = 0
        for row in sparse_valid.itertuples(index=False):
            candidates = recall_candidates(row, models, top_items, 200)
            if row.target_iid in candidates:
                recalled += 1
        recall_rate = recalled / len(sparse_valid)
        print(f"Recall@200:     {recall_rate:.4f}", flush=True)
    else:
        print("Ranker training failed (no LightGBM?)", flush=True)


if __name__ == "__main__":
    main()
