"""Quick A/B test: baseline vs cat_feature on sparse validation.

Compares two config pairs:
  A (baseline):  config 5 weights WITHOUT cat_feature
  B (cat_feat):  config 5 weights WITH cat_feature
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from afac2026.recommendation import (
    _build_models,
    _build_category_features,
    _item_feature_index,
    _build_item_feature_bridge,
    _build_feature_bridge_index,
    _score_user,
    _sparsify_validation,
)

DATA = Path("data/A推荐")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
item = pd.read_csv(DATA / "item.csv")
user = pd.read_csv(DATA / "user.csv")

# Build all needed artifacts once
models = _build_models(train, user, item)
cat_feat = _build_category_features(train, user, item)
bridge_data = _build_item_feature_bridge(train, item)
models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
models["item_lookup"] = bridge_data["item_lookup"]
models["item_cols"] = bridge_data["item_cols"]
top_items = [iid for iid, _ in models["popularity"].most_common()]
all_items = item["iid"].tolist()
seen = set(top_items)
top_items.extend([iid for iid in all_items if iid not in seen])
item_index = _item_feature_index(item)
target_items = models.get("target_items", set())

# Build sparse validation set
rng = __import__("numpy").random.default_rng(2026)
valid_mask = rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)
valid = train.iloc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, 2026)
sparse_valid = sparse_valid.merge(user, on="uid", how="left")

# Baseline weights (config 5 cold/history, without cat_feature)
baseline_weights = {
    "cold": {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.1, "user_pair": 0.05, "user_group": 2.5,
        "item_feature": 0.05, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
        "item_feature_bridge": 0.5, "bucket_pop": 0.2,
    },
    "history": {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.05, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "item_feature_bridge": 0.4, "bucket_pop": 0.08,
    },
}

# Cat_feature weights (add cat_feature)
cat_weights = {
    "cold": {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.1, "user_pair": 0.05, "user_group": 2.5,
        "item_feature": 0.05, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
        "item_feature_bridge": 0.5, "bucket_pop": 0.2,
        "cat_feature": 0.01,
    },
    "history": {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.05, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "item_feature_bridge": 0.4, "bucket_pop": 0.08,
        "cat_feature": 0.005,
    },
}

def compute_ndcg(valid_df, weights, use_cat_feat=False):
    scores_list = []
    for row in valid_df.itertuples(index=False):
        pred = _score_user(
            row, models, item, item_index, top_items, 50,
            weights, cat_feat if use_cat_feat else None,
        )
        try:
            rank = pred.index(row.target_iid) + 1
            scores_list.append(1.0 / __import__("math").log2(rank + 1))
        except ValueError:
            scores_list.append(0.0)
    return float(__import__("numpy").mean(scores_list)) if scores_list else 0.0

print("=== A/B Test: Category Features ===")
print()

bl = compute_ndcg(sparse_valid, baseline_weights, use_cat_feat=False)
print(f"Baseline (no cat_feature):     sparse NDCG@10 = {bl:.5f}")

ca = compute_ndcg(sparse_valid, cat_weights, use_cat_feat=True)
print(f"With cat_feature:              sparse NDCG@10 = {ca:.5f}")

print(f"Difference:                                    {ca - bl:+.5f}")
print()

if ca > bl:
    print("=> cat_feature helps! Run full pipeline.")
else:
    print("=> cat_feature doesn't help (or hurts).")

# Also test at higher cat_feature weights to find the sweet spot
print()
print("--- cat_feature weight sweep (history) ---")
for hw in [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]:
    cw = {"cold": {**cat_weights["cold"]}, "history": {**cat_weights["history"]}}
    cw["cold"]["cat_feature"] = hw * 2  # cold = 2x history
    cw["history"]["cat_feature"] = hw
    s = compute_ndcg(sparse_valid, cw, use_cat_feat=True)
    print(f"  cat_feature history={hw:.3f} cold={hw*2:.3f} => sparse NDCG@10 = {s:.5f}")
