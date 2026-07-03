"""Fast A/B test: LightGBM Ranker vs rule-based (optimized for speed)."""
import sys, math, time
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from afac2026.recommendation import (
    _build_models, _build_item_feature_bridge, _build_feature_bridge_index,
    _item_feature_index, _score_user, _sparsify_validation, _split_seq,
)
from afac2026.ranker import recall_candidates, train_ranker, predict_ranker

train = pd.read_csv("data/A推荐/train.csv")
test = pd.read_csv("data/A推荐/test.csv")
item = pd.read_csv("data/A推荐/item.csv")
user = pd.read_csv("data/A推荐/user.csv")

seed = 2026
rng = np.random.default_rng(seed)

# Smaller validation: only 800 users for faster iteration
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=800, replace=False)] = True
inner = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)

# Build sparse validation (test-like truncation)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

# Build models
models = _build_models(inner, user)
bridge_data = _build_item_feature_bridge(inner, item)
models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
models["item_lookup"] = bridge_data["item_lookup"]
models["item_cols"] = bridge_data["item_cols"]

top_items = [iid for iid, _ in models["popularity"].most_common()]
all_items = item["iid"].tolist()
seen = set(top_items)
top_items.extend([iid for iid in all_items if iid not in seen])
item_index = _item_feature_index(item)

BASE = {
    "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
    "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
    "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
    "item_feature_bridge": 0.0, "bucket_pop": 0.0,
}

def ndcg(pred, target):
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0

# Baseline
print("=== Rule-based baseline ===")
rule_scores = []
for row in sparse_valid.itertuples(index=False):
    pred = _score_user(row, models, item, item_index, top_items, 10, BASE)
    rule_scores.append(ndcg(pred, row.target_iid))
rule_mean = float(np.mean(rule_scores))
print(f"  NDCG@10 = {rule_mean:.4f}")

# LightGBM
print("\n=== LightGBM Ranker ===")
t0 = time.time()

# Recall for all validation users
valid_cands = {}
for row in sparse_valid.itertuples(index=False):
    valid_cands[row.uid] = recall_candidates(row, models, top_items, 200)

hit = sum(1 for row in sparse_valid.itertuples(index=False)
          if row.uid in valid_cands and row.target_iid in valid_cands[row.uid])
print(f"  Recall coverage: {hit}/{len(valid_cands)} = {hit/len(valid_cands)*100:.1f}%")

ranker_pack = train_ranker(inner, valid, models, item, item_index, top_items)

if ranker_pack:
    print(f"  Training took: {time.time()-t0:.1f}s")
    print(f"  Features: {ranker_pack['feature_names']}")

    lgb_preds = predict_ranker(ranker_pack, sparse_valid, valid_cands, models, item, item_index, top_items, 10)
    lgb_scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = lgb_preds.get(row.uid, [])
        lgb_scores.append(ndcg(pred, row.target_iid))
    lgb_mean = float(np.mean(lgb_scores))
    print(f"  NDCG@10 = {lgb_mean:.4f} (delta: {lgb_mean - rule_mean:+.4f})")

    # Fusion
    from afac2026.recommendation import _fuse_ranked_lists
    print("\n=== Rule + LGBM Fusion ===")
    for rw in [0.5, 0.7, 1.0, 1.3]:
        fs = []
        for row in sparse_valid.itertuples(index=False):
            rp = _score_user(row, models, item, item_index, top_items, 50, BASE)
            lp = lgb_preds.get(row.uid, [])
            fs.append(ndcg(_fuse_ranked_lists([(rp, rw), (lp, 1.0)], 10), row.target_iid))
        print(f"  rule_w={rw:.1f} + lgb_w=1.0 => {np.mean(fs):.4f}")

print(f"\nTotal: {time.time()-t0:.1f}s")
