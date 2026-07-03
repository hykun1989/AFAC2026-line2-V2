"""A/B test: improve cold-start by adding more user groups and adjusting weights.

Tests different configurations against the baseline cold-start NDCG.
"""
from __future__ import annotations
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from collections import Counter

DATA = Path("data/A推荐")
train = pd.read_csv(DATA / "train.csv"); test = pd.read_csv(DATA / "test.csv")
item = pd.read_csv(DATA / "item.csv"); user = pd.read_csv(DATA / "user.csv")

# Rebuild train_user for group analysis
user_cols = [c for c in user.columns if c != "uid"]
train_user = train.merge(user, on="uid", how="left")

# Build all group-to-target maps
def build_group_map(group):
    m = {}
    for vals, grp in train_user.groupby(list(group)):
        sk = tuple(str(v) for v in vals) if isinstance(vals, tuple) else (str(vals),)
        m[sk] = Counter(grp["target_iid"])
    return m

all_single_maps = {col: build_group_map([col]) for col in user_cols}
all_group_maps = {}

# All the groups we might want to use
all_groups = [
    ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
    ("u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_01", "u_cat_04"),
    # New candidates
    ("u_cat_01", "u_cat_05"),
    ("u_cat_01", "u_cat_07"),
    ("u_cat_04", "u_cat_06"),
    ("u_cat_01", "u_cat_06"),
    ("u_cat_03", "u_cat_06"),
    ("u_cat_04", "u_cat_07"),
    ("u_cat_03", "u_cat_07"),
    ("u_cat_02", "u_cat_06"),
]
for g in all_groups:
    all_group_maps[g] = build_group_map(g)

def cold_ndcg_from_groups(valid_df, group_weight_map, single_weight=0.1, top_k=50):
    """For each cold user, score using group predictions + single-col."""
    scores_list = []
    for row in valid_df.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        if raw:
            continue  # only cold-start users
        scores = Counter()
        # Single col signals
        for col in user_cols:
            key = (str(getattr(row, col)),)
            cnt = all_single_maps[col].get(key, Counter())
            for tid, v in cnt.most_common(100):
                scores[tid] += single_weight * math.log1p(v)
        # Group signals
        for group, weight in group_weight_map:
            key = tuple(str(getattr(row, c)) for c in group)
            cnt = all_group_maps[group].get(key, Counter())
            for tid, v in cnt.most_common(100):
                scores[tid] += weight * math.log1p(v)
        if not scores:
            scores_list.append(0.0)
            continue
        # Also add popularity
        pop = Counter(train["target_iid"])
        for rank, (iid, _) in enumerate(pop.most_common(200), start=1):
            scores[iid] += 0.4 / math.log2(rank + 1)
        top = [iid for iid, _ in scores.most_common(top_k)]
        try:
            rank = top.index(row.target_iid) + 1
            scores_list.append(1.0 / math.log2(rank + 1))
        except ValueError:
            scores_list.append(0.0)
    return float(np.mean(scores_list)) if scores_list else 0.0

def _split_seq(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]

# Build sparse validation, focus on cold users
rng = np.random.default_rng(2026)
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
valid = train.loc[valid_mask].reset_index(drop=True)
valid_user = valid.merge(user, on="uid", how="left")

from afac2026.recommendation import _sparsify_validation, _build_models, _item_feature_index, _build_item_feature_bridge, _build_feature_bridge_index, _score_user
sparse_valid = _sparsify_validation(valid, test, 2026)
sparse_valid_user = sparse_valid.merge(user, on="uid", how="left")

# Full-baseline: run _score_user with current config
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

baseline_cold_weights = {
    "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
    "user": 0.1, "user_pair": 0.05, "user_group": 2.5,
    "item_feature": 0.05, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
    "item_feature_bridge": 0.5, "bucket_pop": 0.2,
}

def baseline_ndcg(valid_df):
    scores_list = []
    for row in valid_df.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        w = baseline_cold_weights if not raw else {
            "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
            "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
            "item_feature": 0.05, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
            "item_feature_bridge": 0.4, "bucket_pop": 0.08,
        }
        pred = _score_user(row, models, item, item_index, top_items, 50, w)
        try:
            rank = pred.index(row.target_iid) + 1
            scores_list.append(1.0 / math.log2(rank + 1))
        except ValueError:
            scores_list.append(0.0)
    return float(np.mean(scores_list)) if scores_list else 0.0

print("=== Cold-start weight experiments ===")
print()

# Baseline on cold users only
cold_mask = sparse_valid_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""
cold_users = sparse_valid_user[cold_mask]
if len(cold_users) > 0:
    baseline = baseline_ndcg(sparse_valid_user)
    cold_bl = baseline_ndcg(cold_users)
    print(f"Baseline (all):     sparse NDCG@10 = {baseline:.5f}")
    print(f"Baseline (cold):    sparse NDCG@10 = {cold_bl:.5f}")

    # Experiment 1: add more groups with the same per-group weight (total higher)
    exp1_weights = [("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05", 1.0),
                    ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08", 0.5),
                    ("u_cat_03", "u_cat_04", "u_cat_05", 0.4),
                    ("u_cat_01", "u_cat_04", 1.5),
                    ("u_cat_01", "u_cat_05", 0.3),
                    ("u_cat_01", "u_cat_07", 0.3),
                    ("u_cat_04", "u_cat_06", 0.3)]
    exp1_ndcg = cold_ndcg_from_groups(cold_users, [(g[0], g[1]) for g in exp1_weights], single_weight=0.1)
    print(f"\nExp1 (more groups): cold NDCG = {exp1_ndcg:.5f}")

    # Experiment 2: higher user weight + item_feature_bridge for cold
    exp2_groups = [("u_cat_01", "u_cat_04", 2.0),
                   ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05", 0.8),
                   ("u_cat_03", "u_cat_04", "u_cat_05", 0.4)]
    exp2_ndcg = cold_ndcg_from_groups(cold_users, [(g[0], g[1]) for g in exp2_groups], single_weight=0.2)
    print(f"Exp2 (higher single): cold NDCG = {exp2_ndcg:.5f}")
else:
    print("No cold users in validation set.")
