"""
Analyze signal contributions for len2-3 explore vs repeat users.
Find which signals help the explore case.
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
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
    _parse_counts,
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

    # Len2-3 users only
    len23 = sparse_valid[
        sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip().apply(
            lambda h: 1 < len(_split_seq(h)) <= 3
        )
    ]

    # Classify repeat vs explore: is target in history?
    repeat_rows = []
    explore_rows = []
    for row in len23.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        if row.target_iid in raw:
            repeat_rows.append(row)
        else:
            explore_rows.append(row)

    print(f"Len2-3 total: {len(len23)}")
    print(f"  Repeat: {len(repeat_rows)} ({len(repeat_rows)/len(len23)*100:.1f}%)")
    print(f"  Explore: {len(explore_rows)} ({len(explore_rows)/len(len23)*100:.1f}%)")

    history_weights_base = {
        "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 0.0,
    }
    cold_weights = {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
        "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 1.0,
    }

    def score_rows(rows, weights_override=None):
        w = {"cold": cold_weights, "history": {**history_weights_base, **(weights_override or {})}}
        if weights_override.get("remove_signals"):
            hw = w["history"]
            for sig in weights_override["remove_signals"]:
                hw[sig] = 0.0
        scores = []
        for row in rows:
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            scores.append(ndcg(pred, getattr(row, 'target_iid', '')))
        return float(np.mean(scores))

    print("\n=== Signal Ablation on Len2-3 Explore ===")
    base_explore = score_rows(explore_rows, {})
    base_repeat = score_rows(repeat_rows, {})
    print(f"Base - Repeat:  {base_repeat:.4f}")
    print(f"Base - Explore: {base_explore:.4f}")

    # Test each signal's contribution
    signals = ["last", "seq", "count", "seen_self", "signature", "user", "user_pair", "user_group",
               "item_feature", "pop", "item_feature_bridge", "bucket_pop", "group_pop"]

    for sig in signals:
        removed = score_rows(explore_rows, {"remove_signals": [sig]})
        delta = removed - base_explore
        # negative delta means the signal helps (removing it hurts)
        print(f"  Remove {sig}: {removed:.4f} (delta={delta:+.6f}) {'HELPS' if delta < -0.001 else 'fine' if abs(delta) < 0.003 else 'HURTS'}")

    print("\n=== What helps explore? Testing weight adjustments ===")
    variants = [
        ("item_feature=0.1", {"item_feature": 0.1}),
        ("item_feature=0.2", {"item_feature": 0.2}),
        ("item_feature_bridge=0.5", {"item_feature_bridge": 0.5}),
        ("item_feature_bridge=1.0", {"item_feature_bridge": 1.0}),
        ("bucket_pop=0.5", {"bucket_pop": 0.5}),
        ("bucket_pop=1.0", {"bucket_pop": 1.0}),
        ("group_pop=0.5", {"group_pop": 0.5}),
        ("group_pop=1.0", {"group_pop": 1.0}),
        ("pop=0.8", {"pop": 0.8}),
        ("pop=1.0", {"pop": 1.0}),
        ("last=3.0", {"last": 3.0}),
        ("seq=2.0", {"seq": 2.0}),
        ("all+item_feature=0.1+bridge=0.5+pop=0.6",
         {"item_feature": 0.1, "item_feature_bridge": 0.5, "pop": 0.6, "group_pop": 0.3, "bucket_pop": 0.3}),
    ]
    for name, override in variants:
        e = score_rows(explore_rows, override)
        r = score_rows(repeat_rows, override)
        print(f"  {name}: explore={e:.4f} repeat={r:.4f} explore_delta={e-base_explore:+.6f}")


if __name__ == "__main__":
    main()
