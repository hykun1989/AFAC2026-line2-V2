"""Quick tests: profile_embed + cold bridge signals."""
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

def ndcg(pred, target):
    try: return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError: return 0.0

def bucket(h):
    if pd.isna(h) or str(h).strip() == "": return "empty"
    n = len(h.split(","))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"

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

    # Base weights (history - optimized)
    base_hw = {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "user_feature_bridge": 0.0,
    }
    # Cold weights (optimized from earlier search)
    base_cold = {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 1.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "user_feature_bridge": 0.0,
    }

    def score_config(name, hw, cold=None):
        """Score with given history weights (and optional cold weights)."""
        scores = []
        for row in sparse_valid.itertuples(index=False):
            raw = row.item_seq_raw
            if cold and (pd.isna(raw) or str(raw).strip() == ""):
                w = cold
            else:
                w = hw
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            scores.append(ndcg(pred, row.target_iid))
        return float(np.mean(scores))

    # === Test 1: profile_embed sweep ===
    print("\n=== Test 1: profile_embed sweep (history users) ===", flush=True)
    for pe in [0.0, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]:
        hw = {**base_hw, "profile_embed": pe}
        nd = score_config(f"pe={pe}", hw)
        print(f"  profile_embed={pe:>4.1f}  NDCG={nd:.4f}", flush=True)

    # === Test 2: Cold config sweep ===
    print("\n=== Test 2: Cold config with bridge signals ===", flush=True)
    # Baseline cold
    nd_base = score_config("cold_baseline", base_hw, base_cold)
    print(f"  cold baseline:                 NDCG={nd_base:.4f}", flush=True)

    # Cold + user_feature_bridge
    cold_ufb = {**base_cold, "user_feature_bridge": 0.5}
    nd_ufb = score_config("cold+ufb", base_hw, cold_ufb)
    print(f"  cold + user_feature_bridge=0.5: NDCG={nd_ufb:.4f}  delta={nd_ufb-nd_base:+.4f}", flush=True)

    # Cold + profile_pop
    cold_pp = {**base_cold, "profile_pop": 0.5}
    nd_pp = score_config("cold+pp", base_hw, cold_pp)
    print(f"  cold + profile_pop=0.5:        NDCG={nd_pp:.4f}  delta={nd_pp-nd_base:+.4f}", flush=True)

    # Cold + profile_embed
    cold_pe = {**base_cold, "profile_embed": 1.0}
    nd_pe = score_config("cold+pe", base_hw, cold_pe)
    print(f"  cold + profile_embed=1.0:      NDCG={nd_pe:.4f}  delta={nd_pe-nd_base:+.4f}", flush=True)

    # Cold + all three
    cold_all = {**base_cold, "user_feature_bridge": 0.5, "profile_pop": 0.5, "profile_embed": 1.0}
    nd_all = score_config("cold+all", base_hw, cold_all)
    print(f"  cold + all three:              NDCG={nd_all:.4f}  delta={nd_all-nd_base:+.4f}", flush=True)

    # === Test 3: History with profile_embed + seq_embed combined ===
    print("\n=== Test 3: History combined embedding signals ===", flush=True)
    for pe, se in [(0.5, 5.0), (1.0, 5.0), (1.0, 3.0), (0.5, 3.0)]:
        hw = {**base_hw, "profile_embed": pe, "seq_embed": se}
        nd = score_config(f"pe={pe},se={se}", hw)
        print(f"  profile_embed={pe:>3.1f} seq_embed={se:>3.1f}  NDCG={nd:.4f}", flush=True)

    # === Test 4: Full cold config with all enhancements ===
    print("\n=== Test 4: Best combined config ===", flush=True)
    best_hw = {**base_hw, "profile_embed": 1.0, "seq_embed": 5.0}
    best_cold = {**base_cold, "user_feature_bridge": 0.5, "profile_pop": 0.5, "profile_embed": 1.0}
    nd_best = score_config("best", best_hw, best_cold)
    print(f"  Best combined: NDCG={nd_best:.4f}  vs baseline={nd_base:.4f}  delta={nd_best-nd_base:+.4f}", flush=True)

    # Bucket breakdown
    by_bucket = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for row in sparse_valid.itertuples(index=False):
        raw = row.item_seq_raw
        if pd.isna(raw) or str(raw).strip() == "":
            w = best_cold
        else:
            w = best_hw
        pred = _score_user(row, models, item, item_index, top_items, 10, w)
        b = bucket(getattr(row, "item_seq_raw", ""))
        by_bucket[b].append(ndcg(pred, row.target_iid))
    print("  Bucket breakdown:")
    for b in ["empty", "len1", "len2_3", "len4p"]:
        avg = float(np.mean(by_bucket[b])) if by_bucket[b] else 0.0
        print(f"    {b}: {avg:.4f} (n={len(by_bucket[b])})", flush=True)

if __name__ == "__main__":
    main()
