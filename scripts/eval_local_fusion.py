"""
Local evaluation: fuse server-trained GRU predictions with local production pipeline.
"""
import csv
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _build_models, _split_seq, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _sparsify_validation,
)


def bucket(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}

# Production best config weights (from trajectory.json)
PROD_WEIGHTS = {
    "cold": {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0,
        "diffusion": 0.0, "novelty": 0.0, "group_pop": 1.0,
        "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0,
        "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
    },
    "history": {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "novelty": 0.0,
        "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0,
        "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
    },
}


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    # Build validation set matching production pipeline
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")
    print(f"Inner: {len(inner)}, Valid: {len(sparse_valid)}", flush=True)

    # Load GRU predictions from server
    gru_preds_path = ROOT / "submission" / "gru_predictions.npz"
    if not gru_preds_path.exists():
        print("ERROR: gru_predictions.npz not found! Run GRU on server first.", flush=True)
        return

    data = np.load(gru_preds_path)
    sv_logits = data["logits"]
    with open(ROOT / "submission" / "gru_meta.txt") as f:
        import json
        meta = json.load(f)
    target_indices = set(meta["target_indices"])
    idx_to_iid = {int(k): v for k, v in meta["idx_to_iid"].items()}
    print(f"Loaded GRU predictions: {sv_logits.shape}", flush=True)

    # Build rule models
    print("Building rule models...", flush=True)
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    # === V3 baseline: production weights + GRU uniform gw=1.0 ===
    print("\n=== V3: uniform gw=1.0 ===", flush=True)
    v3_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        raw = row.item_seq_raw
        w = PROD_WEIGHTS["cold"] if (pd.isna(raw) or str(raw).strip() == "") else PROD_WEIGHTS["history"]
        rule_pred = _score_user(row, models, item, item_index, top_items, 10, w)

        # Add GRU uniform
        gs = {tidx: sv_logits[i][tidx] for tidx in target_indices}
        gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
        if raw and gp:
            scnt = Counter()
            for rk, iid in enumerate(rule_pred, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            for rk, iid in enumerate(gp, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            pred10 = [iid for iid, _ in scnt.most_common(10)]
        else:
            pred10 = rule_pred[:10]
        try:
            rank = pred10.index(row.target_iid) + 1
            v3_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            v3_scores.append(0.0)
    v3_ndcg = float(np.mean(v3_scores))
    print(f"  V3 (uniform): {v3_ndcg:.4f}", flush=True)

    # === V4 adaptive: production weights + GRU adaptive weights ===
    print("\n=== V4: adaptive per-segment weights ===", flush=True)
    v4_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        raw = row.item_seq_raw
        w = PROD_WEIGHTS["cold"] if (pd.isna(raw) or str(raw).strip() == "") else PROD_WEIGHTS["history"]
        rule_pred = _score_user(row, models, item, item_index, top_items, 10, w)

        bkt = bucket(raw)
        gw = ADAPTIVE_WEIGHTS.get(bkt, 0.0)
        if bkt != "empty" and gw > 0:
            gs = {tidx: sv_logits[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scnt = Counter()
            for rk, iid in enumerate(rule_pred, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            for rk, iid in enumerate(gp, 1): scnt[iid] += gw / math.log2(rk + 1)
            pred10 = [iid for iid, _ in scnt.most_common(10)]
        else:
            pred10 = rule_pred[:10]
        try:
            rank = pred10.index(row.target_iid) + 1
            v4_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            v4_scores.append(0.0)
    v4_ndcg = float(np.mean(v4_scores))
    print(f"  V4 (adaptive): {v4_ndcg:.4f}  delta={v4_ndcg-v3_ndcg:+.4f}", flush=True)

    # Calibration
    print(f"\n=== Calibration ===", flush=True)
    print(f"  V3 offline (rules only):  {v3_ndcg:.4f}", flush=True)
    print(f"  V3 online (known):        0.4883", flush=True)
    bias = 0.4883 - v3_ndcg
    print(f"  Rule-only→Online bias:    {bias:+.4f}", flush=True)

    # For V4 online prediction, we need V3 full pipeline score
    # V3 score = production pipeline (cold LR + seq XGB + rules) + GRU uniform
    # This eval only has rules + GRU, so we can only estimate
    print(f"\n  Note: This eval lacks cold LR + seq XGB.", flush=True)
    print(f"  V3 full pipeline online:  0.4883", flush=True)
    print(f"  V4 adaptive improvement:  {v4_ndcg-v3_ndcg:+.4f}", flush=True)
    print(f"  V4 estimated online:      {0.4883 + (v4_ndcg-v3_ndcg):.4f}", flush=True)


if __name__ == "__main__":
    main()
