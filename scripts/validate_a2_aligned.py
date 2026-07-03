"""
A2 Aligned Profile Validation — compare aligned vs random validation scores.

The aligned validation selects validation users whose profile distribution
matches the public test set, giving more realistic offline scores.
"""
from __future__ import annotations

import json
import math
import sys
import time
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
)

TEST_BUCKET_WEIGHTS = {
    "empty": 0.3515, "len1": 0.1003, "len2_3": 0.4474, "len4p": 0.1008,
}

PROFILE_COLS = ["u_cat_01", "u_cat_02", "u_cat_04", "u_cat_08"]


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


def _add_profile(frame: pd.DataFrame, user: pd.DataFrame) -> pd.DataFrame:
    merged = frame.merge(user, on="uid", how="left")
    uid_num = merged["uid"].map(_uid_num).astype(int)
    merged["uid_bin_5000"] = (uid_num // 5000).astype(str)
    merged["profile_key"] = (
        merged[PROFILE_COLS].astype(str).agg("|".join, axis=1)
        + "|b5000=" + merged["uid_bin_5000"].astype(str)
    )
    merged["profile_fallback"] = merged[PROFILE_COLS].astype(str).agg("|".join, axis=1)
    return merged


def hist_len_bucket(hist: str) -> str:
    if pd.isna(hist) or str(hist).strip() == "":
        return "empty"
    length = len(_split_seq(hist))
    if length == 1:
        return "len1"
    if length <= 3:
        return "len2_3"
    return "len4p"


def compute_ndcg(pred: list[str], target: str, top_k: int = 10) -> float:
    try:
        rank = pred.index(target) + 1
        return 1.0 / math.log2(rank + 1) if rank <= top_k else 0.0
    except ValueError:
        return 0.0


def _tv_distance(left: pd.Series, right: pd.Series) -> float:
    l = left.astype(str).value_counts(normalize=True)
    r = right.astype(str).value_counts(normalize=True)
    keys = set(l.index).union(r.index)
    return float(0.5 * sum(abs(float(l.get(key, 0.0)) - float(r.get(key, 0.0))) for key in keys))


def _aligned_valid_indices(train_profile: pd.DataFrame, test_profile: pd.DataFrame, size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    key_to_train: dict[str, list[int]] = defaultdict(list)
    for pos, key in enumerate(train_profile["profile_key"].tolist()):
        key_to_train[key].append(pos)
    test_counts = test_profile["profile_key"].value_counts(normalize=True).to_dict()
    selected: list[int] = []
    used: set[int] = set()
    for key, frac in sorted(test_counts.items(), key=lambda item: -item[1]):
        want = int(round(frac * size))
        candidates = [idx for idx in key_to_train.get(key, []) if idx not in used]
        if want <= 0 or not candidates:
            continue
        take = min(want, len(candidates), size - len(selected))
        if take <= 0:
            break
        picked = rng.choice(candidates, size=take, replace=False).tolist()
        selected.extend(picked)
        used.update(picked)
        if len(selected) >= size:
            break
    if len(selected) < size:
        remaining = np.asarray([idx for idx in range(len(train_profile)) if idx not in used], dtype=np.int32)
        if len(remaining):
            extra = rng.choice(remaining, size=min(size - len(selected), len(remaining)), replace=False).tolist()
            selected.extend(extra)
    return np.asarray(selected[:size], dtype=np.int32)


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    # Build profiles
    train_profile = _add_profile(train, user).reset_index(drop=True)
    test_profile = _add_profile(test, user).reset_index(drop=True)

    print("=== Profile Distribution Comparison ===")
    for col in PROFILE_COLS + ["uid_bin_5000"]:
        tv = _tv_distance(train_profile[col], test_profile[col])
        print(f"  {col} TV distance: {tv:.4f}")

    # Aligned split
    aligned_idx = _aligned_valid_indices(train_profile, test_profile, 1600, 2026)
    aligned_valid = train_profile.iloc[aligned_idx].reset_index(drop=True)

    # Random split
    rng = np.random.default_rng(2026)
    random_idx = rng.choice(len(train_profile), size=1600, replace=False)
    random_valid = train_profile.iloc[random_idx].reset_index(drop=True)

    print("\n=== TV Distance from Test Profile ===")
    for name, valid in [("Aligned", aligned_valid), ("Random", random_valid)]:
        print(f"  {name}:")
        for col in PROFILE_COLS:
            tv = _tv_distance(valid[col], test_profile[col])
            print(f"    {col}: {tv:.4f}")
        tv_fb = _tv_distance(valid["profile_fallback"], test_profile["profile_fallback"])
        print(f"    profile_fallback: {tv_fb:.4f}")

    # Evaluate history-length bucket distribution
    print("\n=== Bucket Distribution (test vs aligned vs random) ===")
    for name, df in [("Test", test_profile), ("Aligned", aligned_valid), ("Random", random_valid)]:
        buckets = df["item_seq_raw"].map(hist_len_bucket).value_counts(normalize=True).to_dict()
        print(f"  {name}: {json.dumps({b: round(v, 4) for b, v in sorted(buckets.items())})}")

    # Score comparison using sparse validation
    print("\n=== Scoring Comparison ===")
    sparse_aligned = _sparsify_validation(aligned_valid, test, 2026).merge(user, on="uid", how="left")
    sparse_random = _sparsify_validation(random_valid, test, 2026 + 13).merge(user, on="uid", how="left")

    inner_train_aligned = train.drop(index=aligned_valid.index).reset_index(drop=True)
    inner_train_random = train.drop(index=random_valid.index).reset_index(drop=True)

    weights = {
        "cold": {
            "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
            "user": 0.1, "user_pair": 0.05, "user_group": 1.5,
            "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0,
        },
        "history": {
            "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
            "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
            "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
        },
    }

    results = {}
    for name, inner_train, sparse_val in [
        ("aligned", inner_train_aligned, sparse_aligned),
        ("random", inner_train_random, sparse_random),
    ]:
        models = _build_models(inner_train, user, item)
        bridge_data = _build_item_feature_bridge(inner_train, item)
        models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
        models["item_lookup"] = bridge_data["item_lookup"]
        models["item_cols"] = bridge_data["item_cols"]
        top_items = [iid for iid, _ in models["popularity"].most_common()]
        all_items = item["iid"].tolist()
        seen = set(top_items)
        top_items.extend([iid for iid in all_items if iid not in seen])
        item_index = _item_feature_index(item)

        bucket_scores = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
        for row in sparse_val.itertuples(index=False):
            pred = _score_user(row, models, item, item_index, top_items, 10, weights)
            score = compute_ndcg(pred, row.target_iid)
            bucket = hist_len_bucket(getattr(row, "item_seq_raw", ""))
            bucket_scores[bucket].append(score)

        bucket_mean = {b: float(np.mean(v)) if v else 0.0 for b, v in bucket_scores.items()}
        bucket_n = {b: len(v) for b, v in bucket_scores.items()}
        test_weighted = sum(bucket_mean[b] * TEST_BUCKET_WEIGHTS.get(b, 0.0) for b in bucket_mean)
        results[name] = {"test_weighted": test_weighted, "by_bucket": bucket_mean, "bucket_n": bucket_n}

        print(f"\n  {name}:")
        print(f"    test_weighted NDCG@10: {test_weighted:.4f}")
        for b in bucket_mean:
            print(f"    {b}: NDCG={bucket_mean[b]:.4f} (n={bucket_n[b]})")

    print(f"\n=== Summary ===")
    delta = results["aligned"]["test_weighted"] - results["random"]["test_weighted"]
    print(f"Aligned - Random delta: {delta:+.6f}")


if __name__ == "__main__":
    main()
