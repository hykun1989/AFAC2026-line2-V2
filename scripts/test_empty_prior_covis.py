"""
Fast test: impact of empty_prior + len1_covis vs baseline.
Uses pre-fitted cold LR/XGB and sequence models.
"""
from __future__ import annotations

import json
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
    _build_empty_priors,
    _build_short_covis,
    _apply_empty_prior,
    _apply_len1_covis,
    _insert_midpop_tail,
    _fit_cold_start_classifier,
    _fit_cold_start_xgb,
    _fit_sequence_xgb_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sequence_xgb_predictions,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _sparsify_validation,
    _augment_sparse_training,
    _uses_diffusion,
    _split_seq,
    _build_item_diffusion,
)

TEST_BUCKET_WEIGHTS = {
    "empty": 0.3515, "len1": 0.1003, "len2_3": 0.4474, "len4p": 0.1008,
}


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


def evaluate(
    valid: pd.DataFrame,
    models: dict,
    item: pd.DataFrame,
    item_index: dict,
    top_items: list[str],
    pop_rank: dict[str, int],
    weights: dict,
    cold_predictions: dict,
    cold_xgb_predictions: dict,
    sequence_predictions_list: list[dict],
    empty_priors: dict = None,
    empty_support: dict = None,
    covis: dict = None,
    config: dict = None,
) -> dict:
    bucket_scores = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for row in valid.itertuples(index=False):
        rule_pred = _score_user(row, models, item, item_index, top_items, 100, weights)
        if row.uid in cold_predictions:
            ranked_lists = [(cold_predictions[row.uid], 1.5), (rule_pred, 1.0)]
            if row.uid in cold_xgb_predictions:
                ranked_lists.append((cold_xgb_predictions[row.uid], 1.2))
            base_pred = _fuse_ranked_lists(ranked_lists, 10)
            if empty_priors is not None:
                base_pred = _apply_empty_prior(base_pred, row, empty_priors, empty_support)
            pred = base_pred
        elif sequence_predictions_list and row.uid in sequence_predictions_list[0]:
            sequence_weights = config.get("sequence_xgb_weights", [0.25] * len(sequence_predictions_list)) if config else [0.25]
            ranked_lists = [(rule_pred, 1.0)]
            for predictions, weight in zip(sequence_predictions_list, sequence_weights):
                if weight:
                    ranked_lists.append((predictions[row.uid], weight))
            base_pred = _fuse_ranked_lists(ranked_lists, 10)
            if config and config.get("midpop_tail_insert"):
                base_pred = _insert_midpop_tail(base_pred, rule_pred, pop_rank, 10)
            if covis is not None:
                pred = _apply_len1_covis(base_pred, row, covis, top_items, pop_rank)
            else:
                pred = base_pred
        else:
            base_pred = rule_pred[:10]
            pred = base_pred
        score = compute_ndcg(pred, row.target_iid)
        bucket = hist_len_bucket(getattr(row, "item_seq_raw", ""))
        bucket_scores[bucket].append(score)
    bucket_mean = {b: float(np.mean(v)) if v else 0.0 for b, v in bucket_scores.items()}
    bucket_n = {b: len(v) for b, v in bucket_scores.items()}
    test_weighted = sum(bucket_mean[b] * TEST_BUCKET_WEIGHTS.get(b, 0.0) for b in bucket_mean)
    return {"test_weighted": test_weighted, "by_bucket": bucket_mean, "bucket_n": bucket_n}


def main():
    started = time.time()
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    seed = 2026
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=1600, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    all_items = item["iid"].astype(str).tolist()

    print("stage=build_models", flush=True)
    models = _build_models(inner, user, item)
    bridge_data = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models["item_lookup"] = bridge_data["item_lookup"]
    models["item_cols"] = bridge_data["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)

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

    print("stage=build_post_processing", flush=True)
    empty_priors, empty_support = _build_empty_priors(inner, user)
    covis = _build_short_covis(inner, item)

    print("stage=fit_cold_lr", flush=True)
    cold_model = _fit_cold_start_classifier(inner, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb(inner, user)

    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    cold_predictions = _cold_start_predictions(cold_model, empty, 100) if not empty.empty else {}
    cold_xgb_predictions = _cold_start_xgb_predictions(cold_xgb_model, empty, 100) if not empty.empty else {}

    print("stage=fit_sequence_xgb", flush=True)
    seq_train = _augment_sparse_training(inner, test, seed, repeats=1)
    seq_model = _fit_sequence_xgb_classifier(seq_train, user, item)
    non_empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    seq100 = _sequence_xgb_predictions(seq_model, non_empty, user, item, 100) if not non_empty.empty else {}
    sequence_predictions_list = [seq100]

    config = {"sequence_xgb_weights": [0.25], "midpop_tail_insert": False}

    print("stage=eval_baseline", flush=True)
    baseline = evaluate(sparse_valid, models, item, item_index, top_items, pop_rank,
                        weights, cold_predictions, cold_xgb_predictions, sequence_predictions_list,
                        empty_priors=None, empty_support=None, covis=None, config=config)
    print(f"baseline: {baseline['test_weighted']:.4f}")
    for b in baseline["by_bucket"]:
        print(f"  {b}: {baseline['by_bucket'][b]:.4f} (n={baseline['bucket_n'][b]})")

    print("stage=eval_with_post_processing", flush=True)
    with_pp = evaluate(sparse_valid, models, item, item_index, top_items, pop_rank,
                       weights, cold_predictions, cold_xgb_predictions, sequence_predictions_list,
                       empty_priors=empty_priors, empty_support=empty_support, covis=covis, config=config)
    print(f"with_post_processing: {with_pp['test_weighted']:.4f}")
    for b in with_pp["by_bucket"]:
        print(f"  {b}: {with_pp['by_bucket'][b]:.4f} (n={with_pp['bucket_n'][b]})")

    delta = with_pp["test_weighted"] - baseline["test_weighted"]
    print(f"\ndelta: {delta:+.6f}")
    for b in baseline["by_bucket"]:
        d = with_pp["by_bucket"][b] - baseline["by_bucket"][b]
        print(f"  {b}: {d:+.6f}")

    result = {
        "baseline": baseline,
        "with_post_processing": with_pp,
        "delta": delta,
        "runtime_seconds": round(time.time() - started, 3),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
