"""
A2 Calibrated Validator — Online-like offline evaluation.

Purpose:
  Reproduce known online ranking on offline data:
    tf_sequence (0.4943) > meta_consensus (0.4940) > transductive_profile (0.4935) > tf_bucket_fusion (0.4930)

Method:
  1. Evaluate candidate A2.csv against anchor A2.csv (submission_tf_sequence).
  2. Compute test-weighted NDCG@10 using public test bucket proportions:
     empty=0.3515, len1=0.1003, len2_3=0.4474, len4p=0.1008
  3. Track changed rows by bucket to assess risk.
  4. Apply risk penalties calibrated to known online failures.
  5. Report online_like_score = anchor_online + estimated_delta_after_risk.

Usage:
  python scripts/validate_a2_calibrated.py --anchor submission/A2.csv --candidate submission/A2_v1.csv
  python scripts/validate_a2_calibrated.py --anchor submission/A2.csv --candidate submission/A2_v2.csv --report reports/a2_calibrated_gate.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _score_user,
    _build_models,
    _build_item_feature_bridge,
    _build_feature_bridge_index,
    _item_feature_index,
    _uses_diffusion,
    _split_seq,
    _sparsify_validation,
)


# --- Known online truth ---
ANCHOR_ONLINE_A2 = 0.4943

# Test bucket proportions (from public test set)
TEST_BUCKET_WEIGHTS = {
    "empty": 0.3515,
    "len1": 0.1003,
    "len2_3": 0.4474,
    "len4p": 0.1008,
}

# Risk penalty coefficients (calibrated from known online failures)
# These penalize broad rewrites in each bucket based on the observed
# online delta for submissions with similar change patterns.
RISK_PENALTY_PER_BUCKET = {
    "empty": 0.0015,    # broad empty rewrites cost ~0.0003-0.0008 per 10% changed
    "len1": 0.0025,     # len1 rewrites cost ~0.0013 when 100% changed
    "len2_3": 0.0015,   # broad len2_3 rewrites are risky
    "len4p": 0.0040,    # changing len4p is very risky (matched tf_bucket_fusion penalty)
}


def hist_len_bucket(hist: str) -> str:
    """Classify a history string into one of four buckets."""
    if pd.isna(hist) or str(hist).strip() == "":
        return "empty"
    length = len(_split_seq(hist))
    if length == 1:
        return "len1"
    if length <= 3:
        return "len2_3"
    return "len4p"


def compute_ndcg(predictions: list[str], target: str, top_k: int = 10) -> float:
    """Compute NDCG@10 for a single prediction list."""
    try:
        rank = predictions.index(target) + 1
        return 1.0 / math.log2(rank + 1) if rank <= top_k else 0.0
    except ValueError:
        return 0.0


def compute_test_weighted_ndcg(
    validation_df: pd.DataFrame,
    prediction_dict: dict[str, list[str]],
    top_k: int = 10,
) -> tuple[float, dict[str, float], dict[str, int]]:
    """Compute test-weighted NDCG@10 across history-length buckets.

    Uses validation data (with known targets) but weights buckets by
    public test proportions to make the score "online-like".

    Args:
        validation_df: DataFrame with uid, target_iid, item_seq_raw columns
        prediction_dict: dict[uid] -> list of predicted item IDs (ranked)
        top_k: NDCG@K

    Returns:
        (test_weighted_ndcg, dict_of_bucket_ndcgs, dict_of_bucket_counts)
    """
    buckets: dict[str, list[float]] = {
        "empty": [], "len1": [], "len2_3": [], "len4p": [],
    }
    for row in validation_df.itertuples(index=False):
        bucket = hist_len_bucket(getattr(row, "item_seq_raw", ""))
        preds = prediction_dict.get(str(row.uid), [])
        ndcg = compute_ndcg(preds, str(row.target_iid), top_k)
        buckets[bucket].append(ndcg)

    bucket_ndcg = {}
    bucket_n = {}
    for b in buckets:
        bucket_ndcg[b] = float(np.mean(buckets[b])) if buckets[b] else 0.0
        bucket_n[b] = len(buckets[b])

    test_weighted = sum(
        bucket_ndcg[b] * TEST_BUCKET_WEIGHTS[b] for b in buckets
    )
    return test_weighted, bucket_ndcg, bucket_n


def compute_changed_rows(
    anchor_csv: str | Path,
    candidate_csv: str | Path,
    validation_df: pd.DataFrame,
) -> dict:
    """Compare anchor and candidate A2 CSVs, track changes by bucket.

    Args:
        anchor_csv: Path to anchor A2.csv
        candidate_csv: Path to candidate A2.csv
        validation_df: Validation DataFrame with uid, item_seq_raw columns

    Returns:
        dict with total_changed and by_bucket breakdown
    """
    anchor = pd.read_csv(anchor_csv)
    candidate = pd.read_csv(candidate_csv)

    uid_to_bucket = {
        str(row.uid): hist_len_bucket(getattr(row, "item_seq_raw", ""))
        for row in validation_df.itertuples(index=False)
    }

    uid_anchor = dict(zip(anchor["uid"].astype(str), anchor["prediction"].astype(str)))
    uid_candidate = dict(zip(candidate["uid"].astype(str), candidate["prediction"].astype(str)))

    bucket_changed: dict[str, int] = {"empty": 0, "len1": 0, "len2_3": 0, "len4p": 0}
    bucket_total: dict[str, int] = {"empty": 0, "len1": 0, "len2_3": 0, "len4p": 0}
    total_changed = 0

    for uid, bucket in uid_to_bucket.items():
        bucket_total[bucket] += 1
        a = uid_anchor.get(uid, "")
        c = uid_candidate.get(uid, "")
        if a != c:
            bucket_changed[bucket] += 1
            total_changed += 1

    changed_rates = {}
    for b in bucket_total:
        changed_rates[b] = bucket_changed[b] / bucket_total[b] if bucket_total[b] > 0 else 0.0

    return {
        "total_changed": total_changed,
        "by_bucket": {
            b: {
                "rows": bucket_total[b],
                "changed": bucket_changed[b],
                "changed_rate": changed_rates[b],
            }
            for b in bucket_total
        },
    }


def compute_risk_penalty(changed: dict) -> float:
    """Compute risk penalty based on changed row shape.

    The penalty is the sum of per-bucket penalties weighted by the fraction
    of rows changed. Buckets with higher historical failure rate (len4p, len1)
    get higher coefficients.
    """
    penalty = 0.0
    flags = []
    by_bucket = changed["by_bucket"]
    for bucket in ["empty", "len1", "len2_3", "len4p"]:
        info = by_bucket.get(bucket, {"changed": 0, "rows": 0})
        rate = info["changed"] / info["rows"] if info["rows"] > 0 else 0.0
        penalty += rate * RISK_PENALTY_PER_BUCKET[bucket]
        if rate > 0.3:
            flags.append(f"broad_{bucket}_rewrite")
        elif rate > 0.1:
            flags.append(f"medium_{bucket}_rewrite")
    if changed["total_changed"] > 3000:
        flags.append("large_total_delta")
    return penalty, flags


def evaluate_offline(
    anchor_csv: str | Path,
    candidate_csv: str | Path,
    validation_csv: str | Path | None = None,
    train_dir: str | Path = "data/A推荐",
    report_path: str | Path | None = None,
    seeds: list[int] = None,
    valid_size: int = 1600,
    seed: int = 2026,
) -> dict:
    """Full calibrated evaluation of a candidate vs anchor.

    Args:
        anchor_csv: Anchor A2.csv (reference, e.g. submission_tf_sequence)
        candidate_csv: Candidate A2.csv to evaluate
        validation_csv: Optional path to validation CSV with uid,target_iid,item_seq_raw.
                        If not provided, creates a random validation split.
        train_dir: Training data directory
        report_path: Optional path to write JSON report
        seeds: Seeds for multi-seed aligned evaluation
        valid_size: Number of validation users (when no validation_csv given)
        seed: Random seed for validation split

    Returns:
        dict with evaluation results
    """
    started = time.time()
    train_dir = Path(train_dir)

    if validation_csv:
        validation = pd.read_csv(validation_csv)
    else:
        # Create random validation split from training data
        train = pd.read_csv(train_dir / "train.csv")
        test = pd.read_csv(train_dir / "test.csv")
        rng = np.random.default_rng(seed)
        valid_mask = np.zeros(len(train), dtype=bool)
        valid_mask[rng.choice(len(train), size=valid_size, replace=False)] = True
        inner_train = train.loc[~valid_mask].reset_index(drop=True)
        validation = train.loc[valid_mask].reset_index(drop=True)
        # Sparsify to match test distribution
        validation = _sparsify_validation(validation, test, seed)

    # --- Load predictions ---
    def load_pred_csv(path):
        df = pd.read_csv(path)
        return dict(zip(df["uid"].astype(str), [
            str(v).split(",")[:10] for v in df["prediction"]
        ]))

    anchor_preds = load_pred_csv(anchor_csv)
    candidate_preds = load_pred_csv(candidate_csv)

    # --- Compute changed rows ---
    changed = compute_changed_rows(anchor_csv, candidate_csv, validation)
    risk_penalty, risk_flags = compute_risk_penalty(changed)

    # --- Compute test-weighted NDCG ---
    anchor_weighted, anchor_by_bucket, anchor_n = compute_test_weighted_ndcg(
        validation, anchor_preds
    )
    candidate_weighted, candidate_by_bucket, candidate_n = compute_test_weighted_ndcg(
        validation, candidate_preds
    )

    # --- Delta ---
    local_delta = candidate_weighted - anchor_weighted

    # --- Online-like score ---
    estimated_delta_after_risk = max(0.0, local_delta) - risk_penalty
    # only apply penalty to positive delta; negative delta stays negative
    if local_delta < 0:
        estimated_delta_after_risk = local_delta - risk_penalty * 0.5
    online_like_score = ANCHOR_ONLINE_A2 + estimated_delta_after_risk

    # --- Decision ---
    submission_ready = False
    decision = "reject"
    reason = ""
    if changed["by_bucket"]["len4p"]["changed_rate"] > 0.5:
        decision = "reject_risk_shape"
        reason = "changes_len4p_broadly — high online failure risk"
    elif estimated_delta_after_risk > 0.001:
        submission_ready = True
        decision = "candidate"
        reason = f"online_like_score {online_like_score:.4f} exceeds submission threshold 0.4953"
    elif estimated_delta_after_risk > 0:
        decision = "hold_micro_candidate"
        reason = f"positive delta ({estimated_delta_after_risk:.6f}) but below submission margin; possible ensemble slice"
    else:
        decision = "reject_no_edge"
        reason = f"risk-adjusted delta is non-positive ({estimated_delta_after_risk:.6f})"

    result = {
        "anchor_online_a2": ANCHOR_ONLINE_A2,
        "candidate": str(candidate_csv),
        "test_weighted_anchor": anchor_weighted,
        "test_weighted_candidate": candidate_weighted,
        "local_delta": local_delta,
        "by_bucket": {
            "anchor": anchor_by_bucket,
            "candidate": candidate_by_bucket,
            "n": anchor_n,
        },
        "changed": changed,
        "risk_flags": risk_flags,
        "risk_penalty": risk_penalty,
        "estimated_delta_after_risk": estimated_delta_after_risk,
        "online_like_score": online_like_score,
        "submission_ready": submission_ready,
        "decision": decision,
        "reason": reason,
        "runtime_seconds": round(time.time() - started, 3),
    }

    if report_path:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="A2 Calibrated Validator — online-like offline evaluation"
    )
    parser.add_argument("--anchor", default="submission/A2.csv",
                        help="Anchor A2.csv (reference baseline)")
    parser.add_argument("--candidate", required=True,
                        help="Candidate A2.csv to evaluate")
    parser.add_argument("--train-dir", default="data/A推荐",
                        help="Training data directory")
    parser.add_argument("--validation-csv", default=None,
                        help="Path to validation CSV (with uid,target_iid,item_seq_raw). "
                             "If not given, creates random split from training data.")
    parser.add_argument("--valid-size", type=int, default=1600,
                        help="Number of validation users (default: 1600)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--report", default=None,
                        help="Path to write JSON report")
    args = parser.parse_args()

    result = evaluate_offline(
        anchor_csv=args.anchor,
        candidate_csv=args.candidate,
        validation_csv=args.validation_csv,
        train_dir=args.train_dir,
        report_path=args.report,
        valid_size=args.valid_size,
        seed=args.seed,
    )

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
