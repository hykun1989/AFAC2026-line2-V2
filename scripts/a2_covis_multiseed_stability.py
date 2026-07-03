"""A2 multi-seed co-visitation/session-kNN stability validation.

Purpose:
- submit05 showed v21 bucket tuning did not improve online over v20.
- This script tests a different, competition-proven source from OTTO/H&M style
  solutions: item-item co-visitation / session-kNN recall for short histories.

It is validation-only and does not overwrite submission files.
It intentionally avoids GPU and heavy neural models so it can run while A1 owns
GPU7.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_feature_bridge_index,
    _build_item_feature_bridge,
    _build_models,
    _dedup_in_order,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
    _split_seq,
)


BASE_WEIGHTS = {
    "cold": {
        "last": 0.0,
        "seq": 0.0,
        "count": 0.0,
        "seen_self": 0.0,
        "user": 0.05,
        "user_pair": 0.2,
        "user_group": 5.0,
        "item_feature": 0.0,
        "pop": 0.4,
        "signature": 0.0,
        "diffusion": 0.0,
        "novelty": 0.0,
        "group_pop": 1.0,
        "user_feature_bridge": 0.0,
        "icat0_penalty": 0.0,
        "profile_pop": 0.0,
        "seq_embed": 0.0,
        "emb_sim": 0.0,
        "profile_embed": 0.0,
        "pred_embed": 0.0,
    },
    "history": {
        "last": 3.0,
        "seq": 1.2,
        "count": 0.7,
        "seen_self": 12.0,
        "user": 0.25,
        "user_pair": 0.1,
        "user_group": 0.15,
        "item_feature": 0.02,
        "pop": 0.4,
        "signature": 5.5,
        "diffusion": 0.0,
        "novelty": 0.0,
        "user_feature_bridge": 0.0,
        "icat0_penalty": 0.0,
        "profile_pop": 0.0,
        "seq_embed": 0.0,
        "emb_sim": 0.0,
        "profile_embed": 0.0,
        "pred_embed": 0.0,
    },
}


def data_dir() -> Path:
    candidates = [ROOT / "data" / "rec_data", ROOT / "data" / "A推荐", ROOT / "data" / "A鎺ㄨ崘"]
    for path in candidates:
        if (path / "train.csv").exists() and (path / "test.csv").exists():
            return path
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def bucket(raw: object) -> str:
    n = len(_split_seq(raw))
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred[:10].index(str(target)) + 2)
    except ValueError:
        return 0.0


def normalize_counter(counter: Counter[str], limit: int) -> list[tuple[str, float]]:
    if not counter:
        return []
    max_score = max(counter.values())
    return [(iid, float(score) / max_score) for iid, score in counter.most_common(limit)]


def build_covis(train: pd.DataFrame, target_items: set[str], limit: int = 120) -> dict[str, list[tuple[str, float]]]:
    """Build item -> target co-visitation lists.

    We focus on target prediction, so every source item votes for the row target.
    Recent items receive larger weights, and self-target transitions are kept
    because the baseline already uses seen_self heavily.
    """
    item_to_target: dict[str, Counter[str]] = defaultdict(Counter)
    pair_to_target: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in train.itertuples(index=False):
        target = str(row.target_iid)
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup) or _dedup_in_order(raw)
        recent = dedup[-20:] if dedup else raw[-20:]
        for pos, iid in enumerate(reversed(recent), start=1):
            weight = 1.0 / math.sqrt(pos)
            item_to_target[str(iid)][target] += weight
        if len(recent) >= 2:
            pair = tuple(str(x) for x in recent[-2:])
            pair_to_target[pair][target] += 2.0
        if len(recent) >= 3:
            pair = tuple(str(x) for x in recent[-3:])
            pair_to_target[pair][target] += 2.5

    result = {iid: normalize_counter(counter, limit) for iid, counter in item_to_target.items()}
    result["_pairs"] = {  # type: ignore[assignment]
        "|".join(pair): normalize_counter(counter, limit) for pair, counter in pair_to_target.items()
    }
    return result


def covis_rank(row, covis: dict, popularity: list[str], top_k: int = 100) -> list[str]:
    raw = _split_seq(getattr(row, "item_seq_raw", ""))
    dedup = _split_seq(getattr(row, "item_seq_dedup", "")) or _dedup_in_order(raw)
    scores: Counter[str] = Counter()
    pairs = covis.get("_pairs", {})
    for size, weight in [(3, 2.0), (2, 1.5)]:
        if len(dedup) >= size:
            key = "|".join(str(x) for x in dedup[-size:])
            for iid, score in pairs.get(key, []):
                scores[iid] += weight * score
    for pos, iid in enumerate(reversed(dedup[-10:]), start=1):
        recency = 1.0 / math.sqrt(pos)
        for target, score in covis.get(str(iid), []):
            scores[target] += recency * score
    if not scores:
        return popularity[:top_k]
    ranked = [iid for iid, _ in scores.most_common(top_k)]
    seen = set(ranked)
    ranked.extend([iid for iid in popularity if iid not in seen][: max(0, top_k - len(ranked))])
    return ranked[:top_k]


def score_rows(preds: list[list[str]], targets: list[str], buckets: list[str]) -> dict:
    scores = [ndcg(p, t) for p, t in zip(preds, targets)]
    out = {"overall": float(np.mean(scores)) if scores else 0.0}
    for b in ["empty", "len1", "len2_3", "len4p"]:
        idx = [i for i, bb in enumerate(buckets) if bb == b]
        out[b] = float(np.mean([scores[i] for i in idx])) if idx else 0.0
        out[f"{b}_n"] = len(idx)
    return out


def run_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    seed: int,
    weights: list[float],
    apply_buckets: set[str],
) -> dict:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(1200, int(len(train) * 0.04))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    item_index = _item_feature_index(item)
    popularity = [str(iid) for iid, _ in models["popularity"].most_common()]
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in set(popularity)])
    covis = build_covis(inner, set(inner["target_iid"].astype(str)))

    base_preds = []
    covis_preds = []
    for row in sparse_valid.itertuples(index=False):
        base_preds.append(_score_user(row, models, item, item_index, popularity, 100, BASE_WEIGHTS))
        covis_preds.append(covis_rank(row, covis, popularity, 100))

    targets = sparse_valid["target_iid"].astype(str).tolist()
    buckets = [bucket(x) for x in sparse_valid["item_seq_raw"].tolist()]
    base_score = score_rows([p[:10] for p in base_preds], targets, buckets)
    covis_score = score_rows([p[:10] for p in covis_preds], targets, buckets)

    candidates = []
    for w in weights:
        preds = []
        for base, cv, b in zip(base_preds, covis_preds, buckets):
            if b not in apply_buckets or w <= 0:
                preds.append(base[:10])
            else:
                preds.append(_fuse_ranked_lists([(base, 1.0), (cv, w)], 10))
        sc = score_rows(preds, targets, buckets)
        candidates.append({"covis_weight": w, "scores": sc, "delta_vs_base": sc["overall"] - base_score["overall"]})
    candidates.sort(key=lambda x: x["scores"]["overall"], reverse=True)
    return {
        "seed": seed,
        "n_valid": len(sparse_valid),
        "base": base_score,
        "covis_only": covis_score,
        "best": candidates[0],
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--weights", default="0,0.02,0.05,0.1,0.2,0.35,0.5,0.8")
    parser.add_argument("--apply-buckets", default="len1,len2_3,len4p")
    parser.add_argument("--out", default="logs/a2_parallel/a2_covis_multiseed_stability_20260630.json")
    args = parser.parse_args()

    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    weights = [float(x) for x in args.weights.split(",") if x.strip()]
    apply_buckets = {x.strip() for x in args.apply_buckets.split(",") if x.strip()}

    results = []
    for seed in seeds:
        print(f"Seed {seed}", flush=True)
        result = run_seed(train, test, user, item, seed, weights, apply_buckets)
        print(json.dumps({"seed": seed, "base": result["base"], "best": result["best"]}, ensure_ascii=False), flush=True)
        results.append(result)

    best_by_seed = [r["best"] for r in results]
    summary = {
        "seeds": seeds,
        "apply_buckets": sorted(apply_buckets),
        "mean_base": float(np.mean([r["base"]["overall"] for r in results])),
        "mean_best": float(np.mean([r["best"]["scores"]["overall"] for r in results])),
        "mean_delta": float(np.mean([r["best"]["delta_vs_base"] for r in results])),
        "std_delta": float(np.std([r["best"]["delta_vs_base"] for r in results])),
        "wins": int(sum(r["best"]["delta_vs_base"] > 0 for r in results)),
        "best_weights": [r["best"]["covis_weight"] for r in results],
        "bucket_mean_delta": {},
    }
    for b in ["empty", "len1", "len2_3", "len4p"]:
        summary["bucket_mean_delta"][b] = float(
            np.mean([r["best"]["scores"][b] - r["base"][b] for r in results])
        )

    out = {"summary": summary, "results": results}
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
