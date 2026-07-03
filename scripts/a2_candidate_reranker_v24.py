"""A2 v24 candidate-pool reranker validation.

This is validation-only by default.  It builds a per-user candidate pool from
rule/base, co-visitation, popularity, bucket popularity, and user-group sources,
then reranks candidates with a query-group ranker when LightGBM/XGBoost is
available.  If neither package exists, it falls back to a sklearn tree
classifier while preserving the same per-query reranking/evaluation path.

The default validation keeps empty users on the v20-style rule baseline and
applies reranking only to len1/len2_3 users.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if importlib.util.find_spec("xgboost") is None:
    class _MissingXGBoost:
        def __getattr__(self, name: str) -> Any:
            raise ImportError("xgboost is not installed in this Python environment")

    sys.modules["xgboost"] = _MissingXGBoost()

from afac2026.recommendation import (  # noqa: E402
    _build_feature_bridge_index,
    _build_item_feature_bridge,
    _build_models,
    _dedup_in_order,
    _fuse_ranked_lists,
    _item_feature_index,
    _parse_counts,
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

SOURCE_NAMES = ["base", "covis", "pop", "user_group", "bucket_pop"]
USER_GROUPS = [
    ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
    ("u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_01", "u_cat_04"),
]


def data_dir() -> Path:
    for path in [ROOT / "data" / "rec_data"]:
        if (path / "train.csv").exists() and (path / "test.csv").exists():
            return path
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists() and (p / "test.csv").exists())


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


def build_covis(train: pd.DataFrame, limit: int = 180) -> dict[str, dict[str, list[tuple[str, float]]]]:
    item_to_target: dict[str, Counter[str]] = defaultdict(Counter)
    sig_to_target: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for row in train.itertuples(index=False):
        target = str(row.target_iid)
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup) or _dedup_in_order(raw)
        recent = dedup[-20:] if dedup else raw[-20:]
        for pos, iid in enumerate(reversed(recent), start=1):
            item_to_target[str(iid)][target] += 1.0 / math.sqrt(pos)
        for size, weight in [(2, 2.0), (3, 2.5)]:
            if len(recent) >= size:
                sig_to_target[tuple(str(x) for x in recent[-size:])][target] += weight
    return {
        "item": {iid: normalize_counter(counter, limit) for iid, counter in item_to_target.items()},
        "sig": {"|".join(sig): normalize_counter(counter, limit) for sig, counter in sig_to_target.items()},
    }


def covis_scores(row: Any, covis: dict, limit: int = 180) -> Counter[str]:
    raw = _split_seq(getattr(row, "item_seq_raw", ""))
    dedup = _split_seq(getattr(row, "item_seq_dedup", "")) or _dedup_in_order(raw)
    scores: Counter[str] = Counter()
    for size, weight in [(3, 2.0), (2, 1.5)]:
        if len(dedup) >= size:
            key = "|".join(str(x) for x in dedup[-size:])
            for iid, score in covis["sig"].get(key, []):
                scores[iid] += weight * score
    for pos, iid in enumerate(reversed(dedup[-10:]), start=1):
        recency = 1.0 / math.sqrt(pos)
        for target, score in covis["item"].get(str(iid), []):
            scores[target] += recency * score
    return Counter(dict(scores.most_common(limit)))


def build_bucket_pop(train: pd.DataFrame) -> dict[str, list[str]]:
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train.itertuples(index=False):
        counters[bucket(row.item_seq_raw)][str(row.target_iid)] += 1
    counters["all"] = Counter(train["target_iid"].astype(str))
    return {key: [iid for iid, _ in value.most_common()] for key, value in counters.items()}


def user_group_scores(row: Any, models: dict, limit: int = 160) -> Counter[str]:
    scores: Counter[str] = Counter()
    if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
        full_signature = tuple(str(getattr(row, col)) for col in models["user_cols"])
        for iid, value in models["user_group_to_target"].get(("all", full_signature), Counter()).most_common(limit):
            scores[str(iid)] += math.log1p(value)
    for group in USER_GROUPS:
        if all(hasattr(row, col) for col in group):
            signature = tuple(str(getattr(row, col)) for col in group)
            key = ("|".join(group), signature)
            for iid, value in models["user_group_to_target"].get(key, Counter()).most_common(limit):
                scores[str(iid)] += math.log1p(value)
    if hasattr(row, "u_cat_01"):
        try:
            c1 = int(getattr(row, "u_cat_01"))
        except (TypeError, ValueError):
            c1 = None
        if c1 is not None:
            for rank, (iid, _) in enumerate(models.get("group_pop_by_cat01", {}).get(c1, [])[:limit], start=1):
                scores[str(iid)] += 1.0 / math.log2(rank + 1)
    return scores


def ranked_from_scores(scores: Counter[str], fallback: list[str], limit: int) -> list[str]:
    ranked = [iid for iid, _ in scores.most_common(limit)]
    seen = set(ranked)
    ranked.extend([str(iid) for iid in fallback if str(iid) not in seen][: max(0, limit - len(ranked))])
    return ranked[:limit]


def make_source_bundle(row: Any, ctx: dict, limit: int) -> tuple[dict[str, list[str]], dict[str, Counter[str]]]:
    base = _score_user(row, ctx["models"], ctx["item"], ctx["item_index"], ctx["top_items"], limit, BASE_WEIGHTS)
    covis_sc = covis_scores(row, ctx["covis"], limit)
    user_sc = user_group_scores(row, ctx["models"], limit)
    b = bucket(getattr(row, "item_seq_raw", ""))
    sources = {
        "base": [str(x) for x in base[:limit]],
        "covis": ranked_from_scores(covis_sc, ctx["top_items"], limit),
        "pop": ctx["top_items"][:limit],
        "user_group": ranked_from_scores(user_sc, ctx["top_items"], limit),
        "bucket_pop": (ctx["bucket_pop"].get(b) or ctx["bucket_pop"].get("all") or ctx["top_items"])[:limit],
    }
    return sources, {"covis": covis_sc, "user_group": user_sc}


def make_sources(row: Any, ctx: dict, limit: int) -> dict[str, list[str]]:
    sources, _ = make_source_bundle(row, ctx, limit)
    return sources


def collect_candidates(sources: dict[str, list[str]], max_candidates: int, force_item: str | None = None) -> list[str]:
    pool: list[str] = []
    seen: set[str] = set()
    round_limit = max(len(v) for v in sources.values())
    for rank in range(round_limit):
        for name in SOURCE_NAMES:
            items = sources.get(name, [])
            if rank >= len(items):
                continue
            iid = str(items[rank])
            if iid not in seen:
                seen.add(iid)
                pool.append(iid)
                if len(pool) >= max_candidates:
                    break
        if len(pool) >= max_candidates:
            break
    if force_item is not None and str(force_item) not in seen:
        pool.append(str(force_item))
    return pool


def item_lookup_dict(item: pd.DataFrame) -> dict[str, dict[str, str]]:
    return item.set_index("iid").astype(str).to_dict("index")


def source_rank_maps(sources: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    return {name: {str(iid): rank for rank, iid in enumerate(items, start=1)} for name, items in sources.items()}


def candidate_features(
    row: Any,
    cand: str,
    sources: dict[str, list[str]],
    rank_maps: dict[str, dict[str, int]],
    source_scores: dict[str, Counter[str]],
    ctx: dict,
) -> list[float]:
    raw = _split_seq(getattr(row, "item_seq_raw", ""))
    dedup = _split_seq(getattr(row, "item_seq_dedup", "")) or _dedup_in_order(raw)
    counts = _parse_counts(getattr(row, "item_seq_counts", ""))
    b = bucket(getattr(row, "item_seq_raw", ""))
    models = ctx["models"]
    pop_rank = ctx["pop_rank"]
    item_lookup = ctx["item_lookup_dict"]

    values: list[float] = [
        float(b == "empty"),
        float(b == "len1"),
        float(b == "len2_3"),
        float(b == "len4p"),
        min(len(raw), 80) / 80.0,
        min(len(dedup), 80) / 80.0,
        float(cand in raw),
        float(cand in dedup),
        float(bool(raw) and raw[-1] == cand),
        math.log1p(counts.get(cand, 0)),
        1.0 / math.log2(pop_rank.get(cand, 100000) + 2),
        math.log1p(models["popularity"].get(cand, 0)),
    ]

    source_rr_sum = 0.0
    source_hits = 0.0
    for name in SOURCE_NAMES:
        rank = rank_maps.get(name, {}).get(cand, 0)
        hit = float(rank > 0)
        rr = 1.0 / math.log2(rank + 1) if rank > 0 else 0.0
        values.extend([hit, rr, math.log1p(rank) if rank > 0 else 0.0])
        source_rr_sum += rr
        source_hits += hit
    values.extend([source_hits, source_rr_sum])

    last_score = sig1 = sig2 = sig3 = 0.0
    if raw:
        last_score = models["last_to_target"].get(raw[-1], Counter()).get(cand, 0.0)
        sig1 = models["signature_to_target"].get(tuple(raw[-1:]), Counter()).get(cand, 0.0)
        if len(raw) >= 2:
            sig2 = models["signature_to_target"].get(tuple(raw[-2:]), Counter()).get(cand, 0.0)
        if len(raw) >= 3:
            sig3 = models["signature_to_target"].get(tuple(raw[-3:]), Counter()).get(cand, 0.0)
    seq_score = 0.0
    count_score = 0.0
    for pos, iid in enumerate(reversed(dedup[-25:]), start=1):
        seq_score += models["seq_to_target"].get(iid, Counter()).get(cand, 0.0) / math.sqrt(pos)
    for iid, count in counts.items():
        count_score += models["count_to_target"].get(iid, Counter()).get(cand, 0.0) * math.log1p(count)

    user_score = 0.0
    for col in models["user_cols"]:
        if hasattr(row, col):
            user_score += models["user_to_target"].get((col, str(getattr(row, col))), Counter()).get(cand, 0.0)
    group_score = source_scores.get("user_group", Counter()).get(cand, 0.0)
    covis_score = source_scores.get("covis", Counter()).get(cand, 0.0)
    values.extend(
        [
            math.log1p(last_score),
            math.log1p(sig1),
            math.log1p(sig2),
            math.log1p(sig3),
            math.log1p(seq_score),
            math.log1p(count_score),
            math.log1p(user_score),
            math.log1p(group_score),
            math.log1p(covis_score),
        ]
    )

    cand_item = item_lookup.get(cand, {})
    recent_match = 0.0
    profile_score = 0.0
    if cand_item:
        for iid in dedup[-8:]:
            seen_item = item_lookup.get(iid, {})
            for col, value in cand_item.items():
                if seen_item.get(col) == value:
                    recent_match += 1.0
        bridge = models.get("user_feature_bridge", {})
        for ucol, mapping in bridge.items():
            if not hasattr(row, ucol):
                continue
            uval = getattr(row, ucol)
            if isinstance(uval, float) and uval == uval and uval.is_integer():
                uval = int(uval)
            u_map = mapping.get(uval, mapping.get(str(uval), {}))
            for icol, ival in cand_item.items():
                profile_score += float(u_map.get(icol, {}).get(str(ival), 0.0))
    values.extend([recent_match, profile_score])
    return values


def build_context(inner: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> dict:
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [str(iid) for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in seen])
    return {
        "models": models,
        "item": item,
        "item_index": _item_feature_index(item),
        "top_items": top_items,
        "pop_rank": {iid: rank for rank, iid in enumerate(top_items, start=1)},
        "item_lookup_dict": item_lookup_dict(item),
        "covis": build_covis(inner),
        "bucket_pop": build_bucket_pop(inner),
    }


def make_matrix(
    rows: list[Any],
    ctx: dict,
    max_candidates: int,
    source_limit: int,
    force_target: bool,
) -> tuple[np.ndarray, np.ndarray, list[int], list[list[str]], list[list[str]], list[str]]:
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    groups: list[int] = []
    all_candidates: list[list[str]] = []
    base_preds: list[list[str]] = []
    buckets: list[str] = []
    for row in rows:
        sources, source_scores = make_source_bundle(row, ctx, source_limit)
        target = str(getattr(row, "target_iid")) if hasattr(row, "target_iid") else None
        candidates = collect_candidates(sources, max_candidates, target if force_target else None)
        rank_maps = source_rank_maps(sources)
        for cand in candidates:
            x_rows.append(candidate_features(row, cand, sources, rank_maps, source_scores, ctx))
            y_rows.append(1 if target is not None and cand == target else 0)
        groups.append(len(candidates))
        all_candidates.append(candidates)
        base_preds.append(sources["base"][:10])
        buckets.append(bucket(getattr(row, "item_seq_raw", "")))
    return (
        np.asarray(x_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int32),
        groups,
        all_candidates,
        base_preds,
        buckets,
    )


class RankModel:
    def __init__(self, kind: str, model: Any):
        self.kind = kind
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.kind in {"lgbm_ranker", "xgb_ranker"}:
            return np.asarray(self.model.predict(x), dtype=np.float32)
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(x)[:, 1], dtype=np.float32)
        return np.asarray(self.model.predict(x), dtype=np.float32)


def fit_rank_model(x: np.ndarray, y: np.ndarray, groups: list[int], seed: int, prefer: str, n_jobs: int) -> RankModel:
    if prefer in {"auto", "lgbm"}:
        try:
            import lightgbm as lgb  # type: ignore

            model = lgb.LGBMRanker(
                objective="lambdarank",
                metric="ndcg",
                n_estimators=260,
                learning_rate=0.045,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=6.0,
                random_state=seed,
                n_jobs=n_jobs,
                verbose=-1,
            )
            model.fit(x, y, group=groups)
            return RankModel("lgbm_ranker", model)
        except Exception as exc:
            print(f"[ranker] LightGBM unavailable or failed: {exc}", flush=True)
            if prefer == "lgbm":
                raise
    if prefer in {"auto", "xgb"}:
        try:
            import xgboost as xgb  # type: ignore

            model = xgb.XGBRanker(
                objective="rank:ndcg",
                n_estimators=260,
                max_depth=4,
                learning_rate=0.045,
                subsample=0.9,
                colsample_bytree=0.9,
                min_child_weight=4.0,
                reg_lambda=6.0,
                tree_method="hist",
                eval_metric="ndcg@10",
                n_jobs=n_jobs,
                random_state=seed,
            )
            model.fit(x, y, group=groups, verbose=False)
            return RankModel("xgb_ranker", model)
        except Exception as exc:
            print(f"[ranker] XGBoost unavailable or failed: {exc}", flush=True)
            if prefer == "xgb":
                raise

    from sklearn.ensemble import HistGradientBoostingClassifier

    sample_weight = np.where(y > 0, 8.0, 1.0).astype(np.float32)
    model = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.045,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=seed,
    )
    model.fit(x, y, sample_weight=sample_weight)
    return RankModel("sklearn_hgb_classifier", model)


def rerank_candidates(
    x: np.ndarray,
    groups: list[int],
    candidates: list[list[str]],
    base_preds: list[list[str]],
    buckets: list[str],
    model: RankModel,
    apply_buckets: set[str],
    keep_top_n: int,
) -> list[list[str]]:
    preds: list[list[str]] = []
    offset = 0
    for group_size, cand_list, base, b in zip(groups, candidates, base_preds, buckets):
        if b not in apply_buckets:
            preds.append(base[:10])
            offset += group_size
            continue
        locked = [str(iid) for iid in base[:keep_top_n]]
        scores = model.predict(x[offset : offset + group_size])
        order = np.argsort(-scores)
        out: list[str] = locked[:]
        for pos in order:
            iid = cand_list[int(pos)]
            if iid not in out:
                out.append(iid)
            if len(out) == 10:
                break
        for iid in base:
            if iid not in out:
                out.append(iid)
            if len(out) == 10:
                break
        preds.append(out[:10])
        offset += group_size
    return preds


def covis_fused_preds(rows: list[Any], ctx: dict, base_preds: list[list[str]], buckets: list[str], weight: float) -> list[list[str]]:
    out: list[list[str]] = []
    for row, base, b in zip(rows, base_preds, buckets):
        if b in {"len1", "len2_3"}:
            cv = make_sources(row, ctx, 100)["covis"]
            out.append(_fuse_ranked_lists([(base, 1.0), (cv, weight)], 10))
        else:
            out.append(base[:10])
    return out


def score_rows(preds: list[list[str]], targets: list[str], buckets: list[str]) -> dict[str, float | int]:
    scores = [ndcg(p, t) for p, t in zip(preds, targets)]
    out: dict[str, float | int] = {"overall": float(np.mean(scores)) if scores else 0.0}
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
    args: argparse.Namespace,
) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(args.valid_min, int(len(train) * args.valid_frac))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

    train_parts = []
    for offset in range(args.train_aug_repeats):
        sampled = _sparsify_validation(inner, test, seed + 100 + offset)
        train_parts.append(sampled)
    sparse_train = pd.concat(train_parts, ignore_index=True).merge(user, on="uid", how="left")
    sparse_train = sparse_train[sparse_train["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    if args.train_rows > 0 and len(sparse_train) > args.train_rows:
        sparse_train = sparse_train.sample(args.train_rows, random_state=seed).reset_index(drop=True)
    else:
        sparse_train = sparse_train.reset_index(drop=True)

    ctx = build_context(inner, user, item)
    train_rows = list(sparse_train.itertuples(index=False))
    valid_rows = list(sparse_valid.itertuples(index=False))
    x_train, y_train, train_groups, _, _, _ = make_matrix(
        train_rows, ctx, args.max_candidates, args.source_limit, force_target=True
    )
    print(
        f"[seed {seed}] train_rows={len(train_rows)} train_matrix={x_train.shape} pos_rate={float(y_train.mean()):.5f}",
        flush=True,
    )
    model = fit_rank_model(x_train, y_train, train_groups, seed, args.model, args.n_jobs)
    x_valid, _, valid_groups, candidates, base_preds, buckets = make_matrix(
        valid_rows, ctx, args.max_candidates, args.source_limit, force_target=False
    )
    rerank_preds = rerank_candidates(
        x_valid,
        valid_groups,
        candidates,
        base_preds,
        buckets,
        model,
        set(args.apply_buckets.split(",")),
        args.keep_top_n,
    )
    covis_preds = covis_fused_preds(valid_rows, ctx, base_preds, buckets, args.covis_weight)
    targets = sparse_valid["target_iid"].astype(str).tolist()
    base_score = score_rows(base_preds, targets, buckets)
    covis_score = score_rows(covis_preds, targets, buckets)
    rerank_score = score_rows(rerank_preds, targets, buckets)
    bucket_delta = {
        b: float(rerank_score[b]) - float(base_score[b])
        for b in ["empty", "len1", "len2_3", "len4p"]
    }
    return {
        "seed": seed,
        "model": model.kind,
        "n_train_queries": len(train_rows),
        "n_train_samples": int(x_train.shape[0]),
        "n_valid": len(valid_rows),
        "base": base_score,
        "covis_fused": covis_score,
        "reranker": rerank_score,
        "delta_vs_base": float(rerank_score["overall"]) - float(base_score["overall"]),
        "delta_vs_covis": float(rerank_score["overall"]) - float(covis_score["overall"]),
        "bucket_delta_vs_base": bucket_delta,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def summarize(results: list[dict], apply_buckets: list[str]) -> dict:
    deltas = np.array([r["delta_vs_base"] for r in results], dtype=np.float64)
    covis_deltas = np.array([float(r["covis_fused"]["overall"]) - float(r["base"]["overall"]) for r in results])
    summary = {
        "seeds": [r["seed"] for r in results],
        "models": sorted({r["model"] for r in results}),
        "apply_buckets": apply_buckets,
        "mean_base": float(np.mean([r["base"]["overall"] for r in results])),
        "mean_covis": float(np.mean([r["covis_fused"]["overall"] for r in results])),
        "mean_reranker": float(np.mean([r["reranker"]["overall"] for r in results])),
        "mean_delta_vs_base": float(deltas.mean()) if len(deltas) else 0.0,
        "std_delta_vs_base": float(deltas.std(ddof=0)) if len(deltas) else 0.0,
        "wins_vs_base": int((deltas > 0).sum()),
        "mean_covis_delta_vs_base": float(covis_deltas.mean()) if len(covis_deltas) else 0.0,
        "wins_covis_vs_base": int((covis_deltas > 0).sum()),
        "bucket_mean_delta_vs_base": {},
    }
    for b in ["empty", "len1", "len2_3", "len4p"]:
        summary["bucket_mean_delta_vs_base"][b] = float(np.mean([r["bucket_delta_vs_base"][b] for r in results]))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--apply-buckets", default="len1,len2_3")
    parser.add_argument("--model", choices=["auto", "lgbm", "xgb", "sklearn"], default="auto")
    parser.add_argument("--valid-frac", type=float, default=0.04)
    parser.add_argument("--valid-min", type=int, default=1200)
    parser.add_argument("--train-aug-repeats", type=int, default=2)
    parser.add_argument("--train-rows", type=int, default=8000)
    parser.add_argument("--max-candidates", type=int, default=55)
    parser.add_argument("--source-limit", type=int, default=100)
    parser.add_argument("--keep-top-n", type=int, default=3)
    parser.add_argument("--covis-weight", type=float, default=0.5)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--out", default="logs/a2_parallel/a2_candidate_reranker_v24.json")
    args = parser.parse_args()

    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    apply_buckets = [x.strip() for x in args.apply_buckets.split(",") if x.strip()]

    print(
        json.dumps(
            {
                "data_dir": str(dd),
                "train": len(train),
                "test": len(test),
                "seeds": seeds,
                "apply_buckets": apply_buckets,
                "model": args.model,
                "max_candidates": args.max_candidates,
                "source_limit": args.source_limit,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    results = []
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        result = run_seed(train, test, user, item, seed, args)
        results.append(result)
        payload = {
            "summary": summarize(results, apply_buckets),
            "results": results,
            "status": "partial" if len(results) < len(seeds) else "complete",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"seed_done": seed, "delta": result["delta_vs_base"], "model": result["model"]}), flush=True)

    print(json.dumps({"saved": str(out_path), "summary": summarize(results, apply_buckets)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
