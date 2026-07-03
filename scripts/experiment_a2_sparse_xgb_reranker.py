from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _fit_cold_start_classifier,
    _fit_cold_start_xgb,
    _fuse_ranked_lists,
    _item_feature_index,
    _parse_counts,
    _score_user,
    _sparsify_validation,
    _split_seq,
)


def _data_dir() -> Path:
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _candidate_features(row, cand: str, rank: int, models: dict, pop_rank: dict[str, int]) -> list[float]:
    raw = _split_seq(row.item_seq_raw)
    counts = _parse_counts(row.item_seq_counts)
    dedup = _split_seq(row.item_seq_dedup)
    values = [
        1.0 / math.log2(rank + 1),
        1.0 / math.log2(pop_rank.get(cand, 100000) + 2),
        float(cand in raw),
        float(bool(raw) and raw[-1] == cand),
        math.log1p(counts.get(cand, 0)),
        float(len(raw)),
    ]
    last_score = 0.0
    sig1 = sig2 = sig3 = 0.0
    if raw:
        last_score = models["last_to_target"].get(raw[-1], {}).get(cand, 0.0)
        if len(raw) >= 1:
            sig1 = models["signature_to_target"].get(tuple(raw[-1:]), {}).get(cand, 0.0)
        if len(raw) >= 2:
            sig2 = models["signature_to_target"].get(tuple(raw[-2:]), {}).get(cand, 0.0)
        if len(raw) >= 3:
            sig3 = models["signature_to_target"].get(tuple(raw[-3:]), {}).get(cand, 0.0)
    seq_score = 0.0
    count_score = 0.0
    for pos, iid in enumerate(reversed(dedup[-25:]), start=1):
        seq_score += models["seq_to_target"].get(iid, {}).get(cand, 0.0) / math.sqrt(pos)
    for iid, count in counts.items():
        count_score += models["count_to_target"].get(iid, {}).get(cand, 0.0) * math.log1p(count)
    user_score = 0.0
    for col in models["user_cols"]:
        if hasattr(row, col):
            user_score += models["user_to_target"].get((col, str(getattr(row, col))), {}).get(cand, 0.0)
    values.extend(
        [
            math.log1p(last_score),
            math.log1p(sig1),
            math.log1p(sig2),
            math.log1p(sig3),
            math.log1p(seq_score),
            math.log1p(count_score),
            math.log1p(user_score),
        ]
    )
    return values


def _make_train_matrix(rows, models, item, item_index, top_items, weights, max_candidates: int):
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    x_rows = []
    y_rows = []
    for row in rows:
        candidates = _score_user(row, models, item, item_index, top_items, max_candidates, weights)
        if row.target_iid not in candidates:
            candidates = [row.target_iid] + candidates
        for rank, cand in enumerate(candidates[:max_candidates], start=1):
            x_rows.append(_candidate_features(row, cand, rank, models, pop_rank))
            y_rows.append(1 if cand == row.target_iid else 0)
    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32)


def _rerank(row, candidates: list[str], ranker, models, top_items) -> list[str]:
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    x_rows = np.asarray(
        [_candidate_features(row, cand, rank, models, pop_rank) for rank, cand in enumerate(candidates, start=1)],
        dtype=np.float32,
    )
    scores = ranker.predict_proba(x_rows)[:, 1]
    order = np.argsort(-scores)
    return [candidates[pos] for pos in order[:10]]


def main() -> None:
    data_dir = _data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    seed = 2026
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    sparse_train = pd.concat(
        [_sparsify_validation(inner, test, seed + offset) for offset in [1, 2, 3]],
        ignore_index=True,
    ).merge(user, on="uid", how="left")

    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)

    train_rows = [row for row in sparse_train.itertuples(index=False) if str(row.item_seq_raw).strip()]
    # Keep training matrix tractable while preserving short-history distribution.
    train_rows = train_rows[:70000]
    x_train, y_train = _make_train_matrix(train_rows, models, item, item_index, top_items, weights, 35)
    print("matrix", x_train.shape, "pos_rate", float(y_train.mean()), flush=True)
    ranker = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=220,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=8.0,
        reg_lambda=8.0,
        reg_alpha=0.2,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=4,
        random_state=seed,
    )
    ranker.fit(x_train, y_train, verbose=False)

    lr = _fit_cold_start_classifier(inner, user, item["iid"].astype(str).tolist())
    xgb_cold = _fit_cold_start_xgb(inner, user)
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr100 = _cold_start_predictions(lr, empty, 100)
    xgb100 = _cold_start_xgb_predictions(xgb_cold, empty, 100)
    scores = []
    base_scores = []
    non_empty_scores = []
    empty_scores = []
    for row in sparse_valid.itertuples(index=False):
        rule = _score_user(row, models, item, item_index, top_items, 100, weights)
        base_scores.append(_ndcg(rule[:10], row.target_iid))
        if row.uid in lr100:
            pred = _fuse_ranked_lists([(lr100[row.uid], 1.0), (xgb100[row.uid], 0.7), (rule, 0.7)], 10)
            score = _ndcg(pred, row.target_iid)
            empty_scores.append(score)
        else:
            pred = _rerank(row, rule, ranker, models, top_items)
            score = _ndcg(pred, row.target_iid)
            non_empty_scores.append(score)
        scores.append(score)
    print("base", float(np.mean(base_scores)))
    print("rerank", float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "non_empty", float(np.mean(non_empty_scores)))


if __name__ == "__main__":
    main()
