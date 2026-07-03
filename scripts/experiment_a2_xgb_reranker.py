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
    _fit_cold_start_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _parse_counts,
    _score_user,
    _sparsify_validation,
    _split_seq,
)


def _data_dir() -> Path:
    return next(
        p
        for p in (ROOT / "data").iterdir()
        if (p / "train.csv").exists() and (p / "test.csv").exists()
    )


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _group_features(row, cand: str, rank: int, models: dict, pop_rank: dict[str, int], item_lookup: dict[str, dict]) -> list[float]:
    raw = _split_seq(row.item_seq_raw)
    dedup = _split_seq(row.item_seq_dedup)
    counts = _parse_counts(row.item_seq_counts)
    features: list[float] = [
        1.0 / math.log2(rank + 1),
        1.0 / math.log2(pop_rank.get(cand, 100000) + 2),
        float(cand in raw),
        float(cand in dedup),
        math.log1p(counts.get(cand, 0)),
        float(bool(raw) and raw[-1] == cand),
    ]
    if raw:
        last_counts = models["last_to_target"].get(raw[-1])
        features.append(math.log1p(last_counts.get(cand, 0)) if last_counts else 0.0)
        for size in [1, 2, 3]:
            if len(raw) >= size:
                sig_counts = models["signature_to_target"].get(tuple(raw[-size:]))
                features.append(math.log1p(sig_counts.get(cand, 0)) if sig_counts else 0.0)
            else:
                features.append(0.0)
    else:
        features.extend([0.0, 0.0, 0.0, 0.0])
    seq_sum = 0.0
    count_sum = 0.0
    for pos, iid in enumerate(reversed(dedup[-25:]), start=1):
        bucket = models["seq_to_target"].get(iid)
        if bucket:
            seq_sum += bucket.get(cand, 0.0) / math.sqrt(pos)
    for iid, count in counts.items():
        bucket = models["count_to_target"].get(iid)
        if bucket:
            count_sum += bucket.get(cand, 0.0) * math.log1p(count)
    features.extend([math.log1p(seq_sum), math.log1p(count_sum)])

    user_score = 0.0
    for col in models["user_cols"]:
        if hasattr(row, col):
            bucket = models["user_to_target"].get((col, str(getattr(row, col))))
            if bucket:
                user_score += bucket.get(cand, 0.0)
    features.append(math.log1p(user_score))

    group_score = 0.0
    if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
        full_signature = tuple(str(getattr(row, col)) for col in models["user_cols"])
        bucket = models["user_group_to_target"].get(("all", full_signature))
        if bucket:
            group_score += bucket.get(cand, 0.0)
    for group in [
        ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
        ("u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_01", "u_cat_04"),
    ]:
        if all(hasattr(row, col) for col in group):
            signature = tuple(str(getattr(row, col)) for col in group)
            bucket = models["user_group_to_target"].get(("|".join(group), signature))
            if bucket:
                group_score += bucket.get(cand, 0.0)
    features.append(math.log1p(group_score))

    cand_item = item_lookup.get(cand, {})
    if dedup and cand_item:
        match = 0
        recent = dedup[-8:]
        for iid in recent:
            seen_item = item_lookup.get(iid, {})
            for col, value in cand_item.items():
                if seen_item.get(col) == value:
                    match += 1
        features.append(float(match))
    else:
        features.append(0.0)
    features.append(float(len(raw)))
    return features


def _make_training_data(train_user: pd.DataFrame, models: dict, item: pd.DataFrame, item_index: dict, top_items: list[str], weights: dict, max_neg: int):
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    x_rows = []
    y_rows = []
    for row in train_user.itertuples(index=False):
        candidates = _score_user(row, models, item, item_index, top_items, max_neg, weights)
        if row.target_iid not in candidates:
            candidates = [row.target_iid] + candidates
        for rank, cand in enumerate(candidates[:max_neg], start=1):
            x_rows.append(_group_features(row, cand, rank, models, pop_rank, item_lookup))
            y_rows.append(1 if cand == row.target_iid else 0)
    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32)


def _rerank(row, candidates: list[str], model, models: dict, item: pd.DataFrame, top_items: list[str]) -> list[str]:
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    x_rows = [
        _group_features(row, cand, rank, models, pop_rank, item_lookup)
        for rank, cand in enumerate(candidates, start=1)
    ]
    proba = model.predict_proba(np.asarray(x_rows, dtype=np.float32))[:, 1]
    order = np.argsort(-proba)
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
    inner_train = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    train_user = inner_train.merge(user, on="uid", how="left")

    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)
    x_train, y_train = _make_training_data(train_user, models, item, item_index, top_items, weights, max_neg=35)
    print("train matrix", x_train.shape, "positive_rate", float(y_train.mean()), flush=True)
    ranker = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=350,
        max_depth=4,
        learning_rate=0.045,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=4.0,
        reg_lambda=5.0,
        reg_alpha=0.1,
        tree_method="hist",
        eval_metric="logloss",
        n_jobs=4,
        random_state=seed,
    )
    ranker.fit(x_train, y_train, verbose=False)

    cold_model = _fit_cold_start_classifier(inner_train, user, item["iid"].astype(str).tolist())
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    cold50 = _cold_start_predictions(cold_model, empty, 50)
    scores = []
    base_scores = []
    empty_scores = []
    non_empty_scores = []
    for row in sparse_valid.itertuples(index=False):
        candidates = _score_user(row, models, item, item_index, top_items, 80, weights)
        if row.uid in cold50:
            pred = _fuse_ranked_lists([(cold50[row.uid], 1.5), (candidates, 0.4)], 10)
            score = _ndcg(pred, row.target_iid)
            empty_scores.append(score)
        else:
            pred = _rerank(row, candidates, ranker, models, item, top_items)
            score = _ndcg(pred, row.target_iid)
            non_empty_scores.append(score)
        scores.append(score)
        base_scores.append(_ndcg(candidates[:10], row.target_iid))
    print("base_rule_only", float(np.mean(base_scores)))
    print("rerank_all", float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "non_empty", float(np.mean(non_empty_scores)))


if __name__ == "__main__":
    main()
