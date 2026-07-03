from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _cold_start_predictions,
    _fit_cold_start_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sparsify_validation,
)


def _data_dir() -> Path:
    return next(
        p
        for p in (ROOT / "data").iterdir()
        if (p / "train.csv").exists() and (p / "test.csv").exists()
    )


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


def _uid_keys(uid: str) -> list[tuple[str, str]]:
    num = _uid_num(uid)
    keys = []
    for mod in [50, 100, 200, 500, 1000, 2000, 5000]:
        keys.append((f"mod_{mod}", str(num % mod)))
    for size in [50, 100, 250, 500, 1000, 2000]:
        keys.append((f"bin_{size}", str(num // size)))
    return keys


def _build_uid_tables(train: pd.DataFrame) -> dict[tuple[str, str], Counter]:
    tables: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in train.itertuples(index=False):
        for key in _uid_keys(row.uid):
            tables[key][row.target_iid] += 1
    return tables


def _uid_table_pred(tables: dict[tuple[str, str], Counter], uid: str, top_items: list[str], top_k: int) -> list[str]:
    scores = Counter()
    for key in _uid_keys(uid):
        bucket = tables.get(key, Counter())
        total = sum(bucket.values())
        if not total:
            continue
        shrink = total / (total + 20.0)
        for iid, count in bucket.most_common(80):
            scores[iid] += shrink * math.log1p(count) / math.sqrt(total)
    for rank, iid in enumerate(top_items[:100], start=1):
        scores[iid] += 0.01 / math.log2(rank + 1)
    result = [iid for iid, _ in scores.most_common(top_k)]
    for iid in top_items:
        if len(result) >= top_k:
            break
        if iid not in result:
            result.append(iid)
    return result[:top_k]


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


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

    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 1.5, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr_model = _fit_cold_start_classifier(inner_train, user, item["iid"].astype(str).tolist())
    lr50 = _cold_start_predictions(lr_model, empty, 50)
    uid_tables = _build_uid_tables(inner_train)
    rule50 = {row.uid: _score_user(row, models, item, item_index, top_items, 50, weights) for row in empty.itertuples(index=False)}
    uid50 = {row.uid: _uid_table_pred(uid_tables, row.uid, top_items, 50) for row in empty.itertuples(index=False)}

    combos = [
        [("lr", 1.5), ("rule", 0.4)],
        [("uid", 1.0)],
        [("uid", 1.0), ("rule", 0.4)],
        [("lr", 1.2), ("uid", 1.0), ("rule", 0.4)],
        [("lr", 1.0), ("uid", 1.5), ("rule", 0.4)],
        [("lr", 1.5), ("uid", 0.5), ("rule", 0.4)],
    ]
    for combo in combos:
        scores = []
        empty_scores = []
        non_empty_scores = []
        for row in sparse_valid.itertuples(index=False):
            if row.uid in lr50:
                parts = []
                for name, weight in combo:
                    source = lr50[row.uid] if name == "lr" else uid50[row.uid] if name == "uid" else rule50[row.uid]
                    parts.append((source, weight))
                pred = _fuse_ranked_lists(parts, 10)
                score = _ndcg(pred, row.target_iid)
                empty_scores.append(score)
            else:
                pred = _score_user(row, models, item, item_index, top_items, 10, weights)
                score = _ndcg(pred, row.target_iid)
                non_empty_scores.append(score)
            scores.append(score)
        print(combo, "all", float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "non_empty", float(np.mean(non_empty_scores)))


if __name__ == "__main__":
    main()
