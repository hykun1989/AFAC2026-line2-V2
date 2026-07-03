from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _dedup_in_order,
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


def _counts_text(items: list[str]) -> str:
    counts: dict[str, int] = {}
    for iid in items:
        counts[iid] = counts.get(iid, 0) + 1
    return ",".join(f"{iid}:{count}" for iid, count in counts.items())


def _augment_sparse(train: pd.DataFrame, test: pd.DataFrame, seed: int, repeats: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_lengths = test["item_seq_raw"].fillna("").map(
        lambda value: 0 if str(value).strip() == "" else len(_split_seq(value))
    ).to_numpy()
    parts = [train]
    for _ in range(repeats):
        sampled_lengths = rng.choice(test_lengths, size=len(train), replace=True)
        part = train.copy()
        raw_values = []
        dedup_values = []
        count_values = []
        for row, keep_len in zip(part.itertuples(index=False), sampled_lengths):
            raw = _split_seq(row.item_seq_raw)
            kept = raw[-int(keep_len) :] if keep_len > 0 else []
            raw_values.append(",".join(kept) if kept else "")
            dedup_values.append(",".join(_dedup_in_order(kept)) if kept else "")
            count_values.append(_counts_text(kept) if kept else "")
        part["item_seq_raw"] = raw_values
        part["item_seq_dedup"] = dedup_values
        part["item_seq_counts"] = count_values
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _history_matrix(df: pd.DataFrame, iid_to_pos: dict[str, int], mode: str) -> sparse.csr_matrix:
    rows = []
    cols = []
    vals = []
    for row_idx, row in enumerate(df.itertuples(index=False)):
        counts = _parse_counts(row.item_seq_counts)
        if not counts:
            raw = _split_seq(row.item_seq_raw)
            counts = {iid: 1 for iid in raw}
        last = _split_seq(row.item_seq_raw)[-1:] if _split_seq(row.item_seq_raw) else []
        for iid, count in counts.items():
            pos = iid_to_pos.get(iid)
            if pos is None:
                continue
            if mode == "binary":
                value = 1.0
            elif mode == "log":
                value = math.log1p(count)
            else:
                value = math.sqrt(count)
            rows.append(row_idx)
            cols.append(pos)
            vals.append(value)
        for iid in last:
            pos = iid_to_pos.get(iid)
            if pos is not None:
                rows.append(row_idx)
                cols.append(pos)
                vals.append(2.0)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(df), len(iid_to_pos)), dtype=np.float32)


def _target_matrix(df: pd.DataFrame, iid_to_pos: dict[str, int]) -> sparse.csr_matrix:
    rows = []
    cols = []
    for row_idx, target in enumerate(df["target_iid"].astype(str)):
        pos = iid_to_pos.get(target)
        if pos is not None:
            rows.append(row_idx)
            cols.append(pos)
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(df), len(iid_to_pos)),
    )


def _fit_ridge_map(x: sparse.csr_matrix, y: sparse.csr_matrix, reg: float) -> np.ndarray:
    xtx = (x.T @ x).toarray().astype(np.float64)
    xty = (x.T @ y).toarray().astype(np.float64)
    diag = np.diag_indices_from(xtx)
    xtx[diag] += reg
    return np.linalg.solve(xtx, xty).astype(np.float32)


def _top_from_scores(scores: np.ndarray, item_ids: list[str], k: int) -> list[str]:
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    return [item_ids[pos] for pos in top]


def _rank_fuse(lists: list[tuple[list[str], float]], k: int) -> list[str]:
    scores: dict[str, float] = {}
    for items, weight in lists:
        for rank, iid in enumerate(items, start=1):
            scores[iid] = scores.get(iid, 0.0) + weight / math.log2(rank + 1)
    return [iid for iid, _ in sorted(scores.items(), key=lambda pair: -pair[1])[:k]]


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
    augmented = _augment_sparse(inner_train, test, seed, repeats=2)

    item_ids = item["iid"].astype(str).tolist()
    iid_to_pos = {iid: pos for pos, iid in enumerate(item_ids)}
    y = _target_matrix(augmented, iid_to_pos)

    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item_ids if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {
            "last": 0.0,
            "seq": 0.0,
            "count": 0.0,
            "seen_self": 0.0,
            "user": 0.1,
            "user_pair": 0.05,
            "user_group": 1.5,
            "item_feature": 0.0,
            "pop": 0.4,
            "signature": 0.0,
            "diffusion": 0.0,
        },
        "history": {
            "last": 1.5,
            "seq": 1.0,
            "count": 0.7,
            "seen_self": 16.0,
            "user": 0.25,
            "user_pair": 0.1,
            "user_group": 0.15,
            "item_feature": 0.02,
            "pop": 0.4,
            "signature": 2.0,
            "diffusion": 0.0,
        },
    }
    rule50 = [
        _score_user(row, models, item, item_index, top_items, 50, weights)
        for row in sparse_valid.itertuples(index=False)
    ]

    for mode in ["binary", "log", "sqrt"]:
        x_train = _history_matrix(augmented, iid_to_pos, mode)
        x_valid = _history_matrix(sparse_valid, iid_to_pos, mode)
        for reg in [20.0, 80.0, 200.0, 500.0, 1000.0]:
            coef = _fit_ridge_map(x_train, y, reg)
            pred_scores = x_valid @ coef
            graph50 = [_top_from_scores(np.asarray(pred_scores[row_pos]).ravel(), item_ids, 50) for row_pos in range(pred_scores.shape[0])]
            for graph_w, rule_w in [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (0.5, 1.0), (0.25, 1.0)]:
                scores = []
                empty_scores = []
                non_empty_scores = []
                for row_pos, row in enumerate(sparse_valid.itertuples(index=False)):
                    pred = _rank_fuse([(graph50[row_pos], graph_w), (rule50[row_pos], rule_w)], 10)
                    score = _ndcg(pred, row.target_iid)
                    scores.append(score)
                    if str(row.item_seq_raw).strip():
                        non_empty_scores.append(score)
                    else:
                        empty_scores.append(score)
                print(
                    "ease",
                    mode,
                    reg,
                    graph_w,
                    rule_w,
                    float(np.mean(scores)),
                    "empty",
                    float(np.mean(empty_scores)) if empty_scores else 0.0,
                    "non_empty",
                    float(np.mean(non_empty_scores)) if non_empty_scores else 0.0,
                )


if __name__ == "__main__":
    main()
