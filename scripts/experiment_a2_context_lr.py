from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _dedup_in_order,
    _item_feature_index,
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


def _context_frame(df: pd.DataFrame, user: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(user, on="uid", how="left").copy()
    contexts = []
    for row in out.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        dedup = _dedup_in_order(raw)
        record = {
            "hist_len_bin": "0"
            if not raw
            else ("1" if len(raw) == 1 else ("2_3" if len(raw) <= 3 else ("4_10" if len(raw) <= 10 else "11p"))),
        }
        for pos in range(1, 6):
            record[f"last_raw_{pos}"] = raw[-pos] if len(raw) >= pos else "__none__"
            record[f"last_dedup_{pos}"] = dedup[-pos] if len(dedup) >= pos else "__none__"
        contexts.append(record)
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(contexts)], axis=1)


def _augment_sparse(train: pd.DataFrame, test: pd.DataFrame, seed: int, repeats: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_lengths = test["item_seq_raw"].fillna("").map(
        lambda value: 0 if str(value).strip() == "" else len(_split_seq(value))
    ).to_numpy()
    rows = []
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
            counts = {}
            for iid in kept:
                counts[iid] = counts.get(iid, 0) + 1
            count_values.append(",".join(f"{iid}:{cnt}" for iid, cnt in counts.items()) if counts else "")
        part["item_seq_raw"] = raw_values
        part["item_seq_dedup"] = dedup_values
        part["item_seq_counts"] = count_values
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _top(scores: np.ndarray, classes: np.ndarray, labels: LabelEncoder, k: int) -> list[str]:
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    return labels.inverse_transform(classes[top]).tolist()


def _rank_fuse(a: list[str], b: list[str], aw: float, bw: float, k: int) -> list[str]:
    scores: dict[str, float] = {}
    for items, weight in [(a, aw), (b, bw)]:
        for rank, iid in enumerate(items, start=1):
            scores[iid] = scores.get(iid, 0.0) + weight / math.log2(rank + 1)
    return [iid for iid, _ in sorted(scores.items(), key=lambda pair: -pair[1])[:k]]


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
    sparse_valid = _sparsify_validation(valid, test, seed)

    augmented = _augment_sparse(inner_train, test, seed, repeats=2)
    train_ctx = _context_frame(augmented, user)
    valid_ctx = _context_frame(sparse_valid, user)
    feature_cols = [
        col
        for col in train_ctx.columns
        if col.startswith("u_cat_") or col.startswith("last_") or col == "hist_len_bin"
    ]
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2)
    x_train = encoder.fit_transform(train_ctx[feature_cols].astype(str))
    x_valid = encoder.transform(valid_ctx[feature_cols].astype(str))
    label_encoder = LabelEncoder()
    label_encoder.fit(item["iid"].tolist())
    y_train = label_encoder.transform(train_ctx["target_iid"])

    candidates = [
        (
            "sgd_context",
            SGDClassifier(
                loss="log_loss",
                alpha=5e-6,
                max_iter=120,
                tol=1e-4,
                n_jobs=4,
                random_state=seed,
            ),
        ),
        (
            "lr_context",
            LogisticRegression(
                C=1.0,
                max_iter=300,
                solver="saga",
                n_jobs=4,
                random_state=seed,
            ),
        ),
    ]

    models = _build_models(inner_train, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in seen])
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
        for row in valid_ctx.itertuples(index=False)
    ]

    for name, model in candidates:
        model.fit(x_train, y_train)
        score_matrix = model.predict_proba(x_valid) if hasattr(model, "predict_proba") else model.decision_function(x_valid)
        model50 = [
            _top(score_matrix[row_pos], model.classes_, label_encoder, 50)
            for row_pos in range(score_matrix.shape[0])
        ]
        for aw, bw in [(1.0, 0.0), (1.0, 0.3), (1.0, 0.7), (1.5, 0.4), (0.7, 1.0)]:
            scores = []
            for row_pos, row in enumerate(valid_ctx.itertuples(index=False)):
                pred = _rank_fuse(model50[row_pos], rule50[row_pos], aw, bw, 10)
                scores.append(_ndcg(pred, row.target_iid))
            print(name, aw, bw, float(np.mean(scores)))


if __name__ == "__main__":
    main()
