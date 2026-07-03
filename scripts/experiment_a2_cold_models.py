from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PassiveAggressiveClassifier, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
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


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _top_from_scores(scores: np.ndarray, classes: np.ndarray, labels: LabelEncoder, k: int) -> list[str]:
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    return labels.inverse_transform(classes[top]).tolist()


def _model_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    return model.decision_function(x)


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

    user_cols = [col for col in user.columns if col != "uid"]
    encoder = OneHotEncoder(handle_unknown="ignore")
    train_user = inner_train.merge(user, on="uid", how="left")
    x_train = encoder.fit_transform(train_user[user_cols].astype(str))
    label_encoder = LabelEncoder()
    label_encoder.fit(item["iid"].tolist())
    y_train = label_encoder.transform(train_user["target_iid"])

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
    empty_mask = sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""
    empty = sparse_valid[empty_mask]
    x_empty = encoder.transform(empty[user_cols].astype(str))
    non_empty_scores = [
        _ndcg(_score_user(row, models, item, item_index, top_items, 10, weights), row.target_iid)
        for row in sparse_valid[~empty_mask].itertuples(index=False)
    ]

    candidates = [
        ("mnb", MultinomialNB(alpha=0.5)),
        ("bnb", BernoulliNB(alpha=0.5)),
        ("cnb", ComplementNB(alpha=0.5)),
        ("ridge_1", RidgeClassifier(alpha=1.0)),
        ("ridge_10", RidgeClassifier(alpha=10.0)),
        (
            "sgd_log",
            SGDClassifier(
                loss="log_loss",
                alpha=1e-5,
                max_iter=200,
                tol=1e-4,
                n_jobs=4,
                random_state=seed,
            ),
        ),
        (
            "pa",
            PassiveAggressiveClassifier(
                C=0.2,
                max_iter=200,
                tol=1e-4,
                n_jobs=4,
                random_state=seed,
            ),
        ),
    ]

    for name, model in candidates:
        model.fit(x_train, y_train)
        score_matrix = _model_scores(model, x_empty)
        empty_scores = []
        for row_pos, row in enumerate(empty.itertuples(index=False)):
            pred = _top_from_scores(score_matrix[row_pos], model.classes_, label_encoder, 10)
            empty_scores.append(_ndcg(pred, row.target_iid))
        all_score = (
            float(np.mean(empty_scores)) * len(empty_scores)
            + float(np.mean(non_empty_scores)) * len(non_empty_scores)
        ) / (len(empty_scores) + len(non_empty_scores))
        print(name, "all", all_score, "empty", float(np.mean(empty_scores)))


if __name__ == "__main__":
    main()
