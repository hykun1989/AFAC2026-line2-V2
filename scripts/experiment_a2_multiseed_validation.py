from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
    _score_user,
    _sparsify_validation,
)


def _data_dir() -> Path:
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def _ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0


def _score_seed(train: pd.DataFrame, test: pd.DataFrame, item: pd.DataFrame, user: pd.DataFrame, seed: int, variants: dict) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = _sparsify_validation(train.loc[valid_mask].reset_index(drop=True), test, seed).merge(user, on="uid", how="left")
    item_ids = item["iid"].astype(str).tolist()

    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item_ids if iid not in seen])
    item_index = _item_feature_index(item)
    lr = _fit_cold_start_classifier(inner, user, item_ids)
    xgb = _fit_cold_start_xgb(inner, user)
    empty = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr100 = _cold_start_predictions(lr, empty, 100)
    xgb100 = _cold_start_xgb_predictions(xgb, empty, 100)
    results = {}
    for name, cfg in variants.items():
        scores = []
        for row in valid.itertuples(index=False):
            rule = _score_user(row, models, item, item_index, top_items, 100, cfg["weights"])
            if row.uid in lr100:
                ranked = [(lr100[row.uid], cfg["lr_w"]), (rule, cfg["rule_w"])]
                if cfg["xgb_w"]:
                    ranked.append((xgb100[row.uid], cfg["xgb_w"]))
                pred = _fuse_ranked_lists(ranked, 10)
            else:
                pred = rule[:10]
            scores.append(_ndcg(pred, row.target_iid))
        results[name] = float(np.mean(scores))
    return results


def main() -> None:
    data_dir = _data_dir()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    base_history = {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0}
    cold = {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0}
    variants = {
        "current": {"weights": {"cold": cold, "history": base_history}, "lr_w": 1.0, "xgb_w": 0.7, "rule_w": 0.7},
        "no_xgb": {"weights": {"cold": cold, "history": base_history}, "lr_w": 1.5, "xgb_w": 0.0, "rule_w": 0.4},
        "more_rule": {"weights": {"cold": cold, "history": base_history}, "lr_w": 1.0, "xgb_w": 0.7, "rule_w": 1.0},
        "more_lr": {"weights": {"cold": cold, "history": base_history}, "lr_w": 1.5, "xgb_w": 0.5, "rule_w": 0.7},
    }
    all_scores = {name: [] for name in variants}
    for seed in [2026, 7, 19]:
        scores = _score_seed(train, test, item, user, seed, variants)
        print("seed", seed, scores, flush=True)
        for name, score in scores.items():
            all_scores[name].append(score)
    for name, scores in all_scores.items():
        print("summary", name, float(np.mean(scores)), float(np.std(scores)), scores, flush=True)


if __name__ == "__main__":
    main()
