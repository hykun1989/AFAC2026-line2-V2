from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (  # noqa: E402
    _build_models,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _dedup_in_order,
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


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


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
        part = train.copy()
        sampled = rng.choice(test_lengths, size=len(train), replace=True)
        raw_values = []
        dedup_values = []
        count_values = []
        for row, keep_len in zip(part.itertuples(index=False), sampled):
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


def _feature_frame(frame: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    data = frame.merge(user, on="uid", how="left") if "u_cat_01" not in frame.columns else frame.copy()
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    rows = []
    for row in data.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        top_count_item = "__none__"
        if counts:
            top_count_item = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
        uid_num = _uid_num(row.uid)
        rec = {
            "uid_num": uid_num / 50000.0,
            "hist_len": len(raw),
            "unique_len": len(dedup),
            "uid_mod_100": str(uid_num % 100),
            "uid_mod_500": str(uid_num % 500),
            "uid_mod_1000": str(uid_num % 1000),
            "uid_bin_500": str(uid_num // 500),
            "uid_bin_1000": str(uid_num // 1000),
            "top_count_item": top_count_item,
        }
        for pos in range(1, 6):
            rec[f"last_{pos}"] = raw[-pos] if len(raw) >= pos else "__none__"
            rec[f"dedup_last_{pos}"] = dedup[-pos] if len(dedup) >= pos else "__none__"
        last_item = raw[-1] if raw else "__none__"
        last_features = item_lookup.get(last_item, {})
        top_features = item_lookup.get(top_count_item, {})
        for col in [c for c in item.columns if c != "iid"]:
            rec[f"last_{col}"] = last_features.get(col, "__none__")
            rec[f"top_{col}"] = top_features.get(col, "__none__")
        rows.append(rec)
    context = pd.DataFrame(rows)
    merged = pd.concat([data.reset_index(drop=True), context], axis=1)
    cat_cols = [col for col in merged.columns if col.startswith("u_cat_")]
    cat_cols.extend(
        [
            col
            for col in context.columns
            if col not in {"uid_num", "hist_len", "unique_len"}
        ]
    )
    num_cols = ["uid_num", "hist_len", "unique_len"]
    return merged, cat_cols, num_cols


def _fit_model(train: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame):
    features, cat_cols, num_cols = _feature_frame(train, user, item)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(features[cat_cols].astype(str))
    x_num = features[num_cols].to_numpy(dtype=np.float32)
    x_train = np.hstack([x_num, x_cat]).astype(np.float32)
    labels = LabelEncoder()
    y = labels.fit_transform(features["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(labels.classes_),
        n_estimators=520,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2.0,
        reg_lambda=4.0,
        reg_alpha=0.1,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y, verbose=False)
    return model, encoder, labels, cat_cols, num_cols


def _predict(model_pack, frame: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    model, encoder, labels, cat_cols, num_cols = model_pack
    features, _, _ = _feature_frame(frame, user, item)
    x_cat = encoder.transform(features[cat_cols].astype(str))
    x_num = features[num_cols].to_numpy(dtype=np.float32)
    x = np.hstack([x_num, x_cat]).astype(np.float32)
    proba = model.predict_proba(x)
    result = {}
    for row_pos, uid in enumerate(features["uid"].tolist()):
        k = min(top_k, proba.shape[1])
        top = np.argpartition(proba[row_pos], -k)[-k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = labels.inverse_transform(top).tolist()
    return result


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
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = _sparsify_validation(train.loc[valid_mask].reset_index(drop=True), test, seed)
    augmented = _augment_sparse(inner, test, seed, repeats=2)

    model_pack = _fit_model(augmented, user, item)
    valid_user = valid.merge(user, on="uid", how="left")
    seq100 = _predict(model_pack, valid_user, user, item, 100)

    models = _build_models(inner, user)
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    seen = set(top_items)
    top_items.extend([iid for iid in item["iid"].astype(str).tolist() if iid not in seen])
    item_index = _item_feature_index(item)
    weights = {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.1, "user_pair": 0.05, "user_group": 1.5, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0},
        "history": {"last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0},
    }
    lr = _fit_cold_start_classifier(inner, user, item["iid"].astype(str).tolist())
    cold_xgb = _fit_cold_start_xgb(inner, user)
    empty = valid_user[valid_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    lr100 = _cold_start_predictions(lr, empty, 100)
    xgb100 = _cold_start_xgb_predictions(cold_xgb, empty, 100)

    combos = [
        ("seq_only", 1.0, 0.0),
        ("rule_seq_low", 0.25, 1.0),
        ("rule_seq_mid", 0.5, 1.0),
        ("rule_seq_high", 1.0, 1.0),
        ("rule_seq_more", 1.5, 1.0),
    ]
    for name, seq_w, rule_w in combos:
        scores = []
        empty_scores = []
        non_empty_scores = []
        for row in valid_user.itertuples(index=False):
            rule = _score_user(row, models, item, item_index, top_items, 100, weights)
            if row.uid in lr100:
                pred = _fuse_ranked_lists([(lr100[row.uid], 1.0), (xgb100[row.uid], 0.7), (rule, 0.7)], 10)
                score = _ndcg(pred, row.target_iid)
                empty_scores.append(score)
            else:
                pred = _fuse_ranked_lists([(rule, rule_w), (seq100[row.uid], seq_w)], 10)
                score = _ndcg(pred, row.target_iid)
                non_empty_scores.append(score)
            scores.append(score)
        print(name, float(np.mean(scores)), "empty", float(np.mean(empty_scores)), "non_empty", float(np.mean(non_empty_scores)), flush=True)


if __name__ == "__main__":
    main()
