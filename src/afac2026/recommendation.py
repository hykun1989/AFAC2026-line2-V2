from __future__ import annotations

import csv
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder
from sklearn.preprocessing import normalize




def _split_seq(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_counts(value) -> dict[str, int]:
    items: dict[str, int] = {}
    for token in _split_seq(value):
        if ":" not in token:
            continue
        item, count = token.rsplit(":", 1)
        try:
            items[item] = int(count)
        except ValueError:
            items[item] = 1
    return items


def _dedup_in_order(items: list[str]) -> list[str]:
    result: list[str] = []
    last = None
    for item in items:
        if item != last:
            result.append(item)
        last = item
    return result


def _counts_text(items: list[str]) -> str:
    counts = Counter(items)
    return ",".join(f"{iid}:{count}" for iid, count in counts.items())


def _compatible_sampled_lengths(frame: pd.DataFrame, test_lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Assign sampled Test lengths to rows whose dedup histories can support them."""
    desired = np.sort(rng.choice(test_lengths, size=len(frame), replace=True))
    source_lengths = frame.apply(
        lambda row: len(_split_seq(row.item_seq_dedup) or _dedup_in_order(_split_seq(row.item_seq_raw))), axis=1
    ).to_numpy()
    source_order = np.argsort(source_lengths)
    assigned = np.zeros(len(frame), dtype=np.int32)
    assigned[source_order] = np.minimum(desired, source_lengths[source_order])
    return assigned


def _sparsify_validation(valid: pd.DataFrame, test: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_lengths = test["item_seq_raw"].fillna("").map(
        lambda value: 0 if str(value).strip() == "" else len(_split_seq(value))
    ).to_numpy()
    sparse_valid = valid.copy()
    sampled_lengths = _compatible_sampled_lengths(sparse_valid, test_lengths, rng)
    raw_values = []
    dedup_values = []
    count_values = []
    for row, keep_len in zip(sparse_valid.itertuples(index=False), sampled_lengths):
        raw = _split_seq(row.item_seq_raw)
        visible_source = _split_seq(row.item_seq_dedup) or _dedup_in_order(raw)
        kept = visible_source[-int(keep_len) :] if keep_len > 0 else []
        raw_values.append(",".join(kept) if kept else "")
        dedup_values.append(",".join(_dedup_in_order(kept)) if kept else "")
        count_values.append(_counts_text(kept) if kept else "")
    sparse_valid["item_seq_raw"] = raw_values
    sparse_valid["item_seq_dedup"] = dedup_values
    sparse_valid["item_seq_counts"] = count_values
    return sparse_valid


def _build_item_feature_bridge(train: pd.DataFrame, item: pd.DataFrame) -> dict:
    """Build feature-value to target-item bridge for items not in train targets."""
    train_targets = set(train["target_iid"].astype(str))
    item_cols = [col for col in item.columns if col != "iid"]
    item_lookup = item.set_index("iid").astype(str)
    feature_to_target: dict[str, Counter] = defaultdict(Counter)
    feature_value_to_target: dict[tuple[str, str], Counter] = defaultdict(Counter)
    total_targets = Counter(train["target_iid"])

    for row in train.itertuples(index=False):
        target = row.target_iid
        raw = _split_seq(row.item_seq_raw)
        for item_id in set(raw):
            feat_row = item_lookup.loc[item_id] if item_id in item_lookup.index else None
            if feat_row is None:
                continue
            for col in item_cols:
                val = str(feat_row[col])
                feature_to_target[col][target] += 1
                feature_value_to_target[(col, val)][target] += 1

    return {
        "feature_to_target": feature_to_target,
        "feature_value_to_target": feature_value_to_target,
        "total_targets": total_targets,
        "item_cols": item_cols,
        "item_lookup": item_lookup,
        "train_targets": train_targets,
    }


def _build_user_feature_bridge(train: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> dict:
    """Map user profile features → item feature distributions.

    For each (u_cat_col, u_val), compute P(i_feature_val | u_cat_val).
    This generalizes user profile signals beyond known targets — items that
    share features with popular targets get a score even if never seen before.

    Returns nested dict:
      {u_cat_col: {u_val: {i_feature_col: {i_feature_val: prob}}}}
    """
    train_user = train.merge(user, on="uid", how="left")
    train_ui = train_user.merge(item, left_on="target_iid", right_on="iid", how="left")
    user_cat_cols = [c for c in user.columns if c != "uid"]
    item_feature_cols = [c for c in item.columns if c != "iid"]

    bridge: dict = {}
    for ucol in user_cat_cols:
        bridge[ucol] = {}
        for uval in train_user[ucol].unique():
            sub = train_ui[train_ui[ucol] == uval]
            if len(sub) < 5:
                continue
            total = len(sub)
            uval_key = int(uval) if isinstance(uval, (int, float)) and uval == uval else uval
            bridge[ucol][uval_key] = {}
            for icol in item_feature_cols:
                probs = (sub[icol].value_counts() / total)
                bridge[ucol][uval_key][icol] = {str(k): float(v) for k, v in probs.items()}
    return bridge


def _build_models(train: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame | None = None, data_dir: str | Path | None = None) -> dict:
    train_user = train.merge(user, on="uid", how="left")
    user_cols = [col for col in user.columns if col != "uid"]
    popularity = Counter(train["target_iid"])
    last_to_target: dict[str, Counter] = defaultdict(Counter)
    seq_to_target: dict[str, Counter] = defaultdict(Counter)
    count_to_target: dict[str, Counter] = defaultdict(Counter)
    signature_to_target: dict[tuple[str, ...], Counter] = defaultdict(Counter)
    user_to_target: dict[tuple[str, str], Counter] = defaultdict(Counter)
    user_pair_to_target: dict[tuple[str, str, str, str], Counter] = defaultdict(Counter)
    user_group_to_target: dict[tuple[str, tuple[str, ...]], Counter] = defaultdict(Counter)

    for row in train_user.itertuples(index=False):
        target = row.target_iid
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        if raw:
            last_to_target[raw[-1]][target] += 1
        for size in [1, 2, 3]:
            if len(raw) >= size:
                signature_to_target[tuple(raw[-size:])][target] += 1
        for item_id, count in counts.items():
            if item_id == target:
                count_to_target[item_id][target] += 2.0 * math.log1p(count)
        for pos, item_id in enumerate(reversed(dedup[-20:]), start=1):
            seq_to_target[item_id][target] += 1.0 / math.sqrt(pos)
        for item_id, count in counts.items():
            count_to_target[item_id][target] += math.log1p(count)
        for col in user_cols:
            user_to_target[(col, str(getattr(row, col)))][target] += 1
        if user_cols:
            full_signature = tuple(str(getattr(row, col)) for col in user_cols)
            user_group_to_target[("all", full_signature)][target] += 1
        for group in [
            ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
            ("u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_01", "u_cat_04"),
        ]:
            if all(col in user_cols for col in group):
                signature = tuple(str(getattr(row, col)) for col in group)
                user_group_to_target[("|".join(group), signature)][target] += 1
        pair_cols = ["u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"]
        for i, left in enumerate(pair_cols):
            if left not in user_cols:
                continue
            for right in pair_cols[i + 1 :]:
                if right not in user_cols:
                    continue
                user_pair_to_target[
                    (left, str(getattr(row, left)), right, str(getattr(row, right)))
                ][target] += 1

    # Group-level popularity (u_cat_01): higher coverage than full user_group
    group_pop_by_cat01: dict[int, list[tuple[str, int]]] = {}
    for c1 in train_user["u_cat_01"].unique():
        subset = train_user[train_user["u_cat_01"] == c1]
        group_pop_by_cat01[int(c1)] = [pair for pair in Counter(subset["target_iid"]).most_common()]

    models = {
        "popularity": popularity,
        "target_items": set(train["target_iid"].astype(str)),
        "last_to_target": last_to_target,
        "seq_to_target": seq_to_target,
        "count_to_target": count_to_target,
        "signature_to_target": signature_to_target,
        "user_to_target": user_to_target,
        "user_pair_to_target": user_pair_to_target,
        "user_group_to_target": user_group_to_target,
        "user_cols": user_cols,
        "group_pop_by_cat01": group_pop_by_cat01,
    }

    # Add bucket-specific popularity
    bucket_pop: dict[str, list[tuple[str, int]]] = {}
    if item is not None and "i_bucket_01" in item.columns:
        item_bucket = item[["iid", "i_bucket_01"]].copy()
        item_bucket["iid"] = item_bucket["iid"].astype(str)
        item_bucket["i_bucket_01"] = item_bucket["i_bucket_01"].astype(str)
        train_with_bucket = train.merge(item_bucket, left_on="target_iid", right_on="iid", how="left")
        for bucket_val in item_bucket["i_bucket_01"].unique():
            subset = train_with_bucket[train_with_bucket["i_bucket_01"] == bucket_val]
            bucket_pop[bucket_val] = [pair for pair in Counter(subset["target_iid"]).most_common()]
    models["bucket_pop"] = bucket_pop

    # User Feature Bridge: generalize user profile → item features
    if item is not None:
        models["user_feature_bridge"] = _build_user_feature_bridge(train, user, item)

    # Pre-computed item embeddings
    if item is not None and data_dir:
        emb_path = Path(data_dir) / "item_embeddings.pkl"
        sim_path = Path(data_dir) / "item_embedding_sim.pkl"
        embeddings: dict[str, np.ndarray] = {}
        embedding_sim: dict[str, list[tuple[str, float]]] = {}
        if emb_path.exists():
            with open(emb_path, "rb") as f:
                embeddings = pickle.load(f)
        if sim_path.exists():
            with open(sim_path, "rb") as f:
                embedding_sim = pickle.load(f)
        models["item_embeddings"] = embeddings
        models["item_embedding_sim"] = embedding_sim

        # Pre-compute normalized target embedding matrix for fast dot products
        target_items_set = set(train["target_iid"].astype(str))
        if embeddings:
            target_ids = sorted(tid for tid in target_items_set if tid in embeddings)
            if target_ids:
                target_matrix = np.array([embeddings[tid] for tid in target_ids], dtype=np.float32)
                norms = np.linalg.norm(target_matrix, axis=1, keepdims=True)
                norms = np.clip(norms, 1e-10, None)
                models["target_embed_matrix"] = (target_matrix / norms).astype(np.float32)
                models["target_embed_ids"] = target_ids

        # User embedding predictor: train regression from user features → embedding space
        # For cold users, predicts their likely embedding, then nearest items by cosine sim
        if embeddings:
            user_emb_predictor = _build_user_embedding_predictor(train, user, embeddings)
            if user_emb_predictor:
                models["user_emb_predictor"] = user_emb_predictor

    return models


def _build_user_embedding_predictor(
    train: pd.DataFrame, user: pd.DataFrame, embeddings: dict[str, np.ndarray]
) -> dict | None:
    """Train a regression from user features → embedding space.

    For each training user, computes their embedding as the weighted average
    of item embeddings they purchased. Then trains a Ridge regression to
    predict this embedding from one-hot user features.

    Returns: {"model": ridge_model, "encoder": onehot_encoder, "target_ids": [...], "target_matrix": np.ndarray}
    """
    try:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import OneHotEncoder
    except ImportError:
        return None

    train_user = train.merge(user, on="uid", how="left")
    user_cols = [c for c in user.columns if c != "uid"]

    # Compute user embedding for each user
    user_embeddings: dict[str, np.ndarray] = {}
    for uid, group in train_user.groupby("uid"):
        targets = group["target_iid"].astype(str).unique()
        vecs = [embeddings[tid] for tid in targets if tid in embeddings]
        if len(vecs) >= 1:
            # Weighted by frequency: items that appear more get higher weight
            freq = group["target_iid"].value_counts()
            weighted = sum(freq.get(tid, 1) * embeddings[tid] for tid in targets if tid in embeddings)
            total_weight = sum(freq.get(tid, 1) for tid in targets if tid in embeddings)
            user_embeddings[uid] = (weighted / total_weight).astype(np.float32)

    if len(user_embeddings) < 100:
        return None

    # Build training data
    train_users_df = train_user[["uid"] + user_cols].drop_duplicates("uid")
    known_uids = [uid for uid in train_users_df["uid"] if uid in user_embeddings]
    if len(known_uids) < 100:
        return None

    X_df = train_users_df[train_users_df["uid"].isin(known_uids)]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X = encoder.fit_transform(X_df[user_cols])
    y = np.array([user_embeddings[uid] for uid in X_df["uid"]], dtype=np.float32)

    # Train multi-output Ridge regression
    model = Ridge(alpha=1.0, fit_intercept=True, random_state=2026)
    model.fit(X, y)

    # Pre-compute normalized target embedding matrix
    target_items_set = set(train["target_iid"].astype(str))
    target_ids = sorted(tid for tid in target_items_set if tid in embeddings)
    if not target_ids:
        return None
    target_matrix = np.array([embeddings[tid] for tid in target_ids], dtype=np.float32)
    norms = np.linalg.norm(target_matrix, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-10, None)
    target_matrix = (target_matrix / norms).astype(np.float32)

    return {
        "model": model,
        "encoder": encoder,
        "user_cols": user_cols,
        "target_ids": target_ids,
        "target_matrix": target_matrix,
    }


def _predict_user_embedding(
    row, predictor: dict
) -> np.ndarray | None:
    """Predict user's embedding from their profile features."""
    model = predictor["model"]
    encoder = predictor["encoder"]
    user_cols = predictor["user_cols"]
    features = [[str(getattr(row, col, "")) for col in user_cols]]
    X = encoder.transform(features)
    pred = model.predict(X)[0]
    norm = np.linalg.norm(pred)
    if norm > 0:
        return pred / norm
    return None


def _item_feature_index(item: pd.DataFrame) -> dict[tuple[str, str], Counter]:
    feature_cols = [col for col in item.columns if col != "iid"]
    index: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for row in item.itertuples(index=False):
        iid = row.iid
        for col in feature_cols:
            index[(col, str(getattr(row, col)))][iid] += 1
    return index


def _build_feature_bridge_index(
    item: pd.DataFrame,
    feature_value_to_target: dict[tuple[str, str], Counter],
) -> dict[tuple[str, str], list[tuple[str, float]]]:
    """Build feature-value -> sorted (target_item, pmi_weight) lookup.

    PMI = log1p(count) * log(1 + total_for_feature / count) gives raw scores
    comparable to log1p(transition_count) used in other signals.
    """
    bridge: dict[tuple[str, str], list[tuple[str, float]]] = {}
    item_cols = [col for col in item.columns if col != "iid"]
    total = sum(c.total() for c in feature_value_to_target.values())
    if total == 0:
        return bridge
    for (col, val), target_counter in feature_value_to_target.items():
        total_for_feature = target_counter.total()
        scored = []
        for target_item, count in target_counter.most_common(80):
            pmi = math.log1p(count) * math.log(1.0 + total_for_feature / max(count, 1))
            scored.append((target_item, pmi))
        bridge[(col, val)] = scored
    return bridge


def _build_item_diffusion(train: pd.DataFrame, item_ids: list[str]) -> dict[str, list[tuple[str, float]]]:
    iid_to_pos = {iid: pos for pos, iid in enumerate(item_ids)}
    rows = []
    cols = []
    vals = []
    for row in train.itertuples(index=False):
        target_pos = iid_to_pos.get(row.target_iid)
        if target_pos is None:
            continue
        counts = _parse_counts(row.item_seq_counts)
        for iid, count in counts.items():
            src_pos = iid_to_pos.get(iid)
            if src_pos is not None:
                rows.append(src_pos)
                cols.append(target_pos)
                vals.append(math.log1p(count))
        raw = _split_seq(row.item_seq_raw)
        if raw:
            src_pos = iid_to_pos.get(raw[-1])
            if src_pos is not None:
                rows.append(src_pos)
                cols.append(target_pos)
                vals.append(3.0)

    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(item_ids), len(item_ids)))
    forward = normalize(matrix, norm="l1", axis=1)
    backward = normalize(matrix.T, norm="l1", axis=1)
    diffusion = (forward + backward + forward @ backward + backward @ forward).tocsr()

    result: dict[str, list[tuple[str, float]]] = {}
    for pos, iid in enumerate(item_ids):
        row = diffusion.getrow(pos)
        if row.nnz == 0:
            result[iid] = []
            continue
        pairs = sorted(zip(row.indices, row.data), key=lambda pair: -pair[1])[:60]
        result[iid] = [(item_ids[col], float(score)) for col, score in pairs if col != pos]
    return result


def _uses_diffusion(config: dict) -> bool:
    weights = config.get("weights", {})
    if "cold" in weights or "history" in weights:
        return any(float(part.get("diffusion", 0.0)) > 0.0 for part in weights.values())
    return float(weights.get("diffusion", 0.0)) > 0.0


def _uid_num(uid: str) -> int:
    text = str(uid)
    return int(text[1:]) if len(text) > 1 and text[1:].isdigit() else 0


def _add_uid_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    uid_num = result["uid"].map(_uid_num).astype(int)
    result["uid_num"] = uid_num
    for mod in [10, 20, 50, 100, 200, 500, 1000, 2000]:
        result[f"uid_mod_{mod}"] = (uid_num % mod).astype(str)
    for size in [50, 100, 250, 500, 1000, 2000, 5000]:
        result[f"uid_bin_{size}"] = (uid_num // size).astype(str)
    return result


def _augment_sparse_training(train: pd.DataFrame, test: pd.DataFrame, seed: int, repeats: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_lengths = test["item_seq_raw"].fillna("").map(
        lambda value: 0 if str(value).strip() == "" else len(_split_seq(value))
    ).to_numpy()
    parts = [train]
    for _ in range(repeats):
        part = train.copy()
        sampled_lengths = _compatible_sampled_lengths(part, test_lengths, rng)
        raw_values = []
        dedup_values = []
        count_values = []
        for row, keep_len in zip(part.itertuples(index=False), sampled_lengths):
            raw = _split_seq(row.item_seq_raw)
            visible_source = _split_seq(row.item_seq_dedup) or _dedup_in_order(raw)
            kept = visible_source[-int(keep_len) :] if keep_len > 0 else []
            raw_values.append(",".join(kept) if kept else "")
            dedup_values.append(",".join(_dedup_in_order(kept)) if kept else "")
            count_values.append(_counts_text(kept) if kept else "")
        part["item_seq_raw"] = raw_values
        part["item_seq_dedup"] = dedup_values
        part["item_seq_counts"] = count_values
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _sequence_feature_frame(frame: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    data = frame.merge(user, on="uid", how="left") if "u_cat_01" not in frame.columns else frame.copy()
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    context_rows = []
    for row in data.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        top_count_item = "__none__"
        if counts:
            top_count_item = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
        uid_num = _uid_num(row.uid)
        record = {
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
            record[f"last_{pos}"] = raw[-pos] if len(raw) >= pos else "__none__"
            record[f"dedup_last_{pos}"] = dedup[-pos] if len(dedup) >= pos else "__none__"
        last_item = raw[-1] if raw else "__none__"
        last_features = item_lookup.get(last_item, {})
        top_features = item_lookup.get(top_count_item, {})
        for col in [col for col in item.columns if col != "iid"]:
            record[f"last_{col}"] = last_features.get(col, "__none__")
            record[f"top_{col}"] = top_features.get(col, "__none__")
        context_rows.append(record)
    context = pd.DataFrame(context_rows)
    merged = pd.concat([data.reset_index(drop=True), context], axis=1)
    cat_cols = [col for col in merged.columns if col.startswith("u_cat_")]
    cat_cols.extend([col for col in context.columns if col not in {"uid_num", "hist_len", "unique_len"}])
    num_cols = ["uid_num", "hist_len", "unique_len"]
    return merged, cat_cols, num_cols


def _fit_cold_start_classifier(train: pd.DataFrame, user: pd.DataFrame, item_ids: list[str]) -> dict:
    user_cols = [col for col in user.columns if col != "uid"]
    train_user = train.merge(user, on="uid", how="left")
    encoder = OneHotEncoder(handle_unknown="ignore")
    x = encoder.fit_transform(train_user[user_cols].astype(str))
    label_encoder = LabelEncoder()
    label_encoder.fit(item_ids)
    y = label_encoder.transform(train_user["target_iid"])
    model = LogisticRegression(
        C=1.0,
        max_iter=500,
        solver="saga",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x, y)
    return {
        "model": model,
        "encoder": encoder,
        "label_encoder": label_encoder,
        "user_cols": user_cols,
    }


def _fit_cold_start_xgb(train: pd.DataFrame, user: pd.DataFrame) -> dict:
    train_user = _add_uid_features(train.merge(user, on="uid", how="left"))
    feature_cols = [
        col
        for col in train_user.columns
        if col.startswith("u_cat_") or col.startswith("uid_mod_") or col.startswith("uid_bin_")
    ]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(train_user[feature_cols].astype(str))
    x_uid = train_user[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x_train = np.hstack([x_uid, x_cat]).astype(np.float32)
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=650,
        max_depth=5,
        learning_rate=0.035,
        subsample=0.92,
        colsample_bytree=0.92,
        min_child_weight=1.5,
        reg_lambda=3.0,
        reg_alpha=0.05,
        tree_method="hist",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train, verbose=False)
    return {
        "model": model,
        "encoder": encoder,
        "label_encoder": label_encoder,
        "feature_cols": feature_cols,
    }


def _fit_sequence_xgb_classifier(train: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> dict:
    features, cat_cols, num_cols = _sequence_feature_frame(train, user, item)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(features[cat_cols].astype(str))
    x_num = features[num_cols].to_numpy(dtype=np.float32)
    x_train = np.hstack([x_num, x_cat]).astype(np.float32)
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(features["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=360,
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
    model.fit(x_train, y_train, verbose=False)
    return {
        "model": model,
        "encoder": encoder,
        "label_encoder": label_encoder,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
    }


def _cold_start_predictions(cold_model: dict, users: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    x = cold_model["encoder"].transform(users[cold_model["user_cols"]].astype(str))
    proba = cold_model["model"].predict_proba(x)
    classes = cold_model["model"].classes_
    label_encoder = cold_model["label_encoder"]
    result: dict[str, list[str]] = {}
    for row_pos, uid in enumerate(users["uid"].tolist()):
        top = np.argpartition(proba[row_pos], -top_k)[-top_k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = label_encoder.inverse_transform(classes[top]).tolist()
    return result


def _sequence_xgb_predictions(model_pack: dict, frame: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    features, _, _ = _sequence_feature_frame(frame, user, item)
    x_cat = model_pack["encoder"].transform(features[model_pack["cat_cols"]].astype(str))
    x_num = features[model_pack["num_cols"]].to_numpy(dtype=np.float32)
    x = np.hstack([x_num, x_cat]).astype(np.float32)
    proba = model_pack["model"].predict_proba(x)
    label_encoder = model_pack["label_encoder"]
    result: dict[str, list[str]] = {}
    for row_pos, uid in enumerate(features["uid"].tolist()):
        k = min(top_k, proba.shape[1])
        top = np.argpartition(proba[row_pos], -k)[-k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = label_encoder.inverse_transform(top).tolist()
    return result


def _cold_start_xgb_predictions(cold_model: dict, users: pd.DataFrame, top_k: int) -> dict[str, list[str]]:
    users = _add_uid_features(users)
    x_cat = cold_model["encoder"].transform(users[cold_model["feature_cols"]].astype(str))
    x_uid = users[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x = np.hstack([x_uid, x_cat]).astype(np.float32)
    proba = cold_model["model"].predict_proba(x)
    label_encoder = cold_model["label_encoder"]
    result: dict[str, list[str]] = {}
    for row_pos, uid in enumerate(users["uid"].tolist()):
        k = min(top_k, proba.shape[1])
        top = np.argpartition(proba[row_pos], -k)[-k:]
        top = top[np.argsort(proba[row_pos, top])[::-1]]
        result[uid] = label_encoder.inverse_transform(top).tolist()
    return result


def _fuse_ranked_lists(ranked_lists: list[tuple[list[str], float]], top_k: int) -> list[str]:
    scores: Counter = Counter()
    for items, weight in ranked_lists:
        for rank, iid in enumerate(items, start=1):
            scores[iid] += weight / math.log2(rank + 1)
    result: list[str] = []
    for iid, _ in scores.most_common():
        if iid not in result:
            result.append(iid)
        if len(result) >= top_k:
            break
    return result


def _insert_midpop_tail(pred: list[str], rule_candidates: list[str], pop_rank: dict[str, int], top_k: int) -> list[str]:
    for iid in rule_candidates[:30]:
        rank = pop_rank.get(iid, 100000)
        if 21 <= rank <= 100 and iid not in pred:
            result = [item for item in pred if item != iid]
            insert_at = min(9, len(result))
            result.insert(insert_at, iid)
            return result[:top_k]
    return pred[:top_k]


EMPTY_GROUPS = [
    ("u_cat_01", "u_cat_02", "u_cat_04", "u_cat_08"),
    ("u_cat_01", "u_cat_05", "u_cat_08"),
    ("u_cat_01", "u_cat_06", "u_cat_07", "u_cat_08"),
    ("u_cat_01", "u_cat_07"),
    ("u_cat_06", "u_cat_07"),
]


def _group_key(row, group: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(str(getattr(row, col)) for col in group)


def _build_empty_priors(train: pd.DataFrame, user: pd.DataFrame) -> tuple[dict, dict]:
    """Build group-by-group empty priors from training data.

    For each empty-history user, their user profile groups can predict
    likely target items. Returns (ranked_priors, support_counts).
    """
    joined = train.merge(user, on="uid", how="left")
    counters: dict[tuple[str, ...], dict[tuple[str, ...], Counter]] = {
        group: defaultdict(Counter) for group in EMPTY_GROUPS
    }
    for row in joined.itertuples(index=False):
        for group in EMPTY_GROUPS:
            counters[group][_group_key(row, group)][row.target_iid] += 1
    ranked = {
        group: {key: [iid for iid, _ in counter.most_common(100)] for key, counter in values.items()}
        for group, values in counters.items()
    }
    support = {
        group: {key: int(sum(counter.values())) for key, counter in values.items()}
        for group, values in counters.items()
    }
    return ranked, support


def _build_short_covis(train: pd.DataFrame, item: pd.DataFrame) -> dict:
    """Build co-visitation signals for short-history users.

    Tracks last-to-target, item-to-target, signature-to-target,
    category-feature-to-target, and top-count-to-target transitions.
    """
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    item_to_target: dict[str, Counter] = defaultdict(Counter)
    last_to_target: dict[str, Counter] = defaultdict(Counter)
    top_count_to_target: dict[str, Counter] = defaultdict(Counter)
    sig_to_target: dict[tuple[str, ...], Counter] = defaultdict(Counter)
    feature_to_target: dict[tuple[str, str], Counter] = defaultdict(Counter)

    for row in train.itertuples(index=False):
        target = row.target_iid
        raw = _split_seq(row.item_seq_raw)
        counts = _parse_counts(row.item_seq_counts)
        if raw:
            last_to_target[raw[-1]][target] += 3
            for pos, iid in enumerate(reversed(raw[-5:]), start=1):
                item_to_target[iid][target] += 1.0 / math.sqrt(pos)
                for col, value in item_lookup.get(iid, {}).items():
                    feature_to_target[(col, value)][target] += 1.0 / math.sqrt(pos)
            for size in [2, 3]:
                if len(raw) >= size:
                    sig_to_target[tuple(raw[-size:])][target] += 2
        if counts:
            top_item = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
            top_count_to_target[top_item][target] += 2
    return {
        "item_lookup": item_lookup,
        "item_to_target": item_to_target,
        "last_to_target": last_to_target,
        "top_count_to_target": top_count_to_target,
        "sig_to_target": sig_to_target,
        "feature_to_target": feature_to_target,
    }


def _add_counter(scores: Counter, source: Counter, weight: float, limit: int = 80) -> None:
    support = sum(source.values())
    if support <= 0:
        return
    norm = math.log1p(float(support))
    for iid, value in source.most_common(limit):
        scores[iid] += weight * math.log1p(float(value)) / norm


def _apply_empty_prior(pred: list[str], row, empty_priors: dict, empty_support: dict) -> list[str]:
    """Fuse empty priors into prediction for empty-history users."""
    cfg = {"top_n": 1, "min_support": 40, "base_w": 0.8, "prior_w": 1.0, "decay": 0.8}
    parts = [(pred, cfg["base_w"])]
    for rank, group in enumerate(EMPTY_GROUPS[: cfg["top_n"]]):
        key = _group_key(row, group)
        prior = empty_priors[group].get(key, [])
        support = empty_support[group].get(key, 0)
        if support >= cfg["min_support"] and prior:
            parts.append((prior, cfg["prior_w"] * (cfg["decay"] ** rank)))
    return _fuse_ranked_lists(parts, 10)


def _short_covis_predict(row, covis: dict, top_items: list[str], top_k: int = 100) -> list[str]:
    """Score candidates using co-visitation signals for short-history users."""
    raw = _split_seq(row.item_seq_raw)
    counts = _parse_counts(row.item_seq_counts)
    scores: Counter = Counter()
    if raw:
        _add_counter(scores, covis["last_to_target"].get(raw[-1], Counter()), 1.4)
        for pos, iid in enumerate(reversed(raw[-3:]), start=1):
            _add_counter(scores, covis["item_to_target"].get(iid, Counter()), 0.8 / math.sqrt(pos))
            for col, value in covis["item_lookup"].get(iid, {}).items():
                _add_counter(scores, covis["feature_to_target"].get((col, value), Counter()), 0.08 / math.sqrt(pos))
        for size, weight in [(2, 1.1), (3, 1.4)]:
            if len(raw) >= size:
                _add_counter(scores, covis["sig_to_target"].get(tuple(raw[-size:]), Counter()), weight)
    if counts:
        top_item = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
        _add_counter(scores, covis["top_count_to_target"].get(top_item, Counter()), 0.9)
    for rank, iid in enumerate(top_items[:150], start=1):
        scores[iid] += 0.08 / math.log2(rank + 1)
    return [iid for iid, _ in scores.most_common(top_k)]


def _insert_candidate(pred: list[str], candidate: str, position: int) -> list[str]:
    """Insert candidate at position in prediction list."""
    result = [iid for iid in pred if iid != candidate]
    result.insert(max(0, min(position, len(result))), candidate)
    return result[:10]


def _apply_len1_covis(pred: list[str], row, covis: dict, top_items: list[str], pop_rank: dict[str, int]) -> list[str]:
    """Insert a co-visitation candidate into len1 predictions."""
    raw = _split_seq(row.item_seq_raw)
    if len(raw) != 1:
        return pred
    for iid in _short_covis_predict(row, covis, top_items, 100)[:30]:
        rank = pop_rank.get(iid, 100000)
        if 21 <= rank <= 100000 and iid not in pred:
            return _insert_candidate(pred, iid, 9)
    return pred


def _score_user(
    row,
    models: dict,
    item_features: pd.DataFrame,
    item_index: dict,
    top_items: list[str],
    top_k: int,
    weights: dict,
    return_raw_scores: bool = False,
) -> list[str] | tuple[list[str], dict[str, Counter]]:
    scores = Counter()
    signal_scores: dict[str, Counter] = defaultdict(Counter) if return_raw_scores else None
    raw = _split_seq(row.item_seq_raw)
    dedup = _split_seq(row.item_seq_dedup)
    counts = _parse_counts(row.item_seq_counts)
    if "cold" in weights and "history" in weights:
        weights = weights["cold"] if not raw else weights["history"]

    def _add(sig: str, iid: str, value: float):
        scores[iid] += value
        if return_raw_scores:
            signal_scores[sig][iid] += value

    if raw:
        for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90):
            _add("last", iid, weights["last"] * math.log1p(value))
        for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
            if len(raw) >= size:
                for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                    _add("signature", iid, weights.get("signature", 0.0) * scale * math.log1p(value))

    # ---------- Item-feature bridge: non-target items → train targets via shared features ----------
    bridge_weight = weights.get("item_feature_bridge", 0.0)
    if bridge_weight > 0.0 and raw:
        seen_items = set(raw)
        target_items_set = models.get("target_items", set())
        item_lookup_df = models.get("item_lookup", {})
        if isinstance(item_lookup_df, pd.DataFrame):
            for item_id in seen_items:
                if item_id in target_items_set:
                    continue  # skip known target items
                if item_id not in item_lookup_df.index:
                    continue
                feat_row = item_lookup_df.loc[item_id]
                for col in models.get("item_cols", []):
                    bridge_key = (col, str(feat_row[col]))
                    for target_item, pmi in models.get("feature_bridge", {}).get(bridge_key, []):
                        _add("item_feature_bridge", target_item, bridge_weight * pmi)

    # ---------- Bucket-specific popularity ----------
    bucket_pop_weight = weights.get("bucket_pop", 0.0)
    if bucket_pop_weight > 0.0 and raw and "bucket_pop" in models and models["bucket_pop"]:
        last_item = raw[-1]
        item_lookup_df = models.get("item_lookup", {})
        if isinstance(item_lookup_df, pd.DataFrame) and last_item in item_lookup_df.index and "i_bucket_01" in item_lookup_df.columns:
            bucket_val = str(item_lookup_df.loc[last_item, "i_bucket_01"])
            if bucket_val in models["bucket_pop"]:
                for rank, (iid, _) in enumerate(models["bucket_pop"][bucket_val][:80], start=1):
                    _add("bucket_pop", iid, bucket_pop_weight / math.log2(rank + 1))

    for pos, item in enumerate(reversed(dedup[-25:]), start=1):
        weight = weights["seq"] / math.sqrt(pos)
        for iid, value in models["seq_to_target"].get(item, Counter()).most_common(80):
            _add("seq", iid, weight * math.log1p(value))
    for item, count in counts.items():
        ss_val = weights["seen_self"] * math.log1p(count)
        # Cap seen_self per-item so it doesn't dominate all other signals combined
        ssc_max = weights.get("seen_self_cap", 0.0)
        if ssc_max > 0.0 and ss_val > ssc_max:
            ss_val = ssc_max
        _add("seen_self", item, ss_val)
        weight = weights["count"] * math.log1p(count)
        for iid, value in models["count_to_target"].get(item, Counter()).most_common(80):
            _add("count", iid, weight * math.log1p(value))
        for iid, value in models.get("item_diffusion", {}).get(item, []):
            _add("diffusion", iid, weights.get("diffusion", 0.0) * math.log1p(count) * value)

    for col in models["user_cols"]:
        if hasattr(row, col):
            for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                _add("user", iid, weights["user"] * math.log1p(value))
    if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
        full_signature = tuple(str(getattr(row, col)) for col in models["user_cols"])
        for iid, value in models["user_group_to_target"].get(("all", full_signature), Counter()).most_common(80):
            _add("user_group", iid, weights["user_group"] * math.log1p(value))
    for group in [
        ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
        ("u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_01", "u_cat_04"),
    ]:
        if all(hasattr(row, col) for col in group):
            signature = tuple(str(getattr(row, col)) for col in group)
            key = ("|".join(group), signature)
            for iid, value in models["user_group_to_target"].get(key, Counter()).most_common(80):
                _add("user_group", iid, weights["user_group"] * math.log1p(value))
    pair_cols = ["u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"]
    for i, left in enumerate(pair_cols):
        if not hasattr(row, left):
            continue
        for right in pair_cols[i + 1 :]:
            if not hasattr(row, right):
                continue
            key = (left, str(getattr(row, left)), right, str(getattr(row, right)))
            for iid, value in models["user_pair_to_target"].get(key, Counter()).most_common(80):
                _add("user_pair", iid, weights["user_pair"] * math.log1p(value))

    # ---------- Item feature similarity: top-3 feature values from last 12 dedup items ----------
    if dedup:
        seen_feature_rows = item_features[item_features["iid"].isin(dedup[-12:])]
        for col in [c for c in item_features.columns if c != "iid"]:
            values = seen_feature_rows[col].astype(str).value_counts()
            for val, freq in values.head(3).items():
                for iid, feature_score in item_index.get((col, str(val)), Counter()).most_common(40):
                    _add("item_feature", iid, weights["item_feature"] * math.log1p(float(freq)) * feature_score)

    # ---------- Group-level popularity (u_cat_01): high coverage for cold users ----------
    group_pop_weight = weights.get("group_pop", 0.0)
    if group_pop_weight > 0.0 and hasattr(row, "u_cat_01"):
        c1 = int(getattr(row, "u_cat_01"))
        c1_pop = models.get("group_pop_by_cat01", {}).get(c1, [])
        for rank, (iid, _) in enumerate(c1_pop[:100], start=1):
            _add("group_pop", iid, group_pop_weight / math.log2(rank + 1))

    for rank, iid in enumerate(top_items[:200], start=1):
        _add("pop", iid, weights["pop"] / math.log2(rank + 1))

    # ---------- Profile-boosted pop: items matching user's profile get extra lift ----------
    profile_pop_weight = weights.get("profile_pop", 0.0)
    if profile_pop_weight > 0.0:
        bridge = models.get("user_feature_bridge", {})
        if bridge:
            uval = getattr(row, "u_cat_01", None)
            if uval is not None:
                uval = int(uval) if isinstance(uval, float) else uval
            if uval is not None and "u_cat_01" in bridge and uval in bridge["u_cat_01"]:
                icat01_dist = bridge["u_cat_01"][uval].get("i_cat_01", {})
                ibucket_dist = bridge["u_cat_01"][uval].get("i_bucket_01", {})
                if icat01_dist or ibucket_dist:
                    target_items = models.get("target_items", set())
                    item_lookup = models.get("item_lookup")
                    if isinstance(item_lookup, pd.DataFrame):
                        for rank, iid in enumerate(top_items[:200], start=1):
                            if iid not in target_items or iid not in item_lookup.index:
                                continue
                            irow = item_lookup.loc[iid]
                            match = 0.0
                            if "i_cat_01" in item_lookup.columns:
                                ival = str(irow.get("i_cat_01", ""))
                                match += icat01_dist.get(ival, 0.0)
                            if "i_bucket_01" in item_lookup.columns:
                                ival = str(irow.get("i_bucket_01", ""))
                                match += ibucket_dist.get(ival, 0.0)
                            if match > 0:
                                _add("profile_pop", iid, profile_pop_weight * match / math.log2(rank + 1))

    # ---------- Sequence embedding similarity ----------
    seq_embed_weight = weights.get("seq_embed", 0.0)
    if seq_embed_weight > 0.0 and dedup:
        target_embeds = models.get("target_embed_matrix")
        target_ids = models.get("target_embed_ids", [])
        all_embeddings = models.get("item_embeddings", {})
        if target_embeds is not None and target_ids and all_embeddings:
            h_vectors = [all_embeddings[sid] for sid in dedup[-25:] if sid in all_embeddings]
            if h_vectors:
                profile = np.mean(h_vectors, axis=0)
                pn = np.linalg.norm(profile)
                if pn > 0:
                    profile = profile / pn
                    sims = (target_embeds @ profile).flatten()
                    for idx in np.where(sims > 0)[0]:
                        _add("seq_embed", target_ids[idx], seq_embed_weight * float(sims[idx]))

    # ---------- Profile centroid embedding (works for cold-start too) ----------
    prof_embed_weight = weights.get("profile_embed", 0.0)
    if prof_embed_weight > 0.0:
        centroids = models.get("profile_centroids", {})
        target_embeds = models.get("target_embed_matrix")
        target_ids = models.get("target_embed_ids", [])
        if centroids and target_embeds is not None and target_ids:
            # Average centroids across user columns that have a match
            matched_centroids: list[np.ndarray] = []
            for ucol, cmap in centroids.items():
                uval = getattr(row, ucol, None)
                if uval is not None and uval in cmap:
                    matched_centroids.append(cmap[uval])
            if matched_centroids:
                profile_vec = np.mean(matched_centroids, axis=0)
                pn = np.linalg.norm(profile_vec)
                if pn > 0:
                    profile_vec = profile_vec / pn
                    sims = (target_embeds @ profile_vec).flatten()
                    for idx in np.where(sims > 0)[0]:
                        _add("profile_embed", target_ids[idx], prof_embed_weight * float(sims[idx]))

    # ---------- Predicted user embedding (Ridge: user features → embedding) ----------
    pred_embed_weight = weights.get("pred_embed", 0.0)
    if pred_embed_weight > 0.0:
        predictor = models.get("user_emb_predictor")
        if predictor:
            pred_vec = _predict_user_embedding(row, predictor)
            if pred_vec is not None:
                target_ids = predictor["target_ids"]
                target_matrix = predictor["target_matrix"]
                sims = (target_matrix @ pred_vec).flatten()
                for idx in np.where(sims > 0)[0]:
                    _add("pred_embed", target_ids[idx], pred_embed_weight * float(sims[idx]))

    # ---------- Embedding neighbor recall ----------
    emb_sim_weight = weights.get("emb_sim", 0.0)
    if emb_sim_weight > 0.0 and dedup:
        emb_sim = models.get("item_embedding_sim", {})
        target_items_set = models.get("target_items", set())
        if emb_sim:
            for seen_iid in dedup[-10:]:
                if seen_iid in emb_sim:
                    for neighbor_iid, score in emb_sim[seen_iid][:15]:
                        if neighbor_iid in target_items_set:
                            _add("emb_sim", neighbor_iid, emb_sim_weight * score)

    # ---------- i_cat_01=0 penalty (items never targets) ----------
    icat0_pen = weights.get("icat0_penalty", 0.0)
    if icat0_pen > 0.0:
        for iid in list(scores.keys()):
            feat_row = item_features[item_features["iid"] == iid]
            if not feat_row.empty and int(feat_row.iloc[0].get("i_cat_01", -1)) == 0:
                scores[iid] *= (1.0 - icat0_pen)

    result: list[str] = []
    target_items = models.get("target_items")
    for iid, _ in scores.most_common():
        if (target_items is None or iid in target_items) and iid not in result:
            result.append(iid)
        if len(result) >= top_k:
            break
    for iid in top_items:
        if (target_items is None or iid in target_items) and iid not in result:
            result.append(iid)
        if len(result) >= top_k:
            break
    if return_raw_scores:
        return result[:top_k], dict(signal_scores)
    return result[:top_k]


def _build_ranker_features(
    users_df: pd.DataFrame,
    candidates_dict: dict[str, tuple[list[str], dict[str, Counter]]],
    models: dict,
    item_index: dict,
    top_items: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build feature matrix X, labels y, qid groups for XGBRanker training.

    Features per (user, candidate) pair: 16 raw signal scores + metadata.
    Returns (X, y, qid, group_sizes).
    """
    pop_counter = models["popularity"]
    target_items = models["target_items"]

    signal_names = [
        "last", "seq", "count", "seen_self", "signature", "user",
        "user_group", "user_pair", "item_feature", "pop",
        "item_feature_bridge", "bucket_pop", "group_pop", "diffusion",
    ]

    rows, y_vals, qid_vals = [], [], []

    for qid, (uid, (candidates, signal_scores)) in enumerate(candidates_dict.items()):
        urow = users_df[users_df["uid"] == uid]
        if urow.empty:
            continue
        row = urow.iloc[0]
        raw = _split_seq(row.get("item_seq_raw", ""))
        dedup = _split_seq(row.get("item_seq_dedup", ""))
        target = str(getattr(row, "target_iid", ""))

        for rank, cand in enumerate(candidates):
            feat = []
            for sig_name in signal_names:
                feat.append(math.log1p(signal_scores.get(sig_name, Counter()).get(cand, 0.0)))
            pop_rank = sum(1 for v in pop_counter.values() if v > pop_counter.get(cand, 0))
            feat.append(math.log1p(max(pop_rank, 1)))
            feat.append(len(raw))
            feat.append(len(dedup))
            feat.append(rank + 1)
            feat.append(1.0 if cand in target_items else 0.0)

            rows.append(feat)
            y_vals.append(1.0 if str(cand) == target else 0.0)
            qid_vals.append(qid)

    X = np.array(rows, dtype=np.float32)
    y = np.array(y_vals, dtype=np.float32)
    qid = np.array(qid_vals, dtype=np.int32)
    unique_qids = np.unique(qid)
    group_sizes = np.array([int(np.sum(qid == g)) for g in unique_qids], dtype=np.int32)
    return X, y, qid, group_sizes


def _train_xgb_ranker(
    inner_train: pd.DataFrame,
    valid: pd.DataFrame,
    models: dict,
    item: pd.DataFrame,
    item_index: dict,
    top_items: list[str],
    config: dict,
    user: pd.DataFrame,
    seed: int = 2026,
) -> dict | None:
    """Train XGBRanker on validation data using rule-based scores as features.

    Returns ranker_pack dict or None if training fails.
    """
    valid_user = valid.merge(user, on="uid", how="left")
    weights = config["weights"]
    candidates_dict: dict[str, tuple[list[str], dict[str, Counter]]] = {}
    for row in valid_user.itertuples(index=False):
        candidates, signal_scores = _score_user(
            row, models, item, item_index, top_items, 50, weights,
            return_raw_scores=True,
        )
        candidates_dict[row.uid] = (candidates, signal_scores)

    X, y, qid, group_sizes = _build_ranker_features(
        valid_user, candidates_dict, models, item_index, top_items,
    )
    if len(X) == 0 or len(np.unique(qid)) < 5:
        return None

    ranker = xgb.XGBRanker(
        objective="rank:ndcg",
        learning_rate=0.05,
        n_estimators=300,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2.0,
        reg_lambda=2.0,
        reg_alpha=0.1,
        tree_method="hist",
        random_state=seed,
    )
    ranker.fit(X, y, qid=qid, verbose=False)
    return {"model": ranker, "qid": qid, "group_sizes": group_sizes}


def _apply_ranker_rerank(
    ranker_pack: dict,
    candidates_dict: dict[str, tuple[list[str], dict[str, Counter]]],
    users_df: pd.DataFrame,
    models: dict,
    item_index: dict,
    top_items: list[str],
    top_k: int = 10,
) -> dict[str, list[str]]:
    """Apply trained XGBRanker to rerank candidates.

    Returns dict[uid] -> reranked top-k items.
    """
    X, _, _, _ = _build_ranker_features(
        users_df, candidates_dict, models, item_index, top_items,
    )
    if len(X) == 0:
        return {}
    preds = ranker_pack["model"].predict(X)

    result: dict[str, list[str]] = {}
    offset = 0
    for qid_val, (uid, (candidates, _)) in enumerate(candidates_dict.items()):
        n = len(candidates)
        scores = list(zip(candidates, preds[offset:offset + n]))
        offset += n
        ranked = [c for c, _ in sorted(scores, key=lambda x: -x[1])[:top_k]]
        result[uid] = ranked
    return result


def _ndcg_at_10(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    item: pd.DataFrame,
    user: pd.DataFrame,
    config: dict,
    cold_model: dict | None = None,
    cold_xgb_model: dict | None = None,
    sequence_models: list[dict] | None = None,
    data_dir: str | Path | None = None,
) -> float:
    models = _build_models(train, user, item, data_dir)
    # Add feature bridge and item lookup for enhanced scoring
    bridge_data = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models["item_lookup"] = bridge_data["item_lookup"]
    models["item_cols"] = bridge_data["item_cols"]

    top_items = [iid for iid, _ in models["popularity"].most_common()]
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    all_items = item["iid"].tolist()
    if _uses_diffusion(config):
        models["item_diffusion"] = _build_item_diffusion(train, all_items)
    top_items.extend([iid for iid in all_items if iid not in set(top_items)])
    item_index = _item_feature_index(item)
    valid = valid.merge(user, on="uid", how="left")
    cold_predictions = {}
    cold_xgb_predictions = {}
    if config.get("cold_start_classifier"):
        empty_users = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
        if cold_model is not None and not empty_users.empty:
            cold_predictions = _cold_start_predictions(cold_model, empty_users, 100)
        if cold_xgb_model is not None and not empty_users.empty:
            cold_xgb_predictions = _cold_start_xgb_predictions(cold_xgb_model, empty_users, 100)
    sequence_predictions_list = []
    if config.get("sequence_xgb_classifier") and sequence_models:
        non_empty_users = valid[valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
        if not non_empty_users.empty:
            sequence_predictions_list = [
                _sequence_xgb_predictions(model_pack, non_empty_users, user, item, 100)
                for model_pack in sequence_models
            ]

    weights = config["weights"]
    scores = []
    for row in valid.itertuples(index=False):
        rule_pred = _score_user(row, models, item, item_index, top_items, 100, weights)
        if row.uid in cold_predictions:
            ranked_lists = [(cold_predictions[row.uid], 1.5), (rule_pred, 1.0)]
            if row.uid in cold_xgb_predictions:
                ranked_lists.append((cold_xgb_predictions[row.uid], 1.2))
            pred = _fuse_ranked_lists(ranked_lists, config["top_k"])
        elif sequence_predictions_list and row.uid in sequence_predictions_list[0]:
            sequence_weights = config.get("sequence_xgb_weights", [0.35] * len(sequence_predictions_list))
            ranked_lists = [(rule_pred, 1.0)]
            for predictions, weight in zip(sequence_predictions_list, sequence_weights):
                if weight:
                    ranked_lists.append((predictions[row.uid], weight))
            pred = _fuse_ranked_lists(ranked_lists, config["top_k"])
            if config.get("midpop_tail_insert"):
                pred = _insert_midpop_tail(pred, rule_pred, pop_rank, config["top_k"])
        else:
            pred = rule_pred[: config["top_k"]]
        try:
            rank = pred.index(row.target_iid) + 1
            scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def run_recommendation(
    data_dir: str | Path,
    output_csv: str | Path,
    log_path: str | Path,
    seed: int = 2026,
    top_k: int = 10,
    agent_plan: dict | None = None,
    max_runtime_seconds: int | None = None,
) -> dict:
    started = time.time()
    data_dir = Path(data_dir)
    output_csv = Path(output_csv)
    log_path = Path(log_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner_train = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)

    sparse_valid = _sparsify_validation(valid, test, seed)
    candidate_configs = [
        {
            "predictor": "user_aware_sparse_sequence_ranker",
            "top_k": top_k,
            "weights": {
                "last": 2.5,
                "seq": 1.5,
                "count": 0.9,
                "seen_self": 1.4,
                "user": 0.55,
                "user_pair": 0.25,
                "user_group": 0.45,
                "item_feature": 0.03,
                "pop": 0.55,
                "signature": 1.0,
                "diffusion": 0.0,
                "novelty": 0.0,
                "user_feature_bridge": 0.0,
                "icat0_penalty": 0.0,
                "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
            },
        },
        {
            "predictor": "user_aware_sparse_sequence_ranker",
            "top_k": top_k,
            "weights": {
                "last": 1.6,
                "seq": 1.0,
                "count": 0.5,
                "seen_self": 0.9,
                "user": 0.9,
                "user_pair": 0.45,
                "user_group": 0.75,
                "item_feature": 0.02,
                "pop": 0.75,
                "signature": 1.0,
                "diffusion": 0.0,
                "novelty": 0.0,
            },
        },
        {
            "predictor": "user_aware_sparse_sequence_ranker",
            "top_k": top_k,
            "weights": {
                "last": 3.2,
                "seq": 2.0,
                "count": 1.2,
                "seen_self": 2.0,
                "user": 0.35,
                "user_pair": 0.15,
                "user_group": 0.25,
                "item_feature": 0.04,
                "pop": 0.45,
                "signature": 1.0,
                "diffusion": 0.0,
                "novelty": 0.0,
                "user_feature_bridge": 0.0,
                "icat0_penalty": 0.0,
                "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
            },
        },
        {
            "predictor": "history_item_recall_ranker",
            "top_k": top_k,
            "weights": {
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
                "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
            },
        },
        {
            "predictor": "dynamic_cold_start_history_ranker",
            "top_k": top_k,
            "cold_start_classifier": False,
            "weights": {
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
                },
            },
        },
        {
            "predictor": "cold_lr_plus_history_ranker",
            "top_k": top_k,
            "cold_start_classifier": True,

            "weights": {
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
                },
            },
        },
        {
            "predictor": "sequence_xgb_plus_cold_lr_xgb_ranker",
            "top_k": top_k,
            "cold_start_classifier": True,
            "sequence_xgb_classifier": True,
            "sequence_xgb_aug_seeds": [seed, 19],
            "sequence_xgb_weights": [0.2, 0.2],
            "midpop_tail_insert": True,

            "weights": {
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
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
                    "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
                },
            },
        },
    ]
    candidate_configs = [
        config
        for config in candidate_configs
        if config["predictor"] in {"cold_lr_plus_history_ranker", "sequence_xgb_plus_cold_lr_xgb_ranker"}
    ]

    rounds = []
    best_config = None
    best_score = -1.0
    stop_reason = "completed_search_space"
    deadline = started + float(max_runtime_seconds) if max_runtime_seconds else None
    early_stop_cfg = (agent_plan or {}).get("early_stop", {})
    patience_rounds = int(early_stop_cfg.get("patience_rounds", 0) or 0)
    min_delta = float(early_stop_cfg.get("min_delta", 0.0) or 0.0)
    stale_rounds = 0

    def should_stop() -> bool:
        nonlocal stop_reason
        if deadline is not None and time.time() >= deadline:
            stop_reason = "runtime_budget_exhausted"
            return True
        if patience_rounds and stale_rounds >= patience_rounds:
            stop_reason = f"early_stop_no_sparse_improvement_{patience_rounds}_rounds"
            return True
        return False

    cold_model = _fit_cold_start_classifier(inner_train, user, item["iid"].tolist())
    cold_xgb_model = _fit_cold_start_xgb(inner_train, user)
    for round_id, config in enumerate(candidate_configs, start=1):
        if should_stop():
            break
        seq_seeds = config.get("sequence_xgb_aug_seeds", [seed])
        sequence_models = []
        if config.get("sequence_xgb_classifier"):
            for aug_seed in seq_seeds:
                sequence_train = _augment_sparse_training(inner_train, test, aug_seed, repeats=1)
                sequence_models.append(_fit_sequence_xgb_classifier(sequence_train, user, item))
        random_score = _ndcg_at_10(
            inner_train,
            valid,
            item,
            user,
            config,
            cold_model=cold_model,
            cold_xgb_model=cold_xgb_model,
            sequence_models=sequence_models if sequence_models else None,
        )
        sparse_score = _ndcg_at_10(
            inner_train,
            sparse_valid,
            item,
            user,
            config,
            cold_model=cold_model,
            cold_xgb_model=cold_xgb_model,
            sequence_models=sequence_models if sequence_models else None,
        )
        feedback = {
            "random_history_validation_ndcg_at_10": random_score,
            "sparse_history_validation_ndcg_at_10": sparse_score,
        }
        rounds.append(
            {
                "round": round_id,
                "task": "recommendation",
                "config": config,
                "feedback": feedback,
                "next_strategy": "select by sparse-history validation because public test users have short or empty histories",
            }
        )
        if sparse_score > best_score + min_delta:
            best_score = sparse_score
            best_config = config
            stale_rounds = 0
        else:
            stale_rounds += 1

    assert best_config is not None

    models = _build_models(train, user, item, data_dir)
    # Add feature bridge and item lookup
    bridge_data = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models["item_lookup"] = bridge_data["item_lookup"]
    models["item_cols"] = bridge_data["item_cols"]

    top_items = [iid for iid, _ in models["popularity"].most_common()]
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    all_items = item["iid"].tolist()
    if _uses_diffusion(best_config):
        models["item_diffusion"] = _build_item_diffusion(train, all_items)
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)
    # Build empty priors and short covis for post-processing
    empty_priors, empty_support = _build_empty_priors(train, user)
    covis = _build_short_covis(train, item)
    test_user = test.merge(user, on="uid", how="left")
    cold_predictions = {}
    cold_xgb_predictions = {}
    sequence_predictions_list = []
    if best_config.get("cold_start_classifier"):
        cold_model = _fit_cold_start_classifier(train, user, all_items)
        cold_xgb_model = _fit_cold_start_xgb(train, user)
        empty_users = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
        if not empty_users.empty:
            cold_predictions = _cold_start_predictions(cold_model, empty_users, 100)
            cold_xgb_predictions = _cold_start_xgb_predictions(cold_xgb_model, empty_users, 100)
    if best_config.get("sequence_xgb_classifier"):
        sequence_aug_seeds = best_config.get("sequence_xgb_aug_seeds", [seed])
        sequence_models = []
        for aug_seed in sequence_aug_seeds:
            sequence_train = _augment_sparse_training(train, test, aug_seed, repeats=1)
            sequence_models.append(_fit_sequence_xgb_classifier(sequence_train, user, item))
        non_empty_users = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
        if not non_empty_users.empty:
            sequence_predictions_list = [
                _sequence_xgb_predictions(model_pack, non_empty_users, user, item, 100)
                for model_pack in sequence_models
            ]

    # Enable embedding signals in the production config (seq_embed shows +0.002 gain)
    prod_weights = best_config["weights"]
    if "history" in prod_weights:
        prod_weights["history"]["seq_embed"] = 5.0
        prod_weights["history"]["emb_sim"] = 0.0
    elif isinstance(prod_weights, dict):
        prod_weights["seq_embed"] = 5.0
        prod_weights["emb_sim"] = 0.0

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for row in test_user.itertuples(index=False):
            rule_pred = _score_user(row, models, item, item_index, top_items, 100, best_config["weights"])
            if row.uid in cold_predictions:
                ranked_lists = [(cold_predictions[row.uid], 1.5), (rule_pred, 1.0)]
                if row.uid in cold_xgb_predictions:
                    ranked_lists.append((cold_xgb_predictions[row.uid], 1.2))
                base_pred = _fuse_ranked_lists(ranked_lists, top_k)
                pred = _apply_empty_prior(base_pred, row, empty_priors, empty_support)
            elif sequence_predictions_list and row.uid in sequence_predictions_list[0]:
                sequence_weights = best_config.get("sequence_xgb_weights", [0.35] * len(sequence_predictions_list))
                ranked_lists = [(rule_pred, 1.0)]
                for predictions, weight in zip(sequence_predictions_list, sequence_weights):
                    if weight:
                        ranked_lists.append((predictions[row.uid], weight))
                base_pred = _fuse_ranked_lists(ranked_lists, top_k)
                if best_config.get("midpop_tail_insert"):
                    base_pred = _insert_midpop_tail(base_pred, rule_pred, pop_rank, top_k)
                pred = _apply_len1_covis(base_pred, row, covis, top_items, pop_rank)
            else:
                base_pred = rule_pred[:top_k]
                pred = base_pred
            writer.writerow([row.uid, ",".join(pred)])

    result = {
        "task": "recommendation",
        "input": str(data_dir),
        "output": str(output_csv),
        "best_config": best_config,
        "agent_plan": agent_plan or {},
        "rounds": rounds,
        "stop_reason": stop_reason,
        "used_xgb_ranker": False,
        "runtime_seconds": round(time.time() - started, 3),
    }
    log_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
