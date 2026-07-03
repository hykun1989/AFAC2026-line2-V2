"""Test multiple feature engineering ideas from known competition approaches."""

import sys, time, math, json, itertools
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from afac2026.recommendation import (
    _build_models, _build_item_feature_bridge, _build_feature_bridge_index,
    _item_feature_index, _score_user, _sparsify_validation, _split_seq,
    _build_item_diffusion, _parse_counts,
)

train = pd.read_csv("data/A推荐/train.csv")
test = pd.read_csv("data/A推荐/test.csv")
item = pd.read_csv("data/A推荐/item.csv")
user = pd.read_csv("data/A推荐/user.csv")

seed = 2026
rng = np.random.default_rng(seed)
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=max(1200, int(len(train) * 0.04)), replace=False)] = True
inner_train = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

# Build base models
models = _build_models(inner_train, user, item)
bridge_data = _build_item_feature_bridge(inner_train, item)
models["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
models["item_lookup"] = bridge_data["item_lookup"]
models["item_cols"] = bridge_data["item_cols"]

top_items = [iid for iid, _ in models["popularity"].most_common()]
all_items = item["iid"].tolist()
seen_set = set(top_items)
top_items.extend([iid for iid in all_items if iid not in seen_set])
item_index = _item_feature_index(item)

# Baseline weights (best known config)
BASE = {
    "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
    "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
    "item_feature": 0.02, "pop": 0.4, "signature": 2.0,
    "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
}

def ndcg(pred, target):
    try:
        return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError:
        return 0.0

def score_all(weights, extra_state=None):
    """Score all validation users with given weights."""
    scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user(row, models, item, item_index, top_items, 10, weights)
        scores.append(ndcg(pred, row.target_iid))
    return np.mean(scores)

# =======================================================
# FEATURE 1: Re-weighted item_feature using all values, not top-3
# Idea: from Kaggle RecSys solutions — use ALL feature values with PMI-like weighting
# =======================================================
def _score_user_item_feature_all(
    row, models, item_features, item_index, top_items, top_k, weights,
):
    """Modified scoring that uses ALL feature values with proper frequency weighting."""
    from collections import Counter
    scores = Counter()
    raw = _split_seq(row.item_seq_raw)
    dedup = _split_seq(row.item_seq_dedup)
    counts = _parse_counts(row.item_seq_counts)
    if "cold" in weights and "history" in weights:
        w = weights["cold"] if not raw else weights["history"]
    else:
        w = weights

    if raw:
        for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90):
            scores[iid] += w["last"] * math.log1p(value)
        for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
            if len(raw) >= size:
                for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                    scores[iid] += w.get("signature", 0.0) * scale * math.log1p(value)

    # ---------- Enhanced item_feature: ALL values, not just top-3 ----------
    feat_w = w.get("item_feature", 0.0)
    if feat_w > 0.0 and dedup:
        # Use ALL feature values from last 12 items, weighted by frequency
        seen_feature_rows = item_features[item_features["iid"].isin(dedup[-12:])]
        target_set = models.get("target_items", set())
        for col in [c for c in item_features.columns if c != "iid"]:
            # Get ALL value frequencies, not just top-3
            val_freqs = seen_feature_rows[col].astype(str).value_counts()
            for val, freq in val_freqs.items():
                for target_iid, feat_score in item_index.get((col, str(val)), Counter()).most_common(80):
                    if target_iid in target_set:
                        # PMI-style: freq * feature_score, with log1p smoothing
                        contribution = math.log1p(float(freq)) * math.log1p(feat_score)
                        scores[target_iid] += feat_w * contribution

    # ---------- All original signals ----------
    for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
        weight = w["seq"] / math.sqrt(pos)
        for iid, value in models["seq_to_target"].get(item_id, Counter()).most_common(80):
            scores[iid] += weight * math.log1p(value)
    for item_id, count in counts.items():
        scores[item_id] += w["seen_self"] * math.log1p(count)
        weight = w["count"] * math.log1p(count)
        for iid, value in models["count_to_target"].get(item_id, Counter()).most_common(80):
            scores[iid] += weight * math.log1p(value)
        for iid, value in models.get("item_diffusion", {}).get(item_id, []):
            scores[iid] += w.get("diffusion", 0.0) * math.log1p(count) * value

    for col in models["user_cols"]:
        if hasattr(row, col):
            for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                scores[iid] += w["user"] * math.log1p(value)
    if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
        full_sig = tuple(str(getattr(row, col)) for col in models["user_cols"])
        for iid, value in models["user_group_to_target"].get(("all", full_sig), Counter()).most_common(80):
            scores[iid] += w["user_group"] * math.log1p(value)
    for group in [
        ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
        ("u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_01", "u_cat_04"),
    ]:
        if all(hasattr(row, col) for col in group):
            sig = tuple(str(getattr(row, col)) for col in group)
            for iid, value in models["user_group_to_target"].get(("|".join(group), sig), Counter()).most_common(80):
                scores[iid] += w["user_group"] * math.log1p(value)
    pair_cols = ["u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"]
    for i, left in enumerate(pair_cols):
        if not hasattr(row, left):
            continue
        for right in pair_cols[i+1:]:
            if not hasattr(row, right):
                continue
            key = (left, str(getattr(row, left)), right, str(getattr(row, right)))
            for iid, value in models["user_pair_to_target"].get(key, Counter()).most_common(80):
                scores[iid] += w["user_pair"] * math.log1p(value)

    if raw and "bucket_pop" in models and models["bucket_pop"]:
        last_item = raw[-1]
        feat_row = models.get("item_lookup", {})
        if isinstance(feat_row, pd.DataFrame) and last_item in feat_row.index:
            bucket_val = str(feat_row.loc[last_item, "i_bucket_01"]) if "i_bucket_01" in feat_row.columns else None
            if bucket_val and bucket_val in models["bucket_pop"]:
                bpw = w.get("bucket_pop", 0.0)
                if bpw > 0.0:
                    for rank, (iid, _) in enumerate(models["bucket_pop"][bucket_val][:80], start=1):
                        scores[iid] += bpw / math.log2(rank + 1)

    for rank, iid in enumerate(top_items[:200], start=1):
        scores[iid] += w["pop"] / math.log2(rank + 1)

    result = []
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
    return result[:top_k]


# =======================================================
# FEATURE 2: Target item feature transition
# Idea: from session-based RecSys — if last item has features (A,B,C),
# predict items whose features co-occur with (A,B,C) in training sequences
# =======================================================
def _build_feature_transition(train, item):
    """Build feature-value -> feature-value transition counts.
    E.g., if a seq has items with i_cat_01=2 and the target has i_cat_01=4,
    record: (col, src_val) -> (col, tgt_val) as indicating the transition."""
    item_cols = [c for c in item.columns if c != "iid"]
    item_lookup = item.set_index("iid").astype(str)
    transitions = defaultdict(Counter)

    for row in train.itertuples(index=False):
        target = row.target_iid
        raw = _split_seq(row.item_seq_raw)
        if not raw:
            continue
        # Get target item features
        tgt_row = item_lookup.loc[target] if target in item_lookup.index else None
        if tgt_row is None:
            continue

        for item_id in set(raw):
            src_row = item_lookup.loc[item_id] if item_id in item_lookup.index else None
            if src_row is None:
                continue
            for col in item_cols:
                src_val = str(src_row[col])
                tgt_val = str(tgt_row[col])
                if src_val != tgt_val:
                    transitions[(col, src_val)][(col, tgt_val)] += 1

    # Convert to sorted lists
    result = {}
    for key, counter in transitions.items():
        total = sum(counter.values())
        result[key] = [(tgt_val, count / total, count) for tgt_val, count in counter.most_common(20)]
    return result

def score_with_feature_transition(weights, feature_transitions):
    """Score with feature transition signals."""
    item_cols = [c for c in item.columns if c != "iid"]
    item_lookup = item.set_index("iid").astype(str)
    target_items = set(train["target_iid"].astype(str))

    scores_list = []
    for row in sparse_valid.itertuples(index=False):
        scores = Counter()
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        w = weights["cold"] if not raw else weights["history"] if "cold" in weights and "history" in weights else weights

        # Original signals
        if raw:
            for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90):
                scores[iid] += w["last"] * math.log1p(value)
            for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
                if len(raw) >= size:
                    for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                        scores[iid] += w.get("signature", 0.0) * scale * math.log1p(value)

        # FEATURE TRANSITION: predict target item FEATURES from last item features
        ftw = w.get("item_feature_transition", 0.0)
        if ftw > 0.0 and raw:
            last_item = raw[-1]
            last_row = item_lookup.loc[last_item] if last_item in item_lookup.index else None
            if last_row is not None:
                # For each feature of the last item, predict target feature values
                for col in item_cols:
                    src_val = str(last_row[col])
                    key = (col, src_val)
                    if key in feature_transitions:
                        for tgt_val, prob, count in feature_transitions[key]:
                            # Find all target items with this feature value
                            for iid, _ in item_index.get((col, tgt_val), Counter()).most_common(100):
                                scores[iid] += ftw * prob * math.log1p(count)

        # Feature bridge (original)
        bridge_w = w.get("item_feature_bridge", 0.0)
        if bridge_w > 0.0 and raw:
            for item_id in set(raw):
                if item_id in target_items:
                    continue
                feat_row = item_lookup.loc[item_id] if item_id in item_lookup.index else None
                if feat_row is None:
                    continue
                for col in models.get("item_cols", []):
                    bridge_key = (col, str(feat_row[col]))
                    for tgt, pmi in models.get("feature_bridge", {}).get(bridge_key, []):
                        scores[tgt] += bridge_w * pmi

        # All other signals
        for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
            weight = w["seq"] / math.sqrt(pos)
            for iid, value in models["seq_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += weight * math.log1p(value)
        for item_id, count in counts.items():
            scores[item_id] += w["seen_self"] * math.log1p(count)
            weight = w["count"] * math.log1p(count)
            for iid, value in models["count_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += weight * math.log1p(value)
            for iid, value in models.get("item_diffusion", {}).get(item_id, []):
                scores[iid] += w.get("diffusion", 0.0) * math.log1p(count) * value

        for col in models["user_cols"]:
            if hasattr(row, col):
                for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                    scores[iid] += w["user"] * math.log1p(value)
        if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
            full_sig = tuple(str(getattr(row, col)) for col in models["user_cols"])
            for iid, value in models["user_group_to_target"].get(("all", full_sig), Counter()).most_common(80):
                scores[iid] += w["user_group"] * math.log1p(value)
        for group in [
            ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
            ("u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_01", "u_cat_04"),
        ]:
            if all(hasattr(row, col) for col in group):
                sig = tuple(str(getattr(row, col)) for col in group)
                for iid, value in models["user_group_to_target"].get(("|".join(group), sig), Counter()).most_common(80):
                    scores[iid] += w["user_group"] * math.log1p(value)
        pair_cols = ["u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"]
        for i, left in enumerate(pair_cols):
            if not hasattr(row, left):
                continue
            for right in pair_cols[i+1:]:
                if not hasattr(row, right):
                    continue
                key = (left, str(getattr(row, left)), right, str(getattr(row, right)))
                for iid, value in models["user_pair_to_target"].get(key, Counter()).most_common(80):
                    scores[iid] += w["user_pair"] * math.log1p(value)

        if raw and "bucket_pop" in models and models["bucket_pop"]:
            last_item = raw[-1]
            feat_row = models.get("item_lookup", {})
            if isinstance(feat_row, pd.DataFrame) and last_item in feat_row.index:
                bucket_val = str(feat_row.loc[last_item, "i_bucket_01"]) if "i_bucket_01" in feat_row.columns else None
                if bucket_val and bucket_val in models["bucket_pop"]:
                    bpw = w.get("bucket_pop", 0.0)
                    if bpw > 0.0:
                        for rank, (iid, _) in enumerate(models["bucket_pop"][bucket_val][:80], start=1):
                            scores[iid] += bpw / math.log2(rank + 1)

        for rank, iid in enumerate(top_items[:200], start=1):
            scores[iid] += w["pop"] / math.log2(rank + 1)

        result = []
        for iid, _ in scores.most_common():
            if iid in target_items and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break
        for iid in top_items:
            if iid in target_items and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break

        scores_list.append(ndcg(result, row.target_iid))
    return np.mean(scores_list)


# =======================================================
# FEATURE 3: Item-item co-occurrence weighted by category similarity
# Idea: When a user clicks item A with features (cat1=2, cat2=3),
# boost targets that share similar feature profiles — weighted by
# category-level co-occurrence (not identity co-occurrence)
# =======================================================
def _build_category_co_occurrence(train, item):
    """Build category-value to category-value co-occurrence from training data."""
    item_cols = [c for c in item.columns if c != "iid"]
    item_lookup = item.set_index("iid").astype(str)
    # For each pair of category columns, count co-occurrence of their values among targets
    cooc = defaultdict(Counter)

    for row in train.itertuples(index=False):
        target = row.target_iid
        raw = _split_seq(row.item_seq_raw)
        if not raw:
            continue
        tgt_row = item_lookup.loc[target] if target in item_lookup.index else None
        if tgt_row is None:
            continue
        tgt_features = {col: str(tgt_row[col]) for col in item_cols}

        for seq_item in set(raw):
            seq_row = item_lookup.loc[seq_item] if seq_item in item_lookup.index else None
            if seq_row is None:
                continue
            for col in item_cols:
                src_val = str(seq_row[col])
                for tgt_col in item_cols:
                    tgt_val = tgt_features[tgt_col]
                    cooc[(col, src_val)][(tgt_col, tgt_val)] += 1

    result = {}
    for key, counter in cooc.items():
        total = sum(counter.values())
        result[key] = [(tgt, cnt / total, cnt) for tgt, cnt in counter.most_common(50)]
    return result


def score_with_cat_cooc(weights, cat_cooc):
    """Score with category co-occurrence."""
    item_lookup = item.set_index("iid").astype(str)
    target_items = set(train["target_iid"].astype(str))
    item_cols = [c for c in item.columns if c != "iid"]

    scores_list = []
    for row in sparse_valid.itertuples(index=False):
        scores = Counter()
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        w = weights["cold"] if not raw else weights["history"] if "cold" in weights and "history" in weights else weights

        if raw:
            for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90):
                scores[iid] += w["last"] * math.log1p(value)

        # Category co-occurrence
        ccw = w.get("cat_cooc", 0.0)
        if ccw > 0.0 and raw:
            last_item = raw[-1]
            last_row = item_lookup.loc[last_item] if last_item in item_lookup.index else None
            if last_row is not None:
                for col in item_cols:
                    src_val = str(last_row[col])
                    key = (col, src_val)
                    if key in cat_cooc:
                        for (tgt_col, tgt_val), prob, cnt in cat_cooc[key]:
                            for iid, _ in item_index.get((tgt_col, tgt_val), Counter()).most_common(80):
                                scores[iid] += ccw * prob * math.log1p(cnt)

        # Original signals (shortened)
        for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90) if raw else []:
            scores[iid] += w["last"] * math.log1p(value)
        for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
            if raw and len(raw) >= size:
                for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                    scores[iid] += w.get("signature", 0.0) * scale * math.log1p(value)
        for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
            weight = w["seq"] / math.sqrt(pos)
            for iid, value in models["seq_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += weight * math.log1p(value)
        for item_id, count in counts.items():
            scores[item_id] += w["seen_self"] * math.log1p(count)
            weight = w["count"] * math.log1p(count)
            for iid, value in models["count_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += weight * math.log1p(value)
            for iid, value in models.get("item_diffusion", {}).get(item_id, []):
                scores[iid] += w.get("diffusion", 0.0) * math.log1p(count) * value

        for col in models["user_cols"]:
            if hasattr(row, col):
                for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                    scores[iid] += w["user"] * math.log1p(value)
        if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
            full_sig = tuple(str(getattr(row, col)) for col in models["user_cols"])
            for iid, value in models["user_group_to_target"].get(("all", full_sig), Counter()).most_common(80):
                scores[iid] += w["user_group"] * math.log1p(value)
        for group in [
            ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
            ("u_cat_03", "u_cat_04", "u_cat_05"),
            ("u_cat_01", "u_cat_04"),
        ]:
            if all(hasattr(row, col) for col in group):
                sig = tuple(str(getattr(row, col)) for col in group)
                for iid, value in models["user_group_to_target"].get(("|".join(group), sig), Counter()).most_common(80):
                    scores[iid] += w["user_group"] * math.log1p(value)

        for rank, iid in enumerate(top_items[:200], start=1):
            scores[iid] += w["pop"] / math.log2(rank + 1)

        result = []
        for iid, _ in scores.most_common():
            if iid in target_items and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break
        for iid in top_items:
            if iid in target_items and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break

        scores_list.append(ndcg(result, row.target_iid))
    return np.mean(scores_list)


# =======================================================
# FEATURE 4: Sequence XGBoost feature expansion
# Idea: Add more features to the sequence XGBoost classifier
# - Pairwise user-item category interaction features
# - Last item's bucket as a feature
# - User feature cluster labels
# =======================================================
def _build_user_clusters(user, n_clusters=20):
    """Cluster users by their categorical features to create cluster_id feature."""
    from sklearn.cluster import KMeans
    user_cols = [c for c in user.columns if c != "uid"]

    # One-hot encode
    from sklearn.preprocessing import OneHotEncoder
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x = enc.fit_transform(user[user_cols].astype(str))

    km = KMeans(n_clusters=min(n_clusters, len(user)), random_state=2026, n_init=5)
    clusters = km.fit_predict(x)

    user_cluster = pd.DataFrame({"uid": user["uid"], "user_cluster": clusters.astype(str)})
    return user_cluster


# =======================================================
# FEATURE 5: Diffusion signal (was always set to 0)
# Idea: Many Kaggle solutions use item graph diffusion effectively.
# Try proper weight tuning for diffusion.
# =======================================================
def score_with_diffusion(weights):
    """Score with diffusion enabled."""
    local_models = dict(models)
    local_models["item_diffusion"] = _build_item_diffusion(inner_train, all_items)

    scores_list = []
    for row in sparse_valid.itertuples(index=False):
        scores = Counter()
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        w = weights["cold"] if not raw else weights["history"] if "cold" in weights and "history" in weights else weights

        if raw:
            for iid, value in local_models["last_to_target"].get(raw[-1], Counter()).most_common(90):
                scores[iid] += w["last"] * math.log1p(value)
            for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
                if len(raw) >= size:
                    for iid, value in local_models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                        scores[iid] += w.get("signature", 0.0) * scale * math.log1p(value)

        for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
            weight = w["seq"] / math.sqrt(pos)
            for iid, value in local_models["seq_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += weight * math.log1p(value)
        for item_id, count in counts.items():
            scores[item_id] += w["seen_self"] * math.log1p(count)
            cweight = w["count"] * math.log1p(count)
            for iid, value in local_models["count_to_target"].get(item_id, Counter()).most_common(80):
                scores[iid] += cweight * math.log1p(value)
            # DIFFUSION
            for iid, value in local_models.get("item_diffusion", {}).get(item_id, []):
                scores[iid] += w.get("diffusion", 0.0) * math.log1p(count) * value

        for col in models["user_cols"]:
            if hasattr(row, col):
                for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                    scores[iid] += w["user"] * math.log1p(value)
        if models["user_cols"] and all(hasattr(row, col) for col in models["user_cols"]):
            full_sig = tuple(str(getattr(row, col)) for col in models["user_cols"])
            for iid, value in models["user_group_to_target"].get(("all", full_sig), Counter()).most_common(80):
                scores[iid] += w["user_group"] * math.log1p(value)

        for rank, iid in enumerate(top_items[:200], start=1):
            scores[iid] += w["pop"] / math.log2(rank + 1)

        result = []
        for iid, _ in scores.most_common():
            if iid in models["target_items"] and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break
        for iid in top_items:
            if iid in models["target_items"] and iid not in result:
                result.append(iid)
            if len(result) >= 10:
                break

        scores_list.append(ndcg(result, row.target_iid))
    return np.mean(scores_list)


# =======================================================
# Run all tests
# =======================================================
print(f"Baseline (sparse validation): {score_all(BASE):.4f}")
print()

# --- Test 1: Enhanced item_feature (all values, PMI-weighted) ---
print("--- FEATURE 1: All-value item_feature ---")
for w in [0.02, 0.05, 0.1, 0.2, 0.5]:
    test_w = dict(BASE)
    test_w["item_feature"] = w
    scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user_item_feature_all(row, models, item, item_index, top_items, 10, test_w)
        scores.append(ndcg(pred, row.target_iid))
    print(f"  item_feature_all={w:.2f} -> {np.mean(scores):.4f}")

# --- Test 2: Feature transition ---
print("\n--- FEATURE 2: Item feature transition (Kaggle session-based RecSys) ---")
feature_transitions = _build_feature_transition(inner_train, item)
base_cold = dict(BASE)
w2 = {"cold": dict(base_cold), "history": dict(base_cold)}
for ftw in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
    w2_cp = {"cold": dict(base_cold), "history": dict(base_cold)}
    w2_cp["cold"]["item_feature_transition"] = ftw
    w2_cp["history"]["item_feature_transition"] = ftw
    sc = score_with_feature_transition(w2_cp, feature_transitions)
    print(f"  item_feature_transition={ftw:.2f} -> {sc:.4f}")

# --- Test 3: Category co-occurrence ---
print("\n--- FEATURE 3: Category-level co-occurrence (from LightFM hybrid approach) ---")
cat_cooc = _build_category_co_occurrence(inner_train, item)
for ccw in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
    w3 = {"cold": dict(base_cold), "history": dict(base_cold)}
    w3["cold"]["cat_cooc"] = ccw
    w3["history"]["cat_cooc"] = ccw
    sc = score_with_cat_cooc(w3, cat_cooc)
    print(f"  cat_cooc={ccw:.2f} -> {sc:.4f}")

# --- Test 4: Diffusion signal ---
print("\n--- FEATURE 4: Item diffusion signal (was always 0.0) ---")
for dw in [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]:
    w4 = {"cold": dict(base_cold), "history": dict(base_cold)}
    w4["cold"]["diffusion"] = dw
    w4["history"]["diffusion"] = dw
    sc = score_with_diffusion(w4)
    print(f"  diffusion={dw:.2f} -> {sc:.4f}")

# --- Test 5: Combination of best signals ---
print("\n--- FEATURE 5: Best combination grid search ---")
# First find each signal's best weight separately, then combine
best_ft = 0.0
best_ft_score = score_all(BASE)
for ftw in [0.05, 0.1, 0.2, 0.5]:
    w = {"cold": dict(base_cold), "history": dict(base_cold)}
    w["cold"]["item_feature_transition"] = ftw
    w["history"]["item_feature_transition"] = ftw
    sc = score_with_feature_transition(w, feature_transitions)
    if sc > best_ft_score:
        best_ft_score = sc
        best_ft = ftw

best_cc = 0.0
best_cc_score = score_all(BASE)
for ccw in [0.05, 0.1, 0.2, 0.5]:
    w = {"cold": dict(base_cold), "history": dict(base_cold)}
    w["cold"]["cat_cooc"] = ccw
    w["history"]["cat_cooc"] = ccw
    sc = score_with_cat_cooc(w, cat_cooc)
    if sc > best_cc_score:
        best_cc_score = sc
        best_cc = ccw

print(f"Best individual: ft={best_ft} ({best_ft_score:.4f}), cat_cooc={best_cc} ({best_cc_score:.4f})")
print()

# Combined
if best_ft > 0 or best_cc > 0:
    w_comb = {"cold": dict(base_cold), "history": dict(base_cold)}
    w_comb["cold"]["item_feature_transition"] = best_ft
    w_comb["history"]["item_feature_transition"] = best_ft
    w_comb["cold"]["cat_cooc"] = best_cc
    w_comb["history"]["cat_cooc"] = best_cc
    sc_comb = score_with_feature_transition(w_comb, feature_transitions)
    print(f"Combined (ft={best_ft}, cat_cooc={best_cc}): {sc_comb:.4f}")

print("\nDone!")
