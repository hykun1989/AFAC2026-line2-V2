"""Test key feature engineering ideas that could actually work."""
import sys, math, time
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
inner = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

# Build models
models = _build_models(inner, user)
top_items = [iid for iid, _ in models["popularity"].most_common()]
all_items = item["iid"].tolist()
seen_set = set(top_items)
top_items.extend([iid for iid in all_items if iid not in seen_set])
item_index = _item_feature_index(item)
target_items = models["target_items"]

BASE = {
    "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
    "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
    "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
}

def ndcg(pred, target_iid):
    try:
        return 1.0 / math.log2(pred.index(target_iid) + 2)
    except ValueError:
        return 0.0

def baseline_score():
    scores = []
    for row in sparse_valid.itertuples(index=False):
        pred = _score_user(row, models, item, item_index, top_items, 10, BASE)
        scores.append(ndcg(pred, row.target_iid))
    return np.mean(scores)

print(f"Baseline: {baseline_score():.4f}")

# =====================================================
# METHOD: Normalized P(target|item) for seq_to_target
# Instead of 1/sqrt(pos) * log1p(raw_count), use
# 1/sqrt(pos) * log1p(count) * log(1/target_entropy)
# to down-weight items that predict everything equally
# =====================================================
print("\n--- METHOD 1: Entropy-weighted seq_to_target ---")

# Compute target entropy for each item
item_target_entropy = {}
for iid, counter in models["seq_to_target"].items():
    total = sum(counter.values())
    if total < 2:
        item_target_entropy[iid] = 0.0
        continue
    entropy = 0.0
    for count in counter.values():
        p = count / total
        entropy -= p * math.log2(p) if p > 0 else 0
    # Normalize entropy to [0, 1] for 235 classes -> max is log2(235)=7.88
    max_entropy = math.log2(len(target_items))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 1.0
    # Items with LOW entropy (specific to few targets) get boost
    # Items with HIGH entropy (predict all targets equally) get suppressed
    item_target_entropy[iid] = 1.0 - normalized_entropy

def score_with_entropy(weight):
    scores_list = []
    for row in sparse_valid.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        w = BASE

        s = Counter()
        if raw:
            for iid, value in models["last_to_target"].get(raw[-1], Counter()).most_common(90):
                s[iid] += w["last"] * math.log1p(value)
            for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
                if len(raw) >= size:
                    for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                        s[iid] += w["signature"] * scale * math.log1p(value)

        # Entropy-weighted seq
        for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
            pos_w = w["seq"] / math.sqrt(pos)
            entropy_bonus = item_target_entropy.get(item_id, 0.0)
            adjusted_w = pos_w * (1.0 + weight * entropy_bonus)
            for iid, value in models["seq_to_target"].get(item_id, Counter()).most_common(80):
                s[iid] += adjusted_w * math.log1p(value)

        for item_id, count in counts.items():
            s[item_id] += w["seen_self"] * math.log1p(count)
            cw = w["count"] * math.log1p(count)
            for iid, value in models["count_to_target"].get(item_id, Counter()).most_common(80):
                s[iid] += cw * math.log1p(value)
        for col in models["user_cols"]:
            if hasattr(row, col):
                for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                    s[iid] += w["user"] * math.log1p(value)
        if models["user_cols"] and all(hasattr(row, c) for c in models["user_cols"]):
            sig = tuple(str(getattr(row, c)) for c in models["user_cols"])
            for iid, value in models["user_group_to_target"].get(("all", sig), Counter()).most_common(80):
                s[iid] += w["user_group"] * math.log1p(value)
        for rank, iid in enumerate(top_items[:200], start=1):
            s[iid] += w["pop"] / math.log2(rank + 1)

        result = []
        for iid, _ in s.most_common():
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

for ew in [0.0, 0.2, 0.5, 1.0, 2.0, 5.0]:
    print(f"  entropy_bonus={ew:.1f} -> {score_with_entropy(ew):.4f}")

# =====================================================
# METHOD 2: Add P(target|item) normalization to last_to_target
# Current: log1p(raw_count). Better: log1p(count/total_for_item) * log1p(total_for_item)
# This is PMI-like and boosts items that are SPECIFIC to certain targets
# =====================================================
print("\n--- METHOD 2: PMI-weighted last_to_target ---")

# Compute PMI scores: log(count * N / (item_total * target_total))
total_transitions = sum(c.total() for c in models["last_to_target"].values())
target_total = Counter()
for counter in models["last_to_target"].values():
    for target, count in counter.items():
        target_total[target] += count

item_total_last = Counter()
for iid, counter in models["last_to_target"].items():
    item_total_last[iid] = sum(counter.values())

# Precompute PMI for last_to_target
pmi_last = {}
for iid, counter in models["last_to_target"].items():
    item_t = item_total_last[iid]
    scored = []
    for target, count in counter.items():
        if count < 2:  # skip sparse
            continue
        # PMI = log(count * N / (item_total * target_total))
        expected = (item_t / total_transitions) * (target_total[target] / total_transitions)
        pmi = math.log(count * total_transitions / max(item_t * target_total[target], 1)) if count/total_transitions > expected else 0
        pmi = max(0, pmi)
        scored.append((target, count, pmi))
    if scored:
        scored.sort(key=lambda x: -x[2])
        pmi_last[iid] = scored

def score_with_pmi(pmi_weight, count_weight):
    scores_list = []
    for row in sparse_valid.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        dedup = _split_seq(row.item_seq_dedup)
        counts = _parse_counts(row.item_seq_counts)
        w = BASE
        s = Counter()

        if raw and raw[-1] in pmi_last:
            for target, raw_count, pmi in pmi_last[raw[-1]][:90]:
                # Mix raw count and PMI
                raw_score = w["last"] * math.log1p(raw_count)
                pmi_score = pmi_weight * pmi
                s[target] += raw_score * (1.0 + pmi_weight * pmi / (math.log1p(raw_count) + 0.01))

        # Other signals
        for size, scale in [(3, 1.2), (2, 1.0), (1, 0.6)]:
            if raw and len(raw) >= size:
                for iid, value in models["signature_to_target"].get(tuple(raw[-size:]), Counter()).most_common(50):
                    s[iid] += w["signature"] * scale * math.log1p(value)
        for pos, item_id in enumerate(reversed(dedup[-25:]), start=1):
            pos_w = w["seq"] / math.sqrt(pos)
            for iid, value in models["seq_to_target"].get(item_id, Counter()).most_common(80):
                s[iid] += pos_w * math.log1p(value)
        for item_id, count in counts.items():
            s[item_id] += w["seen_self"] * math.log1p(count)
            cw = w["count"] * math.log1p(count)
            for iid, value in models["count_to_target"].get(item_id, Counter()).most_common(80):
                s[iid] += cw * math.log1p(value)

        for col in models["user_cols"]:
            if hasattr(row, col):
                for iid, value in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(100):
                    s[iid] += w["user"] * math.log1p(value)
        if models["user_cols"] and all(hasattr(row, c) for c in models["user_cols"]):
            sig = tuple(str(getattr(row, c)) for c in models["user_cols"])
            for iid, value in models["user_group_to_target"].get(("all", sig), Counter()).most_common(80):
                s[iid] += w["user_group"] * math.log1p(value)
        for rank, iid in enumerate(top_items[:200], start=1):
            s[iid] += w["pop"] / math.log2(rank + 1)

        result = []
        for iid, _ in s.most_common():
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

for pm in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
    print(f"  pmi_last={pm:.2f} -> {score_with_pmi(pm, 0.7):.4f}")

# =====================================================
# METHOD 3: Simple weight tuning on the current best config
# The current pipeline picks between configs. Let's verify
# what the actual best history weights are.
# =====================================================
print("\n--- METHOD 3: Weight tuning for history users ---")

# Quick grid: last x pop
for last in [1.5, 2.0, 2.5, 3.0]:
    for pop in [0.3, 0.4, 0.55, 0.7, 1.0]:
        w = dict(BASE)
        w["last"] = last
        w["pop"] = pop
        scores = []
        for row in sparse_valid.itertuples(index=False):
            raw = _split_seq(row.item_seq_raw)
            if not raw:
                continue
            pred = _score_user(row, models, item, item_index, top_items, 10, w)
            scores.append(ndcg(pred, row.target_iid))
        print(f"  last={last:.1f} pop={pop:.2f} -> warm={np.mean(scores):.4f}")

print("\nDone!")
