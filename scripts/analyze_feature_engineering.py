"""Analyze real feature engineering opportunities for recommendation."""
import pandas as pd, numpy as np
from collections import Counter, defaultdict

train = pd.read_csv("data/A推荐/train.csv")
test = pd.read_csv("data/A推荐/test.csv")
item = pd.read_csv("data/A推荐/item.csv")
user = pd.read_csv("data/A推荐/user.csv")

train_user = train.merge(user, on="uid", how="left")
item_lookup = item.set_index("iid").astype(str)
user_cols = [c for c in user.columns if c != "uid"]
item_cols = [c for c in item.columns if c != "iid"]
target_set = set(train["target_iid"].astype(str))

# ================================================================
# FEATURE IDEA 1: Item-to-target conditional probability (real signal)
# For ANY item in a user's sequence, we can compute P(target | item)
# This is currently partially done via last_to_target / seq_to_target
# But these use raw counts, not normalized probabilities.
# The normalization matters for items with different frequencies!
# ================================================================
print("=" * 60)
print("FEATURE 1: P(target | item) normalization")
print("=" * 60)

seq_pair_counts = defaultdict(Counter)
item_total_counts = Counter()
for row in train.itertuples(index=False):
    target = row.target_iid
    for seq in [row.item_seq_raw, row.item_seq_dedup, row.item_seq_counts]:
        if pd.isna(seq):
            continue
        for part in str(seq).split(","):
            iid = part.split(":")[0].strip()
            if iid:
                seq_pair_counts[iid][target] += 1
                item_total_counts[iid] += 1

# Current code uses log1p(count) for scoring.
# With normalized probability, rare items with high conditional prob get boosted.
# Test: compute normalized vs raw for a few items
print("Item        | Freq  | Raw top-3 targets                    | Norm(P|item) top-3")
print("-" * 80)
for iid, total in item_total_counts.most_common(15):
    raw_top = seq_pair_counts[iid].most_common(3)
    # Normalized by total
    norm_top = sorted(seq_pair_counts[iid].items(), key=lambda x: -x[1]/total)[:3]
    raw_str = ",".join(f"{t}({c})" for t,c in raw_top)
    norm_str = ",".join(f"{t}({c/total:.2f})" for t,c in norm_top)
    print(f"{iid:>10s} | {total:>4d} | {raw_str:45s} | {norm_str}")

# ================================================================
# FEATURE IDEA 2: User feature -> Target item direct mapping (for cold start)
# Cold-start users don't have item sequences, but they have user features.
# The current cold-start models (LR, XGB) use user features.
# Can we add a rule-based "user feature group -> popular targets per group" signal?
# ================================================================
print("\n" + "=" * 60)
print("FEATURE 2: User feature group -> target popularity (cold start)")
print("=" * 60)

# Per user-group, what are the top target items?
for group_cols in [["u_cat_01"], ["u_cat_01", "u_cat_03"],
                    ["u_cat_01", "u_cat_03", "u_cat_05"]]:
    print(f"\nGroup by {group_cols}:")
    group_counts = defaultdict(Counter)
    for row in train_user.itertuples(index=False):
        sig = tuple(str(getattr(row, c)) for c in group_cols)
        group_counts[sig][row.target_iid] += 1

    # For each group, compute NDCG if we just predict the group's top-10
    # This measures how much signal is in user groups
    cold_users = user[~user["uid"].isin(train["uid"])]
    merged = cold_users.merge(user, on="uid", how="left")
    ndcgs = []
    for row in merged.itertuples(index=False):
        sig = tuple(str(getattr(row, c)) for c in group_cols)
        top10 = [iid for iid, _ in group_counts.get(sig, Counter()).most_common(10)]
        if top10 and hasattr(row, "target_iid"):
            pass  # cold users don't have target
    print(f"  Number of user groups: {len(group_counts)}")
    print(f"  Avg targets per group: {np.mean([len(c) for c in group_counts.values()]):.0f}")

# ================================================================
# FEATURE IDEA 3: Last-item sequence position normalization
# Current code uses sqrt(pos) weighting for seq_to_target.
# What if we use a different decay (log, linear, exp)?
# ================================================================
print("\n" + "=" * 60)
print("FEATURE 3: Sequence position weighting alternatives")
print("=" * 60)

# Build seq_to_target with raw counts
seq_to_target = defaultdict(Counter)
for row in train.itertuples(index=False):
    target = row.target_iid
    dedup = []
    if pd.notna(row.item_seq_dedup):
        dedup = [x.strip() for x in str(row.item_seq_dedup).split(",") if x.strip()]
    for pos, item_id in enumerate(reversed(dedup[-20:]), start=1):
        seq_to_target[item_id][target] += 1

# Compare: sqrt decay vs log decay vs linear decay
print("Position weights:")
print("  pos | sqrt(1/pos) | 1/log2(pos+1) | 1/pos | exp(-pos/5)")
for pos in range(1, 21):
    sq = 1.0 / pos ** 0.5
    lg = 1.0 / np.log2(pos + 1)
    ln = 1.0 / pos
    ex = np.exp(-pos / 5)
    if pos <= 5 or pos in [10, 15, 20]:
        print(f"  {pos:3d} | {sq:.4f}      | {lg:.4f}        | {ln:.4f} | {ex:.4f}")

# ================================================================
# FEATURE IDEA 4: Cold-start user similarity bridge
# Cold users (35% of test) have NO history.
# Find "similar" warm users by user features.
# Then borrow their item transition probabilities.
# ================================================================
print("\n" + "=" * 60)
print("FEATURE 4: Cold user -> similar train user item signals")
print("=" * 60)

# For each cold user, find all train users with exact user feature match
user_feature_sig = {}
for row in user.itertuples(index=False):
    sig = tuple(str(getattr(row, c)) for c in user_cols)
    user_feature_sig[row.uid] = sig

# Build signature -> train users mapping
sig_to_train_uids = defaultdict(set)
for row in train.itertuples(index=False):
    if row.uid in user_feature_sig:
        sig_to_train_uids[user_feature_sig[row.uid]].add(row.uid)

# For each test user, check if there are train users with same sig
test_uids = test["uid"].tolist()
unique_sigs = len(set(sig_to_train_uids.keys()))
cold_users_count = 0
cold_with_match = 0
for uid in test_uids:
    sig = user_feature_sig.get(uid)
    if sig and sig in sig_to_train_uids:
        n_matches = len(sig_to_train_uids[sig])
        if n_matches > 0:
            cold_with_match += 1
    cold_users_count += 1

print(f"Test users: {cold_users_count}")
print(f"Test users with matching train user features: {cold_with_match}")
print(f"Unique user feature signatures: {unique_sigs}")

# ================================================================
# FEATURE IDEA 5: Warm-start cold knowledge transfer
# For users with sequences, the current seq_to_target only looks at
# items in THE SAME sequence. But we can also look at item FEATURE
# similarity to generalize to unseen items.
# Already tried via item_feature bridge. BUT: what if we use
# item co-occurrence vectors as "features" for items?
# An item that co-occurs with target T frequently => it's like T
# ================================================================
print("\n" + "=" * 60)
print("FEATURE 5: Co-occurrence profile similarity")
print("=" * 60)

# Build co-occurrence profile for each item: a vector of P(target | item)
# Then for test items not in target set, find the most similar TARGET item
# by cosine similarity of their co-occurrence profiles.
item_set = set(item["iid"].astype(str))
target_list = sorted(target_set)
target_pos = {t: i for i, t in enumerate(target_list)}

# Build sparse vectors: item -> [P(target_1 | item), ...]
n_targets = len(target_list)
item_profile = {}
for iid, counter in seq_pair_counts.items():
    total = item_total_counts[iid]
    if total < 2:
        continue
    vec = np.zeros(n_targets, dtype=np.float32)
    for target, count in counter.items():
        if target in target_pos:
            vec[target_pos[target]] = count / total
    # Normalize so comparison between items of different freq works
    norm = np.linalg.norm(vec)
    if norm > 0:
        item_profile[iid] = vec / norm

# For target items, their self-profile is dominated by themselves
# Instead, build a profile using "other items in same sequence" -> target
item_profile_non_self = defaultdict(Counter)
for row in train.itertuples(index=False):
    target = row.target_iid
    raw = []
    if pd.notna(row.item_seq_raw):
        raw = [x.strip() for x in str(row.item_seq_raw).split(",") if x.strip()]
    for item_id in set(raw):
        if item_id != target:
            item_profile_non_self[item_id][target] += 1

# Now profile non-target items and find similar targets
test_items_set = set()
for seq in test["item_seq_raw"].dropna():
    for part in str(seq).split(","):
        iid = part.strip()
        if iid:
            test_items_set.add(iid)
test_non_targets = [i for i in test_items_set if i not in target_set]
print(f"Non-target items in test: {len(test_non_targets)}")
print(f"Items with non-self profiles: {len(item_profile_non_self)}")

# For each test non-target, find top-5 most similar targets
# by Jaccard of co-occurring targets
for iid in test_non_targets[:5]:
    if iid in item_profile_non_self:
        my_targets = set(item_profile_non_self[iid].keys())
        # Compute Jaccard with each target item's non-self profile
        similarities = []
        for t in target_list:
            their_targets = set(item_profile_non_self.get(t, {}).keys())
            union = my_targets | their_targets
            if union:
                jaccard = len(my_targets & their_targets) / len(union)
                if jaccard > 0:
                    similarities.append((t, jaccard))
        similarities.sort(key=lambda x: -x[1])
        print(f"  {iid}: {similarities[:5]}")
    else:
        print(f"  {iid}: no co-occurrence data")