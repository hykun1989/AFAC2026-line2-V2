#!/usr/bin/env python
"""
Comprehensive Exploratory Data Analysis for AFAC2026 Recommendation Dataset.
===============================================================

Analyzes:
    1. Target item distribution
    2. Sequence length / uniqueness / target-in-history patterns
    3. Transition statistics (last_item -> target)
    4. Item feature informativeness
    5. User feature -> target correlations
    6. Cold-start user patterns
    7. Validation strategy considerations

Run:
    python scripts/analyze_recommendation_features.py

All code is self-contained and only requires numpy, pandas, scipy, sklearn.
"""

from __future__ import annotations

import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "A推荐"


# ── Helpers ────────────────────────────────────────────────────────────────────


def _split_seq(value) -> list[str]:
    """Parse a comma-separated item sequence string into a list of item IDs."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_counts(value) -> dict[str, int]:
    """Parse '<iid>:<count>,...' string into dict."""
    items: dict[str, int] = {}
    for token in _split_seq(value):
        if ":" not in token:
            continue
        item, count_str = token.rsplit(":", 1)
        try:
            items[item] = int(count_str)
        except ValueError:
            items[item] = 1
    return items


def print_header(title: str, char: str = "=") -> None:
    """Print a section header."""
    border = char * 72
    print(f"\n{border}")
    print(f"  {title}")
    print(border)


def print_subheader(title: str) -> None:
    print(f"\n  --- {title} ---")


# ══════════════════════════════════════════════════════════════════════════════
#  1.  TARGET ITEM ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_target_items(train: pd.DataFrame) -> None:
    print_header("1. TARGET ITEM DISTRIBUTION")

    counter = Counter(train["target_iid"])
    total = sum(counter.values())
    n_targets = len(counter)
    counts = np.array(sorted(counter.values(), reverse=True))
    items_sorted = counter.most_common()

    print(f"  Total train users:     {total:,}")
    print(f"  Unique target items:   {n_targets}")
    print(f"  Total catalog items:   (see item.csv)")
    print(f"  Target coverage:       {n_targets} / total catalog")

    # --- Basic distribution stats ---
    print_subheader("Basic distribution statistics")
    print(f"  Min users per target:  {counts.min()}")
    print(f"  Max users per target:  {counts.max()}")
    print(f"  Mean users per target: {counts.mean():.1f}")
    print(f"  Median users per target: {int(np.median(counts))}")
    print(f"  Std dev:               {counts.std():.1f}")

    # --- Long-tail analysis ---
    print_subheader("Long-tail / skew analysis")
    top1_pct = counts[0] / total * 100
    top5_pct = counts[:5].sum() / total * 100
    top10_pct = counts[:10].sum() / total * 100
    top50_pct = counts[:50].sum() / total * 100
    print(f"  Top  1 item:  {counts[0]:>6,} users  ({top1_pct:.2f}%)")
    print(f"  Top  5 items: {counts[:5].sum():>6,} users  ({top5_pct:.2f}%)")
    print(f"  Top 10 items: {counts[:10].sum():>6,} users  ({top10_pct:.2f}%)")
    print(f"  Top 50 items: {counts[:50].sum():>6,} users  ({top50_pct:.2f}%)")

    # Items in tail (<= 1% of users)
    tail_threshold = int(total * 0.01)
    tail_items = sum(1 for c in counts if c <= tail_threshold)
    print(f"  Items with <=1% share: {tail_items} / {n_targets} "
          f"({tail_items / n_targets * 100:.1f}%)")

    # --- Coverage of top-N ---
    print_subheader("Top-N cumulative coverage")
    for n in [1, 3, 5, 10, 20, 30, 50, 100, 200]:
        cum = counts[:n].sum() / total * 100
        print(f"  Top {n:>3}: {cum:5.2f}% cumulative coverage")

    # --- Top-20 most popular targets ---
    print_subheader("Top-20 most popular target items")
    print(f"  {'Rank':>4}  {'Item':>8}  {'Users':>7}  {'Share':>7}")
    print(f"  {'-'*4}  {'-'*8}  {'-'*7}  {'-'*7}")
    for rank, (iid, cnt) in enumerate(items_sorted[:20], start=1):
        print(f"  {rank:>4}  {iid:>8}  {cnt:>7,}  {cnt / total * 100:>6.2f}%")

    # --- Bottom-10 least popular ---
    print_subheader("Bottom-10 least popular target items")
    print(f"  {'Item':>8}  {'Users':>7}  {'Share':>7}")
    print(f"  {'-'*8}  {'-'*7}  {'-'*7}")
    for iid, cnt in items_sorted[-10:]:
        print(f"  {iid:>8}  {cnt:>7,}  {cnt / total * 100:>6.3f}%")

    return counter


# ══════════════════════════════════════════════════════════════════════════════
#  2.  SEQUENCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_sequences(train: pd.DataFrame, test: pd.DataFrame,
                      target_items: set | None = None) -> None:
    print_header("2. SEQUENCE ANALYSIS")

    # --- Parse all sequences ---
    train_raw_lens = []
    train_dedup_lens = []
    train_raw_uniques = []
    test_raw_lens = []
    test_dedup_lens = []

    for value in train["item_seq_raw"]:
        seq = _split_seq(value)
        train_raw_lens.append(len(seq))
    for value in train["item_seq_dedup"]:
        seq = _split_seq(value)
        train_dedup_lens.append(len(seq))
    for value in train["item_seq_counts"]:
        train_raw_uniques.append(len(_parse_counts(value)))

    for value in test["item_seq_raw"]:
        seq = _split_seq(value)
        test_raw_lens.append(len(seq))
    for value in test["item_seq_dedup"]:
        seq = _split_seq(value)
        test_dedup_lens.append(len(seq))

    tr_raw = np.array(train_raw_lens)
    tr_dedup = np.array(train_dedup_lens)
    tr_unique = np.array(train_raw_uniques)
    te_raw = np.array(test_raw_lens)
    te_dedup = np.array(test_dedup_lens)

    # --- Raw sequence length ---
    print_subheader("Raw sequence length (TRAIN)")
    print(f"  Mean:   {tr_raw.mean():.1f}")
    print(f"  Median: {int(np.median(tr_raw))}")
    print(f"  Std:    {tr_raw.std():.1f}")
    print(f"  Min:    {tr_raw.min()}")
    print(f"  Max:    {tr_raw.max()}")
    # Percentiles
    for p in [5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  P{p:>2}: {int(np.percentile(tr_raw, p)):>6,}")
    # Distribution buckets
    print(f"  Length 0  (empty):  {(tr_raw == 0).sum():>6,}  "
          f"({(tr_raw == 0).mean() * 100:.2f}%)")
    for lo, hi in [(1, 1), (2, 3), (4, 5), (6, 10), (11, 20), (21, 50),
                   (51, 100), (101, 200), (201, 500), (501, 999_999)]:
        mask = (tr_raw >= lo) & (tr_raw <= hi)
        count = mask.sum()
        if count > 0:
            print(f"  Length {lo:>3}-{hi:<3}:        {count:>6,}  "
                  f"({count / len(tr_raw) * 100:.2f}%)")

    print()
    print_subheader("Raw sequence length (TEST)")
    print(f"  Mean:   {te_raw.mean():.1f}")
    print(f"  Median: {int(np.median(te_raw))}")
    print(f"  Std:    {te_raw.std():.1f}")
    print(f"  Min:    {te_raw.min()}")
    print(f"  Max:    {te_raw.max()}")
    print(f"  Empty (cold-start):  {(te_raw == 0).sum():>6,}  "
          f"({(te_raw == 0).mean() * 100:.2f}%)")
    for p in [5, 10, 25, 50, 75, 90, 95, 99]:
        print(f"  P{p:>2}: {int(np.percentile(te_raw, p)):>6,}")

    # --- Dedup sequence length ---
    print_subheader("Dedup sequence length (TRAIN)")
    print(f"  Mean:   {tr_dedup.mean():.1f}")
    print(f"  Median: {int(np.median(tr_dedup))}")
    print(f"  Max:    {tr_dedup.max()}")

    print()
    print_subheader("Dedup sequence length (TEST)")
    print(f"  Mean:   {te_dedup.mean():.1f}")
    print(f"  Median: {int(np.median(te_dedup))}")
    print(f"  Max:    {te_dedup.max()}")
    print(f"  Empty:  {(te_dedup == 0).sum():>6,}  "
          f"({(te_dedup == 0).mean() * 100:.2f}%)")

    # --- Unique items per sequence (from counts) ---
    print_subheader("Unique items per sequence (from item_seq_counts, TRAIN)")
    print(f"  Mean:   {tr_unique.mean():.1f}")
    print(f"  Median: {int(np.median(tr_unique))}")
    print(f"  Max:    {tr_unique.max()}")

    # --- Target in history analysis (TRAIN) ---
    print_subheader("Target item in history (TRAIN users)")
    target_in_history = 0
    target_is_last = 0
    target_position_in_seq = []
    for row in train.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        target = str(row.target_iid)
        if target in raw:
            target_in_history += 1
            positions = [i for i, item in enumerate(raw) if item == target]
            # Position as fraction of sequence length (0=first, 1=last)
            last_pos = positions[-1]
            target_position_in_seq.append(last_pos / max(len(raw) - 1, 1))
            if raw[-1] == target:
                target_is_last += 1

    n_train = len(train)
    print(f"  Target IN history:    {target_in_history:>6,}  "
          f"({target_in_history / n_train * 100:.2f}%)")
    print(f"  Target AS LAST item:  {target_is_last:>6,}  "
          f"({target_is_last / n_train * 100:.2f}%)")
    if target_position_in_seq:
        pos_arr = np.array(target_position_in_seq)
        print(f"  Target last-occ position (0=first, 1=last):")
        print(f"    Mean:   {pos_arr.mean():.3f}")
        print(f"    Median: {np.median(pos_arr):.3f}")
        print(f"    P25:    {np.percentile(pos_arr, 25):.3f}")
        print(f"    P75:    {np.percentile(pos_arr, 75):.3f}")

    # --- How many history items are target vs non-target items? ---
    if target_items is not None:
        print_subheader("History composition: target vs non-target items (TRAIN)")
        all_history_items = []
        for value in train["item_seq_raw"]:
            all_history_items.extend(_split_seq(value))
        hist_counter = Counter(all_history_items)
        hist_target_items = {iid for iid in hist_counter if iid in target_items}
        hist_non_target = {iid for iid in hist_counter if iid not in target_items}
        n_hist_total = sum(hist_counter.values())
        n_hist_target = sum(hist_counter[iid] for iid in hist_target_items)
        n_hist_non = n_hist_total - n_hist_target
        print(f"  Total history occurrences:  {n_hist_total:,}")
        print(f"  Occurrences of target items: {n_hist_target:,} "
              f"({n_hist_target / n_hist_total * 100:.2f}%)")
        print(f"  Occurrences of non-target:   {n_hist_non:,} "
              f"({n_hist_non / n_hist_total * 100:.2f}%)")
        print(f"  Unique target items seen in history: {len(hist_target_items)} "
              f"/ {len(target_items)}")
        print(f"  Unique non-target items seen in history: {len(hist_non_target)}"
              if hist_non_target else "  No non-target items in history")

    return tr_raw, te_raw


# ══════════════════════════════════════════════════════════════════════════════
#  3.  TRANSITION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_transitions(train: pd.DataFrame) -> None:
    print_header("3. TRANSITION ANALYSIS")

    # Build last_item -> target counter
    last_to_target: dict[str, Counter] = defaultdict(Counter)
    # Also count total occurrences of each last_item
    last_item_total: Counter = Counter()

    for row in train.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        target = row.target_iid
        if raw:
            last = raw[-1]
            last_to_target[last][target] += 1
            last_item_total[last] += 1

    n_total_last = sum(last_item_total.values())
    n_nonempty = sum(1 for row in train.itertuples()
                     if _split_seq(row.item_seq_raw))

    print(f"  Non-empty train users: {n_nonempty:,}")
    print(f"  Total (last-item, target) pairs: {n_total_last:,}")
    print(f"  Unique last items seen: {len(last_item_total):,}")
    print()

    # --- How predictive is the last item? ---
    print_subheader("Last-item predictability")
    # For each last item, what fraction of its occurrences map to the most common target?
    last_item_predictiveness = []
    for last_item, total in last_item_total.most_common():
        top_target, top_count = last_to_target[last_item].most_common(1)[0]
        pct = top_count / total * 100
        last_item_predictiveness.append((last_item, total, top_target, top_count, pct))

    # Overall, what fraction of users have their last_item -> target as the most common transition?
    # I.e., how often is the most-common target for a last-item the true target?
    correct_via_top = 0
    for row in train.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        target = row.target_iid
        if raw:
            last = raw[-1]
            top_target = last_to_target[last].most_common(1)[0][0]
            if top_target == target:
                correct_via_top += 1

    print(f"  Users whose target matches the most-common target for their last item: "
          f"{correct_via_top:,} / {n_nonempty:,} "
          f"({correct_via_top / max(n_nonempty, 1) * 100:.2f}%)")
    print()

    # Top-20 most common last items and their top-3 target transitions
    print_subheader("Top-20 most common last items  ->  top-3 targets")
    print(f"  {'Last Item':>10}  {'Occurrences':>12}  {'Top-3 targets (% share)'}")
    print(f"  {'-'*10}  {'-'*12}  {'-'*40}")
    for last_item, total in last_item_total.most_common(20):
        top3 = last_to_target[last_item].most_common(3)
        targets_str = ", ".join(
            f"{tgt}({cnt / total * 100:.0f}%)" for tgt, cnt in top3
        )
        print(f"  {last_item:>10}  {total:>12,}  {targets_str}")

    # --- Transition entropy analysis ---
    print_subheader("Transition entropy (uncertainty per last item)")
    entropies = []
    for last_item, total in last_item_total.items():
        probs = np.array([c / total for _, c in last_to_target[last_item].items()])
        probs = probs[probs > 0]
        if len(probs) <= 1:
            entropies.append(0.0)
        else:
            entropy = -np.sum(probs * np.log2(probs))
            entropies.append(entropy)
    entropies = np.array(entropies)
    print(f"  Mean entropy per last-item: {entropies.mean():.2f} bits")
    print(f"  Median entropy:             {np.median(entropies):.2f} bits")
    print(f"  Min entropy (most certain): {max(entropies.min(), 0.0):.2f} bits")
    print(f"  Max entropy (most uncertain): {entropies.max():.2f} bits")

    # --- How many last items map to exactly 1 target (deterministic)? ---
    deterministic = sum(1 for li in last_item_total
                        if len(last_to_target[li]) == 1)
    print(f"  Last items with only 1 possible target: {deterministic} "
          f"({deterministic / max(len(last_item_total), 1) * 100:.1f}%)")

    # --- For each of the 235 target items, top-3 preceding items ---
    print_subheader("For each target item: top-3 most common preceding (last) items")
    target_to_preceding: dict[str, Counter] = defaultdict(Counter)
    for last_item, target_counter in last_to_target.items():
        for target, count in target_counter.items():
            target_to_preceding[target][last_item] += count

    print(f"  {'Target':>8}  {'Users':>7}  {'Top-3 preceding last-items (share)'}")
    print(f"  {'-'*8}  {'-'*7}  {'-'*45}")

    # Sort by total users per target
    target_total = Counter(train["target_iid"])
    for target, total in target_total.most_common(30):
        top3 = target_to_preceding[target].most_common(3)
        if top3:
            items_str = ", ".join(
                f"{item}({cnt / total * 100:.0f}%)" for item, cnt in top3
            )
        else:
            items_str = "(no preceding items)"
        print(f"  {target:>8}  {total:>7,}  {items_str}")

    # --- How many users have target in history vs as last item? ---
    print_subheader("Target presence in history summary")
    history_count = 0
    last_count = 0
    for row in train.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        target = str(row.target_iid)
        if raw and target == raw[-1]:
            last_count += 1
        if raw and target in raw:
            history_count += 1

    n_total = len(train)
    print(f"  Target in history:        {history_count:>6,}  "
          f"({history_count / n_total * 100:.2f}%)")
    print(f"  Target is last item:      {last_count:>6,}  "
          f"({last_count / n_total * 100:.2f}%)")
    print(f"  Target NOT in history:    {n_total - history_count:>6,}  "
          f"({(n_total - history_count) / n_total * 100:.2f}%)")

    return last_to_target, last_item_total


# ══════════════════════════════════════════════════════════════════════════════
#  4.  ITEM FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_item_features(train: pd.DataFrame, item: pd.DataFrame) -> None:
    print_header("4. ITEM FEATURE ANALYSIS")

    item_lookup = item.set_index("iid")
    feature_cols = [col for col in item.columns if col != "iid"]
    target_items = set(train["target_iid"].astype(str))

    # Build: for each feature col, for each feature value, what targets does it appear with?
    # We look at items in user histories (not just target items).
    value_to_target: dict[tuple[str, str], Counter] = defaultdict(Counter)
    value_total: dict[tuple[str, str], int] = defaultdict(int)
    feature_value_counts: dict[str, Counter] = defaultdict(Counter)
    target_value_counts: dict[str, Counter] = defaultdict(Counter)

    for row in train.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        target = row.target_iid
        seen_items = set(raw)
        for item_id in seen_items:
            if item_id not in item_lookup.index:
                continue
            feat_row = item_lookup.loc[item_id]
            for col in feature_cols:
                val = str(feat_row[col])
                feature_value_counts[col][val] += 1
                value_to_target[(col, val)][target] += 1
                value_total[(col, val)] += 1
        # Also record target item features
        if target in item_lookup.index:
            feat_row = item_lookup.loc[target]
            for col in feature_cols:
                val = str(feat_row[col])
                target_value_counts[col][val] += 1

    for col in feature_cols:
        print_subheader(f"Item feature: {col}")

        # --- Number of unique values ---
        n_values = len(feature_value_counts[col])
        print(f"  Unique values: {n_values}")

        # --- How many unique TARGET items per feature value ---
        target_items_per_val = {}
        for val in feature_value_counts[col]:
            tgt_set = set(value_to_target[(col, val)].keys())
            target_items_per_val[val] = len(tgt_set)

        if target_items_per_val:
            tgt_per_val_arr = np.array(list(target_items_per_val.values()))
            print(f"  Unique targets per value: "
                  f"mean={tgt_per_val_arr.mean():.1f}, "
                  f"median={int(np.median(tgt_per_val_arr))}, "
                  f"min={tgt_per_val_arr.min()}, max={tgt_per_val_arr.max()}")

        # --- Feature value distribution ---
        print_subheader(f"  Value distribution for {col}")
        total = sum(feature_value_counts[col].values())
        print(f"  {'Value':>10}  {'Occurrences':>12}  {'Share':>8}  "
              f"{'#Targets':>9}  {'Most-common target':>15}")
        print(f"  {'-'*10}  {'-'*12}  {'-'*8}  {'-'*9}  {'-'*15}")
        for val, cnt in feature_value_counts[col].most_common(20):
            tgt_ctr = value_to_target[(col, val)]
            mc_target, mc_count = tgt_ctr.most_common(1)[0]
            n_tgts = len(tgt_ctr)
            print(f"  {val:>10}  {cnt:>12,}  {cnt / total * 100:>7.2f}%  "
                  f"{n_tgts:>9}  {mc_target:>15}")

        if n_values > 20:
            remaining = n_values - 20
            remaining_occurrences = sum(
                c for v, c in feature_value_counts[col].most_common()[20:]
            )
            print(f"  ... and {remaining} more values "
                  f"({remaining_occurrences:,} total occurrences, "
                  f"{remaining_occurrences / total * 100:.1f}%)")

        # --- PMI analysis: feature value -> target item ---
        print_subheader(f"  PMI analysis for {col} (top-15 most predictive (value->target) pairs)")
        # PMI = log( p(target|value) / p(target) )
        target_total = Counter(train["target_iid"])
        total_users = len(train)

        pmi_scores = []
        for (col_, val), target_counter in value_to_target.items():
            if col_ != col:
                continue
            total_fv = value_total[(col, val)]
            for target, count in target_counter.most_common(5):
                p_target_given_val = count / total_fv
                p_target = target_total[target] / total_users
                pmi = math.log2(p_target_given_val / max(p_target, 1e-10)) if p_target > 0 else 0
                pmi_scores.append((pmi, col, val, target, count, total_fv, target_total[target]))

        pmi_scores.sort(key=lambda x: -x[0])
        print(f"  {'PMI':>8}  {'Value':>10}  {'Target':>10}  {'Count':>6}  "
              f"{'P(tgt|val)':>10}  {'P(tgt)':>8}")
        print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*6}  {'-'*10}  {'-'*8}")
        for pmi, _, val, tgt, cnt, fv_total, tgt_total in pmi_scores[:15]:
            p_given = cnt / fv_total
            p_marg = tgt_total / total_users
            print(f"  {pmi:>8.2f}  {val:>10}  {tgt:>10}  {cnt:>6}  "
                  f"{p_given:>10.4f}  {p_marg:>7.3f}")

        # --- How predictive is each feature value? ---
        # Measure: average conditional entropy across values
        print_subheader(f"  Conditional entropy per value (uncertainty about target)")
        weighted_entropy = 0.0
        total_fv = sum(feature_value_counts[col].values())
        for val, cnt in feature_value_counts[col].items():
            tgt_ctr = value_to_target[(col, val)]
            probs = np.array([c / cnt for _, c in tgt_ctr.items()])
            entropy = -np.sum(probs * np.log2(probs))
            weighted_entropy += (cnt / total_fv) * entropy

        # Marginal entropy of target distribution
        target_probs = np.array(list(Counter(train["target_iid"]).values())) / total_users
        marginal_entropy = -np.sum(target_probs * np.log2(target_probs))

        print(f"  Marginal entropy (before seeing feature): {marginal_entropy:.2f} bits")
        print(f"  Weighted conditional entropy (after seeing feature): {weighted_entropy:.2f} bits")
        print(f"  Information gain: {marginal_entropy - weighted_entropy:.2f} bits")
        print(f"  Relative info gain: "
              f"{(marginal_entropy - weighted_entropy) / marginal_entropy * 100:.2f}%")

    # --- Item bucket analysis ---
    print_subheader("Item bucket (i_bucket_01) crossover with target items")
    bucket_targets: dict[str, set] = defaultdict(set)
    for tgt in target_items:
        if tgt in item_lookup.index:
            bkt = str(item_lookup.loc[tgt, "i_bucket_01"])
            bucket_targets[bkt].add(tgt)
    print(f"  {'Bucket':>8}  {'#Targets':>10}  {'All bucket items':>17}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*17}")
    for bkt_val, targets in sorted(bucket_targets.items()):
        all_in_bucket = len(item_lookup[item_lookup["i_bucket_01"].astype(str) == bkt_val])
        print(f"  {bkt_val:>8}  {len(targets):>10}  {all_in_bucket:>17}")


# ══════════════════════════════════════════════════════════════════════════════
#  5.  USER FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_user_features(train: pd.DataFrame, user: pd.DataFrame) -> None:
    print_header("5. USER FEATURE ANALYSIS")

    train_user = train.merge(user, on="uid", how="left")
    user_cols = [col for col in user.columns if col != "uid"]
    target_total = Counter(train["target_iid"])
    total_users = len(train)

    for col in user_cols:
        print_subheader(f"User feature: {col}")

        # --- Unique values ---
        n_values = train_user[col].nunique()
        print(f"  Unique values: {n_values}")

        # --- Distribution ---
        val_counts = train_user[col].value_counts()
        print(f"  Value distribution:")
        print(f"  {'Value':>10}  {'Users':>8}  {'Share':>8}")
        print(f"  {'-'*10}  {'-'*8}  {'-'*8}")
        for val, cnt in val_counts.head(15).items():
            print(f"  {str(val):>10}  {cnt:>8,}  {cnt / total_users * 100:>7.2f}%")
        if n_values > 15:
            other = val_counts.iloc[15:].sum()
            print(f"  {'(other)':>10}  {other:>8,}  {other / total_users * 100:>7.2f}%")

        # --- Feature -> target correlations ---
        print_subheader(f"  {col} -> Target item correlations")
        # For each value, compute:
        #   - # users
        #   - most common target
        #   - how many distinct targets
        #   - entropy of target distribution for this value

        value_target_analysis = []
        for val, group in train_user.groupby(col):
            targets = group["target_iid"]
            target_counter = Counter(targets)
            n_users = len(group)
            mc_target, mc_count = target_counter.most_common(1)[0]
            n_distinct_targets = len(target_counter)
            # Entropy
            probs = np.array([c / n_users for c in target_counter.values()])
            entropy = -np.sum(probs * np.log2(probs))
            # PMI for most-common target
            p_target_given = mc_count / n_users
            p_target_marg = target_total[mc_target] / total_users
            pmi = math.log2(p_target_given / max(p_target_marg, 1e-10)) if p_target_marg > 0 else 0
            value_target_analysis.append(
                (n_users, val, n_distinct_targets, mc_target,
                 mc_count, mc_count / n_users * 100, entropy, pmi)
            )

        # Sort by number of users descending
        value_target_analysis.sort(key=lambda x: -x[0])

        print(f"  {'Users':>7}  {'Value':>8}  {'#Targets':>9}  "
              f"{'Top target':>10}  {'Top%':>6}  {'Entropy':>7}  {'PMI':>7}")
        print(f"  {'-'*7}  {'-'*8}  {'-'*9}  {'-'*10}  {'-'*6}  {'-'*7}  {'-'*7}")
        for n_users, val, n_tgts, mc_tgt, mc_cnt, pct, ent, pmi in value_target_analysis[:15]:
            print(f"  {n_users:>7,}  {str(val):>8}  {n_tgts:>9}  "
                  f"{mc_tgt:>10}  {pct:>5.1f}%  {ent:>7.2f}  {pmi:>6.2f}")

        # --- Average conditional entropy across all values ---
        weighted_entropy = 0.0
        for val, group in train_user.groupby(col):
            n_users = len(group)
            targets = group["target_iid"]
            probs = np.array([c / n_users for c in Counter(targets).values()])
            entropy = -np.sum(probs * np.log2(probs))
            weighted_entropy += (n_users / total_users) * entropy

        # Marginal entropy
        target_probs = np.array(list(target_total.values())) / total_users
        marginal_entropy = -np.sum(target_probs * np.log2(target_probs))
        print(f"  Marginal entropy: {marginal_entropy:.2f} bits")
        print(f"  Conditional entropy: {weighted_entropy:.2f} bits")
        print(f"  Information gain: {marginal_entropy - weighted_entropy:.2f} bits")
        print(f"  Relative info gain: "
              f"{(marginal_entropy - weighted_entropy) / marginal_entropy * 100:.2f}%")

    # --- Feature interaction analysis ---
    print_subheader("User feature interaction: pairwise information gain")
    pair_results = []
    for i, left in enumerate(user_cols):
        for right in user_cols[i + 1:]:
            # Compute joint conditional entropy: H(target | left, right)
            joint_entropy = 0.0
            for (val_l, val_r), group in train_user.groupby([left, right]):
                n_users = len(group)
                targets = group["target_iid"]
                probs = np.array([c / n_users for c in Counter(targets).values()])
                entropy = -np.sum(probs * np.log2(probs))
                joint_entropy += (n_users / total_users) * entropy

            ig_joint = marginal_entropy - joint_entropy
            pair_results.append((ig_joint, left, right))

    pair_results.sort(key=lambda x: -x[0])
    print(f"  {'IG':>8}  {'Feature 1':>12}  {'Feature 2':>12}")
    print(f"  {'-'*8}  {'-'*12}  {'-'*12}")
    for ig, left, right in pair_results[:15]:
        print(f"  {ig:>8.3f}  {left:>12}  {right:>12}")

    # --- Check specific user feature combinations as used in recommendation.py ---
    print_subheader("Feature combinations used in recommendation.py (IG analysis)")
    combos = [
        ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
        ("u_cat_03", "u_cat_04", "u_cat_05"),
        ("u_cat_01", "u_cat_04"),
    ]
    combo_results = []
    for combo in combos:
        valid_cols = [c for c in combo if c in user_cols]
        if len(valid_cols) < 2:
            continue
        joint_entropy = 0.0
        for vals, group in train_user.groupby(valid_cols):
            n_users = len(group)
            targets = group["target_iid"]
            probs = np.array([c / n_users for c in Counter(targets).values()])
            entropy = -np.sum(probs * np.log2(probs))
            joint_entropy += (n_users / total_users) * entropy
        ig = marginal_entropy - joint_entropy
        combo_results.append((ig, valid_cols))

    combo_results.sort(key=lambda x: -x[0])
    for ig, cols in combo_results:
        print(f"  {cols}: IG = {ig:.3f} bits")

    return train_user


# ══════════════════════════════════════════════════════════════════════════════
#  6.  COLD-START ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_cold_start(train: pd.DataFrame, test: pd.DataFrame,
                       user: pd.DataFrame) -> None:
    print_header("6. COLD-START USER ANALYSIS")

    # Identify cold-start test users (empty history)
    test_cold = test[test["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    test_warm = test[test["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    n_cold = len(test_cold)
    n_warm = len(test_warm)
    print(f"  Test users:            {len(test):,}")
    print(f"  Cold-start (empty):     {n_cold:,}  "
          f"({n_cold / len(test) * 100:.2f}%)")
    print(f"  Warm-start (history):   {n_warm:,}  "
          f"({n_warm / len(test) * 100:.2f}%)")

    # Also check cold-start in train
    train_cold = train[train["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    print(f"  Train users (empty):    {len(train_cold):,}  "
          f"({len(train_cold) / len(train) * 100:.2f}%)")

    # --- Do cold-start train users have different target preferences? ---
    print_subheader("Cold-start vs warm-start target preferences (TRAIN)")
    if len(train_cold) > 0:
        cold_targets = Counter(train_cold["target_iid"])
        warm_uids = set(train["uid"]) - set(train_cold["uid"])
        warm_targets = Counter(train[train["uid"].isin(warm_uids)]["target_iid"])
        cold_total = sum(cold_targets.values())
        warm_total = sum(warm_targets.values())

        print(f"  {'Target':>10}  {'Cold #':>8}  {'Cold %':>8}  "
              f"{'Warm #':>8}  {'Warm %':>8}  {'Ratio':>8}")
        print(f"  {'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")

        all_targets = sorted(set(list(cold_targets.keys()) + list(warm_targets.keys())))
        comparisons = []
        for tgt in all_targets:
            cold_pct = cold_targets[tgt] / cold_total * 100
            warm_pct = warm_targets[tgt] / warm_total * 100
            ratio = cold_pct / max(warm_pct, 0.001)
            comparisons.append((cold_targets[tgt], tgt, cold_pct, warm_pct, ratio))

        comparisons.sort(key=lambda x: -x[0])
        for cnt, tgt, cold_pct, warm_pct, ratio in comparisons[:15]:
            print(f"  {tgt:>10}  {cnt:>8,}  {cold_pct:>7.2f}%  "
                  f"{warm_pct:>7.2f}%  {ratio:>7.2f}x")
    else:
        print("  NOTE: There are NO cold-start users (empty history) in the TRAIN set.")
        print("  All 40,000 train users have at least 1 history item.")
        print("  This means the train set has 0% cold-start rate vs 35% in test.")
        print("  => Cold-start modeling must rely entirely on user features.")

    # --- Cold-start user feature patterns ---
    print_subheader("Cold-start test user feature patterns")
    test_cold_user = test_cold.merge(user, on="uid", how="left")
    user_cols = [col for col in user.columns if col != "uid"]

    for col in user_cols:
        cold_val_counts = test_cold_user[col].value_counts()
        all_val_counts = user[col].value_counts()
        print(f"  {col}: cold users have {cold_val_counts.nunique()} unique values "
              f"(vs {all_val_counts.nunique()} in all users)")

        # Check if specific values are over-represented in cold-start
        cold_ratios = []
        for val in cold_val_counts.index:
            cold_pct = cold_val_counts[val] / len(test_cold_user) * 100
            all_pct = all_val_counts.get(val, 0) / len(user) * 100
            if all_pct > 0:
                ratio = cold_pct / all_pct
                cold_ratios.append((ratio, val, cold_pct, all_pct))

        cold_ratios.sort(key=lambda x: -x[0])
        print(f"    Over-represented values in cold-start:")
        for ratio, val, cold_pct, all_pct in cold_ratios[:5]:
            print(f"      {col}={val}: cold {cold_pct:.2f}% vs all {all_pct:.2f}% "
                  f"(ratio={ratio:.2f}x)")

    # --- Feature-based clustering for cold-start preferences ---
    print_subheader("Clustering cold-start test users by feature combinations")
    if len(user_cols) >= 2:
        # Since no cold-start users in train, we use user features to project
        # the distribution of cold-start test users into known feature groups
        # and show what targets those feature groups prefer in the FULL train set.

        # Merge all data to understand user-feature -> target mappings
        train_user_all = train.merge(user, on="uid", how="left")

        # Use first user feature as the grouping key
        key_col = user_cols[0]
        print(f"  Grouping by {key_col}, target preferences from ALL train users (used as proxy for cold-start):")
        for val, group in test_cold_user.groupby(key_col):
            n_cold = len(group)
            train_group = train_user_all[train_user_all[key_col] == val]
            if len(train_group) < 5:
                continue
            tc = Counter(train_group["target_iid"])
            n_train = len(train_group)
            top3 = tc.most_common(3)
            top3_str = ", ".join(f"{t}({c/n_train*100:.0f}%)" for t, c in top3)
            print(f"    {key_col}={val}: {n_cold} cold-test users, "
                  f"train preference = [{top3_str}]")

        print()
        print(f"  Cold-start test users by {key_col}:")
        for val, group in test_cold_user.groupby(key_col):
            n = len(group)
            pct = n / max(len(test_cold_user), 1) * 100
            print(f"    {key_col}={val}: {n} users ({pct:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
#  7.  VALIDATION STRATEGY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════


def analyze_validation_strategy(train: pd.DataFrame, test: pd.DataFrame,
                                user: pd.DataFrame) -> None:
    print_header("7. VALIDATION STRATEGY ANALYSIS")

    # --- User overlap ---
    train_uids = set(train["uid"])
    test_uids = set(test["uid"])
    overlap = train_uids & test_uids
    print(f"  Train UIDs: {len(train_uids):,}")
    print(f"  Test UIDs:  {len(test_uids):,}")
    print(f"  Overlap:    {len(overlap):,}  "
          f"(expected 0)")

    # Sequence length distributions
    train_lens = np.array([len(_split_seq(v)) for v in train["item_seq_raw"]])
    test_lens = np.array([len(_split_seq(v)) for v in test["item_seq_raw"]])

    print()
    print(f"  {'':>20}  {'TRAIN':>10}  {'TEST':>10}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*10}")
    print(f"  {'% empty':>20}  {np.mean(train_lens == 0) * 100:>9.2f}%  "
          f"{np.mean(test_lens == 0) * 100:>9.2f}%")
    print(f"  {'Mean length':>20}  {train_lens.mean():>10.1f}  {test_lens.mean():>10.1f}")
    print(f"  {'Median length':>20}  {np.median(train_lens):>10.0f}  "
          f"{np.median(test_lens):>10.0f}")
    print(f"  {'P25':>20}  {np.percentile(train_lens, 25):>10.0f}  "
          f"{np.percentile(test_lens, 25):>10.0f}")
    print(f"  {'P75':>20}  {np.percentile(train_lens, 75):>10.0f}  "
          f"{np.percentile(test_lens, 75):>10.0f}")
    print(f"  {'Max':>20}  {train_lens.max():>10,}  {test_lens.max():>10,}")

    # --- Current validation: random split from train ---
    # The current code randomly selects 1200 training users for validation.
    # But test users are 100% non-overlapping with train users.
    # This means the current validation is overly optimistic because:
    #   1. Train and validation share the same item pool
    #   2. The validation set's targets come from the same distribution as train
    #   3. User features might leak info

    print()
    print_subheader("Issue: Random split vs held-out-user split")

    n_users = len(train)
    current_valid_size = 1200

    print(f"  Current validation: random {current_valid_size} users from {n_users:,} train users")
    print(f"  Test scenario:      10,000 completely held-out users (0% overlap with train)")

    # Effect on cold-start: in current validation, cold+non-cold users are mixed.
    # In test, 35% are cold-start. Validation should reflect this proportion.
    train_empty_pct = np.mean(train_lens == 0) * 100
    test_empty_pct = np.mean(test_lens == 0) * 100
    print(f"  Cold-start in train: {train_empty_pct:.2f}%")
    print(f"  Cold-start in test:  {test_empty_pct:.2f}%")

    if test_empty_pct > train_empty_pct * 1.5:
        print(f"  => WARNING: Test has proportionally MORE cold-start users. "
              f"Validation should oversample cold-start users to match.")

    # --- Held-out-user validation ---
    print()
    print_subheader("Held-out-user validation simulation")
    print(f"  Proposed: hold out complete users (not just random rows)")
    print(f"  Steps:")
    print(f"    1. Split users into train_users / held_out_users (e.g., 95/5)")
    print(f"    2. Train models on train_users only")
    print(f"    3. Validate on held_out_users (these users' data is COMPLETELY unseen)")
    print(f"    4. This mimics the real test scenario where user overlap = 0%")
    print()

    # Simulate this split and check how many items are seen/unseen
    rng = np.random.default_rng(42)
    uids = train["uid"].unique()
    held_out_size = max(1200, int(len(uids) * 0.05))
    held_out_uids = set(rng.choice(uids, size=held_out_size, replace=False))
    train_uids_ = set(uids) - held_out_uids

    train_subset = train[train["uid"].isin(train_uids_)]
    held_out = train[train["uid"].isin(held_out_uids)]

    train_targets = set(train_subset["target_iid"].astype(str))
    held_out_targets = set(held_out["target_iid"].astype(str))
    unseen_targets = held_out_targets - train_targets

    # Cold-start in held-out
    held_out_lens = np.array([len(_split_seq(v)) for v in held_out["item_seq_raw"]])
    held_out_cold_pct = np.mean(held_out_lens == 0) * 100

    # Dedup items in held-out history not seen in train
    all_train_history = set()
    for v in train_subset["item_seq_raw"]:
        all_train_history.update(_split_seq(v))
    held_out_history_items = set()
    for v in held_out["item_seq_raw"]:
        held_out_history_items.update(_split_seq(v))
    unseen_history = held_out_history_items - all_train_history

    print(f"  Held-out users:  {held_out_size:,} ({held_out_size / n_users * 100:.1f}%)")
    print(f"  Cold-start in held-out: {held_out_cold_pct:.2f}%")
    print(f"  Unseen targets in held-out: {len(unseen_targets)} / {len(held_out_targets)}")
    print(f"  Unseen history items in held-out: {len(unseen_history)} / "
          f"{len(held_out_history_items)} ({len(unseen_history) / max(len(held_out_history_items), 1) * 100:.1f}%)")

    # --- Recommendation: multi-strategy validation ---
    print()
    print_subheader("Recommended validation approach")
    print(f"  1. RANDOM-HISTORY validation (current sparsify method)")
    print(f"     -> Spoof short sequences to mimic test distribution")
    print(f"     -> Useful for tuning sequence signals and cold-start handling")
    print()
    print(f"  2. HELD-OUT-USER validation")
    print(f"     -> Completely hold out a user set (e.g., 5% of train users)")
    print(f"     -> Prevents user-level feature leakage")
    print(f"     -> Better mimics test condition (0% user overlap)")
    print(f"     -> Critical for user-feature-dependent signals")
    print()
    print(f"  3. CROSS-VALIDATION (the combination)")
    print(f"     -> For held-out users, also apply random-history truncation")
    print(f"     -> This gives the most realistic estimate of test performance")

    return held_out_uids, train_uids_


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    print("=" * 72)
    print("  AFAC2026 RECOMMENDATION DATASET - COMPREHENSIVE EDA")
    print(f"  Data directory: {DATA_DIR}")
    print("=" * 72)

    # ── Load data ──────────────────────────────────────────────────────────
    print("\nLoading data...")
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    item = pd.read_csv(DATA_DIR / "item.csv")
    user = pd.read_csv(DATA_DIR / "user.csv")
    print(f"  Train: {len(train):,} rows x {len(train.columns)} cols")
    print(f"  Test:  {len(test):,} rows x {len(test.columns)} cols")
    print(f"  Items: {len(item):,} rows x {len(item.columns)} cols")
    print(f"  Users: {len(user):,} rows x {len(user.columns)} cols")

    target_items = set(train["target_iid"].astype(str))

    # ── 1. Target item distribution ────────────────────────────────────────
    target_counter = analyze_target_items(train)

    # ── 2. Sequence analysis ───────────────────────────────────────────────
    analyze_sequences(train, test, target_items)

    # ── 3. Transition analysis ─────────────────────────────────────────────
    analyze_transitions(train)

    # ── 4. Item feature analysis ───────────────────────────────────────────
    analyze_item_features(train, item)

    # ── 5. User feature analysis ───────────────────────────────────────────
    analyze_user_features(train, user)

    # ── 6. Cold-start analysis ─────────────────────────────────────────────
    analyze_cold_start(train, test, user)

    # ── 7. Validation strategy ─────────────────────────────────────────────
    analyze_validation_strategy(train, test, user)

    # ── Summary ────────────────────────────────────────────────────────────
    print_header("SUMMARY OF KEY FINDINGS")
    print("""
  After running this EDA, look for these key insights:

  TARGET DISTRIBUTION:
    - Is the target distribution heavily skewed? (long tail)
    - How many targets cover the majority of users?

  SEQUENCE PATTERNS:
    - What fraction of users have their target in history?
    - Is the target often the LAST item in history?
    - How different are train vs test sequence lengths?

  TRANSITIONS:
    - How predictive is the last item for the target?
    - How many "deterministic" transitions exist?
    - Do certain targets consistently follow certain items?

  ITEM FEATURES:
    - Which item feature is most informative (highest information gain)?
    - Are there feature values that strongly predict specific targets?

  USER FEATURES:
    - Which user features provide the most predictive power?
    - Do feature interactions help more than individual features?

  COLD-START:
    - What % of test users are cold-start?
    - Do cold-start users prefer specific targets?
    - Are there user feature patterns associated with cold-start?

  VALIDATION:
    - Does the current random-split validation overestimate performance?
    - Should we switch to held-out-user validation?
""")


if __name__ == "__main__":
    main()
