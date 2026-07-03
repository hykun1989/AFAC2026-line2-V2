"""Analyze what user-group signals actually help cold-start users with correct str conversion."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from collections import Counter

DATA = Path("data/A推荐")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
item = pd.read_csv(DATA / "item.csv")
user = pd.read_csv(DATA / "user.csv")

user_cols = [c for c in user.columns if c != "uid"]
train_user = train.merge(user, on="uid", how="left")
test_user = test.merge(user, on="uid", how="left")

# For a given group of user_cols, build string-keyed target maps
def build_group_map(group):
    """Return dict: tuple(str values) -> Counter(target_iid)"""
    m = {}
    for vals, grp in train_user.groupby(list(group)):
        if isinstance(vals, tuple):
            sk = tuple(str(v) for v in vals)
        else:
            sk = (str(vals),)
        m[sk] = Counter(grp["target_iid"])
    return m

def group_coverage(m, group, df):
    """Return (covered_count, total, avg_mode_frac) for given dataframe."""
    covered = 0
    best_hit = 0
    for row in df.itertuples(index=False):
        key = tuple(str(getattr(row, c)) for c in group)
        if key in m and m[key]:
            covered += 1
            c = m[key]
            total = sum(c.values())
            best = c.most_common(1)[0][1]
            best_hit += best / total
    avg_frac = best_hit / covered if covered else 0
    return covered, len(df), avg_frac

# Check existing groups in the code
print("=== Existing groups in code (with str-key fix) ===")
existing_groups = [
    ("u_cat_01", "u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_02", "u_cat_03", "u_cat_05", "u_cat_08"),
    ("u_cat_03", "u_cat_04", "u_cat_05"),
    ("u_cat_01", "u_cat_04"),
]
full_sig = tuple(user_cols)
existing_groups.append(full_sig)

for group in existing_groups:
    gm = build_group_map(group)
    cov, total, frac = group_coverage(gm, group, test_user)
    print(f"  {','.join(group)}: coverage={cov/total*100:.1f}%, mode_frac={frac:.3f}")

# Best singe feature
print("\n=== Single feature ===")
for col in user_cols:
    gm = build_group_map([col])
    cov, total, frac = group_coverage(gm, [col], test_user)
    print(f"  {col}: coverage={cov/total*100:.1f}%, mode_frac={frac:.3f}")

# Best dual feature pairs
print("\n=== Best dual pairs ===")
pairs = []
for i, c1 in enumerate(user_cols):
    for c2 in user_cols[i+1:]:
        gm = build_group_map([c1, c2])
        cov, total, frac = group_coverage(gm, [c1, c2], test_user)
        cov_pct = cov / total * 100
        pairs.append((c1, c2, cov_pct, frac, cov_pct * frac))
pairs.sort(key=lambda x: -x[4])
for c1, c2, cov, frac, sc in pairs[:10]:
    print(f"  {c1}+{c2}: coverage={cov:.1f}%, mode_frac={frac:.3f}, score={sc:.1f}")

# Cold-start only
empty_test = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
print(f"\n=== Cold-start users (zero history): {len(empty_test)} ===")
print("--- Best dual pairs for cold-start ---")
cold_pairs = []
for i, c1 in enumerate(user_cols):
    for c2 in user_cols[i+1:]:
        gm = build_group_map([c1, c2])
        cov, total, frac = group_coverage(gm, [c1, c2], empty_test)
        cov_pct = cov / total * 100
        cold_pairs.append((c1, c2, cov_pct, frac, cov_pct * frac))
cold_pairs.sort(key=lambda x: -x[4])
for c1, c2, cov, frac, sc in cold_pairs[:10]:
    print(f"  {c1}+{c2}: coverage={cov:.1f}%, mode_frac={frac:.3f}, score={sc:.1f}")

# How many distinct targets does the best pair (u_cat_01+u_cat_04) give each user?
print("\n--- u_cat_01+u_cat_04 target distribution for cold-start ---")
gm = build_group_map(["u_cat_01", "u_cat_04"])
avg_targets = []
for row in empty_test.itertuples(index=False):
    key = (str(row.u_cat_01), str(row.u_cat_04))
    if key in gm:
        avg_targets.append(len(gm[key]))
print(f"  avg distinct targets per cold user: {np.mean(avg_targets):.1f}" if avg_targets else "  no coverage")
