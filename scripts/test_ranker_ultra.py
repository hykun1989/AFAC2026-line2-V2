"""Ultra-fast LightGBM test using existing rule scores as features."""
import sys, math, time
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from afac2026.recommendation import (
    _build_models, _build_item_feature_bridge, _build_feature_bridge_index,
    _item_feature_index, _score_user, _sparsify_validation, _split_seq, _parse_counts,
)

try:
    import lightgbm as lgb
    HAS_LGB = True
except:
    HAS_LGB = False

train = pd.read_csv("data/A推荐/train.csv")
test = pd.read_csv("data/A推荐/test.csv")
item = pd.read_csv("data/A推荐/item.csv")
user = pd.read_csv("data/A推荐/user.csv")

seed = 2026
rng = np.random.default_rng(seed)
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=1200, replace=False)] = True
inner = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

models = _build_models(inner, user)
top_items = [iid for iid, _ in models["popularity"].most_common()]
top_items.extend([iid for iid in item["iid"].tolist() if iid not in set(top_items)])
item_index = _item_feature_index(item)
target_items = models["target_items"]

BASE = {
    "last": 2.0, "seq": 1.0, "count": 0.7, "seen_self": 16.0,
    "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
    "item_feature": 0.02, "pop": 0.4, "signature": 2.0, "diffusion": 0.0,
}

def ndcg(pred, target):
    try: return 1.0 / math.log2(pred.index(target) + 2)
    except ValueError: return 0.0

t0 = time.time()

# Baseline
rule_scores = []
for row in sparse_valid.itertuples(index=False):
    pred = _score_user(row, models, item, item_index, top_items, 10, BASE)
    rule_scores.append(ndcg(pred, row.target_iid))
print(f"Baseline: {np.mean(rule_scores):.4f} ({time.time()-t0:.1f}s)")

# ===== NEW APPROACH: Score all 235 targets directly per user =====
# For each user, compute rule score for ALL target items, not just top-10
# Then LightGBM learns to re-rank based on multi-signal combination

def compute_all_target_scores(row):
    """Compute per-signal scores for ALL target items."""
    raw = _split_seq(row.item_seq_raw)
    dedup = _split_seq(row.item_seq_dedup)
    counts = _parse_counts(row.item_seq_counts)
    last_item = raw[-1] if raw else None

    # Per-signal scores for all targets
    pop_scores = {}
    last_scores = {}
    seq_scores = {}
    user_scores = {}

    for tgt in target_items:
        pop_scores[tgt] = 0.0
        last_scores[tgt] = 0.0
        seq_scores[tgt] = 0.0
        user_scores[tgt] = 0.0

    # Pop (precompute)
    for rank, iid in enumerate(top_items[:200], 1):
        if iid in target_items:
            pop_scores[iid] = 1.0 / math.log2(rank + 1)

    # Last transition
    if last_item:
        for iid, v in models["last_to_target"].get(last_item, Counter()).most_common(235):
            if iid in target_items:
                last_scores[iid] = math.log1p(v)

    # Seq co-occurrence
    for pos, si in enumerate(reversed(dedup[-25:]), 1):
        w = 1.0 / math.sqrt(pos)
        for iid, v in models["seq_to_target"].get(si, Counter()).most_common(235):
            if iid in target_items:
                seq_scores[iid] += w * math.log1p(v)

    # User
    for col in models.get("user_cols", []):
        if hasattr(row, col):
            for iid, v in models["user_to_target"].get((col, str(getattr(row, col))), Counter()).most_common(235):
                if iid in target_items:
                    user_scores[iid] += math.log1p(v)

    return pop_scores, last_scores, seq_scores, user_scores, raw, counts

# Build training data from inner train users
print("Building training data...")
t1 = time.time()
X_train, y_train = [], []
X_valid, y_valid = [], []

target_list = sorted(target_items)
target_pos = {t: i for i, t in enumerate(target_list)}

# Sample a subset of inner users for speed (10000 instead of 39200)
sample_inner = inner.sample(n=10000, random_state=seed, replace=False)

for row in sample_inner.itertuples(index=False):
    pop_s, last_s, seq_s, user_s, raw, counts = compute_all_target_scores(row)
    target = str(row.target_iid)
    for tgt in target_list:
        X_train.append([pop_s.get(tgt, 0), last_s.get(tgt, 0), seq_s.get(tgt, 0), user_s.get(tgt, 0), len(raw)])
        y_train.append(1 if tgt == target else 0)

for row in sparse_valid.itertuples(index=False):
    pop_s, last_s, seq_s, user_s, raw, counts = compute_all_target_scores(row)
    target = str(row.target_iid)
    for tgt in target_list:
        X_valid.append([pop_s.get(tgt, 0), last_s.get(tgt, 0), seq_s.get(tgt, 0), user_s.get(tgt, 0), len(raw)])
        y_valid.append(1 if tgt == target else 0)

X_tr = np.array(X_train, dtype=np.float32)
X_va = np.array(X_valid, dtype=np.float32)
y_tr = np.array(y_train, dtype=np.int32)
y_va = np.array(y_valid, dtype=np.int32)

print(f"  Train: {X_tr.shape}, Valid: {X_va.shape} ({time.time()-t1:.1f}s)")

if HAS_LGB:
    print("Training LightGBM...")
    # Binary classification (target or not)
    params = {
        "objective": "binary", "metric": "ndcg", "ndcg_eval_at": [10],
        "num_leaves": 31, "learning_rate": 0.1, "min_data_in_leaf": 10,
        "num_threads": 4, "verbosity": -1,
    }

    # Group by user
    tr_group = [len(target_list)] * (len(sample_inner))
    va_group = [len(target_list)] * len(sparse_valid)

    tr_data = lgb.Dataset(X_tr, label=y_tr, group=tr_group)
    va_data = lgb.Dataset(X_va, label=y_va, group=va_group, reference=tr_data)

    model = lgb.train(params, tr_data, valid_sets=[va_data],
                      num_boost_round=200, callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)])

    # Predict
    preds = model.predict(X_va)
    n_targets = len(target_list)
    lgb_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        offset = i * n_targets
        scores = list(zip(target_list, preds[offset:offset+n_targets]))
        top = [t for t, _ in sorted(scores, key=lambda x: -x[1])[:10]]
        lgb_scores.append(ndcg(top, row.target_iid))

    lgb_mean = float(np.mean(lgb_scores))
    print(f"\nLightGBM binclass: {lgb_mean:.4f} ({time.time()-t0:.1f}s)")

    # Fusion with rule
    from afac2026.recommendation import _fuse_ranked_lists
    print("\nFusion:")
    for rw in [0.5, 0.7, 1.0, 1.3]:
        fs = []
        for i, row in enumerate(sparse_valid.itertuples(index=False)):
            rp = _score_user(row, models, item, item_index, top_items, 50, BASE)
            offset = i * n_targets
            scores = list(zip(target_list, preds[offset:offset+n_targets]))
            lp = [t for t, _ in sorted(scores, key=lambda x: -x[1])[:10]]
            fs.append(ndcg(_fuse_ranked_lists([(rp, rw), (lp, 1.0)], 10), row.target_iid))
        print(f"  rule_w={rw:.1f} + lgb=1.0 => {np.mean(fs):.4f}")

    # Feature importance
    print("\nFeature importance:")
    for name, imp in zip(["pop", "last", "seq", "user", "hist_len"], model.feature_importance()):
        print(f"  {name}: {imp}")

print(f"\nTotal: {time.time()-t0:.1f}s")
