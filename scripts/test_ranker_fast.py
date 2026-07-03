"""Ultra-fast LightGBM Ranker test — precompute and vectorize."""
import sys, math, time
from collections import Counter, defaultdict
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
# Use small validation set for fast prototyping
valid_mask = np.zeros(len(train), dtype=bool)
valid_mask[rng.choice(len(train), size=800, replace=False)] = True
inner = train.loc[~valid_mask].reset_index(drop=True)
valid = train.loc[valid_mask].reset_index(drop=True)
sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

# Build models
models = _build_models(inner, user)
top_items = [iid for iid, _ in models["popularity"].most_common()]
all_items = item["iid"].tolist()
top_items.extend([iid for iid in all_items if iid not in set(top_items)])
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

# Baseline
t0 = time.time()
rule_scores = []
for row in sparse_valid.itertuples(index=False):
    pred = _score_user(row, models, item, item_index, top_items, 10, BASE)
    rule_scores.append(ndcg(pred, row.target_iid))
rule_mean = float(np.mean(rule_scores))
print(f"Baseline rule: {rule_mean:.4f} ({time.time()-t0:.1f}s)")

# ======== FAST RANKER ========
# Instead of recall_candidates per user, use top-200 popular as default candidates
# and add last-item transitions when available
print("\n=== Fast Ranker ===")
t0 = time.time()

# Precompute: for each user, get candidates (top-200 pop + last-transition items)
top200 = top_items[:200]
item_freq = models.get("popularity", Counter())

def get_candidates_fast(row):
    """Get top-200 candidates using popular + last transition."""
    raw = _split_seq(row.item_seq_raw)
    cands = list(top200)  # default candidates
    if raw:
        last = raw[-1]
        last_trans = list(models["last_to_target"].get(last, Counter()).most_common(100))
        # Add transition items not in top200
        extra = [iid for iid, _ in last_trans if iid not in cands][:50]
        cands = extra + cands
        # Keep first 200 unique
        seen = set()
        cands_unique = []
        for c in cands:
            if c not in seen:
                seen.add(c)
                cands_unique.append(c)
                if len(cands_unique) >= 200:
                    break
        cands = cands_unique
    return cands

# Build feature matrix for train users
item_cols = [c for c in item.columns if c != "iid"]
item_lookup = item.set_index("iid").astype(str).to_dict("index")
max_pop = max(item_freq.values()) if item_freq else 1

def build_rank_dataset(users_df, is_train=True):
    """Build efficient (user, candidate) feature matrix."""
    rows, y_vals, qids = [], [], []
    fnames = None

    for qid, urow in enumerate(users_df.itertuples(index=False)):
        uid = urow.uid
        raw = _split_seq(urow.item_seq_raw)
        dedup = _split_seq(urow.item_seq_dedup)
        counts = _parse_counts(urow.item_seq_counts)
        last_item = raw[-1] if raw else "__none__"
        last_trans = models["last_to_target"].get(last_item, Counter())
        seq_set = set(dedup)
        seq_items_last12 = dedup[-12:] if dedup else []

        cands = get_candidates_fast(urow)
        target = str(urow.target_iid) if is_train else None

        for cand in cands:
            f = {"hist_len": len(raw), "cold": 1 if not raw else 0}

            # Popularity
            p = item_freq.get(cand, 0)
            f["pop_log"] = math.log1p(p)
            f["pop_rank"] = sum(1 for v in item_freq.values() if v > p)

            # Last transition
            lt = last_trans.get(cand, 0)
            f["last_log"] = math.log1p(lt)

            # Seq co-occurrence
            sc = 0.0
            for pos, si in enumerate(reversed(dedup[-25:]), 1):
                sc += math.log1p(models["seq_to_target"].get(si, Counter()).get(cand, 0)) / math.sqrt(pos)
            f["seq_cooc"] = sc

            f["seen_self"] = counts.get(cand, 0)
            f["in_hist"] = 1 if cand in seq_set else 0

            # User features
            u_score = 0.0
            for col in models.get("user_cols", []):
                if hasattr(urow, col):
                    u_score += math.log1p(models["user_to_target"].get((col, str(getattr(urow, col))), Counter()).get(cand, 0))
            f["user_score"] = u_score

            if fnames is None:
                fnames = list(f.keys())
            rows.append([f[k] for k in fnames])
            qids.append(qid)
            y_vals.append(1 if is_train and cand == target else 0)

    X = np.array(rows, dtype=np.float32)
    return X, fnames, np.array(qids), np.array(y_vals)

print("Building train features...")
X_tr, fnames, qid_tr, y_tr = build_rank_dataset(inner, is_train=True)
print(f"  Train: {X_tr.shape[0]} samples, {X_tr.shape[1]} features ({time.time()-t0:.1f}s)")

print("Building valid features...")
X_va, _, qid_va, y_va = build_rank_dataset(sparse_valid, is_train=True)

tr_groups = [sum(1 for q in qid_tr if q == i) for i in range(max(qid_tr)+1)]
va_groups = [sum(1 for q in qid_va if q == i) for i in range(max(qid_va)+1)]

print(f"  Valid: {X_va.shape[0]} samples ({time.time()-t0:.1f}s)")

# Train Ranker
if HAS_LGB:
    print("Training LightGBM...")
    tr_data = lgb.Dataset(X_tr, label=y_tr, group=tr_groups)
    va_data = lgb.Dataset(X_va, label=y_va, group=va_groups, reference=tr_data)

    params = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
        "num_leaves": 64, "learning_rate": 0.05, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l1": 0.1, "lambda_l2": 1.0, "num_threads": 4, "verbosity": -1,
    }

    model = lgb.train(params, tr_data, valid_sets=[va_data],
                      num_boost_round=300,
                      callbacks=[lgb.early_stopping(20), lgb.log_evaluation(50)])

    # Predict
    print("\nEvaluating...")
    lgb_preds = model.predict(X_va)

    offset = 0
    lgb_scores = []
    for qid in range(max(qid_va)+1):
        n = va_groups[qid]
        uid = sparse_valid.iloc[qid].uid
        target = sparse_valid.iloc[qid].target_iid
        cands = get_candidates_fast(sparse_valid.iloc[qid])
        scores = list(zip(cands, lgb_preds[offset:offset+n]))
        offset += n
        top = [c for c, _ in sorted(scores, key=lambda x: -x[1])[:10]]
        lgb_scores.append(ndcg(top, target))

    lgb_mean = float(np.mean(lgb_scores))
    print(f"  LightGBM: {lgb_mean:.4f} (delta: {lgb_mean - rule_mean:+.4f})")

    # Fusion
    from afac2026.recommendation import _fuse_ranked_lists
    print("\n=== Fusion ===")
    for rw in [0.5, 0.7, 1.0, 1.3]:
        fs = []
        for row in sparse_valid.itertuples(index=False):
            rp = _score_user(row, models, item, item_index, top_items, 50, BASE)
            # Re-predict for this user
            cands = get_candidates_fast(row)
            X_u, _, _, _ = build_rank_dataset(pd.DataFrame([row]), is_train=False)
            lp_scores = model.predict(X_u)
            lp = [c for c, _ in sorted(zip(cands, lp_scores), key=lambda x: -x[1])[:10]]
            fs.append(ndcg(_fuse_ranked_lists([(rp, rw), (lp, 1.0)], 10), row.target_iid))
        print(f"  rule_w={rw:.1f} + lgb=1.0 => {np.mean(fs):.4f}")

print(f"\nTotal: {time.time()-t0:.1f}s")
