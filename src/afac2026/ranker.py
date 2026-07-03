"""LightGBM Ranker for A推荐.

Two-stage: recall candidates -> LightGBM LambdaRank.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from .recommendation import _split_seq, _parse_counts


def recall_candidates(row, models, top_items, n=200):
    """Recall candidates via multiple signals."""
    scores = Counter()
    raw = _split_seq(row.item_seq_raw)
    dedup = _split_seq(row.item_seq_dedup)
    counts = _parse_counts(row.item_seq_counts)
    target_items = models.get("target_items", set())

    if raw:
        last = raw[-1]
        for iid, v in models["last_to_target"].get(last, Counter()).most_common(120):
            scores[iid] += math.log1p(v) * 3

        for pos, item_id in enumerate(reversed(dedup[-25:]), 1):
            w = 1.0 / math.sqrt(pos)
            for iid, v in models["seq_to_target"].get(item_id, Counter()).most_common(100):
                scores[iid] += w * math.log1p(v)

    for rank, iid in enumerate(top_items[:300], 1):
        scores[iid] += 1.0 / math.log2(rank + 1)

    result = []
    for iid, _ in scores.most_common():
        if iid in target_items and iid not in result:
            result.append(iid)
        if len(result) >= n:
            break
    for iid in top_items:
        if iid in target_items and iid not in result:
            result.append(iid)
        if len(result) >= n:
            break
    return result[:n]


def build_features(users_df, candidates_dict, models, item, item_index, top_items):
    """Build (user, candidate) feature matrix for ranking."""
    item_cols = [c for c in item.columns if c != "iid"]
    item_lookup = item.set_index("iid").astype(str).to_dict("index")
    item_freq = models.get("popularity", Counter())
    max_pop = max(item_freq.values()) if item_freq else 1

    rows, fnames, qids, y_vals = [], None, [], []
    target_items = models.get("target_items", set())

    for qid, (uid, cands) in enumerate(candidates_dict.items()):
        urow = users_df[users_df["uid"] == uid]
        if urow.empty:
            continue
        row = urow.iloc[0]
        raw = _split_seq(row.get("item_seq_raw", ""))
        dedup = _split_seq(row.get("item_seq_dedup", ""))
        counts = _parse_counts(row.get("item_seq_counts", ""))
        last_item = raw[-1] if raw else "__none__"
        last_trans = models["last_to_target"].get(last_item, Counter())
        seq_set = set(dedup)

        for cand in cands:
            f = {"hist_len": len(raw), "is_cold": int(not raw), "unique_ratio": len(dedup) / max(len(raw), 1)}

            # popularity
            p = item_freq.get(cand, 0)
            f.update(pop_log=math.log1p(p), pop_rank=min(1000, sum(1 for v in item_freq.values() if v > p)),
                     pop_pct=p / max_pop)

            # last transition
            lt = last_trans.get(cand, 0)
            f.update(last_log=math.log1p(lt), last_is_target=int(last_item in target_items))

            # seq co-occurrence
            sc = 0.0
            for pos, si in enumerate(reversed(dedup[-25:]), 1):
                sc += math.log1p(models["seq_to_target"].get(si, Counter()).get(cand, 0)) / math.sqrt(pos)
            f["seq_cooc"] = sc

            f.update(seen_self=counts.get(cand, 0), in_history=int(cand in seq_set),
                     match_last=int(cand == last_item))

            # item feature sim
            fs = 0.0
            if dedup:
                sfr = item[item["iid"].isin(dedup[-12:])]
                for col in item_cols:
                    for val, freq in sfr[col].astype(str).value_counts().head(3).items():
                        fs += math.log1p(freq) * item_index.get((col, str(val)), Counter()).get(cand, 0)
            f["feat_sim"] = fs

            # user signals
            for col in models.get("user_cols", []):
                if hasattr(row, col):
                    uval = str(getattr(row, col))
                    f[f"u_{col}"] = math.log1p(models["user_to_target"].get((col, uval), Counter()).get(cand, 0))

            # ---------- Embedding features ----------
            embeddings = models.get("item_embeddings", {})
            embed_sim = 0.0
            if embeddings and dedup and cand in embeddings:
                h_vectors = [embeddings[si] for si in dedup[-25:] if si in embeddings]
                if h_vectors:
                    profile = np.mean(h_vectors, axis=0)
                    pn = np.linalg.norm(profile)
                    cn = np.linalg.norm(embeddings[cand])
                    if pn > 0 and cn > 0:
                        embed_sim = float(np.dot(profile, embeddings[cand]) / (pn * cn))
            f["embed_sim"] = embed_sim

            emb_sim = models.get("item_embedding_sim", {})
            emb_neighbor = 0.0
            if emb_sim and dedup:
                for seen_iid in dedup[-10:]:
                    if seen_iid in emb_sim:
                        for nid, _ in emb_sim[seen_iid][:5]:
                            if nid == cand:
                                emb_neighbor = 1.0
                                break
                    if emb_neighbor:
                        break
            f["emb_neighbor"] = emb_neighbor

            if fnames is None:
                fnames = list(f.keys())
            rows.append([f[k] for k in fnames])
            qids.append(qid)
            y_vals.append(1 if str(cand) == str(row.target_iid) else 0)

    X = np.array(rows, dtype=np.float32)
    return X, fnames, np.array(qids, dtype=np.int32), np.array(y_vals, dtype=np.int32)


def train_ranker(train_df, valid_df, models, item, item_index, top_items):
    if not HAS_LGB:
        return None

    # Recall for each user
    train_cands = {}
    for row in train_df.itertuples(index=False):
        train_cands[row.uid] = recall_candidates(row, models, top_items, 200)
    valid_cands = {}
    for row in valid_df.itertuples(index=False):
        valid_cands[row.uid] = recall_candidates(row, models, top_items, 200)

    X_tr, fnames, qid_tr, y_tr = build_features(train_df, train_cands, models, item, item_index, top_items)
    X_va, _, qid_va, y_va = build_features(valid_df, valid_cands, models, item, item_index, top_items)

    # Group sizes
    tr_groups = [sum(1 for q in qid_tr if q == i) for i in range(max(qid_tr) + 1)]
    va_groups = [sum(1 for q in qid_va if q == i) for i in range(max(qid_va) + 1)]

    tr_data = lgb.Dataset(X_tr, label=y_tr, group=tr_groups)
    va_data = lgb.Dataset(X_va, label=y_va, group=va_groups, reference=tr_data)

    params = {
        "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10],
        "boosting_type": "gbdt", "num_leaves": 64, "learning_rate": 0.05,
        "min_data_in_leaf": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 5, "lambda_l1": 0.1, "lambda_l2": 1.0,
        "num_threads": 4, "verbosity": -1,
    }

    model = lgb.train(params, tr_data, valid_sets=[va_data], num_boost_round=500,
                      callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])

    return {"model": model, "feature_names": fnames}


def predict_ranker(ranker_pack, users_df, candidates_dict, models, item, item_index, top_items, top_k=10):
    model = ranker_pack["model"]
    X, _, _, _ = build_features(users_df, candidates_dict, models, item, item_index, top_items)
    preds = model.predict(X)

    result = {}
    offset = 0
    for qid, (uid, cands) in enumerate(candidates_dict.items()):
        scores = list(zip(cands, preds[offset:offset + len(cands)]))
        offset += len(cands)
        top = [c for c, _ in sorted(scores, key=lambda x: -x[1])[:top_k]]
        result[uid] = top
    return result
