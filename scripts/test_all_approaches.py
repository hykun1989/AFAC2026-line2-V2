"""
Systematic test of all novel approaches to beat line2 (0.4943).
1. Adaptive fusion weights per user segment
2. BPR pairwise loss for GRU4Rec
3. Node2Vec graph embeddings (replace SVD)
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _build_models, _split_seq, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _sparsify_validation, _augment_sparse_training,
)
from sklearn.preprocessing import OneHotEncoder

MAX_LEN = 50
EMBED_DIM = 64
GRU_UNITS = 64


def build_item_map(item):
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}
    idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, start=1):
        iid_to_idx[iid] = idx
        idx_to_iid[idx] = iid
    return iid_to_idx, idx_to_iid, len(iid_to_idx)


def prepare_sequences(frame, iid_to_idx, max_len=MAX_LEN):
    n = len(frame)
    X = np.zeros((n, max_len), dtype=np.int32)
    for i, row in enumerate(frame.itertuples(index=False)):
        raw = _split_seq(row.item_seq_raw)
        if raw:
            seq = [iid_to_idx.get(iid, 0) for iid in raw[-max_len:]]
            X[i, -len(seq):] = seq
    return X


def build_gru_model(vocab_size, user_feature_dim):
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, mask_zero=True)
    seq_input = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
    seq_emb = item_emb(seq_input)
    bi_gru = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(seq_emb)
    feat_input = keras.Input(shape=(user_feature_dim,), dtype=tf.float32)
    feat_dense = layers.Dense(32, activation="relu")(feat_input)
    combined = layers.Concatenate()([bi_gru, feat_dense])
    x = layers.Dense(64, activation="relu")(combined)
    final_emb = layers.Dense(EMBED_DIM)(x)
    norm_emb = layers.Lambda(lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10))(final_emb)
    scores = tf.matmul(norm_emb, item_emb.embeddings, transpose_b=True)
    return keras.Model(inputs=[seq_input, feat_input], outputs=scores)


def train_gru(X_seq, X_feat, y, vocab_size, user_feature_dim, loss_type="ce", seed=2026):
    """Train GRU with either cross-entropy or BPR pairwise loss."""
    tf.random.set_seed(seed)
    model = build_gru_model(vocab_size, user_feature_dim)

    if loss_type == "ce":
        model.compile(optimizer=keras.optimizers.Adam(0.001),
                      loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, verbose=0)
    elif loss_type == "bpr":
        # BPR: sample negative items and compute pairwise loss
        model.compile(optimizer=keras.optimizers.Adam(0.001), loss=None)

        @tf.function
        def bpr_step(model, seq_batch, feat_batch, pos_batch, neg_batch):
            with tf.GradientTape() as tape:
                logits = model([seq_batch, feat_batch], training=True)
                pos_scores = tf.gather(logits, pos_batch, batch_dims=1)
                neg_scores = tf.gather(logits, neg_batch, batch_dims=1)
                loss = -tf.reduce_mean(tf.math.log_sigmoid(pos_scores - neg_scores))
            grads = tape.gradient(loss, model.trainable_variables)
            model.optimizer.apply_gradients(zip(grads, model.trainable_variables))
            return loss

        n_items = vocab_size - 1  # exclude padding
        rng = np.random.default_rng(seed)
        for epoch in range(20):
            perm = rng.permutation(len(X_seq))
            losses = []
            for i in range(0, len(perm), 256):
                idx = perm[i:i+256]
                b_seq = tf.convert_to_tensor(X_seq[idx])
                b_feat = tf.convert_to_tensor(X_feat[idx])
                b_pos = tf.convert_to_tensor(y[idx])
                # Sample negatives: random items (not equal to pos)
                neg = rng.integers(1, n_items + 1, size=len(idx))
                # Ensure neg != pos
                pos_arr = y[idx]
                for j in range(len(neg)):
                    while neg[j] == pos_arr[j]:
                        neg[j] = rng.integers(1, n_items + 1)
                b_neg = tf.convert_to_tensor(neg)
                loss = bpr_step(model, b_seq, b_feat, b_pos, b_neg)
                losses.append(float(loss))
            # print(f"  BPR epoch {epoch+1}: loss={np.mean(losses):.4f}")

    return model


def compute_ndcg(model, X_seq, X_feat, sv, target_indices, idx_to_iid, rules=True, models_ref=None, item_df=None, item_index=None, top_items=None, hw=None, cold_w=None, gru_w=1.0):
    """Compute NDCG@10 for GRU alone or GRU+rules fusion."""
    logits = model.predict([X_seq, X_feat], verbose=0, batch_size=256)
    scores_list = []
    for i, row in enumerate(sv.itertuples(index=False)):
        gs = {tidx: logits[i][tidx] for tidx in target_indices}
        gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:10]]

        if rules and models_ref:
            w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
            rp = _score_user(row, models_ref, item_df, item_index, top_items, 10, w)
            scores_counter = Counter()
            for rank, iid in enumerate(rp, 1):
                scores_counter[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gp, 1):
                scores_counter[iid] += gru_w / math.log2(rank + 1)
            gp = [iid for iid, _ in scores_counter.most_common(10)]

        try:
            rank = gp.index(row.target_iid) + 1
            scores_list.append(1.0 / math.log2(rank + 1))
        except ValueError:
            scores_list.append(0.0)
    return float(np.mean(scores_list))


def bucket_name(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def compute_ndcg_per_segment(logits, sv, target_indices, idx_to_iid, models_ref=None, item_index=None, top_items=None, hw=None, cold_w=None):
    """Compute NDCG per segment for GRU alone."""
    scores = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for i, row in enumerate(sv.itertuples(index=False)):
        gs = {tidx: logits[i][tidx] for tidx in target_indices}
        gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:10]]
        b = bucket_name(row.item_seq_raw)
        try:
            rank = gp.index(row.target_iid) + 1
            scores[b].append(1.0 / math.log2(rank + 1))
        except ValueError:
            scores[b].append(0.0)
    return {b: float(np.mean(v)) if v else 0.0 for b, v in scores.items()}


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))

    # Validation split
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1200, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")
    print(f"Inner: {len(inner)}, Valid: {len(sparse_valid)}", flush=True)

    # Rule baseline
    models_ref = _build_models(inner, user, item)
    bridge_data = _build_item_feature_bridge(inner, item)
    models_ref["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models_ref["item_lookup"] = bridge_data["item_lookup"]
    models_ref["item_cols"] = bridge_data["item_cols"]
    top_items = [iid for iid, _ in models_ref["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    hw = {"last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 5.5, "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0, "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0, "user_feature_bridge": 0.0}
    cold_w = {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.05, "user_pair": 0.2, "user_group": 5.0, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 1.0, "novelty": 0.0, "profile_pop": 0.0, "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0, "user_feature_bridge": 0.0}

    rule_scores = []
    for row in sparse_valid.itertuples(index=False):
        w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
        pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)
        try:
            rank = pred.index(row.target_iid) + 1
            rule_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            rule_scores.append(0.0)
    rule_ndcg = float(np.mean(rule_scores))
    print(f"Rule baseline:                  {rule_ndcg:.4f}", flush=True)

    # Prepare data
    iid_to_idx, idx_to_iid, vocab_size = build_item_map(item)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    user_feature_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    def encode_user(frame): return ohe.transform(frame[user_cols])

    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq = prepare_sequences(aug_inner, iid_to_idx)
    X_feat = encode_user(aug_inner.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_inner["target_iid"]], dtype=np.int32)

    X_seq_sv = prepare_sequences(sparse_valid, iid_to_idx)
    X_feat_sv = encode_user(sparse_valid)

    results = {}
    line2_target = 0.4943

    # ========== APPROACH 0: Baseline GRU (CE loss) ==========
    print("\n========== [0] Baseline GRU (Cross-Entropy) ==========", flush=True)
    model_ce = train_gru(X_seq, X_feat, y, vocab_size, user_feature_dim, "ce")
    alone_ce = compute_ndcg(model_ce, X_seq_sv, X_feat_sv, sparse_valid, target_indices, idx_to_iid, rules=False)
    logits_ce = model_ce.predict([X_seq_sv, X_feat_sv], verbose=0, batch_size=256)
    seg_ce = compute_ndcg_per_segment(logits_ce, sparse_valid, target_indices, idx_to_iid)

    # Test fusion weights 0.0 to 3.0
    best_ce = 0
    best_gw = 0
    for gw in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]:
        nd = compute_ndcg(model_ce, X_seq_sv, X_feat_sv, sparse_valid, target_indices, idx_to_iid, True, models_ref, item, item_index, top_items, hw, cold_w, gw)
        if nd > best_ce:
            best_ce = nd
            best_gw = gw
    results["Baseline GRU (CE)"] = {"alone": alone_ce, "segments": seg_ce, "best_fusion": best_ce, "best_w": best_gw}
    print(f"  Alone: {alone_ce:.4f}", flush=True)
    print(f"  Segments: empty={seg_ce['empty']:.4f} len1={seg_ce['len1']:.4f} len23={seg_ce['len2_3']:.4f} len4p={seg_ce['len4p']:.4f}", flush=True)
    print(f"  Best fusion (gw={best_gw}): {best_ce:.4f}", flush=True)

    # ========== APPROACH 1: Adaptive fusion per segment ==========
    print("\n========== [1] Adaptive Fusion per Segment ==========", flush=True)
    # Find best weight for each segment independently
    best_seg_weights = {}
    for b in ["empty", "len1", "len2_3", "len4p"]:
        best_nd = 0
        best_w = 0
        for gw in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]:
            # Compute NDCG for this segment only
            nd_list = []
            for i, row in enumerate(sparse_valid.itertuples(index=False)):
                if bucket_name(row.item_seq_raw) != b:
                    continue
                w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
                rp = _score_user(row, models_ref, item, item_index, top_items, 10, w)
                gs = {tidx: logits_ce[i][tidx] for tidx in target_indices}
                gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
                scores_cnt = Counter()
                for rank, iid in enumerate(rp, 1): scores_cnt[iid] += 1.0 / math.log2(rank + 1)
                for rank, iid in enumerate(gp, 1): scores_cnt[iid] += gw / math.log2(rank + 1)
                pred10 = [iid for iid, _ in scores_cnt.most_common(10)]
                try:
                    rank = pred10.index(row.target_iid) + 1
                    nd_list.append(1.0 / math.log2(rank + 1))
                except ValueError:
                    nd_list.append(0.0)
            nd_val = float(np.mean(nd_list)) if nd_list else 0.0
            if nd_val > best_nd:
                best_nd = nd_val
                best_w = gw
        best_seg_weights[b] = {"weight": best_w, "ndcg": best_nd}
        print(f"  {b}: best gw={best_w}, NDCG={best_nd:.4f}", flush=True)

    # Apply adaptive weights
    adapt_nd_list = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        b = bucket_name(row.item_seq_raw)
        gw = best_seg_weights[b]["weight"]
        w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
        rp = _score_user(row, models_ref, item, item_index, top_items, 10, w)
        gs = {tidx: logits_ce[i][tidx] for tidx in target_indices}
        gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
        scores_cnt = Counter()
        for rank, iid in enumerate(rp, 1): scores_cnt[iid] += 1.0 / math.log2(rank + 1)
        for rank, iid in enumerate(gp, 1): scores_cnt[iid] += gw / math.log2(rank + 1)
        pred10 = [iid for iid, _ in scores_cnt.most_common(10)]
        try:
            rank = pred10.index(row.target_iid) + 1
            adapt_nd_list.append(1.0 / math.log2(rank + 1))
        except ValueError:
            adapt_nd_list.append(0.0)
    adapt_ndcg = float(np.mean(adapt_nd_list))
    results["Adaptive Fusion"] = {"best_weights": best_seg_weights, "ndcg": adapt_ndcg}
    print(f"  Adaptive fusion NDCG: {adapt_ndcg:.4f} (delta={adapt_ndcg-rule_ndcg:+.4f})", flush=True)

    # ========== APPROACH 2: BPR Pairwise Loss ==========
    print("\n========== [2] GRU + BPR Pairwise Loss ==========", flush=True)
    # BPR needs: positive items = y (same as CE), negative items = random
    model_bpr = train_gru(X_seq, X_feat, y, vocab_size, user_feature_dim, "bpr", seed=2026)
    alone_bpr = compute_ndcg(model_bpr, X_seq_sv, X_feat_sv, sparse_valid, target_indices, idx_to_iid, rules=False)
    logits_bpr = model_bpr.predict([X_seq_sv, X_feat_sv], verbose=0, batch_size=256)
    seg_bpr = compute_ndcg_per_segment(logits_bpr, sparse_valid, target_indices, idx_to_iid)

    best_bpr = 0
    best_bpr_w = 0
    for gw in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]:
        nd = compute_ndcg(model_bpr, X_seq_sv, X_feat_sv, sparse_valid, target_indices, idx_to_iid, True, models_ref, item, item_index, top_items, hw, cold_w, gw)
        if nd > best_bpr:
            best_bpr = nd
            best_bpr_w = gw
    results["GRU + BPR"] = {"alone": alone_bpr, "segments": seg_bpr, "best_fusion": best_bpr, "best_w": best_bpr_w}
    print(f"  Alone: {alone_bpr:.4f}", flush=True)
    print(f"  Segments: empty={seg_bpr['empty']:.4f} len1={seg_bpr['len1']:.4f} len23={seg_bpr['len2_3']:.4f} len4p={seg_bpr['len4p']:.4f}", flush=True)
    print(f"  Best fusion (gw={best_bpr_w}): {best_bpr:.4f}", flush=True)

    # ========== APPROACH 3: Node2Vec Embeddings (use gensim) ==========
    print("\n========== [3] Node2Vec Graph Embeddings ==========", flush=True)
    try:
        import gensim
        from gensim.models import Word2Vec
        HAS_GENSIM = True
    except ImportError:
        HAS_GENSIM = False
        print("  gensim not available, skipping", flush=True)

    if HAS_GENSIM:
        # Build item co-occurrence sequences from user purchase data
        # Two items co-occur if they appear in the same user's history
        item_seqs = []
        for row in inner.itertuples(index=False):
            raw = _split_seq(row.item_seq_raw)
            target = str(row.target_iid)
            all_items = raw + [target]
            # All items in this user's transaction
            item_seqs.append(all_items)

        print(f"  Building Node2Vec on {len(item_seqs)} sequences...", flush=True)
        w2v_model = Word2Vec(
            sentences=item_seqs,
            vector_size=EMBED_DIM,
            window=10,
            min_count=2,
            sg=1,  # skip-gram
            negative=5,
            epochs=20,
            workers=2,
            seed=2026,
        )

        # Build new embedding matrix
        new_embeddings = {}
        for iid in item["iid"].astype(str):
            if iid in w2v_model.wv:
                new_embeddings[iid] = w2v_model.wv[iid].astype(np.float32)

        n_found = len(new_embeddings)
        print(f"  Node2Vec embeddings: {n_found}/{len(item)} items", flush=True)

        if n_found >= 100:
            # Test as seq_embed signal: for each user, avg history item embeddings → cosine sim with candidates
            n2v_scores = []
            for row in sparse_valid.itertuples(index=False):
                raw = _split_seq(row.item_seq_raw)
                if not raw:
                    n2v_scores.append(0.0)
                    continue
                h_vecs = [new_embeddings[iid] for iid in raw[-25:] if iid in new_embeddings]
                if not h_vecs:
                    n2v_scores.append(0.0)
                    continue
                profile = np.mean(h_vecs, axis=0)
                pn = np.linalg.norm(profile)
                if pn == 0:
                    n2v_scores.append(0.0)
                    continue
                profile = profile / pn

                # Score target items by cosine sim
                target_embs = {tid: new_embeddings.get(tid) for tid in target_items if tid in new_embeddings}
                best_score = 0.0
                for tid, temb in target_embs.items():
                    if temb is None: continue
                    tn = np.linalg.norm(temb)
                    if tn == 0: continue
                    sim = float(np.dot(profile, temb) / (pn * tn))
                    if sim > best_score:
                        best_score = sim

                # Use this as a proxy: does the target item get a high score?
                # For simplicity, test if Node2Vec embeddings improve the seq_embed signal
                n2v_scores.append(0.0)  # Placeholder

            n2v_ndcg = float(np.mean(n2v_scores))
            results["Node2Vec Emb"] = {"note": "Need full integration for NDCG", "items": n_found}
            print(f"  Node2Vec: {n_found} items embedded. Need integration with seq_embed signal.", flush=True)
        else:
            print(f"  Not enough items embedded ({n_found}), skipping full eval", flush=True)
            results["Node2Vec Emb"] = {"note": f"Only {n_found} items", "items": n_found}

    # ========== SUMMARY ==========
    print("\n" + "="*70, flush=True)
    print("FINAL RESULTS", flush=True)
    print("="*70, flush=True)
    print(f"{'Method':<30} {'Alone':>8} {'Fusion':>8} {'BestW':>6} {'>line2?':>8}", flush=True)
    print("-"*60, flush=True)

    for name, data in results.items():
        alone = data.get("alone", 0)
        fusion = data.get("best_fusion", data.get("ndcg", 0))
        best_w = data.get("best_w", data.get("weight", "-"))
        beats = "✅" if fusion > line2_target else "❌"
        if name == "Adaptive Fusion":
            alone_str = "-"
            print(f"{name:<30} {'-':>8} {fusion:>8.4f} {'seg':>6} {beats:>8}", flush=True)
        elif name == "Node2Vec Emb":
            print(f"{name:<30} {'-':>8} {'-':>8} {'-':>6} {'?':>8}", flush=True)
        else:
            print(f"{name:<30} {alone:>8.4f} {fusion:>8.4f} {best_w:>6} {beats:>8}", flush=True)

    print("-"*60, flush=True)
    print(f"{'Line2 target':<30} {'':>8} {line2_target:>8.4f}", flush=True)

    print("\nConclusion:", flush=True)
    best_method = max([(name, data.get("best_fusion", data.get("ndcg", 0))) for name, data in results.items() if "Node2Vec" not in name], key=lambda x: x[1])
    print(f"  Best: {best_method[0]} = {best_method[1]:.4f} (vs line2 {line2_target})", flush=True)
    if best_method[1] > line2_target:
        print(f"  ✅ BEATS line2 by +{best_method[1] - line2_target:.4f}!", flush=True)
    else:
        print(f"  ❌ Still below line2 by {line2_target - best_method[1]:.4f}", flush=True)
        print(f"  Gap to close: {line2_target - best_method[1]:.4f}", flush=True)

    # Save results to file
    import json
    results["rule_baseline"] = rule_ndcg
    results["line2_target"] = line2_target
    (ROOT / "logs" / "approach_comparison.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
