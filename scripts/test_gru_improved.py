"""
Lightweight test: GRU4Rec + item features + attention pooling vs baseline.
Compares V3-style (GRU4Rec + rules + cold LR + seq XGB) with enhanced GRU.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter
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
MAX_EPOCHS = 20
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


def build_gru_baseline(vocab_size, user_feature_dim):
    """Original GRU4Rec V2 (baseline)."""
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, mask_zero=True, name="item_embedding")
    seq_input = keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="item_seq")
    seq_emb = item_emb(seq_input)
    bi_gru = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False), name="bi_gru")(seq_emb)
    feat_input = keras.Input(shape=(user_feature_dim,), dtype=tf.float32, name="user_features")
    feat_dense = layers.Dense(32, activation="relu", name="feat_dense")(feat_input)
    combined = layers.Concatenate(name="concat")([bi_gru, feat_dense])
    x = layers.Dense(64, activation="relu", name="combine_dense")(combined)
    final_emb = layers.Dense(EMBED_DIM, name="final_emb")(x)
    norm_emb = layers.Lambda(lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10))(final_emb)
    scores = tf.matmul(norm_emb, item_emb.embeddings, transpose_b=True)
    return keras.Model(inputs=[seq_input, feat_input], outputs=scores, name="gru_baseline")


def build_gru_enhanced(vocab_size, user_feature_dim, item_cat_info):
    """GRU4Rec + item category embeddings + attention pooling."""
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, mask_zero=True, name="item_embedding")
    item_cat_embs = {}
    for col, vocab_sz in item_cat_info.items():
        item_cat_embs[col] = layers.Embedding(
            input_dim=vocab_sz + 1, output_dim=min(16, max(4, vocab_sz // 2)),
            mask_zero=True, name=f"cat_emb_{col}"
        )

    seq_input = keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="item_seq")
    seq_emb = item_emb(seq_input)  # (B, L, 64)

    # Item category features as additional input sequences
    cat_inputs = {}
    cat_embs_list = [seq_emb]
    for col in item_cat_info:
        inp = keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name=f"cat_{col}")
        cat_inputs[col] = inp
        cat_embs_list.append(item_cat_embs[col](inp))

    # Concatenate all item features
    if len(cat_embs_list) > 1:
        combined_seq = layers.Concatenate(name="item_feat_concat")(cat_embs_list)
    else:
        combined_seq = cat_embs_list[0]

    # Bidirectional GRU with return_sequences=True for attention
    bi_gru = layers.Bidirectional(
        layers.GRU(GRU_UNITS, return_sequences=True),
        name="bi_gru",
    )
    gru_out = bi_gru(combined_seq)  # (B, L, 2*GRU_UNITS)

    # Mean pooling over sequence dimension (simple but effective)
    attn_out = layers.GlobalAvgPooling1D(name="avg_pool")(gru_out)  # (B, 128)

    # User features
    feat_input = keras.Input(shape=(user_feature_dim,), dtype=tf.float32, name="user_features")
    feat_dense = layers.Dense(32, activation="relu", name="feat_dense")(feat_input)

    # Combine attention output + user features
    combined = layers.Concatenate(name="concat")([attn_out, feat_dense])
    x = layers.Dense(64, activation="relu", name="combine_dense")(combined)
    final_emb = layers.Dense(EMBED_DIM, name="final_emb")(x)
    norm_emb = layers.Lambda(lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10))(norm_emb)
    scores = tf.matmul(norm_emb, item_emb.embeddings, transpose_b=True)

    all_inputs = [seq_input, feat_input] + list(cat_inputs.values())
    return keras.Model(inputs=all_inputs, outputs=scores, name="gru_enhanced")


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    user_cols = [c for c in user.columns if c != "uid"]
    item_cat_cols = [c for c in item.columns if c != "iid"]
    target_items = set(train["target_iid"].astype(str))

    # Validation split (1200 users, like production)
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

    hw = {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "pred_embed": 0.0, "user_feature_bridge": 0.0,
    }
    cold_w = {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 1.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "pred_embed": 0.0, "user_feature_bridge": 0.0,
    }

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
    print(f"Rule baseline NDCG@10:         {rule_ndcg:.4f}", flush=True)

    # Prepare data
    iid_to_idx, idx_to_iid, vocab_size = build_item_map(item)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    # Item category maps
    item_cat_info = {}
    cat_value_maps = {}
    for col in item_cat_cols:
        vals = item[col].unique()
        max_val = int(vals.max())
        item_cat_info[col] = max_val
        cat_value_maps[col] = {str(row.iid): int(getattr(row, col)) for row in item.itertuples(index=False)}

    def prepare_cat_seq(frame, col, iid_to_idx, cat_map, max_len=MAX_LEN):
        n = len(frame)
        X = np.zeros((n, max_len), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw:
                vals = [cat_map[iid] for iid in raw[-max_len:] if iid in cat_map]
                X[i, -len(vals):] = vals
        return X

    # One-hot user features
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    user_feature_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]

    def encode_user(frame):
        return ohe.transform(frame[user_cols])

    # === Train baseline GRU (V2) ===
    print("\n=== Training baseline GRU (V2) ===", flush=True)
    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq = prepare_sequences(aug_inner, iid_to_idx)
    X_feat = encode_user(aug_inner.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_inner["target_iid"]], dtype=np.int32)

    model_baseline = build_gru_baseline(vocab_size, user_feature_dim)
    model_baseline.compile(optimizer=keras.optimizers.Adam(0.001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    model_baseline.fit([X_seq, X_feat], y, epochs=MAX_EPOCHS, batch_size=256, callbacks=cb, verbose=0)

    # Predict on validation
    X_seq_sv = prepare_sequences(sparse_valid, iid_to_idx)
    X_feat_sv = encode_user(sparse_valid)
    logits_base = model_baseline.predict([X_seq_sv, X_feat_sv], verbose=0, batch_size=256)

    def gru_ndcg(logits, sv):
        scores_list = []
        for i, row in enumerate(sv.itertuples(index=False)):
            gs = {tidx: logits[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:10]]
            try:
                rank = gp.index(row.target_iid) + 1
                scores_list.append(1.0 / math.log2(rank + 1))
            except ValueError:
                scores_list.append(0.0)
        return float(np.mean(scores_list))

    base_alone = gru_ndcg(logits_base, sparse_valid)
    print(f"Baseline GRU alone NDCG:       {base_alone:.4f}", flush=True)

    # Fusion with rules
    for gw in [0.0, 0.5, 1.0]:
        fused = []
        for i, row in enumerate(sparse_valid.itertuples(index=False)):
            w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
            rp = _score_user(row, models_ref, item, item_index, top_items, 10, w)
            gs = {tidx: logits_base[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scores = Counter()
            for rank, iid in enumerate(rp, 1): scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gp, 1): scores[iid] += gw / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            try:
                rank = pred10.index(row.target_iid) + 1
                fused.append(1.0 / math.log2(rank + 1))
            except ValueError:
                fused.append(0.0)
        print(f"  Baseline + rules gw={gw}: NDCG={float(np.mean(fused)):.4f}", flush=True)

    # === Train enhanced GRU (attention + item features) ===
    print("\n=== Training enhanced GRU (attention + item cats) ===", flush=True)
    # Prepare category sequences
    cat_data_inner = {}
    for col in item_cat_cols:
        cat_data_inner[col] = prepare_cat_seq(aug_inner, col, iid_to_idx, cat_value_maps[col])
    cat_data_sv = {}
    for col in item_cat_cols:
        cat_data_sv[col] = prepare_cat_seq(sparse_valid, col, iid_to_idx, cat_value_maps[col])

    model_enhanced = build_gru_enhanced(vocab_size, user_feature_dim, item_cat_info)
    model_enhanced.compile(optimizer=keras.optimizers.Adam(0.001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))

    train_inputs = [X_seq, X_feat] + [cat_data_inner[col] for col in item_cat_cols]
    model_enhanced.fit(train_inputs, y, epochs=MAX_EPOCHS, batch_size=256, callbacks=cb, verbose=0)

    val_inputs = [X_seq_sv, X_feat_sv] + [cat_data_sv[col] for col in item_cat_cols]
    logits_enh = model_enhanced.predict(val_inputs, verbose=0, batch_size=256)

    enh_alone = gru_ndcg(logits_enh, sparse_valid)
    print(f"Enhanced GRU alone NDCG:       {enh_alone:.4f}  delta={enh_alone-base_alone:+.4f}", flush=True)

    for gw in [0.0, 0.5, 1.0]:
        fused = []
        for i, row in enumerate(sparse_valid.itertuples(index=False)):
            w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
            rp = _score_user(row, models_ref, item, item_index, top_items, 10, w)
            gs = {tidx: logits_enh[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scores = Counter()
            for rank, iid in enumerate(rp, 1): scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gp, 1): scores[iid] += gw / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            try:
                rank = pred10.index(row.target_iid) + 1
                fused.append(1.0 / math.log2(rank + 1))
            except ValueError:
                fused.append(0.0)
        print(f"  Enhanced + rules gw={gw}: NDCG={float(np.mean(fused)):.4f}", flush=True)

    print(f"\n=== Summary ===", flush=True)
    print(f"Baseline GRU alone:   {base_alone:.4f}", flush=True)
    print(f"Enhanced GRU alone:   {enh_alone:.4f}  delta={enh_alone-base_alone:+.4f}", flush=True)
    print(f"(Enh - Base):         {enh_alone - base_alone:+.4f}", flush=True)


if __name__ == "__main__":
    main()
