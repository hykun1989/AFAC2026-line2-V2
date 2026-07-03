"""
GRU4Rec V2: Bidirectional GRU + User Features + More Training.
Outputs to submission/A2_v2.csv (doesn't overwrite previous submission).
"""
from __future__ import annotations

import math
import os
import pickle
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


def build_gru4rec_v2(vocab_size, user_feature_dim, embed_dim=EMBED_DIM, gru_units=GRU_UNITS):
    """GRU4Rec V2: Bidirectional GRU with user features."""
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, mask_zero=True, name="item_embedding")

    # === Sequence tower ===
    seq_input = keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="item_seq")
    seq_emb = item_emb(seq_input)

    # Bidirectional GRU
    bi_gru = layers.Bidirectional(
        layers.GRU(gru_units, return_sequences=False),
        name="bi_gru",
    )(seq_emb)  # (batch, 2*gru_units) = 128

    # === User feature tower ===
    feat_input = keras.Input(shape=(user_feature_dim,), dtype=tf.float32, name="user_features")
    feat_dense = layers.Dense(32, activation="relu", name="feat_dense")(feat_input)

    # === Combine ===
    combined = layers.Concatenate(name="concat")([bi_gru, feat_dense])  # 128 + 32 = 160
    x = layers.Dense(64, activation="relu", name="combine_dense")(combined)
    final_emb = layers.Dense(embed_dim, name="final_emb")(x)  # 64-dim

    # Normalize
    norm_emb = layers.Lambda(
        lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10),
        name="l2_norm",
    )(final_emb)

    # Compute scores: dot with item embedding matrix
    emb_matrix = item_emb.embeddings
    scores = tf.matmul(norm_emb, emb_matrix, transpose_b=True)

    model = keras.Model(inputs=[seq_input, feat_input], outputs=scores, name="gru4rec_v2")
    return model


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
    print(f"Inner: {len(inner)}, Sparse valid: {len(sparse_valid)}", flush=True)

    # Item map
    iid_to_idx, idx_to_iid, vocab_size = build_item_map(item)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    # One-hot encode user features
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    all_users = pd.concat([user[user_cols]]).drop_duplicates()
    ohe.fit(all_users)
    user_feature_dim = ohe.transform([all_users.iloc[0]]).shape[1]
    print(f"User feature dim: {user_feature_dim}", flush=True)

    def encode_user_features(frame):
        # frame already has user features merged
        feat_matrix = ohe.transform(frame[user_cols])
        return frame["uid"].values, feat_matrix

    # Build models (rule)
    models_prod = _build_models(inner, user, item)
    bridge_data = _build_item_feature_bridge(inner, item)
    models_prod["feature_bridge"] = _build_feature_bridge_index(item, bridge_data["feature_value_to_target"])
    models_prod["item_lookup"] = bridge_data["item_lookup"]
    models_prod["item_cols"] = bridge_data["item_cols"]
    top_items = [iid for iid, _ in models_prod["popularity"].most_common()]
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

    # Rule baseline
    rule_scores = []
    for row in sparse_valid.itertuples(index=False):
        w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
        pred = _score_user(row, models_prod, item, item_index, top_items, 10, w)
        try:
            rank = pred.index(row.target_iid) + 1
            rule_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            rule_scores.append(0.0)
    rule_ndcg = float(np.mean(rule_scores))
    print(f"Rule baseline NDCG@10:         {rule_ndcg:.4f}", flush=True)

    # === Train GRU4Rec V2 ===
    print("\n=== Training GRU4Rec V2 (BiGRU + User Features) ===", flush=True)
    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq_inner = prepare_sequences(aug_inner, iid_to_idx)
    _, X_feat_inner = encode_user_features(
        aug_inner.merge(user, on="uid", how="left")
    )
    y_inner = np.array([iid_to_idx.get(str(t), 0) for t in aug_inner["target_iid"]], dtype=np.int32)
    print(f"Augmented inner: {len(X_seq_inner)} rows", flush=True)

    model = build_gru4rec_v2(vocab_size, user_feature_dim)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )

    cb = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3),
    ]
    model.fit(
        [X_seq_inner, X_feat_inner], y_inner,
        epochs=25, batch_size=256, callbacks=cb, verbose=0,
    )

    # Evaluate on sparse validation
    X_seq_sv = prepare_sequences(sparse_valid, iid_to_idx)
    _, X_feat_sv = encode_user_features(sparse_valid)
    logits = model.predict([X_seq_sv, X_feat_sv], verbose=0, batch_size=256)

    def gru_preds(logits_row, n=10):
        scores = {tidx: logits_row[tidx] for tidx in target_indices}
        return [idx_to_iid[idx] for idx in sorted(scores, key=scores.get, reverse=True)[:n]]

    gru_scores_all = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        top10 = gru_preds(logits[i])
        try:
            rank = top10.index(row.target_iid) + 1
            gru_scores_all.append(1.0 / math.log2(rank + 1))
        except ValueError:
            gru_scores_all.append(0.0)
    gru_all_ndcg = float(np.mean(gru_scores_all))
    print(f"GRU4Rec V2 alone NDCG@10:     {gru_all_ndcg:.4f}", flush=True)

    # Fusion sweep
    print("\n=== GRU4Rec V2 + Rule fusion ===", flush=True)
    for gru_w in [0.0, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
        fused = []
        for i, row in enumerate(sparse_valid.itertuples(index=False)):
            w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
            rp = _score_user(row, models_prod, item, item_index, top_items, 10, w)
            gp = gru_preds(logits[i], 100)
            scores = Counter()
            for rank, iid in enumerate(rp, 1):
                scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gp, 1):
                scores[iid] += gru_w / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            try:
                rank = pred10.index(row.target_iid) + 1
                fused.append(1.0 / math.log2(rank + 1))
            except ValueError:
                fused.append(0.0)
        nd = float(np.mean(fused))
        print(f"  gru_w={gru_w:>4.1f} NDCG={nd:.4f} delta={nd-rule_ndcg:+.4f}", flush=True)

    # Best config
    best_w = 2.0
    by_bucket = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
        rp = _score_user(row, models_prod, item, item_index, top_items, 10, w)
        gp = gru_preds(logits[i], 100) if row.item_seq_raw else []
        scores = Counter()
        for rank, iid in enumerate(rp, 1):
            scores[iid] += 1.0 / math.log2(rank + 1)
        for rank, iid in enumerate(gp, 1):
            scores[iid] += best_w / math.log2(rank + 1)
        pred10 = [iid for iid, _ in scores.most_common(10)]
        b = "len1" if len(_split_seq(row.item_seq_raw)) == 1 else "len2_3" if 2 <= len(_split_seq(row.item_seq_raw)) <= 3 else "len4p"
        if pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "":
            b = "empty"
        try:
            rank = pred10.index(row.target_iid) + 1
            by_bucket[b].append(1.0 / math.log2(rank + 1))
        except ValueError:
            by_bucket[b].append(0.0)
    print(f"\n  Bucket breakdown (gru_w={best_w}):")
    for b in ["empty", "len1", "len2_3", "len4p"]:
        avg = float(np.mean(by_bucket[b])) if by_bucket[b] else 0.0
        print(f"    {b}: {avg:.4f} (n={len(by_bucket[b])})", flush=True)

    # === Generate test predictions ===
    print("\n=== Generating V2 test predictions ===", flush=True)
    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq_full = prepare_sequences(aug_train, iid_to_idx)
    _, X_feat_full = encode_user_features(aug_train.merge(user, on="uid", how="left"))
    y_full = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)
    print(f"Full model training: {len(X_seq_full)} rows", flush=True)

    model_full = build_gru4rec_v2(vocab_size, user_feature_dim)
    model_full.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    model_full.fit(
        [X_seq_full, X_feat_full], y_full,
        epochs=30, batch_size=256, callbacks=cb, verbose=0,
    )

    # Full production models
    models_full = _build_models(train, user, item)
    bridge_full = _build_item_feature_bridge(train, item)
    models_full["feature_bridge"] = _build_feature_bridge_index(item, bridge_full["feature_value_to_target"])
    models_full["item_lookup"] = bridge_full["item_lookup"]
    models_full["item_cols"] = bridge_full["item_cols"]
    top_items_full = [iid for iid, _ in models_full["popularity"].most_common()]
    top_items_full.extend([iid for iid in item["iid"].tolist() if iid not in top_items_full])
    item_index_full = _item_feature_index(item)

    test_user = test.merge(user, on="uid", how="left")
    X_seq_test = prepare_sequences(test_user, iid_to_idx)
    _, X_feat_test = encode_user_features(test_user)
    test_logits = model_full.predict([X_seq_test, X_feat_test], verbose=0, batch_size=256)

    import csv
    out_path = ROOT / "submission" / "A2_v2.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for i, row in enumerate(test_user.itertuples(index=False)):
            w = cold_w if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip() == "") else hw
            rp = _score_user(row, models_full, item, item_index_full, top_items_full, 10, w)
            gp = []
            if row.item_seq_raw:
                gs = {tidx: test_logits[i][tidx] for tidx in target_indices}
                gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]

            scores = Counter()
            for rank, iid in enumerate(rp, 1):
                scores[iid] += 1.0 / math.log2(rank + 1)
            if gp:
                for rank, iid in enumerate(gp, 1):
                    scores[iid] += best_w / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            writer.writerow([row.uid, ",".join(pred10)])

    print(f"V2 submission saved to {out_path}", flush=True)

    # Create V2 zip
    import zipfile
    zip_path = ROOT / "submission" / "prediction_v2.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "submission" / "A1.csv", arcname="A1.csv")
        zf.write(out_path, arcname="A2.csv")
    print(f"V2 zip created: {zip_path}", flush=True)

    # Validate
    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_submission.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
