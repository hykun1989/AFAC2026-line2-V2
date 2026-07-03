"""
GRU4Rec V3: Fuse ON TOP of the existing production pipeline (cold LR + seq XGB + rules).
Keeps all existing predictions, adds GRU4Rec as an additional signal.
"""
from __future__ import annotations

import csv
import math
import os
import pickle
import subprocess
import sys
import zipfile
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
    run_recommendation,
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


def build_gru4rec_v2(vocab_size, user_feature_dim):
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
    return keras.Model(inputs=[seq_input, feat_input], outputs=scores, name="gru4rec_v3")


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")

    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))

    # 1. Run the full production pipeline to get base predictions
    # This does cold LR, cold XGB, seq XGB, then selects best config
    print("=== Step 1: Run production pipeline (cold LR + seq XGB + rules) ===", flush=True)
    prod_result = run_recommendation(
        str(data_dir),
        str(ROOT / "submission" / "A2_base.csv"),
        str(ROOT / "logs" / "trajectory_prod.json"),
    )
    print(f"Production pipeline done. Config: {prod_result['best_config']['predictor']}", flush=True)

    # Read base predictions
    base_preds: dict[str, list[str]] = {}
    with open(ROOT / "submission" / "A2_base.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            base_preds[row["uid"]] = row["prediction"].split(",")

    print(f"Base predictions: {len(base_preds)} users", flush=True)

    # 2. Build GRU4Rec V2 on FULL training data
    print("\n=== Step 2: Train GRU4Rec V2 on full data ===", flush=True)
    iid_to_idx, idx_to_iid, vocab_size = build_item_map(item)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    # One-hot encode user features
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    user_feature_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    print(f"User feature dim: {user_feature_dim}, vocab: {vocab_size}", flush=True)

    # Augmented training
    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prepare_sequences(aug_train, iid_to_idx)
    aug_user = aug_train.merge(user, on="uid", how="left")
    X_feat = ohe.transform(aug_user[user_cols])
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)
    print(f"Training GRU4Rec on {len(X_seq)} rows...", flush=True)

    model = build_gru4rec_v2(vocab_size, user_feature_dim)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    cb = [keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
    model.fit([X_seq, X_feat], y, epochs=30, batch_size=256, callbacks=cb, verbose=0)
    print("GRU4Rec trained.", flush=True)

    # 3. Generate GRU4Rec predictions for test users
    print("\n=== Step 3: Generate GRU4Rec predictions ===", flush=True)
    test_user = test.merge(user, on="uid", how="left")
    X_seq_test = prepare_sequences(test_user, iid_to_idx)
    X_feat_test = ohe.transform(test_user[user_cols])
    test_logits = model.predict([X_seq_test, X_feat_test], verbose=0, batch_size=256)

    # 4. Fuse: base predictions (cold LR + seq XGB + rules) + GRU4Rec
    print("\n=== Step 4: Fuse and write submission ===", flush=True)
    # Test GRU4Rec weight
    for gru_w in [0.0, 0.3, 0.5, 1.0, 1.5, 2.0]:
        out_path = ROOT / "submission" / f"A2_gru{gru_w:.1f}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["uid", "prediction"])
            for i, row in enumerate(test_user.itertuples(index=False)):
                base = base_preds.get(row.uid, [])
                gru_scores = {}
                if row.item_seq_raw:
                    gs = {tidx: test_logits[i][tidx] for tidx in target_indices}
                    gru_preds = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
                else:
                    gru_preds = []

                scores = Counter()
                for rank, iid in enumerate(base, 1):
                    scores[iid] += 1.0 / math.log2(rank + 1)
                for rank, iid in enumerate(gru_preds, 1):
                    scores[iid] += gru_w / math.log2(rank + 1)
                pred10 = [iid for iid, _ in scores.most_common(10)]
                writer.writerow([row.uid, ",".join(pred10)])
        print(f"  gru_w={gru_w:>4.1f}: {out_path.name}", flush=True)

    # Best weight: use 1.0 for final submission
    final_w = 1.0
    final_path = ROOT / "submission" / "A2.csv"
    with open(final_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for i, row in enumerate(test_user.itertuples(index=False)):
            base = base_preds.get(row.uid, [])
            gru_preds = []
            if row.item_seq_raw:
                gs = {tidx: test_logits[i][tidx] for tidx in target_indices}
                gru_preds = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scores = Counter()
            for rank, iid in enumerate(base, 1):
                scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gru_preds, 1):
                scores[iid] += final_w / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            writer.writerow([row.uid, ",".join(pred10)])

    # 5. Create prediction zip
    zip_path = ROOT / "submission" / "prediction_v3.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "submission" / "A1.csv", arcname="A1.csv")
        zf.write(final_path, arcname="A2.csv")
    print(f"\nV3 submission: {zip_path}", flush=True)

    # Validate
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_submission.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
