"""
V4: Adaptive fusion per user segment.
- Cold users: production pipeline (cold LR + seq XGB + rules)
- len1: rules + GRU (gw=1.5)
- len2_3: rules + GRU (gw=1.0)
- len4+: rules + GRU (gw=0.8)
Outputs to submission/A2_v4.csv + prediction_v4.zip
"""
from __future__ import annotations

import csv
import math
import os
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

# Adaptive weights per segment (from test_all_approaches.py results)
ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}


def main():
    data_dir = Path("data/A推荐")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))

    # Step 1: Run production pipeline for base predictions
    print("=== Step 1: Production pipeline ===", flush=True)
    base_csv = ROOT / "submission" / "A2_base_v4.csv"
    prod_result = run_recommendation(
        str(data_dir), str(base_csv), str(ROOT / "logs" / "trajectory_v4.json"),
    )
    print(f"Pipeline done. Config: {prod_result['best_config']['predictor']}", flush=True)

    # Read base predictions
    base_preds: dict[str, list[str]] = {}
    with open(base_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_preds[row["uid"]] = row["prediction"].split(",")

    # Step 2: Build and train GRU4Rec
    print("\n=== Step 2: GRU4Rec ===", flush=True)
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}
    idx_to_iid = {0: "__pad__"}
    for idx_val, iid in enumerate(all_iids, start=1):
        iid_to_idx[iid] = idx_val
        idx_to_iid[idx_val] = iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    # Prepare sequences
    def prep_seq(frame):
        n = len(frame)
        X = np.zeros((n, MAX_LEN), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw:
                seq = [iid_to_idx.get(iid, 0) for iid in raw[-MAX_LEN:]]
                X[i, -len(seq):] = seq
        return X

    # User features
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])

    def enc_u(frame):
        return ohe.transform(frame[user_cols])

    # Train GRU4Rec on augmented full data
    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prep_seq(aug_train)
    X_feat = enc_u(aug_train.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)

    # Build model
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, mask_zero=True)
    si = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
    se = item_emb(si)
    bg = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(se)
    fi = keras.Input(shape=(X_feat.shape[1],), dtype=tf.float32)
    fd = layers.Dense(32, activation="relu")(fi)
    co = layers.Concatenate()([bg, fd])
    x = layers.Dense(64, activation="relu")(co)
    fe = layers.Dense(EMBED_DIM)(x)
    ne = layers.Lambda(lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10))(fe)
    scores = tf.matmul(ne, item_emb.embeddings, transpose_b=True)
    model = keras.Model(inputs=[si, fi], outputs=scores)
    model.compile(optimizer=keras.optimizers.Adam(0.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    print("GRU4Rec trained.", flush=True)

    # Step 3: Predict for test users
    print("\n=== Step 3: Predict and fuse with adaptive weights ===", flush=True)
    test_user = test.merge(user, on="uid", how="left")
    X_test_seq = prep_seq(test_user)
    X_test_feat = enc_u(test_user)
    test_logits = model.predict([X_test_seq, X_test_feat], verbose=0, batch_size=256)

    # Build rule models for fusion
    models_ref = _build_models(train, user, item)
    bridge = _build_item_feature_bridge(train, item)
    models_ref["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models_ref["item_lookup"] = bridge["item_lookup"]
    models_ref["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid, _ in models_ref["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    hw = {"last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 5.5, "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0, "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0, "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0, "user_feature_bridge": 0.0}

    def bucket(raw_str):
        if pd.isna(raw_str) or str(raw_str).strip() == "":
            return "empty"
        n = len(_split_seq(raw_str))
        return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"

    out_path = ROOT / "submission" / "A2_v4.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for i, row in enumerate(test_user.itertuples(index=False)):
            bkt = bucket(row.item_seq_raw)

            if bkt == "empty":
                # Cold user: use production pipeline prediction directly
                pred10 = base_preds.get(row.uid, [])[:10]
            else:
                # Non-empty user: fuse rules + GRU with adaptive weight
                gw = ADAPTIVE_WEIGHTS.get(bkt, 1.0)
                rule_pred = _score_user(row, models_ref, item, item_index, top_items, 10, hw)
                gs = {tidx: test_logits[i][tidx] for tidx in target_indices}
                gru_top = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]

                scores_cnt = Counter()
                for rank, iid in enumerate(rule_pred, 1):
                    scores_cnt[iid] += 1.0 / math.log2(rank + 1)
                for rank, iid in enumerate(gru_top, 1):
                    scores_cnt[iid] += gw / math.log2(rank + 1)
                pred10 = [iid for iid, _ in scores_cnt.most_common(10)]

            writer.writerow([row.uid, ",".join(pred10)])

    print(f"Saved: {out_path}", flush=True)

    # Create zip
    zip_path = ROOT / "submission" / "prediction_v4.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "submission" / "A1.csv", arcname="A1.csv")
        zf.write(out_path, arcname="A2.csv")
    print(f"Zipped: {zip_path}", flush=True)

    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_submission.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    print(result.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
