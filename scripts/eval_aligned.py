"""
Aligned offline evaluation: run adaptive fusion ON TOP OF full production pipeline.
This mirrors the V3 approach but with per-segment adaptive GRU weights.
"""
from __future__ import annotations

import csv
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
    _fit_cold_start_classifier, _fit_cold_start_xgb, _fit_sequence_xgb_classifier,
    _cold_start_predictions, _cold_start_xgb_predictions, _sequence_xgb_predictions,
    _fuse_ranked_lists, _insert_midpop_tail, _apply_empty_prior, _apply_len1_covis,
    _build_empty_priors, _build_short_covis,
)
from sklearn.preprocessing import OneHotEncoder

MAX_LEN = 50
EMBED_DIM = 64
GRU_UNITS = 64

# Adaptive weights (from test_all_approaches.py)
ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}

# Config matching the best production config (sequence_xgb_plus_cold_lr_xgb_ranker)
BEST_CONFIG = {
    "predictor": "sequence_xgb_plus_cold_lr_xgb_ranker",
    "top_k": 10,
    "cold_start_classifier": True,
    "sequence_xgb_classifier": True,
    "sequence_xgb_aug_seeds": [2026, 19],
    "sequence_xgb_weights": [0.2, 0.2],
    "midpop_tail_insert": True,
    "weights": {
        "cold": {
            "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
            "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
            "item_feature": 0.0, "pop": 0.4, "signature": 0.0,
            "diffusion": 0.0, "novelty": 0.0, "group_pop": 1.0,
            "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0,
            "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
        },
        "history": {
            "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
            "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
            "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
            "diffusion": 0.0, "novelty": 0.0,
            "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0,
            "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0,
        },
    },
}


def bucket(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def main():
    data_dir = Path("data/rec_data")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))

    # Reproduce production validation split
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")
    print(f"Inner: {len(inner)}, Valid: {len(sparse_valid)}", flush=True)

    # === Step 1: Run production pipeline ===
    print("Step 1: Building production models...", flush=True)
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]

    top_items = [iid for iid, _ in models["popularity"].most_common()]
    pop_rank = {iid: rank for rank, iid in enumerate(top_items, start=1)}
    all_items = item["iid"].tolist()
    seen = set(top_items)
    top_items.extend([iid for iid in all_items if iid not in seen])
    item_index = _item_feature_index(item)

    # Cold models
    print("  Fitting cold LR/XGB...", flush=True)
    cold_model = _fit_cold_start_classifier(inner, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb(inner, user)

    # Sequence models
    print("  Fitting sequence XGB...", flush=True)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(inner, test, aug_seed, repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier(seq_train, user, item))

    # Cold predictions for empty users
    empty_users = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    cold_predictions = _cold_start_predictions(cold_model, empty_users, 100) if not empty_users.empty else {}
    cold_xgb_predictions = _cold_start_xgb_predictions(cold_xgb_model, empty_users, 100) if not empty_users.empty else {}

    # Sequence predictions for non-empty users
    non_empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    sequence_predictions_list = []
    if not non_empty.empty:
        sequence_predictions_list = [
            _sequence_xgb_predictions(mp, non_empty, user, item, 100) for mp in sequence_models
        ]

    # === V3 baseline: production + GRU uniform weight ===
    print("\nStep 2: Building GRU4Rec...", flush=True)
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}; idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, start=1):
        iid_to_idx[iid] = idx; idx_to_iid[idx] = iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    def prep_seq(frame):
        X = np.zeros((len(frame), MAX_LEN), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw:
                seq = [iid_to_idx.get(iid, 0) for iid in raw[-MAX_LEN:]]
                X[i, :len(seq)] = seq
        return X

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    def enc_u(frame): return ohe.transform(frame[user_cols])

    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq = prep_seq(aug_inner)
    X_feat = enc_u(aug_inner.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_inner["target_iid"]], dtype=np.int32)

    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM)
    si = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
    se = item_emb(si)
    bg = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(se)
    fi = keras.Input(shape=(X_feat.shape[1],), dtype=tf.float32)
    fd = layers.Dense(32, activation="relu")(fi)
    co = layers.Concatenate()([bg, fd])
    x = layers.Dense(64, activation="relu")(co)
    fe = layers.Dense(EMBED_DIM)(x)
    ne = keras.layers.UnitNormalization(axis=1)(fe)
    scores = layers.Dense(units=vocab_size, use_bias=False, name="output")(ne)
    model = keras.Model(inputs=[si, fi], outputs=scores)
    model.compile(optimizer=keras.optimizers.Adam(0.001),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    print("GRU4Rec trained!", flush=True)

    # GRU predictions
    X_sv = prep_seq(sparse_valid)
    X_fv = enc_u(sparse_valid)
    sv_logits = model.predict([X_sv, X_fv], verbose=0, batch_size=256)

    # === Score: V3 (uniform gw=1.0) ===
    print("\n=== V3: uniform gw=1.0 ===", flush=True)
    v3_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        w = BEST_CONFIG["weights"]
        rule_pred = _score_user(row, models, item, item_index, top_items, 100, w)

        if row.uid in cold_predictions:
            ranked = [(cold_predictions[row.uid], 1.5), (rule_pred, 1.0)]
            if row.uid in cold_xgb_predictions:
                ranked.append((cold_xgb_predictions[row.uid], 1.2))
            base = _fuse_ranked_lists(ranked, 10)
        elif sequence_predictions_list and row.uid in sequence_predictions_list[0]:
            seq_w = BEST_CONFIG.get("sequence_xgb_weights", [0.35])
            ranked = [(rule_pred, 1.0)]
            for preds, sw in zip(sequence_predictions_list, seq_w):
                if sw: ranked.append((preds[row.uid], sw))
            base = _fuse_ranked_lists(ranked, 10)
        else:
            base = rule_pred[:10]

        # Add GRU with uniform weight
        gs = {tidx: sv_logits[i][tidx] for tidx in target_indices}
        gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
        if row.item_seq_raw and gp:
            scnt = Counter()
            for rk, iid in enumerate(base, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            for rk, iid in enumerate(gp, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            pred10 = [iid for iid, _ in scnt.most_common(10)]
        else:
            pred10 = base
        try:
            rank = pred10.index(row.target_iid) + 1
            v3_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            v3_scores.append(0.0)
    v3_ndcg = float(np.mean(v3_scores))
    print(f"  V3 (uniform gw=1.0): NDCG={v3_ndcg:.4f}", flush=True)

    # === Score: V4 (adaptive weights) ===
    print("\n=== V4: adaptive per-segment weights ===", flush=True)
    v4_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        w = BEST_CONFIG["weights"]
        rule_pred = _score_user(row, models, item, item_index, top_items, 100, w)

        if row.uid in cold_predictions:
            ranked = [(cold_predictions[row.uid], 1.5), (rule_pred, 1.0)]
            if row.uid in cold_xgb_predictions:
                ranked.append((cold_xgb_predictions[row.uid], 1.2))
            base = _fuse_ranked_lists(ranked, 10)
        elif sequence_predictions_list and row.uid in sequence_predictions_list[0]:
            seq_w = BEST_CONFIG.get("sequence_xgb_weights", [0.35])
            ranked = [(rule_pred, 1.0)]
            for preds, sw in zip(sequence_predictions_list, seq_w):
                if sw: ranked.append((preds[row.uid], sw))
            base = _fuse_ranked_lists(ranked, 10)
        else:
            base = rule_pred[:10]

        # Add GRU with adaptive weight
        bkt = bucket(row.item_seq_raw)
        gw = ADAPTIVE_WEIGHTS.get(bkt, 0.0)
        if bkt != "empty" and gw > 0:
            gs = {tidx: sv_logits[i][tidx] for tidx in target_indices}
            gp = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
            scnt = Counter()
            for rk, iid in enumerate(base, 1): scnt[iid] += 1.0 / math.log2(rk + 1)
            for rk, iid in enumerate(gp, 1): scnt[iid] += gw / math.log2(rk + 1)
            pred10 = [iid for iid, _ in scnt.most_common(10)]
        else:
            pred10 = base
        try:
            rank = pred10.index(row.target_iid) + 1
            v4_scores.append(1.0 / math.log2(rank + 1))
        except ValueError:
            v4_scores.append(0.0)
    v4_ndcg = float(np.mean(v4_scores))
    print(f"  V4 (adaptive): NDCG={v4_ndcg:.4f}  delta={v4_ndcg-v3_ndcg:+.4f}", flush=True)

    # Calibrate: V3 offline → V3 online relation
    print(f"\n=== Calibration ===", flush=True)
    print(f"  V3 offline (this eval): {v3_ndcg:.4f}", flush=True)
    print(f"  V3 online (known):      0.4883", flush=True)
    bias = 0.4883 - v3_ndcg
    print(f"  Offline→Online bias:     {bias:+.4f}", flush=True)
    print(f"  V4 online prediction:    {v4_ndcg + bias:.4f}", flush=True)


if __name__ == "__main__":
    main()
