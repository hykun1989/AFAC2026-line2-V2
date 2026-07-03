"""Two-Tower model with simple one-hot input."""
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
from sklearn.preprocessing import OneHotEncoder

tf.get_logger().setLevel("ERROR")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _build_models, _split_seq, _score_user, _item_feature_index,
    _sparsify_validation,
)


def main():
    data_dir = "data/A推荐"
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    item = pd.read_csv(f"{data_dir}/item.csv")
    user = pd.read_csv(f"{data_dir}/user.csv")

    import pickle
    with open(f"{data_dir}/item_embeddings.pkl", "rb") as f:
        item_embeddings = pickle.load(f)

    # User embedding targets: weighted avg of purchased item embeddings
    train_user = train.merge(user, on="uid", how="left")
    user_cols = [c for c in user.columns if c != "uid"]

    user_emb_targets = {}
    for uid, group in train_user.groupby("uid"):
        targets = group["target_iid"].astype(str)
        vecs = [item_embeddings[tid] for tid in targets if tid in item_embeddings]
        if vecs:
            freq = group["target_iid"].value_counts()
            weighted = sum(freq.get(tid, 1) * item_embeddings[tid] for tid in targets if tid in item_embeddings)
            total = sum(freq.get(tid, 1) for tid in targets if tid in item_embeddings)
            emb = (weighted / total).astype(np.float32)
            norm = np.linalg.norm(emb)
            user_emb_targets[uid] = emb / max(norm, 1e-10)

    print(f"User embeddings: {len(user_emb_targets)}", flush=True)

    # One-hot encode user features
    uid_df = train_user[["uid"] + user_cols].drop_duplicates("uid")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    X_all = ohe.fit_transform(uid_df[user_cols])
    y_all = np.array([user_emb_targets[uid] for uid in uid_df["uid"] if uid in user_emb_targets], dtype=np.float32)
    known_uids = [uid for uid in uid_df["uid"] if uid in user_emb_targets]
    X_all = X_all[[uid_df["uid"].tolist().index(uid) for uid in known_uids]]

    print(f"X shape: {X_all.shape}, y shape: {y_all.shape}", flush=True)

    # Split
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(X_all))
    split = int(len(X_all) * 0.9)
    X_tr, y_tr = X_all[perm[:split]], y_all[perm[:split]]
    X_va, y_va = X_all[perm[split:]], y_all[perm[split:]]

    # Build model
    inputs = keras.Input(shape=(X_all.shape[1],), name="user_features")
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dense(16)(x)
    outputs = layers.Lambda(
        lambda v: v / tf.maximum(tf.norm(v, axis=1, keepdims=True), 1e-10)
    )(x)
    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(0.001), loss="mse")
    print("Model built. Training...", flush=True)

    cb = [keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=100, batch_size=128, callbacks=cb, verbose=0)

    # Pre-compute target item embedding matrix
    target_items = set(train["target_iid"].astype(str))
    target_ids = sorted(tid for tid in target_items if tid in item_embeddings)
    tmat = np.array([item_embeddings[tid] for tid in target_ids], dtype=np.float32)
    tnorm = np.linalg.norm(tmat, axis=1, keepdims=True)
    tmat = (tmat / np.clip(tnorm, 1e-10, None)).astype(np.float32)

    # Build validation set
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1200, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    # Predict
    sv_uids = sparse_valid[["uid"] + user_cols].drop_duplicates("uid")
    X_sv = ohe.transform(sv_uids[user_cols])
    preds = model.predict(X_sv, verbose=0)
    user_emb_preds = {}
    for i, uid in enumerate(sv_uids["uid"].values):
        emb = preds[i]
        norm = np.linalg.norm(emb)
        if norm > 0:
            user_emb_preds[uid] = emb / norm

    # Two-tower-only NDCG
    tt_scores = []
    for row in sparse_valid.itertuples(index=False):
        if row.uid in user_emb_preds:
            sims = tmat @ user_emb_preds[row.uid]
            top10 = [target_ids[idx] for idx in np.argsort(sims)[-10:][::-1]]
        else:
            top10 = []
        if row.target_iid in top10:
            rank = top10.index(row.target_iid) + 1
            tt_scores.append(1.0 / math.log2(rank + 1))
        else:
            tt_scores.append(0.0)
    tt_ndcg = float(np.mean(tt_scores))
    print(f"Two-tower NDCG@10:         {tt_ndcg:.4f}", flush=True)

    # Rule baseline
    models_ref = _build_models(inner, user, item)
    top_items = [iid for iid, _ in models_ref["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    base_hw = {
        "last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0,
        "user": 0.25, "user_pair": 0.1, "user_group": 0.15,
        "item_feature": 0.02, "pop": 0.4, "signature": 5.5,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 0.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "pred_embed": 0.0,
    }
    base_cold = {
        "last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0,
        "user": 0.05, "user_pair": 0.2, "user_group": 5.0,
        "item_feature": 0.0, "pop": 0.4, "signature": 0.0,
        "diffusion": 0.0, "item_feature_bridge": 0.0, "bucket_pop": 0.0,
        "group_pop": 1.0, "novelty": 0.0, "profile_pop": 0.0,
        "icat0_penalty": 0.0, "seq_embed": 0.0, "emb_sim": 0.0,
        "profile_embed": 0.0, "pred_embed": 0.0,
    }
    rule_scores = []
    for row in sparse_valid.itertuples(index=False):
        raw = row.item_seq_raw
        w = base_cold if (pd.isna(raw) or str(raw).strip() == "") else base_hw
        pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)
        if row.target_iid in pred:
            rank = pred.index(row.target_iid) + 1
            rule_scores.append(1.0 / math.log2(rank + 1))
        else:
            rule_scores.append(0.0)
    rule_ndcg = float(np.mean(rule_scores))
    print(f"Rule baseline NDCG@10:      {rule_ndcg:.4f}", flush=True)
    print(f"Two-tower vs rule delta:    {tt_ndcg - rule_ndcg:+.4f}", flush=True)

    # Fusion sweep
    print("\n=== Fusion: rules + two-tower ===", flush=True)
    for tt_w in [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]:
        fused = []
        for row in sparse_valid.itertuples(index=False):
            raw = row.item_seq_raw
            w = base_cold if (pd.isna(raw) or str(raw).strip() == "") else base_hw
            rule_pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)
            tt_pred = []
            if row.uid in user_emb_preds:
                sims = tmat @ user_emb_preds[row.uid]
                tt_pred = [target_ids[idx] for idx in np.argsort(sims)[-100:][::-1]]
            scores = Counter()
            for rank, iid in enumerate(rule_pred, 1):
                scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(tt_pred, 1):
                scores[iid] += tt_w / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            if row.target_iid in pred10:
                rank = pred10.index(row.target_iid) + 1
                fused.append(1.0 / math.log2(rank + 1))
            else:
                fused.append(0.0)
        nd = float(np.mean(fused))
        print(f"  tt_w={tt_w:>4.1f} NDCG={nd:.4f} delta={nd-rule_ndcg:+.4f}", flush=True)

    # Bucket breakdown at best weight
    best_tt_w = 0.2
    by_bucket = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for row in sparse_valid.itertuples(index=False):
        raw = row.item_seq_raw
        w = base_cold if (pd.isna(raw) or str(raw).strip() == "") else base_hw
        rule_pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)
        tt_pred = []
        if row.uid in user_emb_preds:
            sims = tmat @ user_emb_preds[row.uid]
            tt_pred = [target_ids[idx] for idx in np.argsort(sims)[-100:][::-1]]
        scores = Counter()
        for rank, iid in enumerate(rule_pred, 1):
            scores[iid] += 1.0 / math.log2(rank + 1)
        for rank, iid in enumerate(tt_pred, 1):
            scores[iid] += best_tt_w / math.log2(rank + 1)
        pred10 = [iid for iid, _ in scores.most_common(10)]

        b = "len1" if len(_split_seq(raw)) == 1 else "len2_3" if 2 <= len(_split_seq(raw)) <= 3 else "len4p"
        if pd.isna(raw) or str(raw).strip() == "":
            b = "empty"
        if row.target_iid in pred10:
            rank = pred10.index(row.target_iid) + 1
            by_bucket[b].append(1.0 / math.log2(rank + 1))
        else:
            by_bucket[b].append(0.0)
    print(f"\n  Bucket breakdown (tt_w={best_tt_w}):")
    for b in ["empty", "len1", "len2_3", "len4p"]:
        avg = float(np.mean(by_bucket[b])) if by_bucket[b] else 0.0
        print(f"    {b}: {avg:.4f} (n={len(by_bucket[b])})", flush=True)


if __name__ == "__main__":
    main()
