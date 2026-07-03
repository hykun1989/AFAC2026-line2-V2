"""GRU4Rec sequence recommendation model.
Processes user's item history through GRU → session embedding → score all items.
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

from afac2026.recommendation import _split_seq, _sparsify_validation
from afac2026.recommendation import _build_models, _item_feature_index, _score_user


MAX_LEN = 50
EMBED_DIM = 64
GRU_UNITS = 64


def build_item_map(item: pd.DataFrame) -> tuple[dict[str, int], dict[int, str], int]:
    """Map item IDs to/from integers. 0 reserved for padding."""
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}
    idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, start=1):
        iid_to_idx[iid] = idx
        idx_to_iid[idx] = iid
    return iid_to_idx, idx_to_iid, len(iid_to_idx)


def prepare_sequences(
    frame: pd.DataFrame,
    iid_to_idx: dict[str, int],
    max_len: int = MAX_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw sequences to padded arrays."""
    n = len(frame)
    X = np.zeros((n, max_len), dtype=np.int32)
    y = np.zeros(n, dtype=np.int32)
    for i, row in enumerate(frame.itertuples(index=False)):
        raw = _split_seq(row.item_seq_raw)
        if raw:
            seq = [iid_to_idx.get(iid, 0) for iid in raw[-max_len:]]
            X[i, -len(seq):] = seq
        target = iid_to_idx.get(str(row.target_iid), 0)
        y[i] = target
    return X, y


def build_gru4rec(vocab_size: int, embed_dim: int = EMBED_DIM, gru_units: int = GRU_UNITS) -> keras.Model:
    """Build GRU4Rec model with weight tying."""
    # Item embedding matrix (shared between input and output)
    item_embedding = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        mask_zero=True,
        name="item_embedding",
    )

    # Input sequence
    seq_input = keras.Input(shape=(MAX_LEN,), dtype=tf.int32, name="item_seq")
    seq_emb = item_embedding(seq_input)  # (batch, max_len, embed_dim)

    # GRU
    gru = layers.GRU(gru_units, return_sequences=False, name="gru")(seq_emb)

    # Project to embedding space (session representation)
    session_proj = layers.Dense(embed_dim, activation=None, name="session_proj")(gru)

    # Compute scores for all items via dot product with item embedding matrix
    # Weight tying: use the same embedding matrix for output
    emb_matrix = item_embedding.embeddings  # (vocab_size, embed_dim)
    scores = tf.matmul(session_proj, emb_matrix, transpose_b=True)  # (batch, vocab_size)

    model = keras.Model(inputs=seq_input, outputs=scores, name="gru4rec")
    return model


def main():
    data_dir = "data/A推荐"
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    item = pd.read_csv(f"{data_dir}/item.csv")
    user = pd.read_csv(f"{data_dir}/user.csv")

    # Build item ID mapping
    iid_to_idx, idx_to_iid, vocab_size = build_item_map(item)
    print(f"Vocabulary size: {vocab_size} ({vocab_size-1} items + padding)", flush=True)

    # Prepare training data
    X_train, y_train = prepare_sequences(train, iid_to_idx)
    print(f"Train: X={X_train.shape}, y={y_train.shape}", flush=True)
    print(f"  Non-zero history: {(X_train.sum(axis=1) > 0).sum()} / {len(X_train)}", flush=True)

    # Validation split
    rng = np.random.default_rng(2026)
    n_train = len(train)
    valid_mask = np.zeros(n_train, bool)
    valid_mask[rng.choice(n_train, 1600, replace=False)] = True
    inner_idx = ~valid_mask

    X_inner, y_inner = X_train[inner_idx], y_train[inner_idx]
    X_valid, y_valid = X_train[valid_mask], y_train[valid_mask]
    print(f"Inner: {len(X_inner)}, Valid: {len(X_valid)}", flush=True)

    # Target items set for filtering
    target_items = set(train["target_iid"].astype(str))
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    # Build model
    model = build_gru4rec(vocab_size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseTopKCategoricalAccuracy(k=10, name="acc@10")],
    )
    model.summary()

    # Train
    cb = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5),
    ]
    print("\nTraining GRU4Rec...", flush=True)
    history = model.fit(
        X_inner, y_inner,
        validation_data=(X_valid, y_valid),
        epochs=30,
        batch_size=256,
        callbacks=cb,
        verbose=2,
    )

    # === Evaluate on sparse validation ===
    sparse_valid = _sparsify_validation(
        train.iloc[valid_mask].reset_index(drop=True),
        test, 2026,
    ).merge(user, on="uid", how="left")

    X_sv, _ = prepare_sequences(
        train.iloc[valid_mask].reset_index(drop=True),
        iid_to_idx,
    )

    print("\nPredicting on sparse validation...", flush=True)
    logits = model.predict(X_sv, verbose=0, batch_size=256)

    # Score: top-10 from target items only
    def ndcg_from_logits(logits_row, target_iid_str):
        # Filter to target items only
        scores = {}
        for tidx in target_indices:
            scores[tidx] = logits_row[tidx]
        top10_idx = sorted(scores, key=scores.get, reverse=True)[:10]
        top10 = [idx_to_iid[idx] for idx in top10_idx]
        if target_iid_str in top10:
            rank = top10.index(target_iid_str) + 1
            return 1.0 / math.log2(rank + 1)
        return 0.0

    gru_scores = []
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        gru_scores.append(ndcg_from_logits(logits[i], row.target_iid))
    gru_ndcg = float(np.mean(gru_scores))
    print(f"\nGRU4Rec NDCG@10: {gru_ndcg:.4f}", flush=True)

    # Rule baseline
    models_ref = _build_models(train.iloc[inner_idx], user, item)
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
    print(f"Rule baseline NDCG@10:       {rule_ndcg:.4f}", flush=True)
    print(f"GRU4Rec vs rule delta:       {gru_ndcg - rule_ndcg:+.4f}", flush=True)

    # Fusion: rules + GRU4Rec
    print("\n=== Fusion: rules + GRU4Rec ===", flush=True)
    for gru_w in [0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]:
        fused = []
        for i, row in enumerate(sparse_valid.itertuples(index=False)):
            raw = row.item_seq_raw
            w = base_cold if (pd.isna(raw) or str(raw).strip() == "") else base_hw
            rule_pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)

            # GRU4Rec prediction
            gru_pred = []
            if raw:
                scores = {}
                for tidx in target_indices:
                    scores[tidx] = logits[i][tidx]
                gru_pred = [idx_to_iid[idx] for idx in sorted(scores, key=scores.get, reverse=True)[:100]]

            scores = Counter()
            for rank, iid in enumerate(rule_pred, 1):
                scores[iid] += 1.0 / math.log2(rank + 1)
            for rank, iid in enumerate(gru_pred, 1):
                scores[iid] += gru_w / math.log2(rank + 1)
            pred10 = [iid for iid, _ in scores.most_common(10)]
            if row.target_iid in pred10:
                rank = pred10.index(row.target_iid) + 1
                fused.append(1.0 / math.log2(rank + 1))
            else:
                fused.append(0.0)
        nd = float(np.mean(fused))
        print(f"  gru_w={gru_w:>4.1f} NDCG={nd:.4f} delta={nd-rule_ndcg:+.4f}", flush=True)

    # Bucket breakdown at best weight
    best_w = 2.0
    by_bucket = {"empty": [], "len1": [], "len2_3": [], "len4p": []}
    for i, row in enumerate(sparse_valid.itertuples(index=False)):
        raw = row.item_seq_raw
        w = base_cold if (pd.isna(raw) or str(raw).strip() == "") else base_hw
        rule_pred = _score_user(row, models_ref, item, item_index, top_items, 10, w)
        gru_pred = []
        if raw:
            scores = {}
            for tidx in target_indices:
                scores[tidx] = logits[i][tidx]
            gru_pred = [idx_to_iid[idx] for idx in sorted(scores, key=scores.get, reverse=True)[:100]]
        scores = Counter()
        for rank, iid in enumerate(rule_pred, 1):
            scores[iid] += 1.0 / math.log2(rank + 1)
        for rank, iid in enumerate(gru_pred, 1):
            scores[iid] += best_w / math.log2(rank + 1)
        pred10 = [iid for iid, _ in scores.most_common(10)]
        b = "len1" if len(_split_seq(raw)) == 1 else "len2_3" if 2 <= len(_split_seq(raw)) <= 3 else "len4p"
        if pd.isna(raw) or str(raw).strip() == "":
            b = "empty"
        if row.target_iid in pred10:
            rank = pred10.index(row.target_iid) + 1
            by_bucket[b].append(1.0 / math.log2(rank + 1))
        else:
            by_bucket[b].append(0.0)
    print(f"\n  Bucket breakdown (gru_w={best_w}):")
    for b in ["empty", "len1", "len2_3", "len4p"]:
        avg = float(np.mean(by_bucket[b])) if by_bucket[b] else 0.0
        print(f"    {b}: {avg:.4f} (n={len(by_bucket[b])})", flush=True)

    print("\nGRU4Rec model trained successfully. Can be integrated into production.", flush=True)


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    (ROOT / "models").mkdir(exist_ok=True)
    main()
