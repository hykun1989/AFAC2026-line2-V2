"""
Train 5 student models with different seeds, ensemble predictions.
Then evaluate on cold-start validation.
"""
from __future__ import annotations

import math
import os
import sys
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import _split_seq, _sparsify_validation, _augment_sparse_training
from sklearn.preprocessing import OneHotEncoder


class StudentNet(nn.Module):
    def __init__(self, input_dim, num_targets, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden//2, num_targets),
        )
    def forward(self, x): return self.net(x)


def train_student(X, T, y, target_ids, input_dim, seed, hidden=128, epochs=50):
    """Train one student with given seed. Returns (model, cold_ndcg)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    student = StudentNet(input_dim, len(target_ids), hidden).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.001, weight_decay=1e-5)
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    ce_loss = nn.CrossEntropyLoss()

    dataset = TensorDataset(X, T, y)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)
    TEMP = 4.0

    for epoch in range(epochs):
        student.train()
        total_loss = 0
        for xb, tb, yb in loader:
            xb, tb, yb = xb.to(device), tb.to(device), yb.to(device)
            optimizer.zero_grad()
            slog = student(xb)
            loss1 = kl_loss(nn.functional.log_softmax(slog / TEMP, 1), nn.functional.softmax(tb / TEMP, 1)) * TEMP * TEMP
            loss2 = ce_loss(slog, yb)
            loss = 0.5 * loss1 + 0.5 * loss2
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
    return student


def main():
    data_dir = Path("data/rec_data")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))
    target_ids = sorted(target_items)

    print("Loading teacher GRU4Rec and generating logits...", flush=True)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")

    MAX_LEN, EMBED_DIM, GRU_UNITS = 50, 64, 64
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}; idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, start=1): iid_to_idx[iid] = idx; idx_to_iid[idx] = iid
    vocab_size = len(iid_to_idx)
    target_idx_list = sorted({iid_to_idx[t] for t in target_items if t in iid_to_idx})

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    input_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    print(f"  Input dim: {input_dim}, Targets: {len(target_ids)}", flush=True)

    def prep_seq(frame):
        X = np.zeros((len(frame), MAX_LEN), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw: seq = [iid_to_idx.get(iid, 0) for iid in raw[-MAX_LEN:]]; X[i, :len(seq)] = seq
        return X
    def enc_u(frame): return ohe.transform(frame[user_cols])

    # Teacher GRU4Rec
    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prep_seq(aug_train)
    X_feat = enc_u(aug_train.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)

    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM)
    si = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
    se = item_emb(si); bg = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(se)
    fi = keras.Input(shape=(input_dim,), dtype=tf.float32)
    fd = layers.Dense(32, activation="relu")(fi)
    co = layers.Concatenate()([bg, fd]); x = layers.Dense(64, activation="relu")(co)
    fe = layers.Dense(EMBED_DIM)(x); ne = keras.layers.UnitNormalization(axis=1)(fe)
    scores = layers.Dense(units=vocab_size, use_bias=False)(ne)
    teacher = keras.Model(inputs=[si, fi], outputs=scores)
    teacher.compile(optimizer=keras.optimizers.Adam(0.001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    teacher.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    print("  Teacher trained!", flush=True)

    # Teacher logits for ALL training users
    train_user = train.merge(user, on="uid", how="left")
    teacher_logits = teacher.predict([prep_seq(train), enc_u(train_user)], verbose=0, batch_size=256)
    teacher_target_logits = teacher_logits[:, target_idx_list]
    print(f"  Teacher logits: {teacher_target_logits.shape}", flush=True)

    # Training data for students
    X_all = torch.from_numpy(enc_u(train_user)).float()
    T_all = torch.from_numpy(teacher_target_logits).float()
    y_all = torch.from_numpy(np.array([target_idx_list.index(iid_to_idx.get(str(t)))
                                        for t in train["target_iid"]], dtype=np.int64))

    # Also prepare data for the ORIGINAL student size (128 hidden)
    # Train 5 students with different seeds (larger model: 256 hidden)
    print("\nTraining 5-student ensemble (hidden=256)...", flush=True)
    SEEDS = [2026, 42, 123, 456, 789]
    students = []

    for seed in SEEDS:
        print(f"  Training student seed={seed}...", flush=True)
        s = train_student(X_all, T_all, y_all, target_ids, input_dim, seed, hidden=256, epochs=50)
        students.append(s)
        print(f"    Done.", flush=True)

    # Save ensemble
    torch.save([s.state_dict() for s in students], ROOT / "models" / "student_ensemble.pt")
    with open(ROOT / "models" / "student_ensemble_meta.pkl", "wb") as f:
        pickle.dump({"target_ids": target_ids, "input_dim": input_dim, "seeds": SEEDS}, f)
    print(f"\nEnsemble saved to models/student_ensemble.pt", flush=True)

    # Evaluate on cold-start validation
    print("\nEvaluating on cold-start validation...", flush=True)
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1200, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    cold_users = sparse_valid[pd.isna(sparse_valid["item_seq_raw"]) |
                              sparse_valid["item_seq_raw"].astype(str).str.strip().eq("")]
    print(f"  Cold users: {len(cold_users)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_cold = torch.from_numpy(enc_u(cold_users)).float().to(device)

    # Evaluate individual students and ensemble
    all_student_scores = []
    for s in students:
        s.to(device).eval()
        with torch.no_grad():
            scores = s(X_cold).cpu().numpy()
        all_student_scores.append(scores)

    # Ensemble: average probabilities (softmax)
    all_probs = []
    for scores in all_student_scores:
        # Convert logits to probabilities
        exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        all_probs.append(probs)
    ensemble_probs = np.mean(all_probs, axis=0)

    import math
    def compute_ndcg(scores_matrix):
        ndcg_list = []
        for idx, row in enumerate(cold_users.itertuples(index=False)):
            top10_idx = np.argsort(scores_matrix[idx])[-10:][::-1]
            top10 = [target_ids[i] for i in top10_idx]
            try:
                rank = top10.index(row.target_iid) + 1
                ndcg_list.append(1.0 / math.log2(rank + 1))
            except ValueError:
                ndcg_list.append(0.0)
        return float(np.mean(ndcg_list))

    print(f"\n  Results:", flush=True)
    for i, (seed, scores) in enumerate(zip(SEEDS, all_student_scores)):
        nd = compute_ndcg(scores)
        print(f"    Student seed={seed}: cold NDCG={nd:.4f}", flush=True)

    ensemble_ndcg = compute_ndcg(ensemble_probs)
    print(f"    Ensemble (5 models): cold NDCG={ensemble_ndcg:.4f}", flush=True)

    # Compare with single original student
    # Load original student
    orig_student = StudentNet(input_dim, len(target_ids), hidden=128)
    orig_state = torch.load(ROOT / "models" / "cold_student.pt", map_location="cpu", weights_only=True)
    orig_student.load_state_dict(orig_state)
    orig_student.to(device).eval()
    with torch.no_grad():
        orig_scores = orig_student(X_cold).cpu().numpy()
    orig_ndcg = compute_ndcg(orig_scores)
    print(f"    Original (128, single): cold NDCG={orig_ndcg:.4f}", flush=True)
    print(f"    Ensemble improvement: {ensemble_ndcg - orig_ndcg:+.4f}", flush=True)

    # Save ensemble predictions for later use
    np.save(ROOT / "models" / "ensemble_cold_preds.npy", ensemble_probs)
    pd.DataFrame({"uid": cold_users["uid"].values}).to_csv(ROOT / "models" / "ensemble_cold_uids.csv", index=False)


if __name__ == "__main__":
    main()
