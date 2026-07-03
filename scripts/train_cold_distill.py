"""
Cold-start knowledge distillation for V7.
Teacher: GRU4Rec (trained on full history) - already have this.
Student: MLP that uses only user features → predicts Teacher's output distribution.
Target: cold-start users from 0.35 NDCG → 0.50+ NDCG.
"""
from __future__ import annotations

import math
import os
import sys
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
    """Student network: user features → scores for 235 target items."""
    def __init__(self, input_dim: int, num_targets: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_targets),
        )

    def forward(self, x):
        return self.net(x)


def main():
    data_dir = Path("data/rec_data")
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))
    target_ids = sorted(target_items)

    print("Loading GRU4Rec teacher...", flush=True)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")

    MAX_LEN, EMBED_DIM, GRU_UNITS = 50, 64, 64
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}; idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, start=1): iid_to_idx[iid] = idx; idx_to_iid[idx] = iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}
    target_idx_list = sorted(target_indices)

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
    input_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    print(f"Input dim: {input_dim}, Target items: {len(target_ids)}", flush=True)

    def enc_u(frame): return ohe.transform(frame[user_cols])

    # Build teacher GRU
    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM)
    si = keras.Input(shape=(MAX_LEN,), dtype=tf.int32)
    se = item_emb(si)
    bg = layers.Bidirectional(layers.GRU(GRU_UNITS, return_sequences=False))(se)
    fi = keras.Input(shape=(input_dim,), dtype=tf.float32)
    fd = layers.Dense(32, activation="relu")(fi)
    co = layers.Concatenate()([bg, fd])
    x = layers.Dense(64, activation="relu")(co)
    fe = layers.Dense(EMBED_DIM)(x)
    ne = keras.layers.UnitNormalization(axis=1)(fe)
    scores = layers.Dense(units=vocab_size, use_bias=False)(ne)
    teacher = keras.Model(inputs=[si, fi], outputs=scores)

    # Train teacher on augmented data
    print("Training teacher GRU4Rec...", flush=True)
    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prep_seq(aug_train)
    X_feat = enc_u(aug_train.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)
    teacher.compile(optimizer=keras.optimizers.Adam(0.001),
                    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    teacher.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    print("Teacher trained!", flush=True)

    # Generate teacher logits for ALL training users
    print("Generating teacher soft targets...", flush=True)
    train_user = train.merge(user, on="uid", how="left")
    X_seq_all = prep_seq(train)
    X_feat_all = enc_u(train_user)
    teacher_logits = teacher.predict([X_seq_all, X_feat_all], verbose=0, batch_size=256)
    # Extract only target item scores
    teacher_target_logits = teacher_logits[:, target_idx_list]  # (n, 235)

    # Train student: user features → teacher logits (distillation)
    print("Training student (distillation)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}", flush=True)

    student = StudentNet(input_dim, len(target_ids)).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.001, weight_decay=1e-5)
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    ce_loss = nn.CrossEntropyLoss()

    X_stu = torch.from_numpy(X_feat_all).float()
    T_logits = torch.from_numpy(teacher_target_logits).float()
    y_stu = torch.from_numpy(np.array([target_idx_list.index(iid_to_idx.get(str(t)))
                                        for t in train["target_iid"]], dtype=np.int64))

    dataset = TensorDataset(X_stu, T_logits, y_stu)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    TEMP = 4.0
    for epoch in range(50):
        student.train()
        total_loss = 0
        for xb, tb, yb in loader:
            xb, tb, yb = xb.to(device), tb.to(device), yb.to(device)
            optimizer.zero_grad()
            slog = student(xb)
            # Distillation loss: KL(teacher_softmax(T) || student_log_softmax(T))
            loss1 = kl_loss(
                nn.functional.log_softmax(slog / TEMP, dim=1),
                nn.functional.softmax(tb / TEMP, dim=1),
            ) * TEMP * TEMP
            # CE loss against hard targets
            loss2 = ce_loss(slog, yb)
            loss = 0.5 * loss1 + 0.5 * loss2
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 9:
            print(f"  Epoch {epoch+1}: loss={total_loss/len(loader):.4f}", flush=True)

    # Evaluate on cold-start validation
    print("\nEvaluating on cold-start validation...", flush=True)
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), 1200, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")

    # Cold users only
    cold_users = sparse_valid[pd.isna(sparse_valid["item_seq_raw"]) |
                              sparse_valid["item_seq_raw"].astype(str).str.strip().eq("")]
    print(f"  Cold users: {len(cold_users)}", flush=True)

    X_cold = torch.from_numpy(enc_u(cold_users)).float().to(device)
    student.eval()
    with torch.no_grad():
        student_scores = student(X_cold).cpu().numpy()

    # NDCG for student
    student_ndcg = []
    for idx, row in enumerate(cold_users.itertuples(index=False)):
        pred_scores = student_scores[idx]
        top10_idx = np.argsort(pred_scores)[-10:][::-1]
        top10 = [target_ids[i] for i in top10_idx]
        try:
            rank = top10.index(row.target_iid) + 1
            student_ndcg.append(1.0 / math.log2(rank + 1))
        except ValueError:
            student_ndcg.append(0.0)
    student_ndcg_val = float(np.mean(student_ndcg))
    print(f"  Student cold NDCG@10: {student_ndcg_val:.4f}", flush=True)

    # Compare with rule-based cold
    from afac2026.recommendation import _build_models, _score_user, _item_feature_index, _build_item_feature_bridge, _build_feature_bridge_index
    models_ref = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models_ref["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models_ref["item_lookup"] = bridge["item_lookup"]; models_ref["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid,_ in models_ref["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    cold_w = {"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    rule_ndcg = []
    for row in cold_users.itertuples(index=False):
        pred = _score_user(row, models_ref, item, item_index, top_items, 10, cold_w)
        try:
            rank = pred.index(row.target_iid) + 1
            rule_ndcg.append(1.0 / math.log2(rank + 1))
        except ValueError:
            rule_ndcg.append(0.0)
    rule_ndcg_val = float(np.mean(rule_ndcg))
    print(f"  Rule cold NDCG@10:     {rule_ndcg_val:.4f}", flush=True)
    print(f"  Improvement:          {student_ndcg_val - rule_ndcg_val:+.4f}", flush=True)

    # Save student model
    torch.save(student.state_dict(), ROOT / "models" / "cold_student.pt")
    with open(ROOT / "models" / "student_meta.pkl", "wb") as f:
        import pickle
        pickle.dump({"target_ids": target_ids, "input_dim": input_dim}, f)
    print(f"\nStudent saved to models/cold_student.pt", flush=True)


if __name__ == "__main__":
    main()
