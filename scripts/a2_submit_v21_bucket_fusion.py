"""Generate A2 v21 bucket-specific fusion candidate.

This is the full-data counterpart of remote validation script
``a2_fusion_search_v21_bucket.py``. It preserves the v20 rank-list sources and
changes only the final fusion weights by history-length bucket.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _add_uid_features,
    _augment_sparse_training,
    _build_feature_bridge_index,
    _build_item_feature_bridge,
    _build_models,
    _cold_start_predictions,
    _cold_start_xgb_predictions,
    _fit_cold_start_classifier,
    _fit_cold_start_xgb,
    _fit_sequence_xgb_classifier,
    _fuse_ranked_lists,
    _item_feature_index,
    _score_user,
    _sequence_feature_frame,
    _sequence_xgb_predictions,
    _split_seq,
)
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb


ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}
BUCKET_FUSION_WEIGHTS = {
    "empty": {"v15": 0.6, "base": 0.2, "student": 6.0, "gru": 0.0, "two_stage": 0.4},
    "len1": {"v15": 0.8, "base": 0.4, "student": 4.0, "gru": 0.0, "two_stage": 0.4},
    "len2_3": {"v15": 1.0, "base": 0.3, "student": 4.0, "gru": 0.2, "two_stage": 1.2},
    "len4p": {"v15": 0.7, "base": 0.0, "student": 4.0, "gru": 0.0, "two_stage": 0.6},
}
BEST_CONFIG = {
    "sequence_xgb_aug_seeds": [2026, 19],
    "sequence_xgb_weights": [0.2, 0.2],
    "weights": {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.05, "user_pair": 0.2, "user_group": 5.0, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0, "novelty": 0.0, "group_pop": 1.0, "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0},
        "history": {"last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 5.5, "diffusion": 0.0, "novelty": 0.0, "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0},
    },
}


def _fit_cold_start_xgb_cpu(train: pd.DataFrame, user: pd.DataFrame) -> dict:
    train_user = _add_uid_features(train.merge(user, on="uid", how="left"))
    feature_cols = [
        col
        for col in train_user.columns
        if col.startswith("u_cat_") or col.startswith("uid_mod_") or col.startswith("uid_bin_")
    ]
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(train_user[feature_cols].astype(str))
    x_uid = train_user[["uid_num"]].to_numpy(dtype=np.float32) / 50000.0
    x_train = np.hstack([x_uid, x_cat]).astype(np.float32)
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_user["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=650,
        max_depth=5,
        learning_rate=0.035,
        subsample=0.92,
        colsample_bytree=0.92,
        min_child_weight=1.5,
        reg_lambda=3.0,
        reg_alpha=0.05,
        tree_method="hist",
        device="cpu",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train, verbose=False)
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder, "feature_cols": feature_cols}


def _fit_sequence_xgb_classifier_cpu(train: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame) -> dict:
    features, cat_cols, num_cols = _sequence_feature_frame(train, user, item)
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    x_cat = encoder.fit_transform(features[cat_cols].astype(str))
    x_num = features[num_cols].to_numpy(dtype=np.float32)
    x_train = np.hstack([x_num, x_cat]).astype(np.float32)
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(features["target_iid"].astype(str))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        n_estimators=360,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2.0,
        reg_lambda=4.0,
        reg_alpha=0.1,
        tree_method="hist",
        device="cpu",
        eval_metric="mlogloss",
        n_jobs=4,
        random_state=2026,
    )
    model.fit(x_train, y_train, verbose=False)
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder, "cat_cols": cat_cols, "num_cols": num_cols}


def bucket(raw_str: object) -> str:
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def fuse_rank_lists(lists: list[tuple[list[str], float]], top_k: int = 10) -> list[str]:
    scores: Counter[str] = Counter()
    for items, weight in lists:
        if weight <= 0:
            continue
        for rank, iid in enumerate(items, 1):
            scores[str(iid)] += weight / math.log2(rank + 1)
    return [iid for iid, _ in scores.most_common(top_k)]


def read_rank_csv(path: Path) -> dict[str, list[str]]:
    frame = pd.read_csv(path)
    return {
        str(row.uid): [p.strip() for p in str(row.prediction).split(",") if p.strip()]
        for row in frame.itertuples(index=False)
    }


def main() -> None:
    data_dir = ROOT / "data" / "rec_data"
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))
    test_user = test.merge(user, on="uid", how="left")
    print(f"Train={len(train)} Test={len(test)} Items={len(item)}", flush=True)

    print("Loading v15 rank lists...", flush=True)
    v15_preds = read_rank_csv(ROOT / "submission" / "A2_v15.csv")

    print("Building production base rank lists...", flush=True)
    models = _build_models(train, user, item)
    bridge = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    all_items = item["iid"].tolist()
    cold_model = _fit_cold_start_classifier(train, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb_cpu(train, user)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(train, test, aug_seed, repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier_cpu(seq_train, user, item))

    empty_users = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    non_empty = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    cold_preds = _cold_start_predictions(cold_model, empty_users, 100) if not empty_users.empty else {}
    cold_xgb_preds = _cold_start_xgb_predictions(cold_xgb_model, empty_users, 100) if not empty_users.empty else {}
    seq_preds_list = []
    if not non_empty.empty:
        seq_preds_list = [_sequence_xgb_predictions(mp, non_empty, user, item, 100) for mp in sequence_models]

    base_preds: dict[str, list[str]] = {}
    for row in test_user.itertuples(index=False):
        uid = str(row.uid)
        rp = _score_user(row, models, item, item_index, top_items, 100, BEST_CONFIG["weights"])
        if row.uid in cold_preds:
            ranked = [(cold_preds[row.uid], 1.5), (rp, 1.0)]
            if row.uid in cold_xgb_preds:
                ranked.append((cold_xgb_preds[row.uid], 1.2))
            base_preds[uid] = _fuse_ranked_lists(ranked, 100)
        elif seq_preds_list and row.uid in seq_preds_list[0]:
            ranked = [(rp, 1.0)]
            for sp, sw in zip(seq_preds_list, BEST_CONFIG["sequence_xgb_weights"]):
                if sw:
                    ranked.append((sp[row.uid], sw))
            base_preds[uid] = _fuse_ranked_lists(ranked, 100)
        else:
            base_preds[uid] = rp[:100]
    print(f"Base rank lists: {len(base_preds)}", flush=True)

    print("Building student rank lists...", flush=True)
    import torch
    import torch.nn as nn

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(user[user_cols])
    input_dim = ohe.transform([user.iloc[0][user_cols]]).shape[1]
    target_ids = sorted(target_items)

    class StudentNet(nn.Module):
        def __init__(self, inp_dim: int, num_targs: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(inp_dim, 128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, num_targs),
            )

        def forward(self, x):
            return self.net(x)

    student = StudentNet(input_dim, len(target_ids))
    state = torch.load(str(ROOT / "models" / "cold_student.pt"), map_location="cpu", weights_only=True)
    student.load_state_dict(state)
    student.eval()
    X_user = ohe.transform(test_user[user_cols])
    with torch.no_grad():
        student_scores = student(torch.from_numpy(X_user).float()).numpy()
    student_preds = {}
    for idx, row in enumerate(test_user.itertuples(index=False)):
        top = np.argsort(student_scores[idx])[-100:][::-1]
        student_preds[str(row.uid)] = [target_ids[j] for j in top]
    print(f"Student rank lists: {len(student_preds)}", flush=True)

    print("Training GRU and two-stage rank lists...", flush=True)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.get_logger().setLevel("ERROR")
    max_len, embed_dim, gru_units = 50, 64, 64
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__": 0}
    idx_to_iid = {0: "__pad__"}
    for idx, iid in enumerate(all_iids, 1):
        iid_to_idx[iid] = idx
        idx_to_iid[idx] = iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    def prep_seq(frame: pd.DataFrame) -> np.ndarray:
        x = np.zeros((len(frame), max_len), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw:
                seq = [iid_to_idx.get(iid, 0) for iid in raw[-max_len:]]
                x[i, :len(seq)] = seq
        return x

    def enc_u(frame: pd.DataFrame) -> np.ndarray:
        return ohe.transform(frame[user_cols])

    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prep_seq(aug_train)
    X_feat = enc_u(aug_train.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_train["target_iid"]], dtype=np.int32)
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]

    item_emb = layers.Embedding(input_dim=vocab_size, output_dim=96)
    si = keras.Input(shape=(max_len,), dtype=tf.int32)
    se = item_emb(si)
    bg = layers.Bidirectional(layers.GRU(gru_units, return_sequences=False, dropout=0.2))(se)
    fi = keras.Input(shape=(input_dim,), dtype=tf.float32)
    fd = layers.Dropout(0.1)(layers.Dense(32, activation="relu")(fi))
    co = layers.Concatenate()([bg, fd])
    x = layers.Dropout(0.1)(layers.Dense(96, activation="relu")(co))
    fe = layers.Dense(embed_dim)(x)
    ne = keras.layers.UnitNormalization(axis=1)(fe)
    scores = layers.Dense(units=vocab_size, use_bias=False)(ne)
    gru_model = keras.Model(inputs=[si, fi], outputs=scores)
    gru_model.compile(optimizer=keras.optimizers.Adam(0.001), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    gru_model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    logits = gru_model.predict([prep_seq(test_user), enc_u(test_user)], verbose=0, batch_size=256)
    gru_preds = {}
    for i, row in enumerate(test_user.itertuples(index=False)):
        gs = {tidx: logits[i][tidx] for tidx in target_indices}
        gru_preds[str(row.uid)] = [idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]]
    print(f"GRU rank lists: {len(gru_preds)}", flush=True)

    item_to_cat = dict(zip(item["iid"].astype(str), item["i_cat_01"]))
    cat_to_items: dict[int, list[str]] = defaultdict(list)
    for iid, cat in item_to_cat.items():
        if iid in target_items:
            cat_to_items[int(cat)].append(iid)
    num_cats = int(item["i_cat_01"].max()) + 1

    def build_2stage(seed: int):
        tf.random.set_seed(seed)
        ie = layers.Embedding(vocab_size, 96)
        si2 = keras.Input((max_len,), dtype=tf.int32)
        se2 = ie(si2)
        bg2 = layers.Bidirectional(layers.GRU(64, return_sequences=False, dropout=0.2))(se2)
        fi2 = keras.Input((input_dim,), dtype=tf.float32)
        fd2 = layers.Dense(32, activation="relu")(fi2)
        co2 = layers.Concatenate()([bg2, fd2])
        x2 = layers.Dense(64, activation="relu")(co2)
        x2 = layers.Dropout(0.2)(x2)
        fe2 = layers.Dense(96)(x2)
        ne2 = keras.layers.UnitNormalization(axis=1)(fe2)
        cat_out = layers.Dense(num_cats, name="cat")(ne2)
        item_out = layers.Dense(vocab_size, use_bias=False, name="item")(ne2)
        model = keras.Model([si2, fi2], [cat_out, item_out])
        model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss={"cat": keras.losses.SparseCategoricalCrossentropy(from_logits=True), "item": keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
            loss_weights={"cat": 0.5, "item": 1.0},
        )
        return model

    y_cat = np.array([int(item_to_cat.get(str(t), 0)) for t in aug_train["target_iid"]], dtype=np.int32)
    all_cat_logits = []
    all_item_logits = []
    for seed in [2026, 42, 123]:
        print(f"  two-stage seed={seed}", flush=True)
        model = build_2stage(seed)
        model.fit([X_seq, X_feat], {"cat": y_cat, "item": y}, epochs=20, batch_size=256, callbacks=cb, verbose=0)
        cat_logits, item_logits = model.predict([prep_seq(test_user), enc_u(test_user)], verbose=0, batch_size=256)
        all_cat_logits.append(cat_logits)
        all_item_logits.append(item_logits)
    avg_cat = np.mean(all_cat_logits, axis=0)
    avg_item = np.mean(all_item_logits, axis=0)
    two_stage_preds = {}
    for idx, row in enumerate(test_user.itertuples(index=False)):
        c_probs = np.exp(avg_cat[idx] - avg_cat[idx].max())
        c_probs /= c_probs.sum()
        top_cats = np.argsort(c_probs)[-3:][::-1]
        item_scores = {}
        for cat in top_cats:
            for iid in cat_to_items.get(int(cat), []):
                item_idx = iid_to_idx.get(iid, 0)
                if item_idx > 0:
                    item_scores[iid] = avg_item[idx][item_idx]
        two_stage_preds[str(row.uid)] = [iid for iid, _ in sorted(item_scores.items(), key=lambda item_score: -item_score[1])[:100]]
    print(f"Two-stage rank lists: {len(two_stage_preds)}", flush=True)

    out_path = ROOT / "submission" / "A2_v21_bucket_fusion.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for row in test_user.itertuples(index=False):
            uid = str(row.uid)
            bkt = bucket(row.item_seq_raw)
            weights = BUCKET_FUSION_WEIGHTS[bkt]
            base = base_preds.get(uid, [])
            if bkt == "empty":
                v15 = fuse_rank_lists([(base, 1.0), (student_preds.get(uid, []), 5.0)], 10)
                lists = [
                    (v15, weights["v15"]),
                    (base, weights["base"]),
                    (student_preds.get(uid, []), weights["student"]),
                ]
            else:
                v15 = fuse_rank_lists([(base, 1.0), (gru_preds.get(uid, []), ADAPTIVE_WEIGHTS.get(bkt, 1.0))], 10)
                lists = [
                    (v15, weights["v15"]),
                    (base, weights["base"]),
                    (gru_preds.get(uid, []), weights["gru"]),
                    (two_stage_preds.get(uid, []), weights["two_stage"]),
                ]
            writer.writerow([uid, ",".join(fuse_rank_lists(lists, 10))])
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
