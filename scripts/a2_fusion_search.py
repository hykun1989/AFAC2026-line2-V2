"""A2 rank-list fusion search on the aligned validation split.

This script does not overwrite submissions. It rebuilds validation-time rank
lists for the current v15 route and selected enhancement branches, then searches
rank-list fusion weights by NDCG@10.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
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
    _sequence_xgb_predictions,
    _sparsify_validation,
    _split_seq,
)
from sklearn.preprocessing import OneHotEncoder


ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}
BEST_CONFIG = {
    "sequence_xgb_aug_seeds": [2026, 19],
    "sequence_xgb_weights": [0.2, 0.2],
    "weights": {
        "cold": {"last": 0.0, "seq": 0.0, "count": 0.0, "seen_self": 0.0, "user": 0.05, "user_pair": 0.2, "user_group": 5.0, "item_feature": 0.0, "pop": 0.4, "signature": 0.0, "diffusion": 0.0, "novelty": 0.0, "group_pop": 1.0, "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0},
        "history": {"last": 3.0, "seq": 1.2, "count": 0.7, "seen_self": 12.0, "user": 0.25, "user_pair": 0.1, "user_group": 0.15, "item_feature": 0.02, "pop": 0.4, "signature": 5.5, "diffusion": 0.0, "novelty": 0.0, "user_feature_bridge": 0.0, "icat0_penalty": 0.0, "profile_pop": 0.0, "seq_embed": 0.0, "emb_sim": 0.0, "profile_embed": 0.0, "pred_embed": 0.0},
    },
}


def bucket(raw_str: object) -> str:
    if pd.isna(raw_str) or str(raw_str).strip() == "":
        return "empty"
    n = len(_split_seq(raw_str))
    return "len1" if n == 1 else "len2_3" if n <= 3 else "len4p"


def ndcg(pred: list[str], target: str) -> float:
    try:
        return 1.0 / math.log2(pred[:10].index(target) + 2)
    except ValueError:
        return 0.0


def fuse(lists: list[tuple[list[str], float]], top_k: int = 10) -> list[str]:
    scores: Counter[str] = Counter()
    for items, weight in lists:
        if weight <= 0:
            continue
        for rank, iid in enumerate(items, 1):
            scores[str(iid)] += weight / math.log2(rank + 1)
    return [iid for iid, _ in scores.most_common(top_k)]


def main() -> None:
    data_dir = ROOT / "data" / "rec_data"
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    item = pd.read_csv(data_dir / "item.csv")
    user = pd.read_csv(data_dir / "user.csv")
    user_cols = [c for c in user.columns if c != "uid"]
    target_items = set(train["target_iid"].astype(str))

    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")
    print(f"Inner: {len(inner)}, Valid: {len(sparse_valid)}", flush=True)

    print("Building production rank lists...", flush=True)
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid, _ in models["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    all_items = item["iid"].tolist()
    cold_model = _fit_cold_start_classifier(inner, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb(inner, user)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(inner, test, aug_seed, repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier(seq_train, user, item))

    empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    non_empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    cold_preds = _cold_start_predictions(cold_model, empty, 100) if not empty.empty else {}
    cold_xgb_preds = _cold_start_xgb_predictions(cold_xgb_model, empty, 100) if not empty.empty else {}
    seq_preds_list = []
    if not non_empty.empty:
        seq_preds_list = [_sequence_xgb_predictions(mp, non_empty, user, item, 100) for mp in sequence_models]

    rank_lists: dict[str, list[list[str]]] = {"base": [], "student": [], "gru": [], "two_stage": [], "v15": []}
    targets = sparse_valid["target_iid"].astype(str).tolist()
    buckets = [bucket(x) for x in sparse_valid["item_seq_raw"].tolist()]

    for row in sparse_valid.itertuples(index=False):
        rp = _score_user(row, models, item, item_index, top_items, 100, BEST_CONFIG["weights"])
        if row.uid in cold_preds:
            ranked = [(cold_preds[row.uid], 1.5), (rp, 1.0)]
            if row.uid in cold_xgb_preds:
                ranked.append((cold_xgb_preds[row.uid], 1.2))
            base = _fuse_ranked_lists(ranked, 100)
        elif seq_preds_list and row.uid in seq_preds_list[0]:
            ranked = [(rp, 1.0)]
            for sp, sw in zip(seq_preds_list, BEST_CONFIG["sequence_xgb_weights"]):
                if sw:
                    ranked.append((sp[row.uid], sw))
            base = _fuse_ranked_lists(ranked, 100)
        else:
            base = rp[:100]
        rank_lists["base"].append(base)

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
    X_user = ohe.transform(sparse_valid[user_cols])
    with torch.no_grad():
        student_scores = student(torch.from_numpy(X_user).float()).numpy()
    for idx in range(len(sparse_valid)):
        top = np.argsort(student_scores[idx])[-100:][::-1]
        rank_lists["student"].append([target_ids[j] for j in top])

    print("Training v15-like GRU rank lists...", flush=True)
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
        X = np.zeros((len(frame), max_len), dtype=np.int32)
        for i, row in enumerate(frame.itertuples(index=False)):
            raw = _split_seq(row.item_seq_raw)
            if raw:
                seq = [iid_to_idx.get(iid, 0) for iid in raw[-max_len:]]
                X[i, :len(seq)] = seq
        return X

    def enc_u(frame: pd.DataFrame) -> np.ndarray:
        return ohe.transform(frame[user_cols])

    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq = prep_seq(aug_inner)
    X_feat = enc_u(aug_inner.merge(user, on="uid", how="left"))
    y = np.array([iid_to_idx.get(str(t), 0) for t in aug_inner["target_iid"]], dtype=np.int32)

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
    cb = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
    gru_model.fit([X_seq, X_feat], y, epochs=20, batch_size=256, callbacks=cb, verbose=0)
    gru_logits = gru_model.predict([prep_seq(sparse_valid), enc_u(sparse_valid)], verbose=0, batch_size=256)
    for i in range(len(sparse_valid)):
        gs = {tidx: gru_logits[i][tidx] for tidx in target_indices}
        rank_lists["gru"].append([idx_to_iid[idx] for idx in sorted(gs, key=gs.get, reverse=True)[:100]])

    print("Training two-stage ensemble rank lists...", flush=True)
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
        m = keras.Model([si2, fi2], [cat_out, item_out])
        m.compile(
            optimizer=keras.optimizers.Adam(0.001),
            loss={"cat": keras.losses.SparseCategoricalCrossentropy(from_logits=True), "item": keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
            loss_weights={"cat": 0.5, "item": 1.0},
        )
        return m

    y_cat = np.array([int(item_to_cat.get(str(t), 0)) for t in aug_inner["target_iid"]], dtype=np.int32)
    all_cat_logits = []
    all_item_logits = []
    for seed in [2026, 42, 123]:
        print(f"  two-stage seed={seed}", flush=True)
        model = build_2stage(seed)
        model.fit([X_seq, X_feat], {"cat": y_cat, "item": y}, epochs=20, batch_size=256, callbacks=cb, verbose=0)
        cat_logits, item_logits = model.predict([prep_seq(sparse_valid), enc_u(sparse_valid)], verbose=0, batch_size=256)
        all_cat_logits.append(cat_logits)
        all_item_logits.append(item_logits)
    avg_cat = np.mean(all_cat_logits, axis=0)
    avg_item = np.mean(all_item_logits, axis=0)
    for idx in range(len(sparse_valid)):
        c_probs = np.exp(avg_cat[idx] - avg_cat[idx].max())
        c_probs /= c_probs.sum()
        top_cats = np.argsort(c_probs)[-3:][::-1]
        item_scores = {}
        for cat in top_cats:
            for iid in cat_to_items.get(int(cat), []):
                item_idx = iid_to_idx.get(iid, 0)
                if item_idx > 0:
                    item_scores[iid] = avg_item[idx][item_idx]
        rank_lists["two_stage"].append([iid for iid, _ in sorted(item_scores.items(), key=lambda x: -x[1])[:100]])

    for idx, bkt in enumerate(buckets):
        base = rank_lists["base"][idx]
        if bkt == "empty":
            rank_lists["v15"].append(fuse([(base, 1.0), (rank_lists["student"][idx], 5.0)], 10))
        else:
            rank_lists["v15"].append(fuse([(base, 1.0), (rank_lists["gru"][idx], ADAPTIVE_WEIGHTS.get(bkt, 1.0))], 10))

    print("Searching fusion weights...", flush=True)
    source_ndcg = {name: float(np.mean([ndcg(preds[i], targets[i]) for i in range(len(targets))])) for name, preds in rank_lists.items()}
    for name, score in source_ndcg.items():
        print(f"  {name}: {score:.6f}", flush=True)

    best = {"score": source_ndcg["v15"], "weights": {"v15": 1.0, "base": 0.0, "student": 0.0, "gru": 0.0, "two_stage": 0.0}}
    grids = {
        "v15": [0.4, 0.5, 0.6, 0.8],
        "base": [0.0, 0.1, 0.2, 0.3],
        "student": [0.0, 2.0, 4.0, 6.0, 8.0],
        "gru": [0.0, 0.1, 0.2, 0.3],
        "two_stage": [0.2, 0.4, 0.5, 0.6, 0.8],
    }
    for vw, bw, sw, gw, tw in product(grids["v15"], grids["base"], grids["student"], grids["gru"], grids["two_stage"]):
        scores_for_setting = []
        for i, bkt in enumerate(buckets):
            lists = [(rank_lists["v15"][i], vw), (rank_lists["base"][i], bw)]
            if bkt == "empty":
                lists.append((rank_lists["student"][i], sw))
            else:
                lists.append((rank_lists["gru"][i], gw))
                lists.append((rank_lists["two_stage"][i], tw))
            pred = fuse(lists, 10)
            scores_for_setting.append(ndcg(pred, targets[i]))
        score = float(np.mean(scores_for_setting))
        if score > best["score"]:
            best = {"score": score, "weights": {"v15": vw, "base": bw, "student": sw, "gru": gw, "two_stage": tw}}
            print(f"  new best: {score:.6f} {best['weights']}", flush=True)

    out = {
        "source_ndcg": source_ndcg,
        "best": best,
        "delta_vs_v15": best["score"] - source_ndcg["v15"],
        "n_valid": len(targets),
    }
    out_dir = ROOT / "logs" / "a2_parallel"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fusion_search_20260629.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
