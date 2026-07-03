"""
V5: Full pipeline + GRU4Rec adaptive fusion (builds pipeline manually, like eval_aligned.py).
"""
import csv
import math
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _split_seq, _build_models, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _augment_sparse_training,
    _fit_cold_start_classifier, _fit_cold_start_xgb, _fit_sequence_xgb_classifier,
    _cold_start_predictions, _cold_start_xgb_predictions, _sequence_xgb_predictions,
    _fuse_ranked_lists,
)
from sklearn.preprocessing import OneHotEncoder

ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}

BEST_CONFIG = {
    "predictor": "sequence_xgb_plus_cold_lr_xgb_ranker",
    "top_k": 10,
    "cold_start_classifier": True,
    "sequence_xgb_classifier": True,
    "sequence_xgb_aug_seeds": [2026, 19],
    "sequence_xgb_weights": [0.2, 0.2],
    "midpop_tail_insert": True,
    "weights": {"cold": {"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0},"history":{"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}},
}

def bucket(raw_str):
    if pd.isna(raw_str) or str(raw_str).strip() == "": return "empty"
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

    print("=== Step 1: Production pipeline (cold LR + seq XGB) ===", flush=True)
    models = _build_models(train, user, item)
    bridge = _build_item_feature_bridge(train, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid,_ in models["popularity"].most_common()]
    pop_rank = {iid: rank for rank,iid in enumerate(top_items,start=1)}
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)

    print("  Fitting cold LR/XGB...", flush=True)
    all_items = item["iid"].tolist()
    cold_model = _fit_cold_start_classifier(train, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb(train, user)

    print("  Fitting sequence XGB...", flush=True)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(train, test, aug_seed, repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier(seq_train, user, item))

    test_user = test.merge(user, on="uid", how="left")
    empty_users = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    cold_preds = _cold_start_predictions(cold_model, empty_users, 100) if not empty_users.empty else {}
    cold_xgb_preds = _cold_start_xgb_predictions(cold_xgb_model, empty_users, 100) if not empty_users.empty else {}
    non_empty = test_user[test_user["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    seq_preds_list = []
    if not non_empty.empty:
        seq_preds_list = [_sequence_xgb_predictions(mp, non_empty, user, item, 100) for mp in sequence_models]

    # Get base predictions (production pipeline without GRU)
    base_preds = {}
    for row in test_user.itertuples(index=False):
        w = BEST_CONFIG["weights"]
        rule_pred = _score_user(row, models, item, item_index, top_items, 100, w)
        if row.uid in cold_preds:
            ranked = [(cold_preds[row.uid], 1.5), (rule_pred, 1.0)]
            if row.uid in cold_xgb_preds:
                ranked.append((cold_xgb_preds[row.uid], 1.2))
            base_preds[row.uid] = _fuse_ranked_lists(ranked, 10)
        elif seq_preds_list and row.uid in seq_preds_list[0]:
            ranked = [(rule_pred, 1.0)]
            for sp, sw in zip(seq_preds_list, BEST_CONFIG["sequence_xgb_weights"]):
                if sw: ranked.append((sp[row.uid], sw))
            base_preds[row.uid] = _fuse_ranked_lists(ranked, 10)
        else:
            base_preds[row.uid] = rule_pred[:10]

    print(f"Base predictions: {len(base_preds)} users", flush=True)

    # Step 2: GRU4Rec
    print("\n=== Step 2: GRU4Rec ===", flush=True)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")

    MAX_LEN, EMBED_DIM, GRU_UNITS = 50, 64, 64
    all_iids = sorted(item["iid"].astype(str).tolist())
    iid_to_idx = {"__pad__":0}; idx_to_iid = {0:"__pad__"}
    for idx,iid in enumerate(all_iids,start=1): iid_to_idx[iid]=idx; idx_to_iid[idx]=iid
    vocab_size = len(iid_to_idx)
    target_indices = {iid_to_idx[t] for t in target_items if t in iid_to_idx}

    def prep_seq(frame):
        X = np.zeros((len(frame),MAX_LEN),dtype=np.int32)
        for i,row in enumerate(frame.itertuples(index=False)):
            raw=_split_seq(row.item_seq_raw)
            if raw: seq=[iid_to_idx.get(iid,0) for iid in raw[-MAX_LEN:]]; X[i,:len(seq)]=seq
        return X

    ohe = OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    ohe.fit(user[user_cols])
    def enc_u(frame): return ohe.transform(frame[user_cols])

    aug_train = _augment_sparse_training(train, test, 2026, repeats=2)
    X_seq = prep_seq(aug_train); X_feat = enc_u(aug_train.merge(user,on="uid",how="left"))
    y = np.array([iid_to_idx.get(str(t),0) for t in aug_train["target_iid"]],dtype=np.int32)

    item_emb = layers.Embedding(input_dim=vocab_size,output_dim=EMBED_DIM)
    si = keras.Input(shape=(MAX_LEN,),dtype=tf.int32)
    se = item_emb(si); bg = layers.Bidirectional(layers.GRU(GRU_UNITS,return_sequences=False))(se)
    fi = keras.Input(shape=(X_feat.shape[1],),dtype=tf.float32)
    fd = layers.Dense(32,activation="relu")(fi)
    co = layers.Concatenate()([bg,fd]); x = layers.Dense(64,activation="relu")(co)
    fe = layers.Dense(EMBED_DIM)(x); ne = keras.layers.UnitNormalization(axis=1)(fe)
    scores = layers.Dense(units=vocab_size,use_bias=False)(ne)
    model = keras.Model(inputs=[si,fi],outputs=scores)
    model.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    model.fit([X_seq,X_feat],y,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    print("GRU4Rec trained!",flush=True)

    # Predict
    X_test_seq = prep_seq(test_user); X_test_feat = enc_u(test_user)
    logits = model.predict([X_test_seq,X_test_feat],verbose=0,batch_size=256)

    # Fuse: base predictions + GRU adaptive
    out_path = ROOT / "submission" / "A2_v5.csv"
    with open(out_path,"w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid","prediction"])
        for i,row in enumerate(test_user.itertuples(index=False)):
            base = base_preds.get(row.uid,[])
            bkt = bucket(row.item_seq_raw)
            gw = ADAPTIVE_WEIGHTS.get(bkt,0.0)
            if bkt != "empty" and gw > 0:
                gs = {tidx: logits[i][tidx] for tidx in target_indices}
                gp = [idx_to_iid[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt = Counter()
                for rk,iid in enumerate(base,1): scnt[iid] += 1.0/math.log2(rk+1)
                for rk,iid in enumerate(gp,1): scnt[iid] += gw/math.log2(rk+1)
                pred10 = [iid for iid,_ in scnt.most_common(10)]
            else:
                pred10 = base[:10]
            writer.writerow([row.uid,",".join(pred10)])

    print(f"Saved: {out_path}",flush=True)
    zip_path = ROOT / "submission" / "prediction_v5.zip"
    with zipfile.ZipFile(zip_path,"w",compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT / "submission" / "A1.csv",arcname="A1.csv")
        zf.write(out_path,arcname="A2.csv")
    print(f"Zipped: {zip_path}",flush=True)

    import subprocess
    r = subprocess.run([sys.executable,str(ROOT/"scripts"/"validate_submission.py")],capture_output=True,text=True)
    print(r.stdout.strip(),flush=True)

if __name__=="__main__": main()
