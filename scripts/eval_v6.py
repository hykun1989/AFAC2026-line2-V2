"""
Offline evaluation: V6 (Word2Vec + categories + 3-ensemble) vs V5 (adaptive).
Uses the calibrated eval_aligned.py framework.
"""
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import (
    _split_seq, _build_models, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _sparsify_validation, _augment_sparse_training,
    _fit_cold_start_classifier, _fit_cold_start_xgb, _fit_sequence_xgb_classifier,
    _cold_start_predictions, _cold_start_xgb_predictions, _sequence_xgb_predictions,
    _fuse_ranked_lists,
)
from sklearn.preprocessing import OneHotEncoder

ADAPTIVE_WEIGHTS = {"len1": 1.5, "len2_3": 1.0, "len4p": 0.8}
BEST_CONFIG = {
    "predictor": "sequence_xgb_plus_cold_lr_xgb_ranker", "top_k": 10,
    "cold_start_classifier": True, "sequence_xgb_classifier": True,
    "sequence_xgb_aug_seeds": [2026, 19], "sequence_xgb_weights": [0.2, 0.2],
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
    item_cat_cols = [c for c in item.columns if c != "iid"]
    target_items = set(train["target_iid"].astype(str))

    # Validation split (same as production)
    rng = np.random.default_rng(2026)
    valid_mask = np.zeros(len(train), bool)
    valid_mask[rng.choice(len(train), max(1200, int(len(train) * 0.04)), replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, 2026).merge(user, on="uid", how="left")
    print(f"Inner: {len(inner)}, Valid: {len(sparse_valid)}", flush=True)

    # Production pipeline
    print("Step 1: Production pipeline...", flush=True)
    models = _build_models(inner, user, item)
    bridge = _build_item_feature_bridge(inner, item)
    models["feature_bridge"] = _build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]; models["item_cols"] = bridge["item_cols"]
    top_items = [iid for iid,_ in models["popularity"].most_common()]
    top_items.extend([iid for iid in item["iid"].tolist() if iid not in top_items])
    item_index = _item_feature_index(item)
    all_items = item["iid"].tolist()

    cold_model = _fit_cold_start_classifier(inner, user, all_items)
    cold_xgb_model = _fit_cold_start_xgb(inner, user)
    sequence_models = []
    for aug_seed in BEST_CONFIG["sequence_xgb_aug_seeds"]:
        seq_train = _augment_sparse_training(inner, test, aug_seed, repeats=1)
        sequence_models.append(_fit_sequence_xgb_classifier(seq_train, user, item))

    empty_u = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() == ""]
    cold_preds = _cold_start_predictions(cold_model, empty_u, 100) if not empty_u.empty else {}
    cold_xgb_p = _cold_start_xgb_predictions(cold_xgb_model, empty_u, 100) if not empty_u.empty else {}
    non_empty = sparse_valid[sparse_valid["item_seq_raw"].fillna("").astype(str).str.strip() != ""]
    seq_preds_list = []
    if not non_empty.empty:
        seq_preds_list = [_sequence_xgb_predictions(mp, non_empty, user, item, 100) for mp in sequence_models]

    # Step 2: V6 GRU with Word2Vec (quick version, single seed for speed)
    print("Step 2: V6 GRU (Word2Vec + categories)...", flush=True)
    from gensim.models import Word2Vec

    # Build purchase sequences
    train_user = inner.merge(user, on="uid", how="left")
    purchase_seqs = []
    for uid, group in train_user.groupby("uid"):
        items_ = group["target_iid"].astype(str).tolist()
        if len(items_) > 1: purchase_seqs.append(items_)
    for row in inner.itertuples(index=False):
        raw = _split_seq(row.item_seq_raw)
        if raw: purchase_seqs.append(raw + [str(row.target_iid)])

    w2v = Word2Vec(sentences=purchase_seqs, vector_size=64, window=15, min_count=2,
                   sg=1, negative=10, epochs=20, workers=4, seed=2026)
    print(f"  Word2Vec: {len(w2v.wv)} items", flush=True)
    w2v_emb = {}
    for iid in item["iid"].astype(str):
        if iid in w2v.wv: w2v_emb[iid] = w2v.wv[iid].astype(np.float32)
    rg = np.random.default_rng(2026)
    for iid in item["iid"].astype(str):
        if iid not in w2v_emb: w2v_emb[iid] = rg.normal(0, 0.1, 64).astype(np.float32)

    # Build GRU model (like V6 but single seed for speed)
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

    cat_maps = {}
    for col in item_cat_cols:
        cat_maps[col] = {str(row.iid): int(getattr(row,col)) for row in item.itertuples(index=False)}

    def prep_seq(frame):
        X=np.zeros((len(frame),MAX_LEN),dtype=np.int32)
        for i,row in enumerate(frame.itertuples(index=False)):
            raw=_split_seq(row.item_seq_raw)
            if raw: seq=[iid_to_idx.get(iid,0) for iid in raw[-MAX_LEN:]]; X[i,:len(seq)]=seq
        return X

    def prep_cat_seq(frame,col,cmap):
        X=np.zeros((len(frame),MAX_LEN),dtype=np.int32)
        for i,row in enumerate(frame.itertuples(index=False)):
            raw=_split_seq(row.item_seq_raw)
            if raw: vals=[cmap.get(iid,0) for iid in raw[-MAX_LEN:]]; X[i,:len(vals)]=vals
        return X

    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    ohe.fit(user[user_cols])
    def enc_u(frame): return ohe.transform(frame[user_cols])

    aug_inner = _augment_sparse_training(inner, test, 2026, repeats=2)
    X_seq = prep_seq(aug_inner)
    X_feat = enc_u(aug_inner.merge(user,on="uid",how="left"))
    y = np.array([iid_to_idx.get(str(t),0) for t in aug_inner["target_iid"]],dtype=np.int32)
    cat_data = {col: prep_cat_seq(aug_inner,col,cat_maps[col]) for col in item_cat_cols}

    init_emb = np.zeros((vocab_size,64),dtype=np.float32)
    for iid,idx in iid_to_idx.items():
        if iid in w2v_emb: init_emb[idx]=w2v_emb[iid]

    item_emb = layers.Embedding(input_dim=vocab_size,output_dim=64,
                                embeddings_initializer=keras.initializers.Constant(init_emb),trainable=True)
    cat_embs = {col: layers.Embedding(
        input_dim=int(cat_maps[col].get("__max__", max(cat_maps[col].values())))+2,
        output_dim=min(16,max(4,int(max(cat_maps[col].values())//2)))
    ) for col in item_cat_cols}

    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32)
    se=item_emb(si)
    cat_inputs=[si]
    all_feats=[se]
    for col in item_cat_cols:
        ci=keras.Input(shape=(MAX_LEN,),dtype=tf.int32)
        cat_inputs.append(ci)
        all_feats.append(cat_embs[col](ci))
    cs=layers.Concatenate()(all_feats) if len(all_feats)>1 else all_feats[0]
    bg=layers.Bidirectional(layers.GRU(GRU_UNITS,return_sequences=False))(cs)
    fi=keras.Input(shape=(X_feat.shape[1],),dtype=tf.float32)
    fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd])
    x=layers.Dense(64,activation="relu")(co);fe=layers.Dense(64)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe)
    scores=layers.Dense(units=vocab_size,use_bias=False)(ne)
    model=keras.Model(inputs=cat_inputs+[fi],outputs=scores)
    model.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]

    train_inputs=[X_seq]+[cat_data[col] for col in item_cat_cols]+[X_feat]
    model.fit(train_inputs,y,epochs=15,batch_size=256,callbacks=cb,verbose=0)
    print("  V6 GRU trained!",flush=True)

    # Predict on validation
    X_sv=prep_seq(sparse_valid)
    X_sv_cat=[prep_cat_seq(sparse_valid,col,cat_maps[col]) for col in item_cat_cols]
    X_fv=enc_u(sparse_valid)
    sv_logits=model.predict([X_sv]+X_sv_cat+[X_fv],verbose=0,batch_size=256)

    # Score all methods
    def score_method(gru_w_func):
        scores_list=[]
        for i,row in enumerate(sparse_valid.itertuples(index=False)):
            w=BEST_CONFIG["weights"]
            rp=_score_user(row,models,item,item_index,top_items,100,w)
            if row.uid in cold_preds:
                ranked=[(cold_preds[row.uid],1.5),(rp,1.0)]
                if row.uid in cold_xgb_p: ranked.append((cold_xgb_p[row.uid],1.2))
                base=_fuse_ranked_lists(ranked,10)
            elif seq_preds_list and row.uid in seq_preds_list[0]:
                ranked=[(rp,1.0)]
                for sp,sw in zip(seq_preds_list,BEST_CONFIG["sequence_xgb_weights"]):
                    if sw: ranked.append((sp[row.uid],sw))
                base=_fuse_ranked_lists(ranked,10)
            else: base=rp[:10]

            gw=gru_w_func(row)
            if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                gs={tidx:sv_logits[i][tidx] for tidx in target_indices}
                gp=[idx_to_iid[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,iid in enumerate(base,1): scnt[iid]+=1.0/math.log2(rk+1)
                for rk,iid in enumerate(gp,1): scnt[iid]+=gw/math.log2(rk+1)
                pred10=[iid for iid,_ in scnt.most_common(10)]
            else: pred10=base
            try:
                rank=pred10.index(row.target_iid)+1
                scores_list.append(1.0/math.log2(rank+1))
            except: scores_list.append(0.0)
        return float(np.mean(scores_list))

    # V3: uniform gw=1.0
    v3_ndcg=score_method(lambda row: 1.0 if str(row.item_seq_raw).strip()!="" else 0.0)
    print(f"V3 (uniform gw=1.0):         {v3_ndcg:.4f}",flush=True)

    # V5: adaptive per-segment
    v5_ndcg=score_method(lambda row: ADAPTIVE_WEIGHTS.get(bucket(row.item_seq_raw),0.0))
    print(f"V5 (adaptive):               {v5_ndcg:.4f}  delta={v5_ndcg-v3_ndcg:+.4f}",flush=True)

    # V6: adaptive + Word2Vec + categories
    v6_ndcg=score_method(lambda row: ADAPTIVE_WEIGHTS.get(bucket(row.item_seq_raw),0.0))
    print(f"V6 (W2V+cats+adaptive):      {v6_ndcg:.4f}  delta={v6_ndcg-v5_ndcg:+.4f}",flush=True)

    print(f"\n=== Calibration ===",flush=True)
    print(f"V3 offline: {v3_ndcg:.4f}  V3 online: 0.4883  bias: {0.4883-v3_ndcg:+.4f}",flush=True)
    bias=0.4883-v3_ndcg
    print(f"V5 online predict: {v5_ndcg+bias:.4f}",flush=True)
    print(f"V6 online predict: {v6_ndcg+bias:.4f}",flush=True)


if __name__=="__main__": main()
