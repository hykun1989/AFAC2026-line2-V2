"""
Test: Synthetic history for cold-start users.
For each cold user, find similar training users → aggregate their histories → synthetic sequence → feed to GRU.
No data leakage: all data on INNER set, eval on held-out validation.
"""
from __future__ import annotations
import math, os, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"; os.environ["TF_ENABLE_ONEDNN_OPTS"]="0"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel("ERROR")

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from afac2026.recommendation import _split_seq, _build_models, _score_user, _item_feature_index, _build_item_feature_bridge, _build_feature_bridge_index, _sparsify_validation, _augment_sparse_training
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import NearestNeighbors

MAX_LEN,EMBED_DIM=50,64

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); valid=tr.loc[vm].reset_index(drop=True)
    sv=_sparsify_validation(valid,te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)

    # Rule models for baseline
    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)

    # Build user feature index for neighbor search
    inn_user=inn.merge(us,on="uid",how="left")
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32)
    train_feats=ohe.fit_transform(inn_user[uc])
    # For validation users who have EMPTY history (simulating cold start)
    cold_val=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip().eq("")]
    print(f"Cold validation users: {len(cold_val)}",flush=True)

    # Find similar users - use NearestNeighbors
    nn=NearestNeighbors(n_neighbors=20,metric="cosine")
    nn.fit(train_feats)
    cold_feats=ohe.transform(cold_val[uc])
    distances,indices=nn.kneighbors(cold_feats)
    # Map indices to uids
    train_uids=inn_user["uid"].values
    inn_uids_list=inn["uid"].values

    # Build synthetic history for each cold validation user
    # History = most common items purchased by the k nearest neighbors
    syn_histories={}
    for idx,row in enumerate(cold_val.itertuples(index=False)):
        neighbor_indices=indices[idx]
        neighbor_uids=[train_uids[i] for i in neighbor_indices]
        # Collect all items from these neighbors' training data
        all_items=[]
        for nuid in neighbor_uids:
            # Get this user's training rows
            user_rows=inn[inn["uid"]==nuid]
            for r2 in user_rows.itertuples(index=False):
                raw=_split_seq(r2.item_seq_raw)
                all_items.extend(raw)
                all_items.append(str(r2.target_iid))
        # Most common items as synthetic history (max 50)
        if all_items:
            top_items=[item for item,_ in Counter(all_items).most_common(MAX_LEN)]
            syn_histories[row.uid]=",".join(top_items)

    print(f"Generated {len(syn_histories)} synthetic histories",flush=True)

    # Override validation cold users' histories with synthetic ones
    sv_augmented=sv.copy()
    for i,row in enumerate(sv_augmented.itertuples(index=False)):
        if row.uid in syn_histories:
            sv_augmented.at[i,"item_seq_raw"]=syn_histories[row.uid]

    # Now train GRU with augmented histories
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}
    ind=ohe.transform([us.iloc[0][uc]]).shape[1]

    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),MAX_LEN),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-MAX_LEN:]]; X[i2,:len(sq)]=sq
        return X

    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)

    # GRU model
    ie=layers.Embedding(input_dim=vs,output_dim=EMBED_DIM)
    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(units=vs,use_bias=False)(ne)
    gm=keras.Model(inputs=[si,fi],outputs=sc)
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm.fit([Xs,Xf],y,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    print("GRU trained!",flush=True)

    # Test: score with SYNTHETIC history (cold users get synthetic sequences)
    Xsv=ps(sv_augmented); Xfv=eu_f(sv)
    slog=gm.predict([Xsv,Xfv],verbose=0,batch_size=256)

    def score_all(gru_w,cold_gru_w):
        scs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw
            rp=_score_user(row,md,it,ix,tl,10,w)

            if not is_cold or cold_gru_w>0:
                gw=cold_gru_w if is_cold else gru_w
                gs={ti_:slog[i][ti_] for ti_ in tis}
                gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
            else:
                p10=rp[:10]

            try: rank=p10.index(row.target_iid)+1; scs.append(1.0/math.log2(rank+1))
            except: scs.append(0.0)
        return float(np.mean(scs))

    # Compare: cold GRU weight sweep
    print(f"\nResults (with synthetic history for cold users):",flush=True)
    for cgw in [0.0,0.3,0.5,1.0,2.0,5.0]:
        nd=score_all(gru_w=1.0,cold_gru_w=cgw)
        print(f"  Cold GRU weight={cgw:>4.1f}: Overall NDCG={nd:.4f}",flush=True)

    # Also try without synthetic history (original empty histories)
    Xsv_orig=ps(sv); slog_orig=gm.predict([Xsv_orig,Xfv],verbose=0,batch_size=256)
    orig_scores=[]
    for i,row in enumerate(sv.itertuples(index=False)):
        is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
        w=cw if is_cold else hw
        rp=_score_user(row,md,it,ix,tl,10,w)
        if not is_cold:
            gs={ti_:slog_orig[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            for rk,ii in enumerate(gp,1): scnt[ii]+=1.0/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
        else: p10=rp[:10]
        try: rank=p10.index(row.target_iid)+1; orig_scores.append(1.0/math.log2(rank+1))
        except: orig_scores.append(0.0)
    orig_nd=float(np.mean(orig_scores))
    print(f"\nWithout synthetic history (cold=empty): {orig_nd:.4f}",flush=True)
    print(f"Rule baseline: 0.4705 (from earlier tests)",flush=True)

if __name__=="__main__": main()
