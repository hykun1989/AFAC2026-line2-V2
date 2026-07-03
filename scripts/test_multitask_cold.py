"""
Multi-task GRU: predict target item + user features simultaneously.
Plus: exact profile match recommendation for cold users.
No data leakage: train on INNER, eval on held-out validation.
"""
from __future__ import annotations
import math, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"; os.environ["TF_ENABLE_ONEDNN_OPTS"]="0"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel("ERROR")

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_build_item_feature_bridge,_build_feature_bridge_index,_sparsify_validation,_augment_sparse_training
from sklearn.preprocessing import OneHotEncoder,LabelEncoder

MAX_LEN,EMBED_DIM=50,64

def build_multitask_gru(vs,ind,num_user_features):
    """GRU that predicts both: (1) target item scores (2) user feature values."""
    ie=layers.Embedding(input_dim=vs,output_dim=EMBED_DIM)
    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe)
    # Task 1: item scoring
    item_scores=layers.Dense(units=vs,use_bias=False,name="item_scores")(ne)
    # Task 2: user feature prediction (auxiliary)
    user_pred=layers.Dense(units=num_user_features,name="user_pred")(ne)
    return keras.Model(inputs=[si,fi],outputs=[item_scores,user_pred])

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)

    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),MAX_LEN),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-MAX_LEN:]]; X[i2,:len(sq)]=sq
        return X

    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y_item=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)

    # Encode user features as multi-label target
    le_dict={}
    y_user=np.zeros((len(agi),0))
    for col in uc:
        le=LabelEncoder(); vals=le.fit_transform(agi.merge(us,on="uid",how="left")[col].astype(str))
        y_user=np.column_stack([y_user,vals])
        le_dict[col]=le

    print(f"User feature target dim: {y_user.shape[1]}",flush=True)

    # === Approach 1: Multi-task GRU ===
    print("\n=== Multi-task GRU ===",flush=True)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    tf.random.set_seed(2026)
    gm1=build_multitask_gru(vs,ind,len(uc))
    gm1.compile(optimizer=keras.optimizers.Adam(0.001),
                loss={"item_scores":keras.losses.SparseCategoricalCrossentropy(from_logits=True),"user_pred":"mse"},
                loss_weights={"item_scores":1.0,"user_pred":0.1})
    gm1.fit([Xs,Xf],{"item_scores":y_item,"user_pred":y_user},epochs=20,batch_size=256,callbacks=cb,verbose=0)
    slog1,_=gm1.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)
    best1=0; bg1=0
    for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
            rp=_score_user(row,md,it,ix,tl,10,w)
            gs={ti_:slog1[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>best1: best1,bg1=nd,gw
    alone=[]
    for i,row in enumerate(sv.itertuples(index=False)):
        gs={ti_:slog1[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:10]]
        try: rank=gp.index(row.target_iid)+1; alone.append(1.0/math.log2(rank+1))
        except: alone.append(0.0)
    print(f"  Alone:{float(np.mean(alone)):.4f}  Fused:{best1:.4f}(gw={bg1})",flush=True)

    # === Approach 2: Exact profile match for cold users ===
    print("\n=== Exact Profile Match (cold users) ===",flush=True)
    inn_user=inn.merge(us,on="uid",how="left")
    # Build profile→targets lookup from training data
    # Use top-K most discriminative feature combinations
    groups_to_try=[("u_cat_01",),("u_cat_01","u_cat_02"),("u_cat_01","u_cat_03","u_cat_06"),("u_cat_01","u_cat_04"),("u_cat_02","u_cat_03","u_cat_05")]
    profile_targets={}
    for gcols in groups_to_try:
        for vals,subset in inn_user.groupby(list(gcols)):
            top=Counter(subset["target_iid"]).most_common(20)
            profile_targets[gcols+tuple(str(v) for v in (vals if isinstance(vals,tuple) else [vals]))]=[item for item,_ in top]

    # Score cold users with profile matches
    cold_val=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip().eq("")]
    profile_preds={}
    for row in cold_val.itertuples(index=False):
        scores=Counter()
        weight=1.0
        for gcols in groups_to_try[::-1]:  # more specific groups first (reversed)
            key=gcols+tuple(str(getattr(row,c)) for c in gcols)
            if key in profile_targets:
                for rank,item in enumerate(profile_targets[key],1):
                    scores[item]+=weight/math.log2(rank+1)
            weight*=0.6  # decay weight for broader groups
        profile_preds[row.uid]=[iid for iid,_ in scores.most_common(10)]

    # Fuse profile match with rule predictions
    profile_scores=[]
    for row in cold_val.itertuples(index=False):
        p0=profile_preds.get(row.uid,[])
        rp=_score_user(row,md,it,ix,tl,10,cw)
        scnt=Counter()
        for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
        for rk,ii in enumerate(p0,1): scnt[ii]+=3.0/math.log2(rk+1)
        p10=[iid for iid,_ in scnt.most_common(10)]
        try: rank=p10.index(row.target_iid)+1; profile_scores.append(1.0/math.log2(rank+1))
        except: profile_scores.append(0.0)
    profile_cold_nd=float(np.mean(profile_scores)) if profile_scores else 0.0

    # Baseline cold rules
    rule_cold_scores=[]
    for row in cold_val.itertuples(index=False):
        p0=_score_user(row,md,it,ix,tl,10,cw)
        try: rank=p0.index(row.target_iid)+1; rule_cold_scores.append(1.0/math.log2(rank+1))
        except: rule_cold_scores.append(0.0)
    rule_cold_nd=float(np.mean(rule_cold_scores)) if rule_cold_scores else 0.0
    print(f"  Rule cold NDCG: {rule_cold_nd:.4f}",flush=True)
    print(f"  Profile match cold NDCG: {profile_cold_nd:.4f}",flush=True)
    print(f"  Improvement: {profile_cold_nd-rule_cold_nd:+.4f}",flush=True)

    # === Combined: profile match for cold + GRU for history ===
    print("\n=== Combined: Profile match (cold) + GRU (history) ===",flush=True)
    # Use best single-task GRU (reuse CE baseline from earlier test - just train one)
    tf.random.set_seed(2026)
    ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
    gm2=keras.Model([si,fi],sc)
    gm2.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    gm2.fit([Xs,Xf],y_item,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    l2=gm2.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)

    # Also generate profile predictions for non-cold users
    all_profile_preds=profile_preds.copy()
    non_cold=sv[~sv["item_seq_raw"].fillna("").astype(str).str.strip().eq("")]
    for row in non_cold.itertuples(index=False):
        scores=Counter(); weight=1.0
        for gcols in groups_to_try[::-1]:
            key=gcols+tuple(str(getattr(row,c)) for c in gcols)
            if key in profile_targets:
                for rank,item in enumerate(profile_targets[key],1): scores[item]+=weight/math.log2(rank+1)
            weight*=0.6
        all_profile_preds[row.uid]=[iid for iid,_ in scores.most_common(10)]

    best_combined=0; bg_combined=0
    for pfw in [0.0,0.5,1.0,2.0,3.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
            pp=all_profile_preds.get(row.uid,[])
            gs={ti_:l2[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            for rk,ii in enumerate(pp,1): scnt[ii]+=pfw/math.log2(rk+1)
            if not is_cold:
                for rk,ii in enumerate(gp,1): scnt[ii]+=1.0/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>best_combined: best_combined,bg_combined=nd,pfw
    print(f"  Best combined: {best_combined:.4f} (profile_w={bg_combined})",flush=True)

if __name__=="__main__": main()
