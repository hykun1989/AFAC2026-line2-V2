"""
Test deeper/wider GRU architectures with proper train/val split.
No data leakage: train on INNER, validate on held-out.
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

MAX_LEN,EMBED_DIM=50,64

def build_gru(gu,n_layers,vs,ind,use_bidir=True,dropout=0.0):
    ie=layers.Embedding(input_dim=vs,output_dim=EMBED_DIM)
    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32); se=ie(si)
    x=se
    for l in range(n_layers):
        if use_bidir:
            x=layers.Bidirectional(layers.GRU(gu,return_sequences=l<n_layers-1,dropout=dropout))(x)
        else:
            x=layers.GRU(gu,return_sequences=l<n_layers-1,dropout=dropout)(x)
        if l<n_layers-1:
            x=layers.BatchNormalization()(x)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([x,fd]); x2=layers.Dense(64,activation="relu")(co)
    fe=layers.Dense(EMBED_DIM)(x2); ne=keras.layers.UnitNormalization(axis=1)(fe)
    sc=layers.Dense(units=vs,use_bias=False)(ne)
    return keras.Model(inputs=[si,fi],outputs=sc)

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)
    # Rule baseline
    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)
    rule_scores=[]
    for row in sv.itertuples(index=False):
        w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
        p=_score_user(row,md,it,ix,tl,10,w)
        try: rank=p.index(row.target_iid)+1; rule_scores.append(1.0/math.log2(rank+1))
        except: rule_scores.append(0.0)
    rule_nd=float(np.mean(rule_scores))
    print(f"Rule baseline: {rule_nd:.4f}",flush=True)

    # Data for GRU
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
    y=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    Xsv=ps(sv); Xfv=eu_f(sv)

    # GRU configs to test
    configs=[
        ("GRU64-1layer(orig)",64,1,True,False),
        ("GRU128-1layer",128,1,True,False),
        ("GRU64-2layer",64,2,True,False),
        ("GRU128-2layer",128,2,True,False),
        ("GRU64-3layer",64,3,True,False),
    ]

    for name,gu,layers_,use_bidir,_ in configs:
        print(f"\n=== {name} ===",flush=True)
        tf.random.set_seed(2026)
        gm=build_gru(gu,layers_,vs,ind,use_bidir)
        gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(factor=0.5,patience=2)]
        gm.fit([Xs,Xf],y,epochs=25,batch_size=256,callbacks=cb,verbose=0)
        slog=gm.predict([Xsv,Xfv],verbose=0,batch_size=256)

        # Alone score
        alone=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            gs={ti_:slog[i][ti_] for ti_ in tis}
            gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:10]]
            try: rank=gp.index(row.target_iid)+1; alone.append(1.0/math.log2(rank+1))
            except: alone.append(0.0)
        alone_nd=float(np.mean(alone))

        # Fused with rules
        fused={}
        for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
            fs=[]
            for i,row in enumerate(sv.itertuples(index=False)):
                w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
                rp=_score_user(row,md,it,ix,tl,10,w)
                gs={ti_:slog[i][ti_] for ti_ in tis}
                gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
                if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                    for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
                try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
                except: fs.append(0.0)
            fused[gw]=float(np.mean(fs))
        best_gw=max(fused,key=fused.get)
        print(f"  Alone: {alone_nd:.4f}  Best fuse: {fused[best_gw]:.4f} (gw={best_gw})",flush=True)

    # V3 baseline (original GRU64-1layer)
    print(f"\n=== Reference ===",flush=True)
    print(f"Rule baseline: {rule_nd:.4f}",flush=True)
    print(f"V3 online: 0.4883",flush=True)

if __name__=="__main__": main()
