"""Test Transformer encoder for sequence recommendation. Proper train/val split."""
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

def build_transformer(vs,ind,num_heads=4,num_layers=2,d_model=64):
    """Transformer encoder for sequences."""
    ie=layers.Embedding(input_dim=vs,output_dim=d_model)
    si=keras.Input(shape=(MAX_LEN,),dtype=tf.int32)
    se=ie(si)
    # Positional encoding
    pos_emb=layers.Embedding(input_dim=MAX_LEN,output_dim=d_model)
    positions=np.arange(MAX_LEN)[None,:]
    pe=pos_emb(positions)+se
    x=pe
    for _ in range(num_layers):
        attn_out=layers.MultiHeadAttention(num_heads=num_heads,key_dim=d_model//num_heads)(x,x)
        x=layers.LayerNormalization()(x+attn_out)
        ff=layers.Dense(d_model*2,activation="relu")(x); ff=layers.Dense(d_model)(ff)
        x=layers.LayerNormalization()(x+ff)
    # Global average pooling over sequence
    x=layers.GlobalAveragePooling1D()(x)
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
    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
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

    # Test Transformer vs GRU
    configs=[
        ("GRU64-1layer(baseline)",lambda:layers.Bidirectional(layers.GRU(64,return_sequences=False))),
        ("Transformer-1layer-4head",lambda: None),  # use build_transformer
    ]

    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    Xsv=ps(sv); Xfv=eu_f(sv)

    # GRU baseline
    print("\n=== GRU Baseline ===",flush=True)
    tf.random.set_seed(2026)
    ie1=layers.Embedding(input_dim=vs,output_dim=EMBED_DIM)
    si1=keras.Input(shape=(MAX_LEN,),dtype=tf.int32); se1=ie1(si1)
    bg1=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se1)
    fi1=keras.Input(shape=(ind,),dtype=tf.float32); fd1=layers.Dense(32,activation="relu")(fi1)
    co1=layers.Concatenate()([bg1,fd1]); x1=layers.Dense(64,activation="relu")(co1); fe1=layers.Dense(EMBED_DIM)(x1)
    ne1=keras.layers.UnitNormalization(axis=1)(fe1); sc1=layers.Dense(units=vs,use_bias=False)(ne1)
    gm1=keras.Model(inputs=[si1,fi1],outputs=sc1)
    gm1.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm1.fit([Xs,Xf],y,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    slog1=gm1.predict([Xsv,Xfv],verbose=0,batch_size=256)
    alone1=[]; best_gw1,best_f1=0,0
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
        if float(np.mean(fs))>best_f1: best_f1,best_gw1=float(np.mean(fs)),gw
    for i,row in enumerate(sv.itertuples(index=False)):
        gs={ti_:slog1[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:10]]
        try: rank=gp.index(row.target_iid)+1; alone1.append(1.0/math.log2(rank+1))
        except: alone1.append(0.0)
    print(f"  Alone:{float(np.mean(alone1)):.4f}  Best fuse:{best_f1:.4f}(gw={best_gw1})",flush=True)

    # Transformer
    print("\n=== Transformer (2 layers, 4 heads) ===",flush=True)
    try:
        tf.random.set_seed(2026)
        tm=build_transformer(vs,ind)
        tm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        tm.fit([Xs,Xf],y,epochs=30,batch_size=256,callbacks=cb,verbose=0)
        slog2=tm.predict([Xsv,Xfv],verbose=0,batch_size=256)
        alone2=[]; best_gw2,best_f2=0,0
        for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
            fs=[]
            for i,row in enumerate(sv.itertuples(index=False)):
                w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
                rp=_score_user(row,md,it,ix,tl,10,w)
                gs={ti_:slog2[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
                if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                    for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
                try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
                except: fs.append(0.0)
            if float(np.mean(fs))>best_f2: best_f2,best_gw2=float(np.mean(fs)),gw
        for i,row in enumerate(sv.itertuples(index=False)):
            gs={ti_:slog2[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:10]]
            try: rank=gp.index(row.target_iid)+1; alone2.append(1.0/math.log2(rank+1))
            except: alone2.append(0.0)
        print(f"  Alone:{float(np.mean(alone2)):.4f}  Best fuse:{best_f2:.4f}(gw={best_gw2})",flush=True)
    except Exception as e:
        print(f"  Error: {e}",flush=True)

if __name__=="__main__": main()
