"""
Two-stage: predict i_cat_01 (7 classes) → then target item (within that category).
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
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_sparsify_validation,_augment_sparse_training
from sklearn.preprocessing import OneHotEncoder

MAX_LEN,EMBED_DIM=50,64

def build_category_gru(vs,ind,num_cats):
    ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    cat_logits=layers.Dense(num_cats,name="cat_scores")(fe)
    item_scores=layers.Dense(vs,use_bias=False,name="item_scores")(fe)
    return keras.Model([si,fi],[cat_logits,item_scores])

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))

    # Build item → category map
    item_to_cat=dict(zip(it["iid"].astype(str),it["i_cat_01"]))
    # Map category to items within that category
    cat_to_items=defaultdict(list)
    for iid,cat in item_to_cat.items():
        if iid in ti: cat_to_items[int(cat)].append(iid)
    num_cats=int(it["i_cat_01"].max())+1
    print(f"Categories: {num_cats}, item/cat: {[len(cat_to_items[c]) for c in range(num_cats)]}",flush=True)

    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)

    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); ix=_item_feature_index(it)
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl])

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
    # Category labels for multi-task
    y_cat=np.array([int(item_to_cat.get(str(t),0)) for t in agi["target_iid"]],dtype=np.int32)

    # Train two-stage GRU: predicts both category and item
    print("\nTraining two-stage GRU...",flush=True)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    tf.random.set_seed(2026)
    gm=build_category_gru(vs,ind,num_cats)
    gm.compile(optimizer=keras.optimizers.Adam(0.001),
               loss={"cat_scores":keras.losses.SparseCategoricalCrossentropy(from_logits=True),"item_scores":keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
               loss_weights={"cat_scores":0.5,"item_scores":1.0})
    gm.fit([Xs,Xf],{"cat_scores":y_cat,"item_scores":y_item},epochs=20,batch_size=256,callbacks=cb,verbose=0)
    cat_logits,item_logits=gm.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)

    # Two-stage inference: top-K categories → items within those categories
    def two_stage_pred(item_logits_row,cat_logits_row,n=10):
        # Get category probabilities
        cat_probs=np.exp(cat_logits_row-cat_logits_row.max())/np.exp(cat_logits_row-cat_logits_row.max()).sum()
        # Get item scores only for items in top categories
        top_cats=np.argsort(cat_probs)[-3:][::-1]
        item_scores={}
        for c in top_cats:
            for iid in cat_to_items.get(int(c),[]):
                idx=i2i.get(iid,0)
                if idx in tis: item_scores[idx]=item_logits_row[idx]
        top_items=sorted(item_scores,key=item_scores.get,reverse=True)[:n]
        return [i2i2[idx] for idx in top_items]

    # Score two-stage
    scores_ts=[]
    for i,row in enumerate(sv.itertuples(index=False)):
        two_stage_preds=two_stage_pred(item_logits[i],cat_logits[i])
        rp=_score_user(row,md,it,ix,tl,10,cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw)
        scnt=Counter()
        for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
        for rk,ii in enumerate(two_stage_preds,1): scnt[ii]+=1.0/math.log2(rk+1)
        p10=[iid for iid,_ in scnt.most_common(10)]
        try: rank=p10.index(row.target_iid)+1; scores_ts.append(1.0/math.log2(rank+1))
        except: scores_ts.append(0.0)
    ts_nd=float(np.mean(scores_ts))
    print(f"\nTwo-stage + rules: {ts_nd:.4f}",flush=True)

    # Compare with direct item prediction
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
    best2=0
    for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
            rp=_score_user(row,md,it,ix,tl,10,w)
            gs={ti_:l2[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>best2: best2=nd
    print(f"Direct item + rules: {best2:.4f}",flush=True)
    print(f"Two-stage delta: {ts_nd-best2:+.4f}",flush=True)

if __name__=="__main__": main()
