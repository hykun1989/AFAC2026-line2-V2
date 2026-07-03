"""Test two-stage GRU for ALL users including cold-start."""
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

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    item_to_cat=dict(zip(it["iid"].astype(str),it["i_cat_01"]))
    cat_to_items=defaultdict(list)
    for iid,cat in item_to_cat.items():
        if iid in ti: cat_to_items[int(cat)].append(iid)
    num_cats=int(it["i_cat_01"].max())+1
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inn:{len(inn)} Val:{len(sv)}",flush=True)
    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); ix=_item_feature_index(it)
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl])
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i)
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
    y_i=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    y_c=np.array([int(item_to_cat.get(str(t),0)) for t in agi["target_iid"]],dtype=np.int32)
    ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe)
    cat_scores=layers.Dense(num_cats,name="cat")(ne)
    item_scores=layers.Dense(vs,use_bias=False,name="item")(ne)
    gm=keras.Model([si,fi],[cat_scores,item_scores])
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss={"cat":keras.losses.SparseCategoricalCrossentropy(from_logits=True),"item":keras.losses.SparseCategoricalCrossentropy(from_logits=True)},loss_weights={"cat":0.5,"item":1.0})
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm.fit([Xs,Xf],{"cat":y_c,"item":y_i},epochs=20,batch_size=256,callbacks=cb,verbose=0)
    cl,il=gm.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)
    print("GRU trained!",flush=True)

    def two_stage(row_idx):
        c_probs=np.exp(cl[row_idx]-cl[row_idx].max()); c_probs/=c_probs.sum()
        top_cats=np.argsort(c_probs)[-3:][::-1]
        items={}
        for c in top_cats:
            for iid in cat_to_items.get(int(c),[]):
                idx=i2i.get(iid,0)
                if idx>0: items[iid]=il[row_idx][idx]
        return [iid for iid,_ in sorted(items.items(),key=lambda x:-x[1])[:100]]

    print(f"\nResults:",flush=True)
    for ts_w in [0.0,0.3,0.5,1.0,2.0,3.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
            tp=two_stage(i)
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if ts_w>0:
                for rk,ii in enumerate(tp,1): scnt[ii]+=ts_w/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        by_bkt={"empty":[],"history":[]}
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
            tp=two_stage(i)
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if ts_w>0:
                for rk,ii in enumerate(tp,1): scnt[ii]+=ts_w/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; by_bkt["empty" if is_cold else "history"].append(1.0/math.log2(rank+1))
            except: by_bkt["empty" if is_cold else "history"].append(0.0)
        ec=float(np.mean(by_bkt["empty"])) if by_bkt["empty"] else 0
        hc=float(np.mean(by_bkt["history"])) if by_bkt["history"] else 0
        print(f"  ts_w={ts_w:>4.1f}: Overall={nd:.4f} Cold={ec:.4f} History={hc:.4f}",flush=True)

if __name__=="__main__": main()
