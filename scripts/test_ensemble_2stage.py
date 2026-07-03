"""3-seed ensemble of two-stage GRU with dropout."""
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
MAX_LEN=50

def build_2stage(vs,ind,num_cats,seed):
    tf.random.set_seed(seed)
    ie=layers.Embedding(vs,96); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False,dropout=0.2))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); x=layers.Dropout(0.2)(x)
    fe=layers.Dense(96)(x); ne=keras.layers.UnitNormalization(axis=1)(fe)
    cat_out=layers.Dense(num_cats,name="cat")(ne); item_out=layers.Dense(vs,use_bias=False,name="item")(ne)
    m=keras.Model([si,fi],[cat_out,item_out])
    m.compile(optimizer=keras.optimizers.Adam(0.001),loss={"cat":keras.losses.SparseCategoricalCrossentropy(from_logits=True),"item":keras.losses.SparseCategoricalCrossentropy(from_logits=True)},loss_weights={"cat":0.5,"item":1.0})
    return m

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
    y_i=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    y_c=np.array([int(item_to_cat.get(str(t),0)) for t in agi["target_iid"]],dtype=np.int32)

    Xsv=ps(sv); Xfv=eu_f(sv)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    models=[]; all_cl=[]; all_il=[]
    for seed in [2026,42,123]:
        print(f"  Training seed={seed}...",flush=True)
        gm=build_2stage(vs,ind,num_cats,seed)
        gm.fit([Xs,Xf],{"cat":y_c,"item":y_i},epochs=20,batch_size=256,callbacks=cb,verbose=0)
        cl,il=gm.predict([Xsv,Xfv],verbose=0,batch_size=256)
        models.append(gm); all_cl.append(cl); all_il.append(il)
        print(f"    Done.",flush=True)

    # Ensemble: average logits across models
    avg_cl=np.mean(all_cl,axis=0); avg_il=np.mean(all_il,axis=0)

    def ts_ensemble(idx):
        c_probs=np.exp(avg_cl[idx]-avg_cl[idx].max()); c_probs/=c_probs.sum()
        top_cats=np.argsort(c_probs)[-3:][::-1]
        items={}
        for c in top_cats:
            for iid in cat_to_items.get(int(c),[]):
                ix3=i2i.get(iid,0)
                if ix3>0: items[iid]=avg_il[idx][ix3]
        return [iid for iid,_ in sorted(items.items(),key=lambda x:-x[1])[:100]]

    # Also single model (seed=2026)
    def ts_single(idx):
        c_probs=np.exp(all_cl[0][idx]-all_cl[0][idx].max()); c_probs/=c_probs.sum()
        top_cats=np.argsort(c_probs)[-3:][::-1]
        items={}
        for c in top_cats:
            for iid in cat_to_items.get(int(c),[]):
                ix3=i2i.get(iid,0)
                if ix3>0: items[iid]=all_il[0][idx][ix3]
        return [iid for iid,_ in sorted(items.items(),key=lambda x:-x[1])[:100]]

    # Compare single vs ensemble
    for label,ts_fn in [("Single",ts_single),("Ensemble(3)",ts_ensemble)]:
        best=0; bg=0
        for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
            fs=[]
            for i,row in enumerate(sv.itertuples(index=False)):
                is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
                w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
                tp=ts_fn(i)
                scnt=Counter()
                for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
                if gw>0:
                    for rk,ii in enumerate(tp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
                try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
                except: fs.append(0.0)
            nd=float(np.mean(fs))
            if nd>best: best,bg=nd,gw
        print(f"  {label}: Best={best:.4f}(gw={bg})",flush=True)

if __name__=="__main__": main()
