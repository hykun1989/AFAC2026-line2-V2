"""Test pairwise (LambdaRank-style) loss vs CE."""
import math, os, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"; os.environ["TF_ENABLE_ONEDNN_OPTS"]="0"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.get_logger().setLevel("ERROR")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from afac2026.recommendation import _split_seq, _build_models, _score_user, _item_feature_index, _sparsify_validation, _augment_sparse_training
from sklearn.preprocessing import OneHotEncoder

MAX_LEN,EMBED_DIM=50,64
def build_model(vs,ind):
    ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x2=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x2)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
    return keras.Model([si,fi],sc)

def pairwise_loss(y_true, logits):
    y_one_hot = tf.one_hot(tf.cast(y_true,tf.int32), depth=tf.shape(logits)[1])
    pos_scores = tf.reduce_sum(logits * y_one_hot, axis=1)
    neg_max = tf.reduce_max(logits * (1 - y_one_hot), axis=1)
    return -tf.reduce_mean(tf.math.log_sigmoid(pos_scores - neg_max))

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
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
    y=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    Xsv=ps(sv); Xfv=eu_f(sv)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]

    for name,loss_fn in [("CE",keras.losses.SparseCategoricalCrossentropy(from_logits=True)),("Pairwise",pairwise_loss)]:
        print(f"\n=== {name} Loss ===",flush=True)
        tf.random.set_seed(2026)
        m=build_model(vs,ind)
        m.compile(optimizer=keras.optimizers.Adam(0.001),loss=loss_fn)
        m.fit([Xs,Xf],y,epochs=20,batch_size=256,callbacks=cb,verbose=0)
        l=m.predict([Xsv,Xfv],verbose=0,batch_size=256)
        best_nd=0; best_gw=0
        for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
            fs=[]
            for i,row in enumerate(sv.itertuples(index=False)):
                w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
                rp=_score_user(row,md,it,ix,tl,10,w)
                gs={ti_:l[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                scnt=Counter()
                for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
                if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                    for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
                try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
                except: fs.append(0.0)
            nd=float(np.mean(fs))
            if nd>best_nd: best_nd,best_gw=nd,gw
        alone=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            gs={ti_:l[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:10]]
            try: rank=gp.index(row.target_iid)+1; alone.append(1.0/math.log2(rank+1))
            except: alone.append(0.0)
        print(f"  Alone:{float(np.mean(alone)):.4f}  Fused:{best_nd:.4f}(gw={best_gw})",flush=True)

if __name__=="__main__": main()
