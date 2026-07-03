"""V19: V15 + 5-fold CV student (cold only). Calibration eval."""
import math, os, sys, pickle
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
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_build_item_feature_bridge,_build_feature_bridge_index,_sparsify_validation,_augment_sparse_training,_fit_cold_start_classifier,_cold_start_predictions
from sklearn.preprocessing import OneHotEncoder

MAX_LEN,EMBED_DIM=50,64
ADAPT={"len1":1.5,"len2_3":1.0,"len4p":0.8}
def bucket(rr):
    if pd.isna(rr) or str(rr).strip()=="": return "empty"
    n=len(_split_seq(rr)); return "len1" if n==1 else "len2_3" if n<=3 else "len4p"

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str)); tids=sorted(ti)

    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inn:{len(inn)} Val:{len(sv)}",flush=True)

    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)
    cm=_fit_cold_start_classifier(inn,us,it["iid"].tolist())
    eu=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip()==""]; cp=_cold_start_predictions(cm,eu,100) if not eu.empty else {}

    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}; tix=sorted({i2i[t] for t in ti if t in i2i})
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),MAX_LEN),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-MAX_LEN:]]; X[i2,:len(sq)]=sq
        return X

    # 5-fold CV teacher on inner set
    print("5-fold CV teacher GRU...",flush=True)
    n_inn=len(inn); fold_size=n_inn//5
    tlog=np.zeros((n_inn,len(tix)),dtype=np.float32)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    for fidx in range(5):
        vs_=fidx*fold_size; ve_=(fidx+1)*fold_size if fidx<4 else n_inn
        trm=np.ones(n_inn,bool); trm[vs_:ve_]=False
        tf2=inn.iloc[trm]; vf2=inn.iloc[vs_:ve_]
        tf.random.set_seed(2026+fidx)
        agi=_augment_sparse_training(tf2,te,2026,repeats=2)
        ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
        bg=layers.Bidirectional(layers.GRU(64,return_sequences=False,dropout=0.2))(se)
        fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
        co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co)
        fe=layers.Dense(EMBED_DIM)(x); ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
        gm=keras.Model([si,fi],sc)
        gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        gm.fit([ps(agi),eu_f(agi.merge(us,on="uid",how="left"))],np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32),epochs=12,batch_size=256,callbacks=cb,verbose=0)
        tlog[vs_:ve_]=gm.predict([ps(vf2),eu_f(vf2.merge(us,on="uid",how="left"))],verbose=0,batch_size=256)[:,tix]
        print(f"  Fold {fidx+1}/5",flush=True)

    # One final GRU for inference (trained on full inner)
    print("Final GRU...",flush=True)
    tf.random.set_seed(2026)
    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    sgm=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=sgm(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False,dropout=0.2))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co)
    fe=layers.Dense(EMBED_DIM)(x); ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
    gm=keras.Model([si,fi],sc)
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    gm.fit([ps(agi),eu_f(agi.merge(us,on="uid",how="left"))],np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32),epochs=12,batch_size=256,callbacks=cb,verbose=0)
    gl=gm.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)
    print("GRU done",flush=True)

    # Train student on ALL clean teacher logits
    print("Student...",flush=True)
    import torch,torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    inn_u=inn.merge(us,on="uid",how="left")
    Xs2=torch.from_numpy(eu_f(inn_u)).float(); Ts2=torch.from_numpy(tlog).float()
    y2=torch.from_numpy(np.array([tix.index(i2i.get(str(t))) for t in inn["target_iid"]],dtype=np.int64))
    class SN(nn.Module):
        def __init__(self,ind,nt,hid=128):
            super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
        def forward(self,x): return self.net(x)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st=SN(ind,len(tids),128).to(dev); opt=torch.optim.AdamW(st.parameters(),lr=0.001,weight_decay=1e-5)
    kl=nn.KLDivLoss(reduction="batchmean"); ce=nn.CrossEntropyLoss()
    dl=DataLoader(TensorDataset(Xs2,Ts2,y2),256,shuffle=True)
    for ep in range(50):
        st.train(); tl2=0
        for xb,tb,yb in dl:
            xb,tb,yb=xb.to(dev),tb.to(dev),yb.to(dev); opt.zero_grad()
            sl2=st(xb); loss=.5*kl(nn.functional.log_softmax(sl2/4,1),nn.functional.softmax(tb/4,1))*16+.5*ce(sl2,yb)
            loss.backward(); opt.step(); tl2+=loss.item()
    st.eval(); Xva=torch.from_numpy(eu_f(sv)).float().to(dev)
    with torch.no_grad(): ss=st(Xva).cpu().numpy()

    # Score V19: production rules + GRU + student for COLD ONLY
    print("\nScoring V19...",flush=True)
    best=0; bg=0; bg2=0; bsw=0
    for gw in [0.0,0.5,1.0,1.5,2.0]:
        for sw in [0.0,3.0,5.0,8.0]:
            fs=[]
            for i,row in enumerate(sv.itertuples(index=False)):
                is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
                w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
                if row.uid in cp and is_cold: base=cp[row.uid][:10]
                else: base=rp[:10]
                scnt=Counter()
                for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
                # Student (cold only)
                if is_cold and sw>0:
                    top10_idx=np.argsort(ss[i])[-10:][::-1]; s10=[tids[j] for j in top10_idx]
                    for rk,ii in enumerate(s10,1): scnt[ii]+=sw/math.log2(rk+1)
                # GRU (non-cold only)
                if not is_cold and gw>0:
                    gs={ti_:gl[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                    for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
                p10=[iid for iid,_ in scnt.most_common(10)]
                try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
                except: fs.append(0.0)
            nd=float(np.mean(fs))
            if nd>best: best,bg,bg2,bsw=nd,gw,0,sw
    print(f"\nV19 best: {best:.4f} (GRU_w={bg}, Stud_w={bsw})",flush=True)

    # Baseline: V7 style (without 5-fold student)
    bv7=0; bv7g=0
    for gw in [0.0,0.3,0.5,0.8,1.0,1.5]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
            if row.uid in cp and is_cold: base=cp[row.uid][:10]
            else: base=rp[:10]
            scnt=Counter()
            for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
            if not is_cold and gw>0:
                gs={ti_:gl[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>bv7: bv7,bv7g=nd,gw
    print(f"V7 baseline: {bv7:.4f} (GRU_w={bv7g})",flush=True)
    print(f"V19 delta: {best-bv7:+.4f}",flush=True)

if __name__=="__main__": main()
