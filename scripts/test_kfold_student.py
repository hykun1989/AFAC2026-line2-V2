"""
5-fold CV distillation: train GRU + student on ALL 40K users without leakage.
Each fold: GRU on 32K other folds → logits for 8K held-out fold.
After 5 folds: all 40K users have clean teacher logits.
Then: train student ONCE on all 40K users with clean logits.
Evaluate on independent validation set.
"""
from __future__ import annotations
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
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_sparsify_validation,_augment_sparse_training
from sklearn.preprocessing import OneHotEncoder
MAX_LEN,EMBED_DIM=50,64

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str)); tids=sorted(ti)

    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Val:{len(sv)}",flush=True)

    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"group_pop":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0}
    md=_build_models(inn,us,it); ix=_item_feature_index(it)
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl])

    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tix=sorted({i2i[t] for t in ti if t in i2i})
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),MAX_LEN),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-MAX_LEN:]]; X[i2,:len(sq)]=sq
        return X

    # 5-fold CV on inner data to generate clean teacher logits
    print("5-fold CV teacher...",flush=True)
    n_inn=len(inn); fold_size=n_inn//5
    all_teacher_logits=np.zeros((n_inn,len(tix)),dtype=np.float32)
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]

    for fidx in range(5):
        va_s=fidx*fold_size; va_e=(fidx+1)*fold_size if fidx<4 else n_inn
        tr_mask=np.ones(n_inn,bool); tr_mask[va_s:va_e]=False
        tr_fold=inn.iloc[tr_mask]; va_fold=inn.iloc[va_s:va_e]
        # Train GRU
        tf.random.set_seed(2026+fidx)
        agi=_augment_sparse_training(tr_fold,te,2026,repeats=2)
        Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
        y_i=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
        ie=layers.Embedding(vs,EMBED_DIM,); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
        bg=layers.Bidirectional(layers.GRU(64,return_sequences=False,dropout=0.2))(se)
        fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
        co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co)
        fe=layers.Dense(EMBED_DIM)(x); ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
        gm=keras.Model([si,fi],sc)
        gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        gm.fit([Xs,Xf],y_i,epochs=15,batch_size=256,callbacks=cb,verbose=0)
        # Predict on held-out fold (USING FULL HISTORY, not sparse)
        va_user=va_fold.merge(us,on="uid",how="left")
        tl2=gm.predict([ps(va_fold),eu_f(va_user)],verbose=0,batch_size=256)[:,tix]
        all_teacher_logits[va_s:va_e]=tl2
        print(f"  Fold {fidx+1}: teacher done",flush=True)

    print("All folds done!",flush=True)

    # Now train student on ALL clean logits
    print("Training student on all clean logits...",flush=True)
    import torch,torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    inn_user=inn.merge(us,on="uid",how="left")
    X_stu=torch.from_numpy(eu_f(inn_user)).float()
    T_stu=torch.from_numpy(all_teacher_logits).float()
    y_stu=torch.from_numpy(np.array([tix.index(i2i.get(str(t))) for t in inn["target_iid"]],dtype=np.int64))

    class SN(nn.Module):
        def __init__(self,ind,nt,hid=128):
            super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
        def forward(self,x): return self.net(x)

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student=SN(ind,len(tids),128).to(device)
    opt=torch.optim.AdamW(student.parameters(),lr=0.001,weight_decay=1e-5)
    kl=nn.KLDivLoss(reduction="batchmean"); ce=nn.CrossEntropyLoss()
    dl=DataLoader(TensorDataset(X_stu,T_stu,y_stu),256,shuffle=True)

    for ep in range(50):
        student.train(); tl_=0
        for xb,tb,yb in dl:
            xb,tb,yb=xb.to(device),tb.to(device),yb.to(device); opt.zero_grad()
            sl=student(xb)
            loss=.5*kl(nn.functional.log_softmax(sl/4,1),nn.functional.softmax(tb/4,1))*16+.5*ce(sl,yb)
            loss.backward(); opt.step(); tl_+=loss.item()

    # Evaluate on validation
    X_val=torch.from_numpy(eu_f(sv)).float().to(device)
    student.eval()
    with torch.no_grad(): sv_scores=student(X_val).cpu().numpy()

    # Cold users only
    cold_val=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip().eq("")]
    X_cold=torch.from_numpy(eu_f(cold_val)).float().to(device)
    with torch.no_grad(): cold_scores=student(X_cold).cpu().numpy()

    # NDCG for cold users with student
    cold_ndcg=[]
    for idx,row in enumerate(cold_val.itertuples(index=False)):
        top10_idx=np.argsort(cold_scores[idx])[-10:][::-1]; top10=[tids[j] for j in top10_idx]
        try: rank=top10.index(row.target_iid)+1; cold_ndcg.append(1.0/math.log2(rank+1))
        except: cold_ndcg.append(0.0)
    cold_stu_nd=float(np.mean(cold_ndcg))

    # Rule cold baseline
    rc=[]
    for row in cold_val.itertuples(index=False):
        p=_score_user(row,md,it,ix,tl,10,cw)
        try: rank=p.index(row.target_iid)+1; rc.append(1.0/math.log2(rank+1))
        except: rc.append(0.0)
    rc_nd=float(np.mean(rc))
    print(f"\nRule cold: {rc_nd:.4f}  Student cold: {cold_stu_nd:.4f}  Delta: {cold_stu_nd-rc_nd:+.4f}",flush=True)

    # Fuse student + rules for all users
    best=0; bg=0
    for sw in [0.0,0.5,1.0,2.0,3.0,5.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
            w=cw if is_cold else hw; rp=_score_user(row,md,it,ix,tl,10,w)
            top10_idx=np.argsort(sv_scores[i])[-10:][::-1]; sp=[tids[j] for j in top10_idx]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if sw>0:
                for rk,ii in enumerate(sp,1): scnt[ii]+=sw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>best: best,bg=nd,sw
    print(f"Best overall (student+rule): {best:.4f} (sw={bg})",flush=True)

if __name__=="__main__": main()
