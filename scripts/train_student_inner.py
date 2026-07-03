"""Train students on INNER data only to prevent data leakage."""
from __future__ import annotations
import os, sys, math, pickle
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from afac2026.recommendation import _split_seq, _sparsify_validation, _augment_sparse_training
from sklearn.preprocessing import OneHotEncoder

class StudentNet(nn.Module):
    def __init__(self,ind,nt,hid=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
    def forward(self,x): return self.net(x)

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    # Split inner/valid
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); valid=tr.loc[vm].reset_index(drop=True)
    sv=_sparsify_validation(valid,te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)

    import tensorflow as tf; from tensorflow import keras; from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")
    ML,ED,GU=50,64,64
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix,iid in enumerate(ai2,start=1): i2i[iid]=ix; i2i2[ix]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),ML),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-ML:]]; X[i2,:len(sq)]=sq
        return X

    # Teacher GRU on INNER only
    print("Training teacher on INNER...",flush=True)
    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    ie=layers.Embedding(input_dim=vs,output_dim=ED); si=keras.Input(shape=(ML,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(GU,return_sequences=False))(se)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(ED)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(units=vs,use_bias=False)(ne)
    tc=keras.Model(inputs=[si,fi],outputs=sc)
    tc.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    tc.fit([ps(agi),eu_f(agi.merge(us,on="uid",how="left"))],np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32),epochs=20,batch_size=256,callbacks=cb,verbose=0)
    print("Teacher done",flush=True)

    # Generate teacher logits for INNER only
    inn_user=inn.merge(us,on="uid",how="left"); tlog=tc.predict([ps(inn),eu_f(inn_user)],verbose=0,batch_size=256)
    tix=sorted({i2i[t] for t in ti if t in i2i}); tl=tlog[:,tix]
    X=torch.from_numpy(eu_f(inn_user)).float(); T=torch.from_numpy(tl).float()
    y=torch.from_numpy(np.array([tix.index(i2i.get(str(t))) for t in inn["target_iid"]],dtype=np.int64))
    tids=sorted(ti)

    # Train 5 students on INNER only (reasonable size to avoid overfitting)
    SEEDS=[2026,42,123,456,789]; sts=[]
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        device=torch.device("cuda"); s=StudentNet(ind,len(tids),128).to(device)  # 128 hidden to avoid overfitting
        opt=torch.optim.AdamW(s.parameters(),lr=0.001,weight_decay=1e-5); kl=nn.KLDivLoss(reduction="batchmean"); ce=nn.CrossEntropyLoss()
        dl=DataLoader(TensorDataset(X,T,y),256,shuffle=True)
        for ep in range(50):
            s.train(); tl_=0
            for xb,tb,yb in dl:
                xb,tb,yb=xb.to(device),tb.to(device),yb.to(device); opt.zero_grad()
                sl=s(xb); loss=.5*kl(nn.functional.log_softmax(sl/4,1),nn.functional.softmax(tb/4,1))*16+.5*ce(sl,yb)
                loss.backward(); nn.utils.clip_grad_norm_(s.parameters(),5); opt.step(); tl_+=loss.item()
        sts.append(s.cpu()); print(f"  Seed {sd} done",flush=True)
    torch.save([s.state_dict() for s in sts],ROOT/"models"/"student_inner.pt")
    print("Saved!",flush=True)

    # Evaluate on validation
    student=StudentNet(ind,len(tids),128).to(device)
    sds=torch.load(ROOT/"models"/"student_inner.pt",map_location="cpu",weights_only=True)
    students=[StudentNet(ind,len(tids),128) for _ in sds]
    for ss,sd in zip(students,sds): ss.load_state_dict(sd); ss.to("cpu").eval()

    Xv=torch.from_numpy(eu_f(sv)).float().to("cpu")
    aps=[]
    with torch.no_grad():
        for ss in students:
            lo=ss(Xv).cpu().numpy(); es=np.exp(lo-lo.max(axis=1,keepdims=True)); aps.append(es/es.sum(axis=1,keepdims=True))
    eprobs=np.mean(aps,axis=0)

    # Score with student for cold users only
    from afac2026.recommendation import _build_models, _score_user, _item_feature_index, _build_item_feature_bridge, _build_feature_bridge_index, _fit_cold_start_classifier, _cold_start_predictions
    hw={"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    cw={"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)
    cm=_fit_cold_start_classifier(inn,us,it["iid"].tolist())
    eu=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip()==""]; cp=_cold_start_predictions(cm,eu,100) if not eu.empty else {}

    def score_with_student(sw):
        scs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
            rp=_score_user(row,md,it,ix,tl,10,w)
            if row.uid in cp: base=cp[row.uid][:10]
            else: base=rp[:10]
            scnt=Counter()
            for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
            if sw>0:
                top10_idx=np.argsort(eprobs[i])[-10:][::-1]; sp_=[tids[j] for j in top10_idx]
                for rk,ii in enumerate(sp_,1): scnt[ii]+=sw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; scs.append(1.0/math.log2(rank+1))
            except: scs.append(0.0)
        return float(np.mean(scs))

    no_stu=score_with_student(0)
    with_stu=score_with_student(5.0)
    print(f"\nWithout student (cold rules only): {no_stu:.4f}",flush=True)
    print(f"With student (cold only, inner-trained): {with_stu:.4f}",flush=True)
    print(f"Improvement: {with_stu-no_stu:+.4f}",flush=True)

if __name__=="__main__": main()
