"""Train 10 students (512 hidden) with different seeds."""
from __future__ import annotations
import math, os, sys, pickle
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afac2026.recommendation import _split_seq, _augment_sparse_training
from sklearn.preprocessing import OneHotEncoder

class StudentNet(nn.Module):
    def __init__(self,ind,nt,hid=512):
        super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
    def forward(self,x): return self.net(x)

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    import tensorflow as tf; from tensorflow import keras; from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")
    ML,ED,GU=50,64,64
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}
    for ix,iid in enumerate(ai2,start=1): i2i[iid]=ix
    vs=len(i2i); tix=sorted({i2i[t] for t in ti if t in i2i})

    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),ML),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-ML:]]; X[i2,:len(sq)]=sq
        return X

    print("Teacher GRU...",flush=True)
    agi=_augment_sparse_training(tr,te,2026,repeats=2)
    ie=layers.Embedding(input_dim=vs,output_dim=ED)
    si=keras.Input(shape=(ML,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(GU,return_sequences=False))(se)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(ED)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(units=vs,use_bias=False)(ne)
    tc=keras.Model(inputs=[si,fi],outputs=sc)
    tc.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    tc.fit([ps(agi),eu_f(agi.merge(us,on="uid",how="left"))],np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32),epochs=20,batch_size=256,callbacks=cb,verbose=0)
    print("Teacher done",flush=True)

    tu=tr.merge(us,on="uid",how="left"); tl=tc.predict([ps(tr),eu_f(tu)],verbose=0,batch_size=256)[:,tix]
    X=torch.from_numpy(eu_f(tu)).float(); T=torch.from_numpy(tl).float()
    y=torch.from_numpy(np.array([tix.index(i2i.get(str(t))) for t in tr["target_iid"]],dtype=np.int64))
    tids=sorted(ti)

    SEEDS=[2026,42,123,456,789,10,20,30,40,50]
    sts=[]
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        device=torch.device("cuda"); s=StudentNet(ind,len(tids),512).to(device)
        opt=torch.optim.AdamW(s.parameters(),lr=0.001,weight_decay=1e-5)
        kl=nn.KLDivLoss(reduction="batchmean"); ce=nn.CrossEntropyLoss()
        dl=DataLoader(TensorDataset(X,T,y),256,shuffle=True)
        for ep in range(50):
            s.train(); tl_=0
            for xb,tb,yb in dl:
                xb,tb,yb=xb.to(device),tb.to(device),yb.to(device); opt.zero_grad()
                sl=s(xb); loss=.5*kl(nn.functional.log_softmax(sl/4,1),nn.functional.softmax(tb/4,1))*16+.5*ce(sl,yb)
                loss.backward(); nn.utils.clip_grad_norm_(s.parameters(),5); opt.step(); tl_+=loss.item()
        sts.append(s.cpu())
        print(f"  Seed {sd} done",flush=True)

    torch.save([s.state_dict() for s in sts],ROOT/"models"/"student_ensemble_v2.pt")
    print("Saved!",flush=True)

if __name__=="__main__": main()
