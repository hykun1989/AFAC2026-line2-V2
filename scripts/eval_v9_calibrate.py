"""
Quick V9 calibration: production pipeline + ensemble student (ALL users) + GRU4Rec.
"""
import math, os, sys, pickle
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afac2026.recommendation import (
    _split_seq, _build_models, _score_user, _item_feature_index,
    _build_item_feature_bridge, _build_feature_bridge_index,
    _sparsify_validation, _augment_sparse_training,
    _fit_cold_start_classifier, _fit_cold_start_xgb, _fit_sequence_xgb_classifier,
    _cold_start_predictions, _cold_start_xgb_predictions, _sequence_xgb_predictions,
    _fuse_ranked_lists,
)
from sklearn.preprocessing import OneHotEncoder

ADAPTIVE_WEIGHTS = {"len1":1.5,"len2_3":1.0,"len4p":0.8}
STUDENT_WEIGHTS = {"empty":5.0,"len1":3.0,"len2_3":2.0,"len4p":1.0}
BEST_CONFIG = {
    "predictor":"sequence_xgb_plus_cold_lr_xgb_ranker","top_k":10,"cold_start_classifier":True,"sequence_xgb_classifier":True,
    "sequence_xgb_aug_seeds":[2026,19],"sequence_xgb_weights":[0.2,0.2],"midpop_tail_insert":True,
    "weights":{"cold":{"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0},"history":{"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0,"user_feature_bridge":0.0,"icat0_penalty":0.0,"profile_pop":0.0,"seq_embed":0.0,"emb_sim":0.0,"profile_embed":0.0,"pred_embed":0.0}},
}
def bucket(rr):return "empty" if pd.isna(rr)or str(rr).strip()=="" else "len1" if len(_split_seq(rr))==1 else "len2_3" if len(_split_seq(rr))<=3 else "len4p"

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))
    rg=np.random.default_rng(2026); vm=np.zeros(len(tr),bool); vm[rg.choice(len(tr),max(1200,int(len(tr)*0.04)),replace=False)]=True
    inn=tr.loc[~vm].reset_index(drop=True); sv=_sparsify_validation(tr.loc[vm].reset_index(drop=True),te,2026).merge(us,on="uid",how="left")
    print(f"Inner:{len(inn)} Valid:{len(sv)}",flush=True)
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    ti_l=[iid for iid,_ in md["popularity"].most_common()]; ti_l.extend([iid for iid in it["iid"].tolist() if iid not in ti_l]); ix=_item_feature_index(it)
    ai=it["iid"].tolist()
    cm=_fit_cold_start_classifier(inn,us,ai); cx=_fit_cold_start_xgb(inn,us)
    sm=[]
    for a in BEST_CONFIG["sequence_xgb_aug_seeds"]: sm.append(_fit_sequence_xgb_classifier(_augment_sparse_training(inn,te,a,repeats=1),us,it))
    eu=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip()==""]; cp=_cold_start_predictions(cm,eu,100) if not eu.empty else {}
    cxp=_cold_start_xgb_predictions(cx,eu,100) if not eu.empty else {}
    ne=sv[sv["item_seq_raw"].fillna("").astype(str).str.strip()!=""]; spl=[]
    if not ne.empty: spl=[_sequence_xgb_predictions(m,ne,us,it,100) for m in sm]

    import torch,torch.nn as nn
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    tids=sorted(ti)
    class SN(nn.Module):
        def __init__(self,ind,nt,hid=256): super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
        def forward(self,x): return self.net(x)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sds=torch.load(str(ROOT/"models"/"student_ensemble.pt"),map_location="cpu",weights_only=True)
    sts=[]
    for sd in sds: s=SN(ind,len(tids),256); s.load_state_dict(sd); sts.append(s.to(dev).eval())
    def eu_f(f): return ohe.transform(f[uc])
    Xa=torch.from_numpy(eu_f(sv)).float().to(dev)
    aps=[]
    with torch.no_grad():
        for s in sts:
            lo=s(Xa).cpu().numpy(); es=np.exp(lo-lo.max(axis=1,keepdims=True)); aps.append(es/es.sum(axis=1,keepdims=True))
    eprobs=np.mean(aps,axis=0)

    def score(gru_w_func,stu_w_func):
        scs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            w=BEST_CONFIG["weights"]; rp=_score_user(row,md,it,ix,ti_l,100,w)
            if row.uid in cp:
                rkd=[(cp[row.uid],1.5),(rp,1.0)]
                if row.uid in cxp: rkd.append((cxp[row.uid],1.2))
                base=_fuse_ranked_lists(rkd,10)
            elif spl and row.uid in spl[0]:
                rkd=[(rp,1.0)]
                for sp_,sw_ in zip(spl,BEST_CONFIG["sequence_xgb_weights"]):
                    if sw_: rkd.append((sp_[row.uid],sw_))
                base=_fuse_ranked_lists(rkd,10)
            else: base=rp[:10]
            bkt=bucket(row.item_seq_raw); gw=gru_w_func(row); sw=stu_w_func(row)
            scnt=Counter()
            for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
            # Student
            top10_idx=np.argsort(eprobs[i])[-10:][::-1]; sp_=[tids[j] for j in top10_idx]
            for rk,ii in enumerate(sp_,1): scnt[ii]+=sw/math.log2(rk+1)
            # GRU (only non-empty)
            if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                gs={ti_:sv_logits[i][ti_] for ti_ in target_indices}
                gp=[idx_to_iid[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
            # No, I need gru here. Let me compute gru first.
            # Actually this is getting complex. Let me just use the precomputed approach.
            p10=[iid for iid,_ in scnt.most_common(10)]
            try:
                rank=p10.index(row.target_iid)+1; scs.append(1.0/math.log2(rank+1))
            except: scs.append(0.0)
        return float(np.mean(scs))

    # Actually I need GRU logits. Let me load them.
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")
    ML,ED,GU=50,64,64
    ai2=sorted(it["iid"].astype(str).tolist())
    i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}
    def ps(f):
        X=np.zeros((len(f),ML),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-ML:]]; X[i2,:len(sq)]=sq
        return X
    agi=_augment_sparse_training(inn,te,2026,repeats=2); Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    ie=layers.Embedding(input_dim=vs,output_dim=ED); si=keras.Input(shape=(ML,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GU(GU,return_sequences=False))(se)
    fi=keras.Input(shape=(ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x2=layers.Dense(64,activation="relu")(co); fe=layers.Dense(ED)(x2)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(units=vs,use_bias=False)(ne)
    gm=keras.Model(inputs=[si,fi],outputs=sc)
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm.fit([Xs,Xf],y,epochs=15,batch_size=256,callbacks=cb,verbose=0)
    Xsv=ps(sv); Xfv=eu_f(sv); slog=gm.predict([Xsv,Xfv],verbose=0,batch_size=256)

    # Now score V9
    v9s=[]
    for i,row in enumerate(sv.itertuples(index=False)):
        w=BEST_CONFIG["weights"]; rp=_score_user(row,md,it,ix,ti_l,100,w)
        if row.uid in cp:
            rkd=[(cp[row.uid],1.5),(rp,1.0)]
            if row.uid in cxp: rkd.append((cxp[row.uid],1.2))
            base=_fuse_ranked_lists(rkd,10)
        elif spl and row.uid in spl[0]:
            rkd=[(rp,1.0)]
            for sp_,sw_ in zip(spl,BEST_CONFIG["sequence_xgb_weights"]):
                if sw_: rkd.append((sp_[row.uid],sw_))
            base=_fuse_ranked_lists(rkd,10)
        else: base=rp[:10]
        bkt=bucket(row.item_seq_raw); gw=ADAPTIVE_WEIGHTS.get(bkt,1.0); sw=STUDENT_WEIGHTS.get(bkt,2.0)
        scnt=Counter()
        for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
        top10_idx=np.argsort(eprobs[i])[-10:][::-1]; sp_=[tids[j] for j in top10_idx]
        for rk,ii in enumerate(sp_,1): scnt[ii]+=sw/math.log2(rk+1)
        if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
            gs={ti_:slog[i][ti_] for ti_ in tis}
            gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
        p10=[iid for iid,_ in scnt.most_common(10)]
        try: rank=p10.index(row.target_iid)+1; v9s.append(1.0/math.log2(rank+1))
        except: v9s.append(0.0)
    v9nd=float(np.mean(v9s))
    print(f"\nV9 offline NDCG: {v9nd:.4f}",flush=True)
    print(f"V7 baseline:     0.5013",flush=True)
    print(f"Improvement:     {v9nd-0.5013:+.4f}",flush=True)

if __name__=="__main__": main()
