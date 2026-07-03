"""
V12: Two-stage prediction (category → item) + production pipeline + ensemble student.
Category prediction reduces 235→~50 candidates, making item prediction easier.
"""
from __future__ import annotations
import csv, math, os, sys, pickle, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_build_item_feature_bridge,_build_feature_bridge_index,_augment_sparse_training,_fit_cold_start_classifier,_fit_cold_start_xgb,_fit_sequence_xgb_classifier,_cold_start_predictions,_cold_start_xgb_predictions,_sequence_xgb_predictions,_fuse_ranked_lists
from sklearn.preprocessing import OneHotEncoder

ADAPT={"len1":1.5,"len2_3":1.0,"len4p":0.8}
BEST_CONFIG={"predictor":"sequence_xgb_plus_cold_lr_xgb_ranker","top_k":10,"cold_start_classifier":True,"sequence_xgb_classifier":True,"sequence_xgb_aug_seeds":[2026,19],"sequence_xgb_weights":[0.2,0.2],"midpop_tail_insert":True,"weights":{"cold":{"last":0.0,"seq":0.0,"count":0.0,"seen_self":0.0,"user":0.05,"user_pair":0.2,"user_group":5.0,"item_feature":0.0,"pop":0.4,"signature":0.0,"diffusion":0.0,"novelty":0.0,"group_pop":1.0},"history":{"last":3.0,"seq":1.2,"count":0.7,"seen_self":12.0,"user":0.25,"user_pair":0.1,"user_group":0.15,"item_feature":0.02,"pop":0.4,"signature":5.5,"diffusion":0.0,"novelty":0.0}}}

def bucket(rr):
    if pd.isna(rr) or str(rr).strip()=="": return "empty"
    n=len(_split_seq(rr)); return "len1" if n==1 else "len2_3" if n<=3 else "len4p"

def main():
    dd=Path("data/rec_data"); tr=pd.read_csv(dd/"train.csv"); te=pd.read_csv(dd/"test.csv")
    it=pd.read_csv(dd/"item.csv"); us=pd.read_csv(dd/"user.csv"); uc=[c for c in us.columns if c!="uid"]
    ti=set(tr["target_iid"].astype(str))

    # Build category maps
    item_to_cat=dict(zip(it["iid"].astype(str),it["i_cat_01"]))
    cat_to_items=defaultdict(list)
    for iid,cat in item_to_cat.items():
        if iid in ti: cat_to_items[int(cat)].append(iid)
    num_cats=int(it["i_cat_01"].max())+1
    print(f"Categories:{num_cats}",flush=True)

    # Step 1: Production pipeline
    print("=== Step 1: Production ===",flush=True)
    md=_build_models(tr,us,it); br=_build_item_feature_bridge(tr,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it); ai=it["iid"].tolist()
    cm=_fit_cold_start_classifier(tr,us,ai); cx=_fit_cold_start_xgb(tr,us)
    sm=[]
    for a in BEST_CONFIG["sequence_xgb_aug_seeds"]: sm.append(_fit_sequence_xgb_classifier(_augment_sparse_training(tr,te,a,repeats=1),us,it))
    tu=te.merge(us,on="uid",how="left"); eu=tu[tu["item_seq_raw"].fillna("").astype(str).str.strip()==""]
    cp=_cold_start_predictions(cm,eu,100) if not eu.empty else {}; cxp=_cold_start_xgb_predictions(cx,eu,100) if not eu.empty else {}
    ne=tu[tu["item_seq_raw"].fillna("").astype(str).str.strip()!=""]; spl=[]
    if not ne.empty: spl=[_sequence_xgb_predictions(m,ne,us,it,100) for m in sm]

    base_preds={}
    for row in tu.itertuples(index=False):
        w=BEST_CONFIG["weights"]; rp=_score_user(row,md,it,ix,tl,100,w)
        if row.uid in cp:
            rkd=[(cp[row.uid],1.5),(rp,1.0)]
            if row.uid in cxp: rkd.append((cxp[row.uid],1.2))
            base_preds[row.uid]=_fuse_ranked_lists(rkd,10)
        elif spl and row.uid in spl[0]:
            rkd=[(rp,1.0)]
            for sp_,sw_ in zip(spl,BEST_CONFIG["sequence_xgb_weights"]):
                if sw_: rkd.append((sp_[row.uid],sw_))
            base_preds[row.uid]=_fuse_ranked_lists(rkd,10)
        else: base_preds[row.uid]=rp[:10]
    print(f"  Base: {len(base_preds)}",flush=True)

    # Step 2: Two-stage GRU (category→item)
    print("=== Step 2: Two-stage GRU ===",flush=True)
    import tensorflow as tf; from tensorflow import keras; from tensorflow.keras import layers
    tf.get_logger().setLevel("ERROR")
    ML,ED,GU=50,64,64; ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i)
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),ML),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-ML:]]; X[i2,:len(sq)]=sq
        return X

    agi=_augment_sparse_training(tr,te,2026,repeats=2)
    Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y_i=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)
    y_c=np.array([int(item_to_cat.get(str(t),0)) for t in agi["target_iid"]],dtype=np.int32)

    ie=layers.Embedding(vs,ED); si=keras.Input((ML,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(GU,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(ED)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe)
    cat_scores=layers.Dense(num_cats,name="cat")(ne)
    item_scores=layers.Dense(vs,use_bias=False,name="item")(ne)
    gm=keras.Model([si,fi],[cat_scores,item_scores])
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss={"cat":keras.losses.SparseCategoricalCrossentropy(from_logits=True),"item":keras.losses.SparseCategoricalCrossentropy(from_logits=True)},loss_weights={"cat":0.5,"item":1.0})
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm.fit([Xs,Xf],{"cat":y_c,"item":y_i},epochs=20,batch_size=256,callbacks=cb,verbose=0)
    cl,il=gm.predict([ps(tu),eu_f(tu)],verbose=0,batch_size=256)
    print("  Two-stage GRU trained!",flush=True)

    # Step 3: Ensemble student for cold users
    print("=== Step 3: Ensemble student ===",flush=True)
    import torch,torch.nn as nn
    tids=sorted(ti)
    class SN(nn.Module):
        def __init__(self,ind,nt,hid=256): super().__init__(); self.net=nn.Sequential(nn.Linear(ind,hid),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid,hid//2),nn.ReLU(),nn.Dropout(0.2),nn.Linear(hid//2,nt))
        def forward(self,x): return self.net(x)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sds=torch.load(str(ROOT/"models"/"student_ensemble.pt"),map_location="cpu",weights_only=True)
    sts=[]
    for sd in sds: s=SN(ind,len(tids),256); s.load_state_dict(sd); sts.append(s.to(dev).eval())
    Xa=torch.from_numpy(eu_f(tu)).float().to(dev)
    aps=[]
    with torch.no_grad():
        for s in sts:
            lo=s(Xa).cpu().numpy(); es=np.exp(lo-lo.max(axis=1,keepdims=True)); aps.append(es/es.sum(axis=1,keepdims=True))
    eprobs=np.mean(aps,axis=0)
    print(f"  Loaded {len(sts)} students",flush=True)

    # Step 4: Fuse (production + two-stage GRU + student)
    print("=== Step 4: Fuse ===",flush=True)
    out_path=ROOT/"submission"/"A2_v12.csv"
    with open(out_path,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["uid","prediction"])
        for i,row in enumerate(tu.itertuples(index=False)):
            bkt=bucket(row.item_seq_raw); base=base_preds.get(row.uid,[])
            gw=ADAPT.get(bkt,1.0)
            # Two-stage GRU: top-K categories → items within those cats
            c_probs=np.exp(cl[i]-cl[i].max()); c_probs/=c_probs.sum()
            top_cats=np.argsort(c_probs)[-3:][::-1]
            gru_items={}
            for c in top_cats:
                for iid in cat_to_items.get(int(c),[]):
                    idx=i2i.get(iid,0)
                    if idx>0: gru_items[iid]=il[i][idx]
            ts_gru=sorted(gru_items,key=gru_items.get,reverse=True)[:100]

            # Student prediction
            top10_idx=np.argsort(eprobs[i])[-10:][::-1]; sp_=[tids[j] for j in top10_idx]

            scnt=Counter()
            for rk,ii in enumerate(base,1): scnt[ii]+=1.0/math.log2(rk+1)
            # Student (only for cold users with higher weight)
            sw=5.0 if bkt=="empty" else 1.0
            for rk,ii in enumerate(sp_,1): scnt[ii]+=sw/math.log2(rk+1)
            # Two-stage GRU (all non-cold users)
            if bkt!="empty" and gw>0:
                for rk,ii in enumerate(ts_gru,1): scnt[ii]+=gw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            w.writerow([row.uid,",".join(p10)])

    print(f"Saved:{out_path}",flush=True)
    zp=ROOT/"submission"/"prediction_v12.zip"
    with zipfile.ZipFile(zp,"w",compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(ROOT/"submission"/"A1.csv",arcname="A1.csv"); zf.write(out_path,arcname="A2.csv")
    print(f"Zipped:{zp}",flush=True)
    import subprocess
    r=subprocess.run([sys.executable,str(ROOT/"scripts"/"validate_submission.py")],capture_output=True,text=True)
    print(r.stdout.strip(),flush=True)

if __name__=="__main__": main()
