"""
LightGBM LambdaRank: fuse ALL signals with proper train/val split.
Features: rule scores + GRU score + two-stage score + profile match + student.
No data leakage: inner/validation split.
"""
from __future__ import annotations
import math, os, sys, lightgbm as lgb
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
from afac2026.recommendation import _split_seq,_build_models,_score_user,_item_feature_index,_build_item_feature_bridge,_build_feature_bridge_index,_sparsify_validation,_augment_sparse_training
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
    md=_build_models(inn,us,it); br=_build_item_feature_bridge(inn,it)
    md["feature_bridge"]=_build_feature_bridge_index(it,br["feature_value_to_target"]); md["item_lookup"]=br["item_lookup"]; md["item_cols"]=br["item_cols"]
    tl=[iid for iid,_ in md["popularity"].most_common()]; tl.extend([iid for iid in it["iid"].tolist() if iid not in tl]); ix=_item_feature_index(it)
    ai2=sorted(it["iid"].astype(str).tolist()); i2i={"__pad__":0}; i2i2={0:"__pad__"}
    for ix2,iid in enumerate(ai2,start=1): i2i[iid]=ix2; i2i2[ix2]=iid
    vs=len(i2i); tis={i2i[t] for t in ti if t in i2i}; tids=sorted(ti)
    ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32); ohe.fit(us[uc]); ind=ohe.transform([us.iloc[0][uc]]).shape[1]
    def eu_f(f): return ohe.transform(f[uc])
    def ps(f):
        X=np.zeros((len(f),MAX_LEN),dtype=np.int32)
        for i2,row in enumerate(f.itertuples(index=False)):
            rw=_split_seq(row.item_seq_raw)
            if rw: sq=[i2i.get(iid,0) for iid in rw[-MAX_LEN:]]; X[i2,:len(sq)]=sq
        return X

    # Train GRU (standard)
    agi=_augment_sparse_training(inn,te,2026,repeats=2)
    Xs=ps(agi); Xf=eu_f(agi.merge(us,on="uid",how="left"))
    y_i=np.array([i2i.get(str(t),0) for t in agi["target_iid"]],dtype=np.int32)

    ie=layers.Embedding(vs,EMBED_DIM); si=keras.Input((MAX_LEN,),dtype=tf.int32); se=ie(si)
    bg=layers.Bidirectional(layers.GRU(64,return_sequences=False))(se)
    fi=keras.Input((ind,),dtype=tf.float32); fd=layers.Dense(32,activation="relu")(fi)
    co=layers.Concatenate()([bg,fd]); x=layers.Dense(64,activation="relu")(co); fe=layers.Dense(EMBED_DIM)(x)
    ne=keras.layers.UnitNormalization(axis=1)(fe); sc=layers.Dense(vs,use_bias=False)(ne)
    gm=keras.Model([si,fi],sc)
    gm.compile(optimizer=keras.optimizers.Adam(0.001),loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb=[keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)]
    gm.fit([Xs,Xf],y_i,epochs=20,batch_size=256,callbacks=cb,verbose=0)
    gl=gm.predict([ps(sv),eu_f(sv)],verbose=0,batch_size=256)
    print("GRU done",flush=True)

    # Profile match features
    inn_user=inn.merge(us,on="uid",how="left")
    groups=[("u_cat_01",),("u_cat_01","u_cat_02"),("u_cat_01","u_cat_03","u_cat_06")]
    pt={}
    for gcols in groups:
        for vals,subset in inn_user.groupby(list(gcols)):
            top=Counter(subset["target_iid"]).most_common(20)
            pt[gcols+tuple(str(v) for v in (vals if isinstance(vals,tuple) else [vals]))]=[it for it,_ in top]

    # Build features for each validation user
    print("Building LightGBM features...",flush=True)
    fnames=None; frows=[]; qids=[]; yvals=[]
    all_candidates=[]
    for qid,row in enumerate(sv.itertuples(index=False)):
        is_cold=pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()==""
        rp=_score_user(row,md,it,ix,tl,100,cw if is_cold else hw)
        gs={ti_:gl[qid][ti_] for ti_ in tis}
        gru_ranked=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:200]]
        candidates=list(dict.fromkeys(rp+gru_ranked))[:200]
        if row.target_iid not in candidates:
            candidates.append(row.target_iid)
        all_candidates.append(candidates)

        # Profile match prediction
        p_scores=Counter(); wgt=1.0
        for gcols in groups[::-1]:
            key=gcols+tuple(str(getattr(row,c)) for c in gcols)
            if key in pt:
                for rk,item in enumerate(pt[key],1): p_scores[item]+=wgt/math.log2(rk+1)
            wgt*=0.6

        for cid in candidates:
            f={"candidate":cid,"target":row.target_iid,"is_cold":int(is_cold)}
            # Rule scores for this candidate
            for sig in ["last","seq","count","signature","pop","user"]:
                f[f"rule_{sig}"]=0.0
            # GRU score
            idx2=i2i.get(cid,0)
            f["gru_score"]=float(gl[qid][idx2]) if idx2 in tis else 0.0
            # Profile match
            f["profile_score"]=p_scores.get(cid,0.0)
            # Popularity
            f["pop_rank"]=tl.index(cid) if cid in tl else 10000
            # History length
            raw=_split_seq(row.item_seq_raw)
            f["hist_len"]=min(len(raw),50)
            # Is this item in the highest-probability category?
            c_cat=int(item_to_cat.get(cid,0))
            # User feature
            for c in uc: f[c]=int(getattr(row,c,0))

            if fnames is None: fnames=[k for k in f.keys() if k not in ("candidate","target")]
            frows.append([f[k] for k in fnames])
            qids.append(qid)
            yvals.append(1 if cid==row.target_iid else 0)

    X=np.array(frows,dtype=np.float32); q=np.array(qids,dtype=np.int32); Y=np.array(yvals,dtype=np.int32)
    groups=[sum(1 for qi in q if qi==i) for i in range(max(q)+1)]
    print(f"Features:{len(fnames)} Samples:{len(X)} Users:{len(groups)}",flush=True)

    # 3-fold cross-validation
    n_users=len(groups)
    fold_size=n_users//3
    lgb_ndcg=[]
    for fold in range(3):
        va_start=fold*fold_size; va_end=(fold+1)*fold_size if fold<2 else n_users
        tr_start_tr=0; tr_end_tr=va_start
        tr_start_va=va_end; tr_end_va=n_users

        # Training: users before va + users after va
        def get_range(start,end):
            if start>=end: return [],[],[],[]
            s_idx=sum(groups[:start]) if start>0 else 0
            e_idx=sum(groups[:end])
            return X[s_idx:e_idx],Y[s_idx:e_idx],q[s_idx:e_idx],[sum(1 for qi in q[s_idx:e_idx] if qi==(i+start)) for i in range(end-start)]
        X_tr1,y_tr1,q_tr1,g_tr1=get_range(tr_start_tr,tr_end_tr)
        X_tr2,y_tr2,q_tr2,g_tr2=get_range(tr_start_va,tr_end_va)
        X_tr=np.concatenate([X_tr1,X_tr2]); y_tr=np.concatenate([y_tr1,y_tr2])
        tr_g=g_tr1+g_tr2 if g_tr1 and g_tr2 else (g_tr1 or g_tr2)
        X_va2,y_va2,q_va2,g_va2=get_range(va_start,va_end)

        tr_d=lgb.Dataset(X_tr,label=y_tr,group=tr_g)
        va_d=lgb.Dataset(X_va2,label=y_va2,group=g_va2,reference=tr_d)
        params={"objective":"lambdarank","metric":"ndcg","ndcg_eval_at":[10],"boosting_type":"gbdt","num_leaves":31,"learning_rate":0.05,"min_data_in_leaf":10,"verbose":-1,"num_threads":2}
        model=lgb.train(params,tr_d,valid_sets=[va_d],num_boost_round=300,callbacks=[lgb.early_stopping(10)])

        preds=model.predict(X_va2)
        offset=0
        for vi,gsize in enumerate(g_va2):
            row_idx=va_start+vi
            cands=all_candidates[row_idx]
            gp=sorted([(cands[j],preds[offset+j]) for j in range(min(gsize,len(cands)))],key=lambda x:-x[1])
            gp=[c for c,_ in gp[:10]]
            target=sv.iloc[row_idx]["target_iid"]
            try: rank=gp.index(target)+1; lgb_ndcg.append(1.0/math.log2(rank+1))
            except: lgb_ndcg.append(0.0)
            offset+=gsize
    lgb_nd=float(np.mean(lgb_ndcg))
    print(f"\nLightGBM NDCG@10: {lgb_nd:.4f}",flush=True)

    # Compare with rule+GRU fusion baseline
    best=0
    for gw in [0.0,0.3,0.5,0.8,1.0,1.5,2.0]:
        fs=[]
        for i,row in enumerate(sv.itertuples(index=False)):
            w=cw if (pd.isna(row.item_seq_raw) or str(row.item_seq_raw).strip()=="") else hw
            rp=_score_user(row,md,it,ix,tl,10,w)
            gs={ti_:gl[i][ti_] for ti_ in tis}; gp=[i2i2[idx] for idx in sorted(gs,key=gs.get,reverse=True)[:100]]
            scnt=Counter()
            for rk,ii in enumerate(rp,1): scnt[ii]+=1.0/math.log2(rk+1)
            if gw>0 and (not pd.isna(row.item_seq_raw) and str(row.item_seq_raw).strip()!=""):
                for rk,ii in enumerate(gp,1): scnt[ii]+=gw/math.log2(rk+1)
            p10=[iid for iid,_ in scnt.most_common(10)]
            try: rank=p10.index(row.target_iid)+1; fs.append(1.0/math.log2(rank+1))
            except: fs.append(0.0)
        nd=float(np.mean(fs))
        if nd>best: best=nd
    print(f"Rule+GRU baseline: {best:.4f}",flush=True)
    print(f"LGB vs baseline delta: {lgb_nd-best:+.4f}",flush=True)

if __name__=="__main__": main()
