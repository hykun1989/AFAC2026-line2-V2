"""Self-training with checkpoint/resume. V2."""
import sys, json, os; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

CKPT="/home/huangyk/AFAC2026/logs/self_ckpt.json"
adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)

# Resume or start fresh
if os.path.exists(CKPT):
    d=json.load(open(CKPT)); extended_train=d["nodes"]; round_start=d["round"]+1; prev_best=d["best"]
    print(f"Resume round {round_start} with {len(extended_train)} nodes",flush=True)
else:
    extended_train=list(inner); round_start=0; prev_best=0
    print(f"Fresh start: {len(inner)} train",flush=True)

for round_ in range(round_start,5):
    et=np.array(sorted(extended_train))
    tls=sparse.csr_matrix((np.ones(len(et),dtype=np.float32),(et,labels[et].astype(int))),shape=(adj.shape[0],cc))
    lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
    X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")

    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[et],labels[et].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0
    lp_m=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[et],labels[et].astype(int)); lp_m+=m.predict_proba(X[valid]).astype(np.float32)
    lp_m/=3.0
    lp_p=_label_propagation_scores(aug,labels,et,cc,0.98,150,False)[valid]

    best=0; bw=None
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp_m+pw*lp_p).argmax(1)))
            if sc>best: best,bw=sc,(xw,lw,pw)
    print(f"R{round_}: best={best:.4f} nodes={len(et)}",flush=True)

    if best>prev_best+0.001 and round_<4:
        prob=bw[0]*xp+bw[1]*lp_m+bw[2]*lp_p; conf=prob.max(1); pred=prob.argmax(1)
        mask=np.array([v not in extended_train for v in valid]); vc=conf[mask]; vp=pred[mask]; vi=valid[mask]
        top200=np.argsort(vc)[-200:]; nn=vi[top200]; nl=vp[top200]
        extended_train=list(set(extended_train)|set(nn.tolist()))
        json.dump({"round":round_,"nodes":extended_train,"best":best},open(CKPT,"w"))
        print(f"  +{len(nn)} pseudo (ckpt saved)",flush=True)
    else:
        break
    prev_best=best

print(f"FINAL: {best:.4f}",flush=True)
