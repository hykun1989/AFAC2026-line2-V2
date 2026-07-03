"""
A1 Multi-model: Add CatBoost + sweep LP alphas + deeper XGBoost.
All runs on same split as baseline for fair comparison.
"""
import sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated

t0=time.time()
adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Nodes:{adj.shape[0]} Classes:{cc}",flush=True)

graph=(adj+adj.T).tocsr()
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]
gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
s2h=gn@(gn@attr)
aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)

X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")

# XGBoost (fix: learning_rate, not lr)
import xgboost as xgb
xgb_p=np.zeros((len(valid),cc),dtype=np.float32)
seeds_xgb=[2026,7,19,42]
for s in seeds_xgb:
    m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
    m.fit(X[inner],labels[inner].astype(int),verbose=False)
    xgb_p+=m.predict_proba(X[valid]).astype(np.float32)
xgb_p/=len(seeds_xgb)
print(f"XGBoost done ({len(seeds_xgb)} seeds)",flush=True)

# LightGBM
import lightgbm as lgb
lgb_p=np.zeros((len(valid),cc),dtype=np.float32)
for s in [2026,7,19]:
    m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
    m.fit(X[inner],labels[inner].astype(int))
    lgb_p+=m.predict_proba(X[valid]).astype(np.float32)
lgb_p/=3.0
print("LightGBM done",flush=True)

# CatBoost
try:
    from catboost import CatBoostClassifier
    cb_p=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        cbm=CatBoostClassifier(iterations=500,depth=6,learning_rate=0.03,loss_function="MultiClass",random_seed=s,verbose=0)
        cbm.fit(X[inner],np.array(labels[inner].astype(int)).ravel())
        cb_p+=cbm.predict_proba(X[valid]).astype(np.float32)
    cb_p/=3.0
    print("CatBoost done",flush=True)
    has_cb=True
except: has_cb=False; print("No CatBoost",flush=True)

# LP with multiple alphas
best=0; best_config=""
for alpha in [0.85,0.90,0.95,0.98]:
    lp_p=_label_propagation_scores(aug,labels,inner,cc,alpha,150,False)[valid]
    # Sweep all weights including CatBoost
    models=[("xb",xgb_p),("lgb",lgb_p),("lp",lp_p)]
    if has_cb: models.append(("cb",cb_p))
    n_models=len(models)
    # Grid search with granular weight
    for w1 in np.arange(0,0.6,0.03):
        for w2 in np.arange(0,0.4,0.03):
            for w3 in np.arange(0,0.7,0.03):
                wsum=w1+w2+w3+0
                if wsum>1.0: continue
                if n_models==4:
                    w4=1.0-wsum
                    pred=(w1*xgb_p+w2*lgb_p+w3*lp_p+w4*cb_p).argmax(1)
                else:
                    w4=1.0-wsum
                    pred=(w1*xgb_p+w2*lgb_p+w4*lp_p).argmax(1)
                sc=float(accuracy_score(labels[valid].astype(int),pred))
                if sc>best: best,best_config=sc,f"a={alpha} x={w1:.2f} l={w2:.2f} lp={w3:.2f} cb={w4:.2f}"
    print(f"  LP alpha={alpha}: best={best:.4f}",flush=True)

print(f"\nBest: {best:.4f} config={best_config}",flush=True)
print(f"Time: {time.time()-t0:.0f}s",flush=True)
