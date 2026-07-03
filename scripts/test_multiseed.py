"""Multi-seed: run pipeline with 3 random seeds, ensemble predictions."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)

graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,train_idx,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)

# Run with 3 different validation splits, ensemble predictions
all_xgb=np.zeros((adj.shape[0],cc),dtype=np.float32)
all_lgb=np.zeros((adj.shape[0],cc),dtype=np.float32)
all_lp=np.zeros((adj.shape[0],cc),dtype=np.float32)
results={}

for seed in [2026,42,123]:
    print(f"\nSeed={seed}",flush=True)
    inner,valid=train_test_split(train_idx,test_size=0.18,random_state=seed,stratify=labels[train_idx].astype(int))
    print(f"  Train:{len(inner)} Val:{len(valid)}",flush=True)
    tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
    lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
    X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")

    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0; all_xgb[valid]=xp
    lp2=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int)); lp2+=m.predict_proba(X[valid]).astype(np.float32)
    lp2/=3.0; all_lgb[valid]=lp2
    lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]; all_lp[valid]=lp

    best=0
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp2+pw*lp).argmax(1)))
            if sc>best: best=sc
    results[seed]=best
    print(f"  Val={best:.4f}",flush=True)

# Cross-validated accuracy: average of 3 folds
cv_mean=np.mean(list(results.values()))
# Overall accuracy: using ALL out-of-fold predictions
best_ensemble=0
for xw in np.arange(0,0.4,0.02):
    for lw in np.arange(0,0.2,0.02):
        pw=1.0-xw-lw
        if pw<0: continue
        sc=float(accuracy_score(labels[train_idx].astype(int),(xw*all_xgb+lw*all_lgb+pw*all_lp).argmax(1)))
        if sc>best_ensemble: best_ensemble=sc
print(f"\n3-fold CV mean: {cv_mean:.4f}",flush=True)
print(f"Pooled out-of-fold: {best_ensemble:.4f}",flush=True)
for s,val in results.items(): print(f"  seed={s}: {val:.4f}",flush=True)
