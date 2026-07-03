"""Stacking: use XGB/LGB/LP predictions as meta-features for LightGBM."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)

# Use 3-fold within training nodes for stacking to avoid overfitting
all_meta_X=np.zeros((len(train_idx),3*cc),dtype=np.float32)  # 3 models * 10 classes
all_meta_y=labels[train_idx].astype(int)
graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,train_idx,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)

from sklearn.model_selection import StratifiedKFold
skf=StratifiedKFold(n_splits=3,shuffle=True,random_state=2026)

for fold,(tr,va) in enumerate(skf.split(train_idx,labels[train_idx].astype(int))):
    inner=train_idx[tr]; valid=train_idx[va]
    print(f"Fold {fold+1}: train={len(inner)} val={len(valid)}",flush=True)
    tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
    lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
    X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")

    # XGBoost predictions for this fold
    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0; all_meta_X[va,:cc]=xp

    # LightGBM predictions
    lp2=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int)); lp2+=m.predict_proba(X[valid]).astype(np.float32)
    lp2/=3.0; all_meta_X[va,cc:2*cc]=lp2

    # LP predictions
    lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]; all_meta_X[va,2*cc:]=lp
    print(f"  XGB:{xp.shape} LGB:{lp2.shape} LP:{lp.shape}",flush=True)

# Train meta-model (LightGBM) on stacked predictions
print(f"\nMeta-features: {all_meta_X.shape}",flush=True)
inner_m,valid_m=train_test_split(np.arange(len(train_idx)),test_size=0.18,random_state=2026,stratify=all_meta_y)

# Try different meta-models
import lightgbm as lgb2
for leaf in [15,31,63]:
    for lr in [0.03,0.05,0.1]:
        meta=lgb2.LGBMClassifier(n_estimators=200,num_leaves=leaf,learning_rate=lr,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=2026,verbose=-1)
        meta.fit(all_meta_X[inner_m],all_meta_y[inner_m])
        pred=meta.predict(all_meta_X[valid_m])
        sc=float(accuracy_score(all_meta_y[valid_m],pred))
        print(f"  Meta LGB leaf={leaf} lr={lr}: {sc:.4f}",flush=True)

# Also: simple weighted average baseline
best=0
for xw in np.arange(0,0.4,0.02):
    for lw in np.arange(0,0.2,0.02):
        pw=1.0-xw-lw
        if pw<0: continue
        sc=float(accuracy_score(all_meta_y[valid_m],(xw*all_meta_X[valid_m,:cc]+lw*all_meta_X[valid_m,cc:2*cc]+pw*all_meta_X[valid_m,2*cc:]).argmax(1)))
        if sc>best: best=sc
print(f"\nWeighted avg baseline: {best:.4f}",flush=True)
