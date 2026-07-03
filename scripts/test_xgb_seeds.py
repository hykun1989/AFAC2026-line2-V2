"""Test more XGB seeds."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
graph=(adj+adj.T).tocsr()
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]
gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
s2h=gn@(gn@attr)
X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")
aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]

for n_seeds in [3,5,7,9,11]:
    xgb_p=np.zeros((len(valid),cc),dtype=np.float32)
    for s in range(2026,2026+n_seeds):
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False)
        xgb_p+=m.predict_proba(X[valid]).astype(np.float32)
    xgb_p/=n_seeds
    lgb_p=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int))
        lgb_p+=m.predict_proba(X[valid]).astype(np.float32)
    lgb_p/=3.0
    best=0
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xgb_p+lw*lgb_p+pw*lp).argmax(1)))
            if sc>best: best=sc
    print(f"XGB seeds={n_seeds}: best={best:.4f}",flush=True)
