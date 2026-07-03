"""Grid search optimal XGBoost/LGBM params for A1."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")
lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]
print(f"Dims:{X.shape[1]}",flush=True)

best=0; best_cfg=""
for depth in [3,4,5,6]:
    for n_est in [300,500,800]:
        for lr in [0.02,0.03,0.05]:
            for ss in [0.8,0.9]:
                xp=np.zeros((len(valid),cc),dtype=np.float32)
                for s in [2026,7,19]:
                    m=xgb.XGBClassifier(n_estimators=n_est,max_depth=depth,learning_rate=lr,subsample=ss,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
                    m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
                xp/=3.0
                for xw in np.arange(0,0.5,0.02):
                    pw=1.0-xw
                    if pw<0: continue
                    sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+pw*lp).argmax(1)))
                    if sc>best: best,best_cfg=sc,f"d={depth} n={n_est} lr={lr} ss={ss} xw={xw:.2f}"
    print(f"  depth={depth}: best={best:.4f} ({best_cfg})",flush=True)
print(f"\nBEST: {best:.4f} {best_cfg}",flush=True)
