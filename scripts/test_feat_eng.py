"""
A1 Feature Engineering: test multiple handcrafted features in parallel.
All use the same inner/valid split for fair comparison.
"""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Classes:{cc} Inner:{len(inner)} Val:{len(valid)}",flush=True)

graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs_1hop=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
lfs_2hop=[normalize(gn@lf,norm="l1",axis=1) for lf in lfs_1hop]

# Label entropy features
ent_feats=[]
for lf in lfs_1hop:
    arr=lf.toarray(); eps=1e-10; ent=-np.sum(arr*np.log(arr+eps),axis=1,keepdims=True)
    ent_feats.append(sparse.csr_matrix(ent))
# Feature × label crosses (top-50 attr dims × label)
from sklearn.decomposition import TruncatedSVD
svd=TruncatedSVD(50,random_state=2026); attr_reduced=svd.fit_transform(attr)
cross_feats=[]
for i in range(min(50,attr_reduced.shape[1])):
    for j in range(min(3,len(lfs_1hop))):
        cross=attr_reduced[:,i:i+1]*lfs_1hop[j].toarray()
        cross_feats.append(sparse.csr_matrix(cross))

# Base features
base=[attr,*lfs_1hop,sparse.csr_matrix(np.log1p(deg)),s2h]

configs=[
    ("Baseline(1hop)",base),
    ("+2hop labels",base+lfs_2hop),
    ("+Entropy",base+ent_feats),
    ("+Cross features",base+cross_feats),
    ("+2hop+Entropy+Cross",base+lfs_2hop+ent_feats+cross_feats),
]

results={}
for name,feat_list in configs:
    X=sparse.hstack(feat_list,format="csr")
    print(f"\n{name}: dims={X.shape[1]}",flush=True)
    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0
    lp2=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int)); lp2+=m.predict_proba(X[valid]).astype(np.float32)
    lp2/=3.0
    lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]
    best=0
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp2+pw*lp).argmax(1)))
            if sc>best: best=sc
    results[name]=best
    print(f"  Best: {best:.4f}",flush=True)

print("\n=== RESULTS ===",flush=True)
baseline_val=results.get("Baseline(1hop)",0)
for name,val in results.items():
    delta=val-baseline_val
    flag="<<< NEW BEST" if delta>0 else ""
    print(f"{name:<25} {val:.4f} ({delta:+.4f}) {flag}",flush=True)
