"""
A1 V2: Original model + C&S + structural features. Minimal change.
"""
import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from afac2026.classification import (
    _load_npz, _class_count,
    _graph_label_features, _label_propagation_scores,
    _graph_structural_features, _correct_and_smooth,
    _augment_graph_for_isolated, _knn_label_features,
)

try:
    import xgboost as xgb
except: xgb=None
try:
    import lightgbm as lgb
except: lgb=None

def main():
    adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
    cc=_class_count(labels,train_idx)
    y_train=labels[train_idx].astype(int)

    inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=y_train)
    print(f"Nodes:{adj.shape[0]} Classes:{cc}",flush=True)

    graph=(adj+adj.T).tocsr()
    train_label_seed=sparse.csr_matrix(
        (np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),
        shape=(adj.shape[0],cc),
    )
    # Original features + 2 more: structural + 2-hop label
    label_feats=[]
    for base in [graph,adj,adj.T]:
        label_feats.append(normalize(base@train_label_seed,norm="l1",axis=1))
    degree=np.asarray(graph.sum(axis=1)).ravel()[:,None]
    g_norm=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
    sgc_2hop=g_norm@(g_norm@attr)
    struct=_graph_structural_features(adj)

    xgb_feats=sparse.hstack(
        [attr,*label_feats,sparse.csr_matrix(np.log1p(degree)),sgc_2hop,struct],
        format="csr",
    )
    print(f"Features:{xgb_feats.shape[1]}",flush=True)

    # XGBoost + LGBM (no SMOTE)
    seeds=[2026,7,19]
    xgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
    for s in seeds:
        xm=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        xm.fit(xgb_feats[inner],labels[inner].astype(int),verbose=False)
        xgb_proba+=xm.predict_proba(xgb_feats[valid]).astype(np.float32)
    xgb_proba/=len(seeds)

    lgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
    if lgb:
        for s in seeds:
            lm=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
            lm.fit(xgb_feats[inner],labels[inner].astype(int))
            lgb_proba+=lm.predict_proba(xgb_feats[valid]).astype(np.float32)
        lgb_proba/=len(seeds)

    # Graph augmentation
    aug_graph=_augment_graph_for_isolated(adj,attr,inner,k=10,seed=2026)
    lp=_label_propagation_scores(aug_graph,labels,inner,cc,alpha=0.98,iterations=150,self_loop=False)[valid]

    # Base best (XGB+LGBM+LP ensemble)
    print("\nBase ensemble sweep:",flush=True)
    best_base=0; bw=(0,0,0)
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            pred=(xw*xgb_proba+lw*lgb_proba+pw*lp).argmax(1)
            sc=float(accuracy_score(labels[valid].astype(int),pred))
            if sc>best_base: best_base,bw=sc,(xw,lw,pw)
    print(f"  Base: {best_base:.4f} (x={bw[0]:.2f},l={bw[1]:.2f},lp={bw[2]:.2f})",flush=True)

    # C&S on top of best ensemble
    base_pred=np.zeros((adj.shape[0],cc),dtype=np.float32)
    base_pred[valid]=bw[0]*xgb_proba+bw[1]*lgb_proba+bw[2]*lp
    cs_pred=_correct_and_smooth(adj,base_pred,labels,inner,valid,cc,alpha=0.8,iterations=50,graph_aug=aug_graph)
    cs_acc=float(accuracy_score(labels[valid].astype(int),cs_pred.argmax(1)))
    print(f"  +C&S: {cs_acc:.4f} (delta={cs_acc-best_base:+.4f})",flush=True)

    # Try APPNP smoothing
    from afac2026.classification import _appnp_posterior
    appnp_pred=_appnp_posterior(adj,base_pred,alpha=0.1,n_iter=20)[valid]
    appnp_acc=float(accuracy_score(labels[valid].astype(int),appnp_pred.argmax(1)))
    print(f"  +APPNP: {appnp_acc:.4f} (delta={appnp_acc-best_base:+.4f})",flush=True)

    print(f"\nBest: {max(best_base,cs_acc,appnp_acc):.4f}",flush=True)

if __name__=="__main__": main()
