"""
A1 V3: Focal loss + deeper trees + more seeds + graph augmentation.
No SMOTE, no C&S (both hurt). Focus on model tuning.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from afac2026.classification import (
    _load_npz,_class_count,_label_propagation_scores,
    _augment_graph_for_isolated,_focal_loss_objective,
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

    inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
    print(f"Classes:{cc}",flush=True)

    graph=(adj+adj.T).tocsr()
    train_label_seed=sparse.csr_matrix(
        (np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),
        shape=(adj.shape[0],cc),
    )
    label_feats=[normalize(base@train_label_seed,norm="l1",axis=1) for base in [graph,adj,adj.T]]
    degree=np.asarray(graph.sum(axis=1)).ravel()[:,None]
    g_norm=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
    sgc_2hop=g_norm@(g_norm@attr)

    xgb_feats=sparse.hstack([attr,*label_feats,sparse.csr_matrix(np.log1p(degree)),sgc_2hop],format="csr")
    print(f"Features:{xgb_feats.shape[1]}",flush=True)

    aug_graph=_augment_graph_for_isolated(adj,attr,inner,k=10,seed=2026)

    # Grid search over hyperparams
    configs=[
        ("baseline",3,0.03,[2026,7,19],False),
        ("deeper",5,0.03,[2026,7,19],False),
        ("more_trees",3,0.05,[2026,7,19,42,123],False),
        ("focal_more",5,0.03,[2026,7,19,42],True),
        ("focal_deeper",6,0.02,[2026,7,19,42,123],True),
    ]
    best_overall=0; best_name=""
    for name,md,lr,seeds,use_focal in configs:
        print(f"\n{name}: md={md},lr={lr},seeds={len(seeds)},focal={use_focal}",flush=True)
        kwargs={"n_estimators":500,"max_depth":md,"learning_rate":lr,"subsample":0.9,"colsample_bytree":0.85,"objective":"multi:softprob","num_class":cc,"eval_metric":"mlogloss","tree_method":"hist","n_jobs":4}
        xgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
        for s in seeds:
            if use_focal:
                xm=xgb.XGBClassifier(**kwargs,random_state=s)
                fl=_focal_loss_objective(gamma=2.0)
                xm.fit(xgb_feats[inner],labels[inner].astype(int),verbose=False,obj=fl)
                xgb_proba+=xm.predict_proba(xgb_feats[valid]).astype(np.float32)
            else:
                xm=xgb.XGBClassifier(**kwargs,random_state=s)
                xm.fit(xgb_feats[inner],labels[inner].astype(int),verbose=False)
                xgb_proba+=xm.predict_proba(xgb_feats[valid]).astype(np.float32)
        xgb_proba/=len(seeds)

        lgb_proba=None
        if lgb:
            lgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
            for s in seeds[:3]:
                lm=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
                lm.fit(xgb_feats[inner],labels[inner].astype(int))
                lgb_proba+=lm.predict_proba(xgb_feats[valid]).astype(np.float32)
            lgb_proba/=3.0

        lp=_label_propagation_scores(aug_graph,labels,inner,cc,alpha=0.98,iterations=150,self_loop=False)[valid]

        best=0; bw=(0,0,0)
        for xw in np.arange(0,0.5,0.02):
            lw_list=np.arange(0,0.3,0.02) if lgb_proba is not None else [0]
            for lw in lw_list:
                pw=1.0-xw-lw
                if pw<0: continue
                if lgb_proba is not None:
                    pred=(xw*xgb_proba+lw*lgb_proba+pw*lp).argmax(1)
                else:
                    pred=(xw*xgb_proba+pw*lp).argmax(1)
                sc=float(accuracy_score(labels[valid].astype(int),pred))
                if sc>best: best,bw=sc,(xw,lw,pw)
        print(f"  Best:{best:.4f} (x={bw[0]:.2f},l={bw[1]:.2f},lp={bw[2]:.2f})",flush=True)
        if best>best_overall: best_overall,best_name=best,name
    print(f"\nBest overall: {best_name} = {best_overall:.4f}",flush=True)

if __name__=="__main__": main()
