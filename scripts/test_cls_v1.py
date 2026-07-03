"""
A1 V1: Enhanced XGBoost/LGBM with all advanced features + C&S.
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
    _sgc_feature_propagation, _directed_sgc_propagation,
    _ppr_landmark_features, _graph_structural_features,
    _smote_oversample, _correct_and_smooth,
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
    print(f"Nodes:{adj.shape[0]} Classes:{cc} Train:{len(inner)} Val:{len(valid)}",flush=True)

    # === Enhanced features for XGBoost/LGBM ===
    graph=(adj+adj.T).tocsr()
    train_label_seed=sparse.csr_matrix(
        (np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),
        shape=(adj.shape[0],cc),
    )
    # 1. Multi-hop label features (out/in/undirected × 3 hops)
    label_features=[]
    for base in [graph,adj,adj.T]:
        current=train_label_seed.copy()
        for h in range(3):
            current=normalize(base @ current, norm="l1", axis=1)
            label_features.append(current)
    # 2. SGC features (2-hop attr propagation)
    g_norm=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
    sgc_1hop=g_norm@attr; sgc_2hop=g_norm@sgc_1hop; sgc_3hop=g_norm@sgc_2hop
    # 3. Structural features
    struct=_graph_structural_features(adj)
    # 4. PPR landmarks
    ppr=_ppr_landmark_features(adj,200,2026)
    # 5. KNN label features
    knn_labels=_knn_label_features(attr,labels,inner,cc,k=15,seed=2026)
    # 6. Graph augmentation
    aug_graph=_augment_graph_for_isolated(adj,attr,inner,k=10,seed=2026)

    xgb_feats=sparse.hstack(
        [attr, *label_features, sgc_2hop, sgc_3hop, struct, ppr, knn_labels],
        format="csr",
    )
    print(f"Features: {xgb_feats.shape[1]} dims",flush=True)

    # SMOTE oversample training data
    X_tr=xgb_feats[inner].toarray()
    print("SMOTE...",flush=True)
    X_sm,y_sm=_smote_oversample(X_tr,labels[inner].astype(int),target_ratio=0.3,seed=2026)
    print(f"  SMOTE: {X_tr.shape[0]} -> {X_sm.shape[0]}",flush=True)

    # === XGBoost + LightGBM ensemble ===
    xgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
    seeds=[2026,7,19,42]
    for s in seeds:
        xm=xgb.XGBClassifier(n_estimators=500,max_depth=4,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        xm.fit(X_sm,y_sm,verbose=False)
        xgb_proba+=xm.predict_proba(xgb_feats[valid]).astype(np.float32)
    xgb_proba/=len(seeds)

    lgb_proba=np.zeros((len(valid),cc),dtype=np.float32)
    if lgb:
        for s in seeds:
            lm=lgb.LGBMClassifier(n_estimators=500,max_depth=6,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
            lm.fit(X_sm,y_sm)
            lgb_proba+=lm.predict_proba(xgb_feats[valid]).astype(np.float32)
        lgb_proba/=len(seeds)

    # LP scores with augmented graph
    lp=_label_propagation_scores(aug_graph,labels,inner,cc,alpha=0.95,iterations=150,self_loop=False)[valid]

    # === C&S post-processing ===
    print("C&S...",flush=True)
    base_pred=np.zeros((adj.shape[0],cc),dtype=np.float32)
    base_pred[valid]=0.3*xgb_proba+0.1*lgb_proba+0.6*lp
    cs_pred=_correct_and_smooth(adj,base_pred,labels,inner,valid,cc,alpha=0.8,iterations=50,graph_aug=aug_graph)

    # Grid search weights
    best=0; bw=(0,0,0)
    for xw in np.arange(0,0.6,0.05):
        for lw in np.arange(0,0.3,0.05):
            pw=1.0-xw-lw
            if pw<0: continue
            pred=(xw*xgb_proba+lw*lgb_proba+pw*lp).argmax(1)
            sc=float(accuracy_score(labels[valid].astype(int),pred))
            if sc>best: best,bw=sc,(xw,lw,pw)
    print(f"\nBest ensemble: {best:.4f} (xgb={bw[0]:.2f}, lgb={bw[1]:.2f}, lp={bw[2]:.2f})",flush=True)

    # C&S evaluation
    cs_acc=float(accuracy_score(labels[valid].astype(int),cs_pred.argmax(1)))
    print(f"C&S: {cs_acc:.4f}",flush=True)
    print(f"Best overall: {max(best,cs_acc):.4f}",flush=True)

if __name__=="__main__": main()
