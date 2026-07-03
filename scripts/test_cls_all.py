"""Run all A1 experiments sequentially, save results."""
import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated,_ppr_landmark_features,_graph_structural_features,_knn_label_features,_correct_and_smooth

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Nodes:{adj.shape[0]} Classes:{cc} Train:{len(inner)} Val:{len(valid)}",flush=True)

graph=(adj+adj.T).tocsr()
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]
gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1)
s2h=gn@(gn@attr)
ppr=_ppr_landmark_features(adj,200,2026)
struct=_graph_structural_features(adj)
knn=_knn_label_features(attr,labels,inner,cc,15,2026)
aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
lp=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]

# ===== E1: Enhanced XGBoost/LGBM =====
import xgboost as xgb; import lightgbm as lgb
X_enh=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h,ppr,struct,knn],format="csr")
print(f"Features:{X_enh.shape[1]}",flush=True)

xgb_p=np.zeros((len(valid),cc),dtype=np.float32)
for s in [2026,7,19]:
    m=xgb.XGBClassifier(n_estimators=500,max_depth=3,lr=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
    m.fit(X_enh[inner],labels[inner].astype(int),verbose=False)
    xgb_p+=m.predict_proba(X_enh[valid]).astype(np.float32)
xgb_p/=3.0

lgb_p=np.zeros((len(valid),cc),dtype=np.float32)
for s in [2026,7,19]:
    m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
    m.fit(X_enh[inner],labels[inner].astype(int))
    lgb_p+=m.predict_proba(X_enh[valid]).astype(np.float32)
lgb_p/=3.0

best_enh=0; bw=(0,0,0)
for xw in np.arange(0,0.5,0.02):
    for lw in np.arange(0,0.3,0.02):
        pw=1.0-xw-lw
        if pw<0: continue
        pred=(xw*xgb_p+lw*lgb_p+pw*lp).argmax(1)
        sc=float(accuracy_score(labels[valid].astype(int),pred))
        if sc>best_enh: best_enh,bw=sc,(xw,lw,pw)
print(f"E1(Enhanced): {best_enh:.4f} (x={bw[0]:.2f},l={bw[1]:.2f},lp={bw[2]:.2f})",flush=True)

# ===== E2: Original (baseline) features =====
X_orig=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")
xgb_o=np.zeros((len(valid),cc),dtype=np.float32)
for s in [2026,7,19]:
    m=xgb.XGBClassifier(n_estimators=500,max_depth=3,lr=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
    m.fit(X_orig[inner],labels[inner].astype(int),verbose=False)
    xgb_o+=m.predict_proba(X_orig[valid]).astype(np.float32)
xgb_o/=3.0
lgb_o=np.zeros((len(valid),cc),dtype=np.float32)
for s in [2026,7,19]:
    m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
    m.fit(X_orig[inner],labels[inner].astype(int))
    lgb_o+=m.predict_proba(X_orig[valid]).astype(np.float32)
lgb_o/=3.0
best_orig=0
for xw in np.arange(0,0.5,0.02):
    for lw in np.arange(0,0.3,0.02):
        pw=1.0-xw-lw
        if pw<0: continue
        pred=(xw*xgb_o+lw*lgb_o+pw*lp).argmax(1)
        sc=float(accuracy_score(labels[valid].astype(int),pred))
        if sc>best_orig: best_orig=sc
print(f"E2(Original): {best_orig:.4f}",flush=True)

# ===== E3: Deeper XGBoost + more seeds =====
seeds=[2026,7,19,42,123]; best_deep=0
for md in [4,5,6]:
    xgb_d=np.zeros((len(valid),cc),dtype=np.float32)
    for s in seeds:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=md,lr=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X_orig[inner],labels[inner].astype(int),verbose=False)
        xgb_d+=m.predict_proba(X_orig[valid]).astype(np.float32)
    xgb_d/=len(seeds)
    for xw in np.arange(0,0.5,0.02):
        for lw in np.arange(0,0.3,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            pred=(xw*xgb_d+lw*lgb_o+pw*lp).argmax(1)
            sc=float(accuracy_score(labels[valid].astype(int),pred))
            if sc>best_deep: best_deep=sc
    print(f"  md={md}: best={best_deep:.4f}",flush=True)
print(f"E3(Deeper+MoreSeeds): {best_deep:.4f}",flush=True)

# ===== E4: CatBoost =====
try:
    from catboost import CatBoostClassifier
    best_cb=0
    for dp in [4,6,8]:
        for lr in [0.03,0.05]:
            cb=CatBoostClassifier(iterations=500,depth=dp,learning_rate=lr,loss_function="MultiClass",random_seed=2026,verbose=0)
            cb.fit(X_orig[inner],np.array(labels[inner].astype(int)).ravel())
            sc=float(accuracy_score(labels[valid].astype(int),cb.predict(X_orig[valid]).ravel()))
            if sc>best_cb: best_cb=sc
    print(f"E4(CatBoost): {best_cb:.4f}",flush=True)
except: print("E4: CatBoost not available",flush=True)

# ===== Summary =====
print(f"\n=== SUMMARY ===",flush=True)
print(f"E1(Enhanced): {best_enh:.4f}",flush=True)
print(f"E2(Original): {best_orig:.4f}",flush=True)
print(f"E3(Deeper+5seeds): {best_deep:.4f}",flush=True)
results={"E1_Enhanced":best_enh,"E2_Original":best_orig,"E3_Deeper":best_deep}
Path("/home/huangyk/AFAC2026/logs/cls_all_results.json").write_text(json.dumps(results))
print(f"Saved results",flush=True)
