"""
Node2Vec + XGBoost/LGBM for A1 classification.
Generate node embeddings from random walks on graph.
"""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Train:{len(inner)} Val:{len(valid)} Classes:{cc}",flush=True)

# === Node2Vec via random walks ===
print("Generating Node2Vec embeddings...",flush=True)
n_nodes=adj.shape[0]
# Convert to adjacency list for random walks
adj_list={i:[] for i in range(n_nodes)}
for i,j in zip(*adj.nonzero()):
    adj_list[i].append(j)
# Also add undirected edges
for i,j in zip(*adj.T.nonzero()):
    if j not in adj_list[i]: adj_list[i].append(j)

# Simple random walks
rng=np.random.RandomState(2026)
walks=[]
for node in range(n_nodes):
    if len(adj_list[node])==0: continue
    for _ in range(10):  # 10 walks per node
        walk=[node]
        current=node
        for _ in range(20):  # walk length 20
            nbrs=adj_list[current]
            if not nbrs: break
            current=int(rng.choice(nbrs))
            walk.append(current)
        walks.append([str(w) for w in walk])

print(f"  Walks: {len(walks)}",flush=True)

# Train Word2Vec on walks
from gensim.models import Word2Vec
w2v=Word2Vec(sentences=walks,vector_size=128,window=10,min_count=1,sg=1,negative=5,epochs=10,workers=4,seed=2026)
n2v_emb=np.zeros((n_nodes,128),dtype=np.float32)
for i in range(n_nodes):
    if str(i) in w2v.wv: n2v_emb[i]=w2v.wv[str(i)]
print(f"  Node2Vec done: {n2v_emb.shape}",flush=True)

# === Standard features ===
graph=(adj+adj.T).tocsr()
aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]
gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)

for name,feat_list in [
    ("Original",[attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h]),
    ("+Node2Vec",[attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h,sparse.csr_matrix(n2v_emb)]),
]:
    if name=="Original": continue  # skip, only test +Node2Vec
    X=sparse.hstack(feat_list,format="csr")
    print(f"\n{name}: dims={X.shape[1]}",flush=True)

    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=300,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0
    lp_m=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=300,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int)); lp_m+=m.predict_proba(X[valid]).astype(np.float32)
    lp_m/=3.0
    lp_p=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]

    best=0
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp_m+pw*lp_p).argmax(1)))
            if sc>best: best=sc
    print(f"  Best: {best:.4f}",flush=True)
