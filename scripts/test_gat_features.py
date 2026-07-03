"""GAT embeddings as XGBoost features."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split; from sklearn.preprocessing import normalize
from afac2026.classification import _load_npz,_class_count,_label_propagation_scores,_augment_graph_for_isolated
import torch, torch.nn.functional as F; from torch_geometric.nn import GATConv; from torch_geometric.data import Data
import xgboost as xgb, lightgbm as lgb

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))

graph=(adj+adj.T).tocsr(); aug=_augment_graph_for_isolated(adj,attr,inner,10,2026)
deg=np.asarray(graph.sum(axis=1)).ravel()[:,None]; gn=normalize(graph+sparse.eye(adj.shape[0],format="csr"),norm="l1",axis=1); s2h=gn@(gn@attr)
tls=sparse.csr_matrix((np.ones(len(inner),dtype=np.float32),(inner,labels[inner].astype(int))),shape=(adj.shape[0],cc))
lfs=[normalize(base@tls,norm="l1",axis=1) for base in [graph,adj,adj.T]]

# GAT to get node embeddings
ei_src,ei_dst=adj.nonzero(); ei=torch.tensor(np.vstack([ei_src,ei_dst]),dtype=torch.long)
ei_rev=torch.tensor(np.vstack([ei_dst,ei_src]),dtype=torch.long)
ei=torch.cat([ei,ei_rev],dim=1); ei=torch.unique(ei,dim=1)
x_t=torch.tensor(attr.toarray(),dtype=torch.float32); y_t=torch.tensor(labels,dtype=torch.long)
d=Data(x=x_t,edge_index=ei,y=y_t)

class GATEmb(torch.nn.Module):
    def __init__(self,i,h,c): super().__init__(); self.c1=GATConv(i,h//4,heads=4,dropout=0.3); self.c2=GATConv(h,h//4,heads=4,dropout=0.3); self.lin=torch.nn.Linear(h,c)
    def forward(self,d,return_emb=False): x,ei=d.x,d.edge_index; x=F.relu(self.c1(x,ei)); x=self.c2(x,ei); emb=F.elu(x); return (self.lin(emb),emb) if return_emb else self.lin(emb)

print("Training GAT for embeddings...",flush=True)
torch.manual_seed(2026); gat=GATEmb(x_t.shape[1],128,cc)
opt=torch.optim.Adam(gat.parameters(),lr=0.005,weight_decay=5e-4)
for ep in range(250): gat.train(); opt.zero_grad(); loss=F.cross_entropy(gat(d)[inner],y_t[inner]); loss.backward(); opt.step()
gat.eval()
with torch.no_grad(): _,gat_emb=gat(d,return_emb=True); gat_emb=gat_emb.cpu().numpy()
print(f"GAT embeddings: {gat_emb.shape}",flush=True)

# XGBoost with GAT embeddings as additional features
for name, include_gat in [("Original features",False),("+GAT embeddings",True)]:
    feat_list=[attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h]
    if include_gat: feat_list.append(sparse.csr_matrix(gat_emb))
    X=sparse.hstack(feat_list,format="csr")
    print(f"\n{name}: dims={X.shape[1]}",flush=True)

    xp=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=xgb.XGBClassifier(n_estimators=500,max_depth=3,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multi:softprob",num_class=cc,eval_metric="mlogloss",tree_method="hist",random_state=s,n_jobs=4)
        m.fit(X[inner],labels[inner].astype(int),verbose=False); xp+=m.predict_proba(X[valid]).astype(np.float32)
    xp/=3.0
    lp_m=np.zeros((len(valid),cc),dtype=np.float32)
    for s in [2026,7,19]:
        m=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.03,subsample=0.9,colsample_bytree=0.85,objective="multiclass",num_class=cc,metric="multi_logloss",random_state=s,n_jobs=4,verbose=-1)
        m.fit(X[inner],labels[inner].astype(int)); lp_m+=m.predict_proba(X[valid]).astype(np.float32)
    lp_m/=3.0
    lp_all=_label_propagation_scores(aug,labels,inner,cc,0.98,150,False)[valid]

    best=0
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            pw=1.0-xw-lw
            if pw<0: continue
            sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp_m+pw*lp_all).argmax(1)))
            if sc>best: best=sc
    print(f"  Best: {best:.4f}",flush=True)
