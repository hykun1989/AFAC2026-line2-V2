"""Final ensemble: GAT self-train + XGB + LGB + LP"""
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
X=sparse.hstack([attr,*lfs,sparse.csr_matrix(np.log1p(deg)),s2h],format="csr")

# XGB+LGB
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

# GAT self-train (4 rounds)
ei_src,ei_dst=adj.nonzero(); ei=torch.tensor(np.vstack([ei_src,ei_dst]),dtype=torch.long)
ei_rev=torch.tensor(np.vstack([ei_dst,ei_src]),dtype=torch.long)
ei=torch.cat([ei,ei_rev],dim=1); ei=torch.unique(ei,dim=1)
x_t=torch.tensor(attr.toarray(),dtype=torch.float32); y_t=torch.tensor(labels,dtype=torch.long)
d=Data(x=x_t,edge_index=ei,y=y_t)

class GATNet(torch.nn.Module):
    def __init__(s,i,h,c):super().__init__();s.c1=GATConv(i,h//4,heads=4,dropout=0.3);s.c2=GATConv(h,h//4,heads=4,dropout=0.3);s.lin=torch.nn.Linear(h,c)
    def forward(s,d):x,ei=d.x,d.edge_index;x=F.relu(s.c1(x,ei));x=s.c2(x,ei);x=F.elu(x);return s.lin(x)

ct=list(inner)
for r in range(4):
    mask=torch.zeros(len(y_t),dtype=torch.bool); mask[ct]=True
    torch.manual_seed(2026); gat=GATNet(x_t.shape[1],128,cc)
    opt=torch.optim.Adam(gat.parameters(),lr=0.005,weight_decay=5e-4)
    for _ in range(300): opt.zero_grad(); loss=F.cross_entropy(gat(d)[mask],y_t[mask]); loss.backward(); opt.step()
    if r<3:
        gat.eval()
        with torch.no_grad(): prob=F.softmax(gat(d),dim=1).cpu().numpy(); conf=prob.max(1); pred=prob.argmax(1)
        cand=[v for v in valid if v not in ct]; vc=conf[cand]; vp=pred[cand]
        top150=np.argsort(vc)[-150:]; ct=list(set(ct)|set(np.array(cand)[top150].tolist()))
    print(f"  Round {r+1} GAT done ({len(ct)} nodes)",flush=True)

gat.eval()
with torch.no_grad(): gat_p=F.softmax(gat(d),dim=1).cpu().numpy()

for alpha in [0.95,0.98]:
    lp=_label_propagation_scores(aug,labels,inner,cc,alpha,150,False)[valid]
    best=0; bw=None
    for xw in np.arange(0,0.4,0.02):
        for lw in np.arange(0,0.2,0.02):
            for gw in np.arange(0,0.3,0.02):
                pw=1.0-xw-lw-gw
                if pw<0: continue
                sc=float(accuracy_score(labels[valid].astype(int),(xw*xp+lw*lp2+pw*lp+gw*gat_p[valid]).argmax(1)))
                if sc>best: best,bw=sc,(xw,lw,gw,pw)
    print(f"Alpha={alpha}: {best:.4f} x={bw[0]:.2f} l={bw[1]:.2f} lp={bw[2]:.2f} gat={bw[3]:.2f}",flush=True)
