"""GAT semi-supervised self-training."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split
from afac2026.classification import _load_npz,_class_count
import torch, torch.nn.functional as F; from torch_geometric.nn import GATConv; from torch_geometric.data import Data

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Train:{len(inner)} Val:{len(valid)}",flush=True)

ei_src,ei_dst=adj.nonzero(); ei=torch.tensor(np.vstack([ei_src,ei_dst]),dtype=torch.long)
ei_rev=torch.tensor(np.vstack([ei_dst,ei_src]),dtype=torch.long)
ei=torch.cat([ei,ei_rev],dim=1); ei=torch.unique(ei,dim=1)
x_t=torch.tensor(attr.toarray(),dtype=torch.float32); y_t=torch.tensor(labels,dtype=torch.long)
d=Data(x=x_t,edge_index=ei,y=y_t)

class GATNet(torch.nn.Module):
    def __init__(s,i,h,c):super().__init__();s.c1=GATConv(i,h//4,heads=4,dropout=0.3);s.c2=GATConv(h,h//4,heads=4,dropout=0.3);s.lin=torch.nn.Linear(h,c)
    def forward(s,d):x,ei=d.x,d.edge_index;x=F.relu(s.c1(x,ei));x=s.c2(x,ei);x=F.elu(x);return s.lin(x)

# Self-training with GAT
current_train=list(inner); best_overall=0
for round_ in range(4):
    print(f"\nRound {round_+1}: {len(current_train)} nodes",flush=True)
    mask=torch.zeros(len(y_t),dtype=torch.bool); mask[current_train]=True
    torch.manual_seed(2026); gat=GATNet(x_t.shape[1],128,cc)
    opt=torch.optim.Adam(gat.parameters(),lr=0.005,weight_decay=5e-4)
    bv=0
    for ep in range(300):
        gat.train(); opt.zero_grad()
        loss=F.cross_entropy(gat(d)[mask],y_t[mask]); loss.backward(); opt.step()
        if ep%30==29:
            gat.eval()
            with torch.no_grad(): va=float((gat(d).argmax(1)[valid]==y_t[valid]).float().mean())
            if va>bv: bv=va
    print(f"  GAT val={bv:.4f}",flush=True)
    if bv>best_overall: best_overall=bv

    if round_<3:
        gat.eval()
        with torch.no_grad():
            prob=F.softmax(gat(d),dim=1).cpu().numpy()
            conf=prob.max(1); pred=prob.argmax(1)
        candidates=[v for v in valid if v not in current_train]
        vc=conf[candidates]; vp=pred[candidates]; vi=np.array(candidates)
        top150=np.argsort(vc)[-150:]; nn=vi[top150]; nl=vp[top150]
        current_train=list(set(current_train)|set(nn.tolist()))
        print(f"  +{len(nn)} pseudo-labels",flush=True)

print(f"\nBEST GAT self-train: {best_overall:.4f}",flush=True)
