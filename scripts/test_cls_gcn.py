"""
GCN/GAT for A1 node classification using PyTorch.
"""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split
from afac2026.classification import _load_npz,_class_count

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Nodes:{adj.shape[0]} Classes:{cc}",flush=True)

import torch; import torch.nn as nn; import torch.nn.functional as F
# Build edge index
ei_src,ei_dst=adj.nonzero()
ei=torch.tensor(np.vstack([ei_src,ei_dst]) if len(ei_src)>0 else np.zeros((2,0)),dtype=torch.long)
ei_rev=torch.tensor(np.vstack([ei_dst,ei_src]) if len(ei_src)>0 else np.zeros((2,0)),dtype=torch.long)
ei=torch.cat([ei,ei_rev],dim=1)
ei=torch.unique(ei,dim=1)

x=torch.tensor(attr.toarray() if sparse.issparse(attr) else attr,dtype=torch.float32)
y=torch.tensor(labels,dtype=torch.long)
it=torch.tensor(inner,dtype=torch.long); vt=torch.tensor(valid,dtype=torch.long)

device="cpu"  # GPU OOM, CPU is fine for 13K nodes
x=x.to(device); y=y.to(device); ei=ei.to(device); it=it.to(device); vt=vt.to(device)

class GCN(nn.Module):
    def __init__(self,in_f,hid,n_class):
        super().__init__()
        self.lin1=nn.Linear(in_f,hid); self.lin2=nn.Linear(hid,n_class)
    def forward(self,x,ei):
        # Simple neighbor mean aggregation
        deg=torch.zeros(x.shape[0],device=x.device)
        deg.scatter_add_(0,ei[1],torch.ones(ei.shape[1],device=x.device))
        deg_inv=deg.pow(-0.5); deg_inv[deg_inv==float('inf')]=0
        norm=deg_inv[ei[0]]*deg_inv[ei[1]]
        # 1st layer
        out=torch.zeros(x.shape[0],self.lin1.out_features,device=x.device)
        msg=self.lin1(x)
        out.index_add_(0,ei[1],msg[ei[0]]*norm.unsqueeze(1))
        out=out*deg_inv.unsqueeze(-1).pow(0.5)  # add self-loop effect
        out=F.relu(out); out=F.dropout(out,p=0.5,training=self.training)
        # 2nd layer
        out2=torch.zeros(x.shape[0],self.lin2.out_features,device=x.device)
        msg2=self.lin2(out)
        out2.index_add_(0,ei[1],msg2[ei[0]]*norm.unsqueeze(1))
        out2=out2*deg_inv.unsqueeze(-1).pow(0.5)
        return out2

best_val=0; best_config=""
for hid in [64,128]:
    for lr in [0.01,0.02]:
        for wd in [5e-4]:
            torch.manual_seed(2026)
            m=GCN(x.shape[1],hid,cc).to(device)
            opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=wd)
            bv=0
            for ep in range(200):
                m.train(); opt.zero_grad()
                logits=m(x,ei); loss=F.cross_entropy(logits[it],y[it])
                loss.backward(); opt.step()
                if ep%20==19:
                    m.eval()
                    with torch.no_grad():
                        pred=m(x,ei).argmax(1)
                        va=float((pred[vt]==y[vt]).float().mean())
                        if va>bv: bv=va
            print(f"  GCN h={hid} lr={lr} wd={wd}: val={bv:.4f}",flush=True)
            if bv>best_val: best_val=bv; best_config=f"h={hid} lr={lr} wd={wd}"
print(f"\nBest GCN: {best_val:.4f} ({best_config})",flush=True)
