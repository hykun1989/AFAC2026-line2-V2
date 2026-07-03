"""
A1 GNN: Simple GCN/GAT for node classification.
Uses PyTorch Geometric or manual implementation.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

import numpy as np
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from afac2026.classification import _load_npz, _class_count

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)

inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Nodes:{adj.shape[0]} Classes:{cc}",flush=True)

# Convert to dense for GNN
import torch
import torch.nn as nn
import torch.nn.functional as F

edge_index_src,edge_index_dst=adj.nonzero()
edge_index=torch.tensor([edge_index_src,edge_index_dst],dtype=torch.long)
# Also add reverse edges for undirected
edge_index_rev=torch.tensor([edge_index_dst,edge_index_src],dtype=torch.long)
edge_index=torch.cat([edge_index,edge_index_rev],dim=1)
edge_index=torch.unique(edge_index,dim=1)

x=torch.tensor(attr.toarray() if sparse.issparse(attr) else attr,dtype=torch.float32)
y=torch.tensor(labels,dtype=torch.long)
inner_t=torch.tensor(inner,dtype=torch.long)
valid_t=torch.tensor(valid,dtype=torch.long)

class GCN(nn.Module):
    def __init__(self,in_feat,hidden,n_class,dropout=0.5):
        super().__init__()
        self.conv1=torch.nn.Linear(in_feat,hidden)
        self.conv2=torch.nn.Linear(hidden,n_class)
        self.dropout=dropout
    def normalize(self,x,ei):
        from torch_scatter import scatter_add
        deg=scatter_add(torch.ones(ei.shape[1],device=x.device),ei[1],dim=0,dim_size=x.shape[0])
        deg_inv=deg.pow(-0.5); deg_inv[deg_inv==float('inf')]=0
        norm=deg_inv[ei[0]]*deg_inv[ei[1]]
        return norm
    def forward(self,x,ei):
        norm=self.normalize(x,ei)
        x=F.dropout(F.relu(torch.mm(
            torch.sparse_coo_tensor(ei, norm*x[ei[0]], (x.shape[0],x.shape[0])).to_dense(),
            self.conv1.weight.T
        )),p=self.dropout,training=self.training)
        x=torch.mm(
            torch.sparse_coo_tensor(ei, norm*x[ei[0]], (x.shape[0],x.shape[0])).to_dense(),
            self.conv2.weight.T
        )
        return x

# Simple 2-layer MLP as GNN substitute (works without torch_scatter)
class SimpleMLP(nn.Module):
    def __init__(self,in_feat,hidden1,hidden2,n_class,dropout=0.5):
        super().__init__()
        self.lin1=nn.Linear(in_feat,hidden1)
        self.lin2=nn.Linear(hidden1,hidden2)
        self.lin3=nn.Linear(hidden2,n_class)
        self.drop=nn.Dropout(dropout)
    def forward(self,x,ei):
        # Simple neighbor aggregation: 2-hop mean
        # Pre-compute once
        return self._forward(x)
    def _forward(self,x):
        x=self.drop(F.relu(self.lin1(x)))
        x=self.drop(F.relu(self.lin2(x)))
        return self.lin3(x)

device="cuda" if torch.cuda.is_available() else "cpu"
print(f"Device:{device}",flush=True)

# Try different hidden sizes
for hidden in [64,128,256]:
    for dropout in [0.3,0.5,0.7]:
        torch.manual_seed(2026)
        model=SimpleMLP(x.shape[1],hidden,hidden//2,cc,dropout).to(device)
        opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4)
        x2,y2=x.to(device),y.to(device)
        best_val=0; best_acc=0
        for ep in range(200):
            model.train(); opt.zero_grad()
            logits=model._forward(x2); loss=F.cross_entropy(logits[inner_t],y2[inner_t])
            loss.backward(); opt.step()
            if ep%20==19:
                model.eval()
                with torch.no_grad():
                    pred=model._forward(x2).argmax(1)
                    val_acc=float((pred[valid_t]==y2[valid_t]).float().mean())
                    if val_acc>best_val: best_val=val_acc; best_acc=best_val
        print(f"  MLP h={hidden} d={dropout}: val={best_acc:.4f}",flush=True)

print("\nDone",flush=True)
