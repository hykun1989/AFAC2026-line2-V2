"""PyG GCN + GAT test."""
import sys; from pathlib import Path; ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np; from scipy import sparse; from sklearn.metrics import accuracy_score; from sklearn.model_selection import train_test_split
from afac2026.classification import _load_npz,_class_count
import torch; import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data

adj,attr,labels,train_idx,test_idx=_load_npz("data/cls/A1.npz")
cc=_class_count(labels,train_idx)
inner,valid=train_test_split(train_idx,test_size=0.18,random_state=2026,stratify=labels[train_idx].astype(int))
print(f"Classes:{cc}",flush=True)

ei_src,ei_dst=adj.nonzero()
ei=torch.tensor(np.vstack([ei_src,ei_dst]),dtype=torch.long)
ei_rev=torch.tensor(np.vstack([ei_dst,ei_src]),dtype=torch.long)
ei=torch.cat([ei,ei_rev],dim=1); ei=torch.unique(ei,dim=1)
x=torch.tensor(attr.toarray() if sparse.issparse(attr) else attr,dtype=torch.float32)
y=torch.tensor(labels,dtype=torch.long)
data=Data(x=x,edge_index=ei,y=y)
data.train_mask=torch.zeros(len(y),dtype=torch.bool); data.train_mask[inner]=True
data.val_mask=torch.zeros(len(y),dtype=torch.bool); data.val_mask[valid]=True

class Net(torch.nn.Module):
    def __init__(self,in_f,hid,n_class,model_name="GCN"):
        super().__init__()
        self.model=model_name
        if model_name=="GCN":
            self.conv1=GCNConv(in_f,hid); self.conv2=GCNConv(hid,n_class)
        else:
            self.conv1=GATConv(in_f,hid//4,heads=4,dropout=0.3)
            self.conv2=GATConv(hid,hid//4,heads=4,dropout=0.3)
            self.conv3=torch.nn.Linear(hid,n_class)
    def forward(self,d):
        x,ei=d.x,d.edge_index
        x=F.relu(self.conv1(x,ei)); x=F.dropout(x,p=0.5,training=self.training)
        if self.model=="GCN":
            x=self.conv2(x,ei)
        else:
            x=self.conv2(x,ei); x=F.elu(x); x=self.conv3(x)
        return x

for model_name in ["GCN","GAT"]:
    for hid in [64,128]:
        for lr in [0.01,0.005]:
            torch.manual_seed(2026)
            m=Net(x.shape[1],hid,cc,model_name)
            opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=5e-4)
            bv=0
            for ep in range(200):
                m.train(); opt.zero_grad()
                logits=m(data); loss=F.cross_entropy(logits[data.train_mask],data.y[data.train_mask])
                loss.backward(); opt.step()
                if ep%20==19:
                    m.eval()
                    with torch.no_grad():
                        pred=m(data).argmax(1)
                        va=float((pred[data.val_mask]==data.y[data.val_mask]).float().mean())
                        if va>bv: bv=va
            print(f"  {model_name} h={hid} lr={lr}: val={bv:.4f}",flush=True)
