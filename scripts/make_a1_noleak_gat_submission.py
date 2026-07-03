"""Generate A1 with no-leak GAT + XGB + LGB + LP fusion.

Validation-selected config:
alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50, gat=0.08.
Pseudo labels for test nodes are model predictions only; no test labels exist or
are used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy import sparse
from sklearn.preprocessing import normalize
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)

ALPHA = 0.98
WEIGHTS = {"xgb": 0.34, "lgb": 0.08, "lp": 0.50, "gat": 0.08}
SEEDS = [2026, 7, 19]


class GATNet(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int, classes: int):
        super().__init__()
        self.c1 = GATConv(in_dim, hidden // 4, heads=4, dropout=0.3)
        self.c2 = GATConv(hidden, hidden // 4, heads=4, dropout=0.3)
        self.lin = torch.nn.Linear(hidden, classes)

    def forward(self, data: Data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.c1(x, edge_index))
        x = self.c2(x, edge_index)
        x = F.elu(x)
        return self.lin(x)


def build_features(adj, attr, labels, seed_idx, class_count):
    graph = (adj + adj.T).tocsr()
    deg = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    gn = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    s2h = gn @ (gn @ attr)
    tls = sparse.csr_matrix(
        (np.ones(len(seed_idx), dtype=np.float32), (seed_idx, labels[seed_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    lfs = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    return sparse.hstack([attr, *lfs, sparse.csr_matrix(np.log1p(deg)), s2h], format="csr")


def train_gat_prob(adj, attr, labels, train_idx, test_idx, class_count):
    ei_src, ei_dst = adj.nonzero()
    ei = torch.tensor(np.vstack([ei_src, ei_dst]), dtype=torch.long)
    ei_rev = torch.tensor(np.vstack([ei_dst, ei_src]), dtype=torch.long)
    ei = torch.unique(torch.cat([ei, ei_rev], dim=1), dim=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Data(
        x=torch.tensor(attr.toarray(), dtype=torch.float32),
        edge_index=ei,
        y=torch.tensor(labels.astype(int), dtype=torch.long),
    ).to(device)

    train_y = {int(node): int(labels[int(node)]) for node in train_idx}
    train_nodes = sorted(train_y)
    last_prob = None

    for round_id in range(4):
        mask_nodes = np.array(train_nodes, dtype=np.int64)
        y_train = torch.tensor([train_y[int(node)] for node in mask_nodes], dtype=torch.long, device=device)
        mask_nodes_t = torch.tensor(mask_nodes, dtype=torch.long, device=device)

        torch.manual_seed(2026 + round_id)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(2026 + round_id)
        gat = GATNet(data.x.shape[1], 128, class_count).to(device)
        opt = torch.optim.Adam(gat.parameters(), lr=0.005, weight_decay=5e-4)
        best_state = None
        best_loss = float("inf")

        for _ in range(300):
            gat.train()
            opt.zero_grad()
            logits = gat(data)
            loss = F.cross_entropy(logits[mask_nodes_t], y_train)
            loss.backward()
            opt.step()
            loss_val = float(loss.detach().cpu())
            if loss_val < best_loss:
                best_loss = loss_val
                best_state = {k: v.detach().clone() for k, v in gat.state_dict().items()}

        if best_state is not None:
            gat.load_state_dict(best_state)
        gat.eval()
        with torch.no_grad():
            prob = F.softmax(gat(data), dim=1).detach().cpu().numpy()
        last_prob = prob
        print(f"Round {round_id + 1}: train_nodes={len(train_nodes)} best_loss={best_loss:.6f}", flush=True)

        if round_id < 3:
            candidates = np.array([int(v) for v in test_idx if int(v) not in train_y], dtype=np.int64)
            if len(candidates) == 0:
                continue
            conf = prob[candidates].max(1)
            pred = prob[candidates].argmax(1)
            order = np.argsort(conf)[-150:]
            added = candidates[order]
            for node, pseudo_label in zip(added.tolist(), pred[order].tolist()):
                train_y[int(node)] = int(pseudo_label)
            train_nodes = sorted(train_y)
            print(f"  +{len(added)} pseudo-labeled test nodes", flush=True)

    assert last_prob is not None
    return last_prob[test_idx]


def main() -> None:
    adj, attr, labels, train_idx, test_idx = _load_npz(ROOT / "data" / "cls" / "A1.npz")
    class_count = _class_count(labels, train_idx)
    y = labels.astype(int)
    print(f"Train={len(train_idx)} Test={len(test_idx)} Classes={class_count}", flush=True)

    X = build_features(adj, attr, y, train_idx, class_count)
    print(f"Features: {X.shape}", flush=True)

    xgb_prob = np.zeros((len(test_idx), class_count), dtype=np.float32)
    for seed in SEEDS:
        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=class_count,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cpu",
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X[train_idx], y[train_idx], verbose=False)
        xgb_prob += model.predict_proba(X[test_idx]).astype(np.float32)
    xgb_prob /= len(SEEDS)
    print("XGB done", flush=True)

    lgb_prob = np.zeros((len(test_idx), class_count), dtype=np.float32)
    for seed in SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="multiclass",
            num_class=class_count,
            metric="multi_logloss",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[train_idx], y[train_idx])
        lgb_prob += model.predict_proba(X[test_idx]).astype(np.float32)
    lgb_prob /= len(SEEDS)
    print("LGB done", flush=True)

    aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lp_prob = _label_propagation_scores(aug, y, train_idx, class_count, ALPHA, 150, False)[test_idx]
    print("LP done", flush=True)

    gat_prob = train_gat_prob(adj, attr, y, train_idx, test_idx, class_count)
    print("GAT done", flush=True)

    final_prob = (
        WEIGHTS["xgb"] * xgb_prob
        + WEIGHTS["lgb"] * lgb_prob
        + WEIGHTS["lp"] * lp_prob
        + WEIGHTS["gat"] * gat_prob
    )
    test_pred = final_prob.argmax(axis=1).astype(int)

    sample = pd.read_csv(ROOT / "data" / "cls" / "sample_submission.csv")
    pred_map = dict(zip(test_idx.astype(int), test_pred.tolist()))
    sample["label"] = [int(pred_map[int(idx)]) for idx in sample["test_idx"].to_numpy()]

    out_path = ROOT / "submission" / "A1_noleak_gat_alpha098.csv"
    sample.to_csv(out_path, index=False)
    print(f"Saved: {out_path} rows={len(sample)}", flush=True)


if __name__ == "__main__":
    main()
