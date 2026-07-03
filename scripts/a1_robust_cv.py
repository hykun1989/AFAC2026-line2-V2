"""Robust A1 validation across multiple stratified splits.

The script evaluates fixed configurations rather than promoting weights tuned
on the same split. Per-split tuning is reported only as an optimism diagnostic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)


BASELINE = {"alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78, "gat": 0.0}
NOLEAK_GAT = {"alpha": 0.98, "xgb": 0.34, "lgb": 0.08, "lp": 0.50, "gat": 0.08}
MODEL_SEEDS = [2026, 7, 19]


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


def fit_gbdt_probs(X, labels, inner, valid, class_count):
    xp = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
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
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X[inner], labels[inner].astype(int), verbose=False)
        xp += model.predict_proba(X[valid]).astype(np.float32)
    xp /= len(MODEL_SEEDS)

    lp = np.zeros((len(valid), class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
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
        model.fit(X[inner], labels[inner].astype(int))
        lp += model.predict_proba(X[valid]).astype(np.float32)
    lp /= len(MODEL_SEEDS)
    return xp, lp


def gat_probs(adj, attr, labels, inner, valid, class_count, seed, epochs, pseudo_rounds):
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv

    ei_src, ei_dst = adj.nonzero()
    ei = torch.tensor(np.vstack([ei_src, ei_dst]), dtype=torch.long)
    ei_rev = torch.tensor(np.vstack([ei_dst, ei_src]), dtype=torch.long)
    ei = torch.unique(torch.cat([ei, ei_rev], dim=1), dim=1)
    x_t = torch.tensor(attr.toarray(), dtype=torch.float32)
    y_t = torch.tensor(labels.astype(int), dtype=torch.long)
    data = Data(x=x_t, edge_index=ei, y=y_t)

    class GATNet(torch.nn.Module):
        def __init__(self, in_dim, hidden, classes):
            super().__init__()
            self.c1 = GATConv(in_dim, hidden // 4, heads=4, dropout=0.3)
            self.c2 = GATConv(hidden, hidden // 4, heads=4, dropout=0.3)
            self.lin = torch.nn.Linear(hidden, classes)

        def forward(self, data):
            x, edge_index = data.x, data.edge_index
            x = F.relu(self.c1(x, edge_index))
            x = self.c2(x, edge_index)
            x = F.elu(x)
            return self.lin(x)

    train_y = {int(node): int(labels[int(node)]) for node in inner}
    train_nodes = sorted(train_y)
    prob = None
    for round_id in range(pseudo_rounds + 1):
        mask_nodes = np.array(train_nodes, dtype=np.int64)
        y_train = torch.tensor([train_y[int(node)] for node in mask_nodes], dtype=torch.long)
        mask_nodes_t = torch.tensor(mask_nodes, dtype=torch.long)
        torch.manual_seed(seed + round_id)
        gat = GATNet(x_t.shape[1], 128, class_count)
        opt = torch.optim.Adam(gat.parameters(), lr=0.005, weight_decay=5e-4)
        best_loss = math.inf
        best_state = None
        for _ in range(epochs):
            gat.train()
            opt.zero_grad()
            logits = gat(data)
            loss = F.cross_entropy(logits[mask_nodes_t], y_train)
            loss.backward()
            opt.step()
            loss_val = float(loss.detach())
            if loss_val < best_loss:
                best_loss = loss_val
                best_state = {k: v.detach().clone() for k, v in gat.state_dict().items()}
        if best_state is not None:
            gat.load_state_dict(best_state)
        gat.eval()
        with torch.no_grad():
            prob = F.softmax(gat(data), dim=1).cpu().numpy()
        if round_id < pseudo_rounds:
            candidates = np.array([int(v) for v in valid if int(v) not in train_y], dtype=np.int64)
            conf = prob[candidates].max(1)
            pred = prob[candidates].argmax(1)
            order = np.argsort(conf)[-150:]
            for node, pseudo_label in zip(candidates[order].tolist(), pred[order].tolist()):
                train_y[int(node)] = int(pseudo_label)
            train_nodes = sorted(train_y)
    return prob[valid]


def score_mix(labels, valid, xp, lgbp, lpp, gatp, cfg):
    prob = cfg["xgb"] * xp + cfg["lgb"] * lgbp + cfg["lp"] * lpp
    if cfg.get("gat", 0) and gatp is not None:
        prob += cfg["gat"] * gatp
    return float(accuracy_score(labels[valid].astype(int), prob.argmax(1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.18)
    parser.add_argument("--with-gat", action="store_true")
    parser.add_argument("--gat-epochs", type=int, default=180)
    parser.add_argument("--gat-pseudo-rounds", type=int, default=3)
    parser.add_argument("--out", default="logs/a1_parallel/a1_robust_cv_20260629.json")
    args = parser.parse_args()

    adj, attr, labels, train_idx, _ = _load_npz(ROOT / "data" / "cls" / "A1.npz")
    class_count = _class_count(labels, train_idx)
    split_seeds = [2026, 7, 19, 42, 123, 777, 1009, 2027][: args.splits]
    rows = []

    for split_no, split_seed in enumerate(split_seeds, 1):
        inner, valid = train_test_split(
            train_idx,
            test_size=args.test_size,
            random_state=split_seed,
            stratify=labels[train_idx].astype(int),
        )
        print(f"Split {split_no}/{len(split_seeds)} seed={split_seed} inner={len(inner)} valid={len(valid)}", flush=True)
        X = build_features(adj, attr, labels.astype(int), inner, class_count)
        xp, lgbp = fit_gbdt_probs(X, labels, inner, valid, class_count)
        aug = _augment_graph_for_isolated(adj, attr, inner, 10, split_seed)
        baseline_lp = _label_propagation_scores(aug, labels, inner, class_count, BASELINE["alpha"], 150, False)[valid]
        candidate_lp = _label_propagation_scores(aug, labels, inner, class_count, NOLEAK_GAT["alpha"], 150, False)[valid]

        gatp = None
        if args.with_gat:
            gatp = gat_probs(adj, attr, labels, inner, valid, class_count, split_seed, args.gat_epochs, args.gat_pseudo_rounds)

        base_score = score_mix(labels, valid, xp, lgbp, baseline_lp, None, BASELINE)
        cand_score = score_mix(labels, valid, xp, lgbp, candidate_lp, gatp, NOLEAK_GAT)

        tuned_best = 0.0
        tuned_cfg = None
        gat_grid = [0.0, 0.04, 0.08, 0.12] if args.with_gat else [0.0]
        for xw in np.arange(0, 0.42, 0.04):
            for lw in np.arange(0, 0.22, 0.04):
                for gw in gat_grid:
                    lpw = 1.0 - xw - lw - gw
                    if lpw < 0:
                        continue
                    cfg = {"xgb": float(xw), "lgb": float(lw), "lp": float(lpw), "gat": float(gw)}
                    score = score_mix(labels, valid, xp, lgbp, candidate_lp, gatp, cfg)
                    if score > tuned_best:
                        tuned_best = score
                        tuned_cfg = cfg

        row = {
            "split_seed": split_seed,
            "baseline_fixed": base_score,
            "noleak_gat_fixed": cand_score,
            "delta_fixed": cand_score - base_score,
            "per_split_tuned": tuned_best,
            "per_split_tuned_cfg": tuned_cfg,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {
        "config": vars(args),
        "baseline": BASELINE,
        "noleak_gat": NOLEAK_GAT,
        "rows": rows,
        "mean_baseline_fixed": float(np.mean([r["baseline_fixed"] for r in rows])),
        "mean_noleak_gat_fixed": float(np.mean([r["noleak_gat_fixed"] for r in rows])),
        "mean_delta_fixed": float(np.mean([r["delta_fixed"] for r in rows])),
        "std_delta_fixed": float(np.std([r["delta_fixed"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
        "wins": int(sum(r["delta_fixed"] > 0 for r in rows)),
        "splits": len(rows),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
