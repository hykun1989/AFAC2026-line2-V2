"""A1 four-anchor offline alignment audit.

This script is a diagnostic protocol, not a submission generator. It uses the
online A1 anchors now available:

- submit01 baseline: 0.7612
- submit03 reweighted XGB/LGB/LP: 0.7532
- submit04 no-leak GAT: 0.7554
- submit05 LP-heavy core-gate: 0.7430

The old random CV over-promoted submit03/submit04. The first core gate
(degree_high, degree_low, test_edge_high) then over-promoted submit05. This
audit asks a stricter question: which validation buckets rank the known online
anchors in the same direction as the leaderboard?
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (  # noqa: E402
    _augment_graph_for_isolated,
    _class_count,
    _label_propagation_scores,
    _load_npz,
)


ANCHORS = {
    "submit01_baseline": {
        "online_a1": 0.7612,
        "kind": "xgb_lgb_lp",
        "alpha": 0.98,
        "xgb": 0.16,
        "lgb": 0.06,
        "lp": 0.78,
        "csv": "online_submissions/2026-06-29/submit_01_best_start/A1.csv",
    },
    "submit03_reweighted": {
        "online_a1": 0.7532,
        "kind": "xgb_lgb_lp",
        "alpha": 0.98,
        "xgb": 0.34,
        "lgb": 0.08,
        "lp": 0.50,
        "csv": "online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A1.csv",
    },
    "submit04_gat_cv180": {
        "online_a1": 0.7554,
        "kind": "gat_record_only",
        "alpha": 0.98,
        "xgb": 0.34,
        "lgb": 0.08,
        "lp": 0.50,
        "gat": 0.08,
        "csv": "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A1.csv",
        "note": "GAT is not recomputed in the default audit; use existing 5-split records as a negative anchor.",
    },
    "submit05_lp_heavy_coregate": {
        "online_a1": 0.7430,
        "kind": "xgb_lgb_lp",
        "alpha": 0.90,
        "xgb": 0.04,
        "lgb": 0.02,
        "lp": 0.94,
        "csv": "online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv",
    },
}

CHEAP_ANCHORS = [
    "submit01_baseline",
    "submit03_reweighted",
    "submit05_lp_heavy_coregate",
]
ONLINE_ORDER = sorted(ANCHORS, key=lambda name: ANCHORS[name]["online_a1"], reverse=True)
MODEL_SEEDS = [2026, 7, 19]


def resolve_a1_path() -> Path:
    candidates = [
        ROOT / "data" / "cls" / "A1.npz",
        ROOT / "data" / "A分类" / "A1.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find A1.npz under data/cls or data/A分类")


def graph_features(adj, attr, train_idx, test_idx):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    out_degree = np.asarray(adj.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()

    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1.0
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0

    train_edges = np.asarray(graph @ train_mask).ravel()
    test_edges = np.asarray(graph @ test_mask).ravel()

    attr_norm = normalize(attr, norm="l2", axis=1)
    test_centroid = np.asarray(attr_norm[test_idx].mean(axis=0)).ravel()
    train_centroid = np.asarray(attr_norm[train_idx].mean(axis=0)).ravel()
    feature_sim_to_test = np.asarray(attr_norm @ test_centroid).ravel()
    feature_sim_to_train = np.asarray(attr_norm @ train_centroid).ravel()

    return {
        "degree": degree,
        "out_degree": out_degree,
        "in_degree": in_degree,
        "train_edges": train_edges,
        "test_edges": test_edges,
        "feature_sim_to_test": feature_sim_to_test,
        "feature_sim_to_train": feature_sim_to_train,
        "degree_balance": np.log1p(out_degree) - np.log1p(in_degree),
    }


def build_model_features(adj, attr, labels, seed_idx, class_count):
    graph = (adj + adj.T).tocsr()
    deg = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    gn = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    s2h = gn @ (gn @ attr)
    tls = sparse.csr_matrix(
        (np.ones(len(seed_idx), dtype=np.float32), (seed_idx, labels[seed_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    label_feats = [normalize(base @ tls, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    return sparse.hstack([attr, *label_feats, sparse.csr_matrix(np.log1p(deg)), s2h], format="csr")


def stratified_extreme_split(train_idx, labels, values, frac, mode):
    valid_parts = []
    for cls in sorted(set(labels[train_idx].astype(int))):
        cls_idx = np.array([i for i in train_idx if int(labels[i]) == cls], dtype=np.int64)
        if len(cls_idx) <= 2:
            continue
        order = np.argsort(values[cls_idx])
        n_take = max(1, int(round(len(cls_idx) * frac)))
        chosen = cls_idx[order[-n_take:]] if mode == "high" else cls_idx[order[:n_take]]
        valid_parts.append(chosen)
    valid = np.unique(np.concatenate(valid_parts))
    inner = np.setdiff1d(train_idx, valid, assume_unique=False)
    return inner, valid


def split_suite(train_idx, test_idx, labels, feature_map, frac, random_seeds):
    for seed in random_seeds:
        inner, valid = train_test_split(
            train_idx,
            test_size=frac,
            random_state=seed,
            stratify=labels[train_idx].astype(int),
        )
        yield f"random_seed_{seed}", "random", int(seed), inner, valid

    for feature_name in [
        "degree",
        "out_degree",
        "in_degree",
        "train_edges",
        "test_edges",
        "feature_sim_to_test",
        "feature_sim_to_train",
        "degree_balance",
    ]:
        for mode in ["high", "low"]:
            inner, valid = stratified_extreme_split(train_idx, labels, feature_map[feature_name], frac, mode)
            yield f"{feature_name}_{mode}", feature_name, 0, inner, valid


def fit_gbdt_probs(X, labels, inner, valid, class_count, use_gpu):
    xgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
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
            device="cuda" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X[inner], labels[inner].astype(int), verbose=False)
        xgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    xgb_proba /= len(MODEL_SEEDS)

    lgb_proba = np.zeros((len(valid), class_count), dtype=np.float32)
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
            device="gpu" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[inner], labels[inner].astype(int))
        lgb_proba += model.predict_proba(X[valid]).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def score_cfg(labels, valid, xgb_proba, lgb_proba, lp_by_alpha, cfg):
    lp_proba = lp_by_alpha[cfg["alpha"]]
    prob = cfg["xgb"] * xgb_proba + cfg["lgb"] * lgb_proba + cfg["lp"] * lp_proba
    return float(accuracy_score(labels[valid].astype(int), prob.argmax(1)))


def rank_metrics(offline_scores, anchor_names):
    online = np.array([ANCHORS[name]["online_a1"] for name in anchor_names], dtype=float)
    offline = np.array([offline_scores[name] for name in anchor_names], dtype=float)
    if len(set(np.round(offline, 12))) <= 1:
        spearman = 0.0
        pearson = 0.0
    else:
        spearman = float(spearmanr(online, offline)[0])
        pearson = float(pearsonr(online, offline)[0])

    pair_total = 0
    pair_matches = 0
    pair_rows = []
    for a, b in combinations(anchor_names, 2):
        online_sign = math.copysign(1, ANCHORS[a]["online_a1"] - ANCHORS[b]["online_a1"])
        offline_delta = offline_scores[a] - offline_scores[b]
        offline_sign = 0 if abs(offline_delta) < 1e-12 else math.copysign(1, offline_delta)
        matched = bool(offline_sign == online_sign)
        pair_total += 1
        pair_matches += int(matched)
        pair_rows.append(
            {
                "a": a,
                "b": b,
                "online_delta_a_minus_b": ANCHORS[a]["online_a1"] - ANCHORS[b]["online_a1"],
                "offline_delta_a_minus_b": float(offline_delta),
                "direction_match": matched,
            }
        )

    ranked = sorted(anchor_names, key=lambda name: offline_scores[name], reverse=True)
    return {
        "online_order_subset": [name for name in ONLINE_ORDER if name in anchor_names],
        "offline_order": ranked,
        "spearman": spearman,
        "pearson": pearson,
        "pairwise_matches": pair_matches,
        "pairwise_total": pair_total,
        "pairwise_match_rate": pair_matches / max(pair_total, 1),
        "baseline_top": ranked[0] == "submit01_baseline",
        "lp_heavy_bottom": ranked[-1] == "submit05_lp_heavy_coregate",
        "pairs": pair_rows,
    }


def evaluate_split(adj, attr, labels, class_count, split_name, split_group, split_seed, inner, valid, use_gpu):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = build_model_features(adj, attr, labels.astype(int), inner, class_count)
    xgb_proba, lgb_proba = fit_gbdt_probs(X, labels, inner, valid, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, split_seed or 2026)
    alphas = sorted({ANCHORS[name]["alpha"] for name in CHEAP_ANCHORS})
    lp_by_alpha = {
        alpha: _label_propagation_scores(aug, labels, inner, class_count, alpha, 150, False)[valid]
        for alpha in alphas
    }

    scores = {
        name: score_cfg(labels, valid, xgb_proba, lgb_proba, lp_by_alpha, ANCHORS[name])
        for name in CHEAP_ANCHORS
    }
    metrics = rank_metrics(scores, CHEAP_ANCHORS)
    row = {
        "split": split_name,
        "split_group": split_group,
        "seed": split_seed,
        "n_valid": int(len(valid)),
        "scores": scores,
        "deltas_vs_submit01": {name: scores[name] - scores["submit01_baseline"] for name in CHEAP_ANCHORS if name != "submit01_baseline"},
        **metrics,
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def bucket_edges(values, q=4):
    quantiles = np.unique(np.quantile(values, np.linspace(0, 1, q + 1)))
    if len(quantiles) <= 2:
        return np.array([-np.inf, np.inf], dtype=float)
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    return quantiles


def assign_bucket(values, edges):
    return np.digitize(values, edges[1:-1], right=True)


def read_anchor_predictions(test_idx):
    frames = {}
    for name, meta in ANCHORS.items():
        path = ROOT / meta["csv"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        pred_map = dict(zip(df["test_idx"].astype(int), df["label"].astype(int)))
        frames[name] = np.array([pred_map[int(idx)] for idx in test_idx], dtype=np.int64)
    return frames


def prediction_distribution(pred):
    vals, counts = np.unique(pred, return_counts=True)
    total = max(len(pred), 1)
    return {str(int(v)): float(c / total) for v, c in zip(vals, counts)}


def test_disagreement_audit(test_idx, feature_map):
    preds = read_anchor_predictions(test_idx)
    if "submit01_baseline" not in preds:
        return {"error": "submit01_baseline A1.csv not found", "available": sorted(preds)}

    base = preds["submit01_baseline"]
    overall = {}
    for name, pred in preds.items():
        overall[name] = {
            "online_a1": ANCHORS[name]["online_a1"],
            "disagreement_vs_submit01": float(np.mean(pred != base)),
            "class_distribution": prediction_distribution(pred),
        }

    bucket_rows = []
    test_pos = np.arange(len(test_idx))
    for feature_name in ["degree", "train_edges", "test_edges", "feature_sim_to_test", "degree_balance"]:
        values = feature_map[feature_name][test_idx]
        edges = bucket_edges(values, q=4)
        buckets = assign_bucket(values, edges)
        for bucket_id in sorted(set(buckets.tolist())):
            mask = buckets == bucket_id
            if mask.sum() == 0:
                continue
            row = {
                "feature": feature_name,
                "bucket": int(bucket_id),
                "n_test": int(mask.sum()),
                "value_min": float(values[mask].min()),
                "value_max": float(values[mask].max()),
            }
            for name, pred in preds.items():
                if name == "submit01_baseline":
                    continue
                row[f"{name}_disagree_vs_submit01"] = float(np.mean(pred[mask] != base[mask]))
            bucket_rows.append(row)

    return {
        "overall": overall,
        "bucket_rows": bucket_rows,
        "available_predictions": sorted(preds),
        "test_rows": int(len(test_pos)),
    }


def summarize_eval(rows):
    if not rows:
        return {}
    ranked = sorted(
        rows,
        key=lambda r: (
            r["baseline_top"],
            r["lp_heavy_bottom"],
            r["pairwise_match_rate"],
            r["spearman"],
        ),
        reverse=True,
    )
    by_group = {}
    for row in rows:
        bucket = by_group.setdefault(row["split_group"], [])
        bucket.append(row)
    group_summary = {}
    for group, group_rows in by_group.items():
        group_summary[group] = {
            "n": len(group_rows),
            "baseline_top_rate": float(np.mean([r["baseline_top"] for r in group_rows])),
            "lp_heavy_bottom_rate": float(np.mean([r["lp_heavy_bottom"] for r in group_rows])),
            "mean_pairwise_match_rate": float(np.mean([r["pairwise_match_rate"] for r in group_rows])),
            "mean_spearman": float(np.mean([r["spearman"] for r in group_rows])),
        }
    return {
        "best_aligned_splits": ranked[:10],
        "worst_aligned_splits": list(reversed(ranked[-10:])),
        "group_summary": group_summary,
        "cheap_anchor_online_order": [name for name in ONLINE_ORDER if name in CHEAP_ANCHORS],
        "promotion_protocol": [
            "A candidate must beat submit01 only on split families that rank known anchors correctly.",
            "A split family is aligned only if submit01 is top and submit05 LP-heavy is bottom for cheap anchors.",
            "Random 5-split CV is diagnostic only; it is disqualified as a promotion gate after submit03/submit04.",
            "The old core gate is disqualified after submit05 because it was calibrated with submit03 only.",
            "Submit04 remains a required negative anchor through recorded online score and GAT 5-split history unless --include-gat is added later.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--random-seeds", default="2026,7,19,42,123")
    parser.add_argument("--max-splits", type=int, default=0, help="0 means evaluate all generated splits")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Only compute test submission disagreement buckets")
    parser.add_argument("--out", default="logs/a1_parallel/a1_four_anchor_alignment_20260630.json")
    args = parser.parse_args()

    started = time.time()
    adj, attr, labels, train_idx, test_idx = _load_npz(resolve_a1_path())
    class_count = _class_count(labels, train_idx)
    features = graph_features(adj, attr, train_idx, test_idx)
    submission_audit = test_disagreement_audit(test_idx, features)

    rows = []
    if not args.audit_only:
        seeds = [int(s) for s in args.random_seeds.split(",") if s.strip()]
        splits = list(split_suite(train_idx, test_idx, labels, features, args.frac, seeds))
        if args.max_splits > 0:
            splits = splits[: args.max_splits]
        for split_name, split_group, split_seed, inner, valid in splits:
            rows.append(evaluate_split(adj, attr, labels, class_count, split_name, split_group, split_seed, inner, valid, args.gpu))

    out = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": vars(args),
        "anchors": ANCHORS,
        "online_order": ONLINE_ORDER,
        "old_gate_status": {
            "random_cv": "rejected: promoted submit03/submit04 despite lower online A1 than submit01",
            "core_gate_degree_high_degree_low_test_edge_high": "rejected: promoted submit05 LP-heavy despite online A1=0.7430",
        },
        "submission_disagreement_audit": submission_audit,
        "rows": rows,
        "summary": summarize_eval(rows),
        "runtime_seconds": round(time.time() - started, 3),
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out if args.audit_only else {"saved": str(out_path), "summary": out["summary"]}, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
