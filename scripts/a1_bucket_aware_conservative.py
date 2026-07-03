"""Conservative bucket-aware A1 calibration experiment.

This is a diagnostic A1 experiment. It does not touch submission/A1.csv or A2
artifacts. The protocol is anchored to the known online order:

submit01 baseline > submit04 no-leak GAT > submit03 reweighted > submit05 LP-heavy.

Because recent validation gates over-promoted weaker anchors, this script only
tests tiny corrections and records four-anchor disagreement screens. Low degree
and weak train-neighborhood rows fall back to submit01-style predictions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.classification import (  # noqa: E402
    _appnp_posterior,
    _augment_graph_for_isolated,
    _class_count,
    _correct_and_smooth,
    _label_propagation_scores,
    _load_npz,
)


ANCHORS = {
    "submit01_baseline": {
        "online_a1": 0.7612,
        "csv": "online_submissions/2026-06-29/submit_01_best_start/A1.csv",
    },
    "submit04_gat_cv180": {
        "online_a1": 0.7554,
        "csv": "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A1.csv",
    },
    "submit03_reweighted": {
        "online_a1": 0.7532,
        "csv": "online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A1.csv",
    },
    "submit05_lp_heavy_coregate": {
        "online_a1": 0.7430,
        "csv": "online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv",
    },
}
ONLINE_ORDER = ["submit01_baseline", "submit04_gat_cv180", "submit03_reweighted", "submit05_lp_heavy_coregate"]
BASELINE = {"name": "submit01_baseline", "alpha": 0.98, "xgb": 0.16, "lgb": 0.06, "lp": 0.78}
REWEIGHTED = {"name": "submit03_reweighted", "alpha": 0.98, "xgb": 0.34, "lgb": 0.08, "lp": 0.50}
LP_HEAVY = {"name": "submit05_lp_heavy_coregate", "alpha": 0.90, "xgb": 0.04, "lgb": 0.02, "lp": 0.94}
MODEL_SEEDS = [2026, 7, 19]


def resolve_a1_path() -> Path:
    candidates = [
        ROOT / "data" / "cls" / "A1.npz",
        ROOT / "data" / "A分类" / "A1.npz",
        ROOT / "data" / "A鍒嗙被" / "A1.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("A1.npz not found under expected data directories")


def build_model_features(adj, attr, labels, seed_idx, class_count):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    graph_norm = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    sgc_2hop = graph_norm @ (graph_norm @ attr)
    train_label_seed = sparse.csr_matrix(
        (np.ones(len(seed_idx), dtype=np.float32), (seed_idx, labels[seed_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    label_features = [normalize(base @ train_label_seed, norm="l1", axis=1) for base in [graph, adj, adj.T]]
    return sparse.hstack([attr, *label_features, sparse.csr_matrix(np.log1p(degree)), sgc_2hop], format="csr")


def graph_features(adj, attr, train_idx, test_idx):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    out_degree = np.asarray(adj.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1.0
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    attr_norm = normalize(attr, norm="l2", axis=1)
    test_centroid = np.asarray(attr_norm[test_idx].mean(axis=0)).ravel()
    return {
        "degree": degree,
        "train_edges": np.asarray(graph @ train_mask).ravel(),
        "test_edges": np.asarray(graph @ test_mask).ravel(),
        "degree_balance": np.log1p(out_degree) - np.log1p(in_degree),
        "feature_sim_to_test": np.asarray(attr_norm @ test_centroid).ravel(),
    }


def conservative_mask(features, node_idx):
    degree = features["degree"][node_idx]
    train_edges = features["train_edges"][node_idx]
    balance = features["degree_balance"][node_idx]
    feature_sim = features["feature_sim_to_test"][node_idx]
    sim_q25 = np.quantile(features["feature_sim_to_test"][node_idx], 0.25)
    return (
        (degree >= 2)
        & (train_edges >= 3)
        & ~((balance >= -0.25) & (balance <= 0.05))
        & (feature_sim >= sim_q25)
    )


def fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu):
    xgb_proba = np.zeros((X.shape[0], class_count), dtype=np.float32)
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
        xgb_proba += model.predict_proba(X).astype(np.float32)
    xgb_proba /= len(MODEL_SEEDS)

    lgb_proba = np.zeros((X.shape[0], class_count), dtype=np.float32)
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
        lgb_proba += model.predict_proba(X).astype(np.float32)
    lgb_proba /= len(MODEL_SEEDS)
    return xgb_proba, lgb_proba


def normalize_prob(prob):
    prob = np.maximum(prob, 0.0)
    denom = np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
    return prob / denom


def mix_probs(xgb_proba, lgb_proba, lp_by_alpha, cfg):
    return normalize_prob(cfg["xgb"] * xgb_proba + cfg["lgb"] * lgb_proba + cfg["lp"] * lp_by_alpha[cfg["alpha"]])


def candidate_probabilities(adj, base_prob, xgb_proba, lgb_proba, lp_by_alpha, inner, labels, class_count):
    candidates = {
        "micro_x18_l06_lp76": mix_probs(xgb_proba, lgb_proba, lp_by_alpha, {"alpha": 0.98, "xgb": 0.18, "lgb": 0.06, "lp": 0.76}),
        "micro_x18_l08_lp74": mix_probs(xgb_proba, lgb_proba, lp_by_alpha, {"alpha": 0.98, "xgb": 0.18, "lgb": 0.08, "lp": 0.74}),
        "micro_x20_l06_lp74": mix_probs(xgb_proba, lgb_proba, lp_by_alpha, {"alpha": 0.98, "xgb": 0.20, "lgb": 0.06, "lp": 0.74}),
        "lp_alpha099_base_weights": mix_probs(xgb_proba, lgb_proba, lp_by_alpha, {"alpha": 0.99, "xgb": 0.16, "lgb": 0.06, "lp": 0.78}),
    }
    for alpha in [0.10, 0.20, 0.30]:
        candidates[f"appnp_smooth_a{alpha:.2f}_i20"] = normalize_prob(_appnp_posterior(adj, base_prob, alpha=alpha, n_iter=20))
    for alpha in [0.70, 0.80]:
        cs = _correct_and_smooth(adj, base_prob, labels, inner, np.arange(adj.shape[0]), class_count, alpha=alpha, iterations=30)
        candidates[f"correct_smooth_a{alpha:.2f}_i30"] = normalize_prob(cs)
    return candidates


def gated_predict(base_prob, cand_prob, safe_mask, min_conf, min_gain):
    base_pred = base_prob.argmax(axis=1)
    cand_pred = cand_prob.argmax(axis=1)
    row = np.arange(len(base_pred))
    cand_conf = cand_prob[row, cand_pred]
    base_on_cand = base_prob[row, cand_pred]
    changed = safe_mask & (cand_pred != base_pred) & (cand_conf >= min_conf) & ((cand_conf - base_on_cand) >= min_gain)
    pred = base_pred.copy()
    pred[changed] = cand_pred[changed]
    return pred, changed


def split_suite(train_idx, labels, features, frac, seeds):
    for seed in seeds:
        inner, valid = train_test_split(
            train_idx,
            test_size=frac,
            random_state=seed,
            stratify=labels[train_idx].astype(int),
        )
        yield f"random_seed_{seed}", "random", seed, inner, valid

    def stratified_extreme(values, mode):
        parts = []
        for cls in sorted(set(labels[train_idx].astype(int))):
            cls_idx = train_idx[labels[train_idx].astype(int) == cls]
            order = np.argsort(values[cls_idx])
            n_take = max(1, int(round(len(cls_idx) * frac)))
            parts.append(cls_idx[order[-n_take:]] if mode == "high" else cls_idx[order[:n_take]])
        valid = np.unique(np.concatenate(parts))
        inner = np.setdiff1d(train_idx, valid, assume_unique=False)
        return inner, valid

    for name in ["in_degree_proxy", "feature_sim_to_test", "degree_balance", "train_edges"]:
        values = features["degree"] if name == "in_degree_proxy" else features[name]
        for mode in ["high", "low"]:
            inner, valid = stratified_extreme(values, mode)
            yield f"{name}_{mode}", name, 0, inner, valid


def anchor_order_screen(scores):
    cheap_order = sorted(scores, key=scores.get, reverse=True)
    return {
        "cheap_scores": scores,
        "cheap_offline_order": cheap_order,
        "cheap_online_order": ["submit01_baseline", "submit03_reweighted", "submit05_lp_heavy_coregate"],
        "submit01_top": cheap_order[0] == "submit01_baseline",
        "submit05_bottom": cheap_order[-1] == "submit05_lp_heavy_coregate",
        "fully_aligned_cheap": cheap_order == ["submit01_baseline", "submit03_reweighted", "submit05_lp_heavy_coregate"],
    }


def read_anchor_predictions(test_idx):
    preds = {}
    for name, meta in ANCHORS.items():
        path = ROOT / meta["csv"]
        if not path.exists():
            continue
        df = pd.read_csv(path)
        label_map = dict(zip(df["test_idx"].astype(int), df["label"].astype(int)))
        preds[name] = np.array([label_map[int(idx)] for idx in test_idx], dtype=np.int64)
    return preds


def test_anchor_disagreement(test_idx, features, candidate_pred):
    anchors = read_anchor_predictions(test_idx)
    if "submit01_baseline" not in anchors:
        return {"error": "submit01 anchor csv unavailable", "available": sorted(anchors)}
    base = anchors["submit01_baseline"]
    safe = conservative_mask(features, test_idx)
    risk = ~safe
    candidate = np.asarray(candidate_pred, dtype=np.int64)
    rows = {}
    for name, pred in {**anchors, "candidate": candidate}.items():
        rows[name] = {
            "online_a1": ANCHORS.get(name, {}).get("online_a1"),
            "overall_disagree_vs_submit01": float(np.mean(pred != base)),
            "safe_disagree_vs_submit01": float(np.mean(pred[safe] != base[safe])) if safe.any() else 0.0,
            "risk_disagree_vs_submit01": float(np.mean(pred[risk] != base[risk])) if risk.any() else 0.0,
        }
    failed_overall_min = min(rows[n]["overall_disagree_vs_submit01"] for n in rows if n.startswith("submit0") and n != "submit01_baseline")
    candidate_passes = (
        rows["candidate"]["overall_disagree_vs_submit01"] < failed_overall_min
        and rows["candidate"]["risk_disagree_vs_submit01"] <= 0.01
    )
    return {
        "available_anchors": sorted(anchors),
        "online_order": ONLINE_ORDER,
        "safe_rows": int(safe.sum()),
        "risk_rows": int(risk.sum()),
        "rows": rows,
        "failed_anchor_min_overall_disagreement": float(failed_overall_min),
        "candidate_passes_four_anchor_safety_screen": bool(candidate_passes),
    }


def evaluate_split(adj, attr, labels, class_count, features, split_name, split_group, split_seed, inner, valid, use_gpu):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = build_model_features(adj, attr, labels, inner, class_count)
    xgb_proba, lgb_proba = fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, inner, 10, split_seed or 2026)
    lp_by_alpha = {
        alpha: _label_propagation_scores(aug, labels, inner, class_count, alpha, 150, False)
        for alpha in [0.90, 0.98, 0.99]
    }
    base_prob = mix_probs(xgb_proba, lgb_proba, lp_by_alpha, BASELINE)
    anchor_scores = {
        "submit01_baseline": float(accuracy_score(labels[valid].astype(int), base_prob[valid].argmax(1))),
        "submit03_reweighted": float(accuracy_score(labels[valid].astype(int), mix_probs(xgb_proba, lgb_proba, lp_by_alpha, REWEIGHTED)[valid].argmax(1))),
        "submit05_lp_heavy_coregate": float(accuracy_score(labels[valid].astype(int), mix_probs(xgb_proba, lgb_proba, lp_by_alpha, LP_HEAVY)[valid].argmax(1))),
    }
    anchor_screen = anchor_order_screen(anchor_scores)
    safe = conservative_mask(features, valid)
    cand_probs = candidate_probabilities(aug, base_prob, xgb_proba, lgb_proba, lp_by_alpha, inner, labels, class_count)
    rows = []
    base_score = anchor_scores["submit01_baseline"]
    for name, prob in cand_probs.items():
        for min_conf in [0.48, 0.55, 0.62]:
            for min_gain in [0.03, 0.06, 0.10]:
                pred, changed = gated_predict(base_prob[valid], prob[valid], safe, min_conf, min_gain)
                score = float(accuracy_score(labels[valid].astype(int), pred))
                rows.append(
                    {
                        "name": name,
                        "min_conf": min_conf,
                        "min_gain": min_gain,
                        "score": score,
                        "delta_vs_submit01": score - base_score,
                        "changed_rows": int(changed.sum()),
                        "changed_rate": float(changed.mean()),
                    }
                )
    rows.sort(key=lambda r: (r["delta_vs_submit01"], -r["changed_rate"]), reverse=True)
    best = rows[0]
    print(json.dumps({"split": split_name, "anchor": anchor_screen, "best": best}, ensure_ascii=False), flush=True)
    return {
        "split": split_name,
        "split_group": split_group,
        "anchor_screen": anchor_screen,
        "safe_valid_rows": int(safe.sum()),
        "risk_valid_rows": int((~safe).sum()),
        "base_score": base_score,
        "best": best,
        "top10": rows[:10],
    }


def fit_full_and_write_candidate(adj, attr, labels, train_idx, test_idx, class_count, features, use_gpu, cfg, csv_path):
    print("Fitting full-train candidate for test disagreement audit", flush=True)
    X = build_model_features(adj, attr, labels, train_idx, class_count)
    xgb_proba, lgb_proba = fit_all_gbdt_probs(X, labels, train_idx, class_count, use_gpu)
    aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lp_by_alpha = {
        alpha: _label_propagation_scores(aug, labels, train_idx, class_count, alpha, 150, False)
        for alpha in [0.90, 0.98, 0.99]
    }
    base_prob = mix_probs(xgb_proba, lgb_proba, lp_by_alpha, BASELINE)
    cand_probs = candidate_probabilities(aug, base_prob, xgb_proba, lgb_proba, lp_by_alpha, train_idx, labels, class_count)
    cand = cand_probs[cfg["name"]]
    safe = conservative_mask(features, test_idx)
    pred, changed = gated_predict(base_prob[test_idx], cand[test_idx], safe, cfg["min_conf"], cfg["min_gain"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"test_idx": test_idx.astype(int), "label": pred.astype(int)}).to_csv(csv_path, index=False)
    return {
        "candidate_csv": str(csv_path),
        "test_changed_rows": int(changed.sum()),
        "test_changed_rate": float(changed.mean()),
        "test_anchor_disagreement": test_anchor_disagreement(test_idx, features, pred),
    }


def summarize(split_results):
    aligned = [r for r in split_results if r["anchor_screen"]["fully_aligned_cheap"]]
    rows = []
    keys = set()
    for result in split_results:
        for row in result["top10"]:
            keys.add((row["name"], row["min_conf"], row["min_gain"]))
    for name, min_conf, min_gain in sorted(keys):
        matched = []
        for result in split_results:
            row = next(
                (
                    r
                    for r in result["top10"]
                    if r["name"] == name and r["min_conf"] == min_conf and r["min_gain"] == min_gain
                ),
                None,
            )
            if row is not None:
                matched.append(row)
        if not matched:
            continue
        rows.append(
            {
                "name": name,
                "min_conf": min_conf,
                "min_gain": min_gain,
                "seen_in_top10_splits": len(matched),
                "mean_delta_seen": float(np.mean([r["delta_vs_submit01"] for r in matched])),
                "min_delta_seen": float(np.min([r["delta_vs_submit01"] for r in matched])),
                "mean_changed_rate_seen": float(np.mean([r["changed_rate"] for r in matched])),
            }
        )
    rows.sort(key=lambda r: (r["mean_delta_seen"], -r["mean_changed_rate_seen"]), reverse=True)
    return {
        "n_splits": len(split_results),
        "fully_aligned_cheap_splits": [r["split"] for r in aligned],
        "screening_note": (
            "No validation split is a promotion gate unless it preserves submit01 > submit03 > submit05. "
            "Submit04 is enforced through test-submission disagreement because it is an existing prediction anchor."
        ),
        "best_diagnostic_config": rows[0] if rows else None,
        "top_diagnostic_configs": rows[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--seeds", default="2026,7,19")
    parser.add_argument("--max-splits", type=int, default=6)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="logs/a1_parallel/a1_bucket_aware_conservative_20260630.json")
    parser.add_argument("--candidate-csv", default="logs/a1_parallel/a1_bucket_aware_conservative_candidate_20260630.csv")
    args = parser.parse_args()

    started = time.time()
    adj, attr, labels, train_idx, test_idx = _load_npz(resolve_a1_path())
    class_count = _class_count(labels, train_idx)
    features = graph_features(adj, attr, train_idx, test_idx)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = list(split_suite(train_idx, labels, features, args.frac, seeds))[: args.max_splits]

    split_results = [
        evaluate_split(adj, attr, labels, class_count, features, split_name, split_group, split_seed, inner, valid, args.gpu)
        for split_name, split_group, split_seed, inner, valid in splits
    ]
    summary = summarize(split_results)

    full_candidate = None
    if summary["best_diagnostic_config"] is not None:
        full_candidate = fit_full_and_write_candidate(
            adj,
            attr,
            labels,
            train_idx,
            test_idx,
            class_count,
            features,
            args.gpu,
            summary["best_diagnostic_config"],
            ROOT / args.candidate_csv,
        )

    out = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": vars(args),
        "anchors": ANCHORS,
        "online_order": ONLINE_ORDER,
        "baseline": BASELINE,
        "protocol": {
            "external_ideas": [
                "Correct-and-Smooth: propagate residuals/predictions after a shallow predictor.",
                "SIGN/SGC: reuse propagated graph features for fast tree models.",
                "Kaggle-style calibration: conservative confidence gate with fallback to the strongest public anchor.",
            ],
            "hard_safety_rule": "Rows outside conservative buckets always keep submit01-style predictions.",
            "promotion_rule": "Do not promote unless four-anchor screen passes and gains are not confined to rejected validation gates.",
        },
        "summary": summary,
        "split_results": split_results,
        "full_candidate": full_candidate,
        "runtime_seconds": round(time.time() - started, 3),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out_path), "summary": summary, "full_candidate": full_candidate}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
