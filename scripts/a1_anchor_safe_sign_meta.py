"""A1 anchor-safe SIGN/meta validation experiment.

This is an A1-only diagnostic. It keeps submit01 as the hard fallback and tests
whether SIGN-style multi-hop features plus shallow GBDT/C&S variants can make
small changes that are safer than the three failed online anchors.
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
    for path in [ROOT / "data" / "cls" / "A1.npz", ROOT / "data" / "A鍒嗙被" / "A1.npz"]:
        if path.exists():
            return path
    raise FileNotFoundError("A1.npz not found")


def normalize_prob(prob: np.ndarray) -> np.ndarray:
    prob = np.maximum(prob, 0.0)
    return prob / np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)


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
        "out_degree": out_degree,
        "in_degree": in_degree,
        "train_edges": np.asarray(graph @ train_mask).ravel(),
        "test_edges": np.asarray(graph @ test_mask).ravel(),
        "degree_balance": np.log1p(out_degree) - np.log1p(in_degree),
        "feature_sim_to_test": np.asarray(attr_norm @ test_centroid).ravel(),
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


def fragile_mask_from_anchor_disagreement(test_idx, features, anchors):
    base = anchors["submit01_baseline"]
    failed_names = [n for n in ["submit03_reweighted", "submit04_gat_cv180", "submit05_lp_heavy_coregate"] if n in anchors]
    any_failed_diff = np.zeros(len(test_idx), dtype=bool)
    all_failed_agree_base = np.ones(len(test_idx), dtype=bool)
    for name in failed_names:
        diff = anchors[name] != base
        any_failed_diff |= diff
        all_failed_agree_base &= ~diff

    degree = features["degree"][test_idx]
    train_edges = features["train_edges"][test_idx]
    test_edges = features["test_edges"][test_idx]
    balance = features["degree_balance"][test_idx]
    low_support = (degree <= 1) | (train_edges <= 2) | (test_edges <= 1)
    near_zero_balance = (balance >= -0.19) & (balance <= 0.02)
    fragile = any_failed_diff | low_support | near_zero_balance
    safe_small = all_failed_agree_base & ~low_support & ~near_zero_balance
    return {
        "fragile": fragile,
        "safe_small": safe_small,
        "anchor_unanimous": all_failed_agree_base,
        "failed_any_diff": any_failed_diff,
    }


def build_sign_features(adj, attr, labels, seed_idx, class_count):
    graph = (adj + adj.T).tocsr()
    graph_norm = normalize(graph + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
    degree = np.asarray(graph.sum(axis=1)).ravel()[:, None]
    out_degree = np.asarray(adj.sum(axis=1)).ravel()[:, None]
    in_degree = np.asarray(adj.sum(axis=0)).ravel()[:, None]

    x1 = graph_norm @ attr
    x2 = graph_norm @ x1
    x3 = graph_norm @ x2

    y = sparse.csr_matrix(
        (np.ones(len(seed_idx), dtype=np.float32), (seed_idx, labels[seed_idx].astype(int))),
        shape=(adj.shape[0], class_count),
    )
    label_blocks = []
    for base in [graph, adj, adj.T]:
        base_norm = normalize(base + sparse.eye(adj.shape[0], format="csr"), norm="l1", axis=1)
        l1 = normalize(base_norm @ y, norm="l1", axis=1)
        l2 = normalize(base_norm @ l1, norm="l1", axis=1)
        label_blocks.extend([l1, l2])

    structural = sparse.csr_matrix(
        np.hstack(
            [
                np.log1p(degree),
                np.log1p(out_degree),
                np.log1p(in_degree),
                np.log1p(out_degree + 1.0) - np.log1p(in_degree + 1.0),
            ]
        )
    )
    return sparse.hstack([attr, x1, x2, x3, *label_blocks, structural], format="csr")


def fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu):
    xp = np.zeros((X.shape[0], class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
        model = xgb.XGBClassifier(
            n_estimators=550,
            max_depth=3,
            learning_rate=0.025,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=class_count,
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=4,
        )
        model.fit(X[inner], labels[inner].astype(int), verbose=False)
        xp += model.predict_proba(X).astype(np.float32)
    xp /= len(MODEL_SEEDS)

    lp = np.zeros((X.shape[0], class_count), dtype=np.float32)
    for seed in MODEL_SEEDS:
        model = lgb.LGBMClassifier(
            n_estimators=550,
            max_depth=5,
            learning_rate=0.025,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="multiclass",
            num_class=class_count,
            metric="multi_logloss",
            device="gpu" if use_gpu else "cpu",
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X[inner], labels[inner].astype(int))
        lp += model.predict_proba(X).astype(np.float32)
    lp /= len(MODEL_SEEDS)
    return xp, lp


def mix(xp, lgbp, lp_by_alpha, cfg):
    return normalize_prob(cfg["xgb"] * xp + cfg["lgb"] * lgbp + cfg["lp"] * lp_by_alpha[cfg["alpha"]])


def candidate_probs(adj_aug, base_prob, xp, lgbp, lp_by_alpha, labels, inner, class_count):
    rows = {
        "sign_xgb_lgb_lp_baseline": mix(xp, lgbp, lp_by_alpha, BASELINE),
        "sign_micro_x18_l06_lp76": mix(xp, lgbp, lp_by_alpha, {"alpha": 0.98, "xgb": 0.18, "lgb": 0.06, "lp": 0.76}),
        "sign_micro_x14_l08_lp78": mix(xp, lgbp, lp_by_alpha, {"alpha": 0.98, "xgb": 0.14, "lgb": 0.08, "lp": 0.78}),
        "sign_lp099_x14_l06_lp80": mix(xp, lgbp, lp_by_alpha, {"alpha": 0.99, "xgb": 0.14, "lgb": 0.06, "lp": 0.80}),
    }
    for alpha in [0.05, 0.10, 0.20]:
        rows[f"appnp_on_submit01_a{alpha:.2f}_i20"] = normalize_prob(_appnp_posterior(adj_aug, base_prob, alpha=alpha, n_iter=20))
    for alpha in [0.70, 0.85]:
        cs = _correct_and_smooth(adj_aug, base_prob, labels, inner, np.arange(adj_aug.shape[0]), class_count, alpha=alpha, iterations=30)
        rows[f"cs_on_submit01_a{alpha:.2f}_i30"] = normalize_prob(cs)
    return rows


def split_suite(train_idx, labels, features, frac, seeds):
    for seed in seeds:
        inner, valid = train_test_split(
            train_idx,
            test_size=frac,
            random_state=seed,
            stratify=labels[train_idx].astype(int),
        )
        yield f"random_seed_{seed}", "random", int(seed), inner, valid

    def extreme(values, mode):
        parts = []
        for cls in sorted(set(labels[train_idx].astype(int))):
            cls_idx = train_idx[labels[train_idx].astype(int) == cls]
            order = np.argsort(values[cls_idx])
            n_take = max(1, int(round(len(cls_idx) * frac)))
            parts.append(cls_idx[order[-n_take:]] if mode == "high" else cls_idx[order[:n_take]])
        valid = np.unique(np.concatenate(parts))
        return np.setdiff1d(train_idx, valid, assume_unique=False), valid

    for feature_name in ["degree", "train_edges", "test_edges", "degree_balance", "feature_sim_to_test"]:
        for mode in ["high", "low"]:
            inner, valid = extreme(features[feature_name], mode)
            yield f"{feature_name}_{mode}", feature_name, 0, inner, valid


def anchor_scores(labels, valid, xp, lgbp, lp_by_alpha):
    scores = {
        "submit01_baseline": float(accuracy_score(labels[valid].astype(int), mix(xp, lgbp, lp_by_alpha, BASELINE)[valid].argmax(1))),
        "submit03_reweighted": float(accuracy_score(labels[valid].astype(int), mix(xp, lgbp, lp_by_alpha, REWEIGHTED)[valid].argmax(1))),
        "submit05_lp_heavy_coregate": float(accuracy_score(labels[valid].astype(int), mix(xp, lgbp, lp_by_alpha, LP_HEAVY)[valid].argmax(1))),
    }
    order = sorted(scores, key=scores.get, reverse=True)
    return {
        "scores": scores,
        "offline_order": order,
        "fully_aligned_cheap": order == ["submit01_baseline", "submit03_reweighted", "submit05_lp_heavy_coregate"],
        "submit01_top": order[0] == "submit01_baseline",
        "submit05_bottom": order[-1] == "submit05_lp_heavy_coregate",
    }


def validation_gate_mask(features, valid):
    degree = features["degree"][valid]
    train_edges = features["train_edges"][valid]
    test_edges = features["test_edges"][valid]
    balance = features["degree_balance"][valid]
    return (degree > 1) & (train_edges > 2) & (test_edges > 1) & ~((balance >= -0.19) & (balance <= 0.02))


def gated_prediction(base_prob, cand_prob, allow_mask, min_conf, min_gain):
    base_pred = base_prob.argmax(1)
    cand_pred = cand_prob.argmax(1)
    row = np.arange(len(base_pred))
    cand_conf = cand_prob[row, cand_pred]
    base_on_cand = base_prob[row, cand_pred]
    changed = allow_mask & (cand_pred != base_pred) & (cand_conf >= min_conf) & ((cand_conf - base_on_cand) >= min_gain)
    pred = base_pred.copy()
    pred[changed] = cand_pred[changed]
    return pred, changed


def evaluate_split(adj, attr, labels, class_count, features, split_name, group, seed, inner, valid, use_gpu):
    print(f"Split {split_name}: inner={len(inner)} valid={len(valid)}", flush=True)
    X = build_sign_features(adj, attr, labels, inner, class_count)
    xp, lgbp = fit_all_gbdt_probs(X, labels, inner, class_count, use_gpu)
    adj_aug = _augment_graph_for_isolated(adj, attr, inner, 10, seed or 2026)
    lp_by_alpha = {
        alpha: _label_propagation_scores(adj_aug, labels, inner, class_count, alpha, 150, False)
        for alpha in [0.90, 0.98, 0.99]
    }
    base_prob = mix(xp, lgbp, lp_by_alpha, BASELINE)
    anchor = anchor_scores(labels, valid, xp, lgbp, lp_by_alpha)
    allow = validation_gate_mask(features, valid)
    cand_rows = []
    for name, prob in candidate_probs(adj_aug, base_prob, xp, lgbp, lp_by_alpha, labels, inner, class_count).items():
        for min_conf in [0.50, 0.58, 0.66]:
            for min_gain in [0.04, 0.08, 0.12]:
                pred, changed = gated_prediction(base_prob[valid], prob[valid], allow, min_conf, min_gain)
                score = float(accuracy_score(labels[valid].astype(int), pred))
                cand_rows.append(
                    {
                        "name": name,
                        "min_conf": min_conf,
                        "min_gain": min_gain,
                        "score": score,
                        "delta_vs_submit01": score - anchor["scores"]["submit01_baseline"],
                        "changed_rows": int(changed.sum()),
                        "changed_rate": float(changed.mean()),
                    }
                )
    cand_rows.sort(key=lambda r: (r["delta_vs_submit01"], -r["changed_rate"]), reverse=True)
    print(json.dumps({"split": split_name, "anchor": anchor, "best": cand_rows[0]}, ensure_ascii=False), flush=True)
    return {
        "split": split_name,
        "split_group": group,
        "anchor_screen": anchor,
        "allow_valid_rows": int(allow.sum()),
        "best": cand_rows[0],
        "top10": cand_rows[:10],
    }


def summarize_splits(split_results):
    aligned = [r for r in split_results if r["anchor_screen"]["fully_aligned_cheap"]]
    keys = sorted({(row["name"], row["min_conf"], row["min_gain"]) for res in split_results for row in res["top10"]})
    rows = []
    for key in keys:
        name, min_conf, min_gain = key
        matched = []
        aligned_matched = []
        for res in split_results:
            row = next((r for r in res["top10"] if (r["name"], r["min_conf"], r["min_gain"]) == key), None)
            if row is None:
                continue
            matched.append(row)
            if res["anchor_screen"]["fully_aligned_cheap"]:
                aligned_matched.append(row)
        rows.append(
            {
                "name": name,
                "min_conf": min_conf,
                "min_gain": min_gain,
                "seen_in_top10_splits": len(matched),
                "seen_in_aligned_top10_splits": len(aligned_matched),
                "mean_delta_seen": float(np.mean([r["delta_vs_submit01"] for r in matched])) if matched else -999.0,
                "min_delta_seen": float(np.min([r["delta_vs_submit01"] for r in matched])) if matched else -999.0,
                "mean_delta_aligned": float(np.mean([r["delta_vs_submit01"] for r in aligned_matched])) if aligned_matched else None,
                "min_delta_aligned": float(np.min([r["delta_vs_submit01"] for r in aligned_matched])) if aligned_matched else None,
            }
        )
    rows.sort(
        key=lambda r: (
            r["seen_in_aligned_top10_splits"],
            r["mean_delta_aligned"] if r["mean_delta_aligned"] is not None else -999.0,
            r["mean_delta_seen"],
        ),
        reverse=True,
    )
    return {
        "n_splits": len(split_results),
        "fully_aligned_cheap_splits": [r["split"] for r in aligned],
        "best_diagnostic_config": rows[0] if rows else None,
        "top_diagnostic_configs": rows[:20],
    }


def full_candidate(adj, attr, labels, train_idx, test_idx, class_count, features, use_gpu, cfg, candidate_csv):
    print("Fitting full-train candidate for four-anchor disagreement screen", flush=True)
    anchors = read_anchor_predictions(test_idx)
    if "submit01_baseline" not in anchors:
        return {"error": "submit01 anchor is missing", "available_anchors": sorted(anchors)}
    masks = fragile_mask_from_anchor_disagreement(test_idx, features, anchors)
    X = build_sign_features(adj, attr, labels, train_idx, class_count)
    xp, lgbp = fit_all_gbdt_probs(X, labels, train_idx, class_count, use_gpu)
    adj_aug = _augment_graph_for_isolated(adj, attr, train_idx, 10, 2026)
    lp_by_alpha = {
        alpha: _label_propagation_scores(adj_aug, labels, train_idx, class_count, alpha, 150, False)
        for alpha in [0.90, 0.98, 0.99]
    }
    base_prob = mix(xp, lgbp, lp_by_alpha, BASELINE)
    candidates = candidate_probs(adj_aug, base_prob, xp, lgbp, lp_by_alpha, labels, train_idx, class_count)
    cand_prob = candidates[cfg["name"]]
    pred, changed = gated_prediction(base_prob[test_idx], cand_prob[test_idx], masks["safe_small"], cfg["min_conf"], cfg["min_gain"])

    candidate_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"test_idx": test_idx.astype(int), "label": pred.astype(int)}).to_csv(candidate_csv, index=False)

    base_anchor = anchors["submit01_baseline"]
    anchor_rows = {}
    for name, anchor_pred in anchors.items():
        diff = anchor_pred != base_anchor
        anchor_rows[name] = {
            "online_a1": ANCHORS[name]["online_a1"],
            "overall_disagree_vs_submit01": float(diff.mean()),
            "fragile_disagree_vs_submit01": float(diff[masks["fragile"]].mean()) if masks["fragile"].any() else 0.0,
            "safe_small_disagree_vs_submit01": float(diff[masks["safe_small"]].mean()) if masks["safe_small"].any() else 0.0,
        }
    cand_diff = pred != base_anchor
    anchor_rows["candidate"] = {
        "online_a1": None,
        "overall_disagree_vs_submit01": float(cand_diff.mean()),
        "fragile_disagree_vs_submit01": float(cand_diff[masks["fragile"]].mean()) if masks["fragile"].any() else 0.0,
        "safe_small_disagree_vs_submit01": float(cand_diff[masks["safe_small"]].mean()) if masks["safe_small"].any() else 0.0,
    }
    failed_min = min(
        anchor_rows[n]["overall_disagree_vs_submit01"]
        for n in ["submit03_reweighted", "submit04_gat_cv180", "submit05_lp_heavy_coregate"]
        if n in anchor_rows
    )
    worse_like_submit05 = (
        anchor_rows["candidate"]["overall_disagree_vs_submit01"]
        >= anchor_rows.get("submit05_lp_heavy_coregate", {"overall_disagree_vs_submit01": 1.0})["overall_disagree_vs_submit01"]
    )
    passes = (
        anchor_rows["candidate"]["overall_disagree_vs_submit01"] < failed_min
        and anchor_rows["candidate"]["fragile_disagree_vs_submit01"] == 0.0
        and int(changed.sum()) > 0
        and not worse_like_submit05
    )
    return {
        "candidate_csv": str(candidate_csv),
        "test_changed_rows": int(changed.sum()),
        "test_changed_rate": float(changed.mean()),
        "mask_counts": {k: int(v.sum()) for k, v in masks.items()},
        "anchor_disagreement_rows": anchor_rows,
        "failed_anchor_min_overall_disagreement": float(failed_min),
        "leave_anchor_out_rule": "candidate must be less like every failed anchor than the closest failed anchor is to submit01; fragile rows must remain identical to submit01",
        "candidate_passes_anchor_safety_screen": bool(passes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--seeds", default="2026,7,19")
    parser.add_argument("--max-splits", type=int, default=8)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="logs/a1_parallel/a1_anchor_safe_sign_meta_20260630.json")
    parser.add_argument("--candidate-csv", default="logs/a1_parallel/a1_anchor_safe_sign_meta_candidate_20260630.csv")
    args = parser.parse_args()

    started = time.time()
    adj, attr, labels, train_idx, test_idx = _load_npz(resolve_a1_path())
    class_count = _class_count(labels, train_idx)
    features = graph_features(adj, attr, train_idx, test_idx)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    splits = list(split_suite(train_idx, labels, features, args.frac, seeds))[: args.max_splits]
    split_results = [
        evaluate_split(adj, attr, labels, class_count, features, split_name, group, seed, inner, valid, args.gpu)
        for split_name, group, seed, inner, valid in splits
    ]
    summary = summarize_splits(split_results)
    candidate = None
    if summary["best_diagnostic_config"] is not None:
        candidate = full_candidate(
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
        "failure_analysis": {
            "random_cv": "rejected because it promoted submit03/submit04 while online A1 dropped below submit01",
            "old_core_gate": "rejected because it promoted submit05 while online A1 fell to 0.7430",
            "fragile_regions": "submit05 disagreement is concentrated in low degree, low train/test support, and degree_balance near zero buckets",
        },
        "experiment_idea": {
            "sign": "use precomputed 1/2/3-hop feature propagation plus multi-hop label distributions for XGB/LGB",
            "cs_lp": "test APPNP/C&S-style post-processing only as gated candidates",
            "anchor_safety": "submit01 is hard fallback; failed-anchor disagreement defines no-change regions and a tiny safe-change intersection",
        },
        "promotion_rule": [
            "Random split gains are diagnostic only and cannot promote.",
            "Prefer configs that appear on fully aligned cheap-anchor splits if any exist.",
            "Full candidate must change zero fragile rows.",
            "Full candidate overall disagreement from submit01 must be below the closest failed anchor disagreement.",
            "Reject if the candidate is as globally different from submit01 as submit05 or if it changes no rows.",
        ],
        "summary": summary,
        "split_results": split_results,
        "full_candidate": candidate,
        "runtime_seconds": round(time.time() - started, 3),
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(out_path), "summary": summary, "full_candidate": candidate}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
