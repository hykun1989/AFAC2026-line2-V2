"""A2 v23b conservative empty-history calibration.

This is a safer follow-up to v23.  The original v23 found positive mean lift
for empty-history users, but changed almost every empty row and only won 2/5
seeds.  This script keeps the same source generation and changes only the
policy layer:

- use low-weight source fusion;
- lock the base top ranks;
- promote a segment only when tune lift clears a margin;
- otherwise keep the base prediction unchanged.

It is validation-only by default and does not touch A1 files.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import a2_empty_segment_calibration as v23

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    cfg: v23.Config


def safe_build_sources(
    rows: pd.DataFrame,
    train: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    min_support: int,
    include_student: bool,
) -> tuple[list[dict], dict]:
    """Build v23 source rows, but keep running if the XGB source fails."""
    try:
        return v23.build_sources(rows, train, user, item, min_support, include_student)
    except Exception as exc:
        print(f"warning=xgb_or_source_build_failed fallback=no_xgb error={type(exc).__name__}: {exc}", flush=True)

    models = v23._build_models(train, user, item)
    bridge = v23._build_item_feature_bridge(train, item)
    models["feature_bridge"] = v23._build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    item_index = v23._item_feature_index(item)
    popularity = [str(iid) for iid, _ in models["popularity"].most_common()]
    seen = set(popularity)
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in seen])

    empty = rows[rows["item_seq_raw"].map(v23.is_empty_history)].copy()
    cold_model = v23._fit_cold_start_classifier(train, user, item["iid"].astype(str).tolist())
    lr_preds = v23._cold_start_predictions(cold_model, empty, 100) if not empty.empty else {}
    student_preds = v23.load_student_predictions(empty, train, user, 100) if include_student and not empty.empty else {}
    group_ranked, group_support = v23.build_group_tables(train, user)

    source_rows = []
    support_values = []
    for row in rows.itertuples(index=False):
        rule = v23._score_user(row, models, item, item_index, popularity, 100, v23.BASE_WEIGHTS)
        group_items, segment, support = v23.group_rank(row, group_ranked, group_support, popularity, min_support)
        uid = str(row.uid)
        base_parts = [(lr_preds.get(uid, []), 1.5), (rule, 1.0)]
        base = v23._fuse_ranked_lists([(items, weight) for items, weight in base_parts if items], 100)
        sources = {
            "base": base,
            "rule": rule,
            "lr": lr_preds.get(uid, popularity[:100]),
            "xgb": popularity[:100],
            "group": group_items,
            "pop": popularity[:100],
        }
        if include_student and uid in student_preds:
            sources["student"] = student_preds[uid]
        source_rows.append({"uid": uid, "sources": sources, "segment": segment, "support": support})
        support_values.append(support)

    meta = {
        "student_available": bool(student_preds),
        "xgb_available": False,
        "fallback_reason": "xgb_or_source_build_failed",
        "support_summary": {
            "mean": float(np.mean(support_values)) if support_values else 0.0,
            "median": float(np.median(support_values)) if support_values else 0.0,
            "min": int(min(support_values)) if support_values else 0,
            "max": int(max(support_values)) if support_values else 0,
        },
    }
    return source_rows, meta


def make_conservative_configs(include_student: bool) -> list[v23.Config]:
    configs: list[v23.Config] = [v23.Config("base", 0, (("base", 1.0),))]
    sources = ["group", "xgb", "lr", "pop"]
    if include_student:
        sources.append("student")

    for lock in [3, 5, 7]:
        for source in sources:
            for weight in [0.05, 0.1, 0.2, 0.35, 0.5]:
                configs.append(
                    v23.Config(
                        f"safe_lock{lock}_base_{source}_{weight:g}",
                        lock,
                        (("base", 1.0), (source, weight)),
                    )
                )
        for group_weight in [0.05, 0.1, 0.2, 0.35]:
            for xgb_weight in [0.05, 0.1, 0.2]:
                configs.append(
                    v23.Config(
                        f"safe_lock{lock}_base_group_{group_weight:g}_xgb_{xgb_weight:g}",
                        lock,
                        (("base", 1.0), ("group", group_weight), ("xgb", xgb_weight)),
                    )
                )
    unique = {}
    for cfg in configs:
        unique[(cfg.lock_top, cfg.weights)] = cfg
    return list(unique.values())


def run_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    seed: int,
    configs: list[v23.Config],
    min_support: int,
    min_tune_n: int,
    min_eval_n: int,
    min_tune_delta: float,
    include_student: bool,
) -> dict:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(1200, int(len(train) * 0.04))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = v23._sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    empty = sparse_valid[sparse_valid["item_seq_raw"].map(v23.is_empty_history)].reset_index(drop=True)

    source_rows, meta = safe_build_sources(empty, inner, user, item, min_support, include_student)
    targets = empty["target_iid"].astype(str).tolist()
    segments = [row["segment"] for row in source_rows]

    preds_by_cfg = {
        cfg.name: [v23.apply_config(row["sources"], cfg, 10) for row in source_rows]
        for cfg in configs
    }

    n = len(empty)
    tune_mask = rng.random(n) < 0.5
    tune_idx = [i for i in range(n) if tune_mask[i]]
    eval_idx = [i for i in range(n) if not tune_mask[i]]

    policy = {}
    segment_counts = Counter(segments)
    promoted_segments = 0
    for seg in sorted(segment_counts):
        seg_tune = [i for i in tune_idx if segments[i] == seg]
        seg_eval = [i for i in eval_idx if segments[i] == seg]
        if len(seg_tune) < min_tune_n or len(seg_eval) < min_eval_n:
            policy[seg] = {
                "config": "base",
                "reason": "insufficient_support",
                "tune_n": len(seg_tune),
                "eval_n": len(seg_eval),
            }
            continue

        seg_base = v23.mean_score(seg_tune, preds_by_cfg, "base", targets)
        scores = [(cfg.name, v23.mean_score(seg_tune, preds_by_cfg, cfg.name, targets)) for cfg in configs]
        scores.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = scores[0]
        tune_delta = best_score - seg_base
        if best_name != "base" and tune_delta >= min_tune_delta:
            policy[seg] = {
                "config": best_name,
                "reason": "conservative_segment_lift",
                "tune_n": len(seg_tune),
                "eval_n": len(seg_eval),
                "tune_delta": tune_delta,
            }
            promoted_segments += 1
        else:
            policy[seg] = {
                "config": "base",
                "reason": "below_margin",
                "tune_n": len(seg_tune),
                "eval_n": len(seg_eval),
                "tune_delta": tune_delta,
            }

    changed = 0
    eval_scores = []
    eval_base_scores = []
    for i in eval_idx:
        cfg_name = policy.get(segments[i], {"config": "base"})["config"]
        pred = preds_by_cfg[cfg_name][i]
        base_pred = preds_by_cfg["base"][i]
        changed += int(pred != base_pred)
        eval_scores.append(v23.ndcg(pred, targets[i]))
        eval_base_scores.append(v23.ndcg(base_pred, targets[i]))

    tune_scores = []
    tune_base_scores = []
    for i in tune_idx:
        cfg_name = policy.get(segments[i], {"config": "base"})["config"]
        tune_scores.append(v23.ndcg(preds_by_cfg[cfg_name][i], targets[i]))
        tune_base_scores.append(v23.ndcg(preds_by_cfg["base"][i], targets[i]))

    return {
        "seed": seed,
        "n_valid": int(len(sparse_valid)),
        "empty_n": int(n),
        "empty_tune_n": len(tune_idx),
        "empty_eval_n": len(eval_idx),
        "policy_tune": {
            "score": float(np.mean(tune_scores)) if tune_scores else 0.0,
            "base": float(np.mean(tune_base_scores)) if tune_base_scores else 0.0,
            "delta": float(np.mean(tune_scores) - np.mean(tune_base_scores)) if tune_scores else 0.0,
        },
        "policy_eval": {
            "score": float(np.mean(eval_scores)) if eval_scores else 0.0,
            "base": float(np.mean(eval_base_scores)) if eval_base_scores else 0.0,
            "delta": float(np.mean(eval_scores) - np.mean(eval_base_scores)) if eval_scores else 0.0,
            "changed": changed,
            "changed_rate": changed / len(eval_idx) if eval_idx else 0.0,
        },
        "promoted_segments": promoted_segments,
        "segment_counts": dict(segment_counts),
        "policy": policy,
        "meta": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--student-mode", choices=["none", "frozen"], default="frozen")
    parser.add_argument("--min-support", type=int, default=80)
    parser.add_argument("--min-tune-n", type=int, default=35)
    parser.add_argument("--min-eval-n", type=int, default=35)
    parser.add_argument("--min-tune-delta", type=float, default=0.035)
    parser.add_argument("--out", default="logs/a2_parallel/a2_empty_segment_conservative_v23b_20260630.json")
    args = parser.parse_args()

    started = time.time()
    dd = v23.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    include_student = args.student_mode != "none"
    configs = make_conservative_configs(include_student)

    results = []
    for seed in seeds:
        print(f"seed={seed} stage=run", flush=True)
        result = run_seed(
            train,
            test,
            user,
            item,
            seed,
            configs,
            args.min_support,
            args.min_tune_n,
            args.min_eval_n,
            args.min_tune_delta,
            include_student,
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "policy_eval": result["policy_eval"],
                    "promoted_segments": result["promoted_segments"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        results.append(result)

    deltas = [r["policy_eval"]["delta"] for r in results]
    summary = {
        "mode": "validate",
        "variant": "v23b_conservative_empty_history",
        "data_dir": str(dd),
        "seeds": seeds,
        "student_mode": args.student_mode,
        "min_support": args.min_support,
        "min_tune_n": args.min_tune_n,
        "min_eval_n": args.min_eval_n,
        "min_tune_delta": args.min_tune_delta,
        "config_count": len(configs),
        "mean_empty_base_eval": float(np.mean([r["policy_eval"]["base"] for r in results])) if results else 0.0,
        "mean_empty_policy_eval": float(np.mean([r["policy_eval"]["score"] for r in results])) if results else 0.0,
        "mean_empty_delta": float(np.mean(deltas)) if deltas else 0.0,
        "std_empty_delta": float(np.std(deltas)) if deltas else 0.0,
        "wins": int(sum(d > 0 for d in deltas)),
        "mean_changed_rate": float(np.mean([r["policy_eval"]["changed_rate"] for r in results])) if results else 0.0,
        "mean_promoted_segments": float(np.mean([r["promoted_segments"] for r in results])) if results else 0.0,
        "runtime_seconds": round(time.time() - started, 3),
    }

    out = {"summary": summary, "results": results}
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
