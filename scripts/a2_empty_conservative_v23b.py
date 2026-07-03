"""A2 v23b conservative empty-history calibration.

This validation-only experiment follows up the unstable v23 result.  It reuses
the v23 empty-history source builders, but only enables a segment policy when:

- the segment has enough tune/eval support,
- the candidate beats base on the tune half by a margin,
- the candidate's tune changed_rate stays below a configured cap.

All non-empty histories remain out of scope.  The script writes incremental JSON
so a remote run is inspectable before all seeds finish.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

import a2_empty_segment_calibration as v23  # noqa: E402
from afac2026.recommendation import _sparsify_validation  # noqa: E402


EXTERNAL_EVIDENCE = [
    {
        "name": "GRU4Rec session-based recommendation paper",
        "url": "https://arxiv.org/abs/1511.06939",
        "use": "Short/limited-history recommenders benefit from session-aware sources; keep empty-history work separate.",
    },
    {
        "name": "Session-kNN vs GRU4Rec RecSys 2017",
        "url": "https://web-ainf.aau.at/pub/jannach/files/Conference_RecSys_2017.pdf",
        "use": "Nearest-neighbor/session baselines and weighted hybrids are competitive; prefer conservative blending.",
    },
    {
        "name": "OTTO Kaggle recommender system",
        "url": "https://www.kaggle.com/competitions/otto-recommender-system",
        "use": "Competition setting emphasizes multiple candidate sources rather than replacing the base ranker.",
    },
    {
        "name": "H&M silver medal solution repo",
        "url": "https://github.com/Wp-Zhang/H-M-Fashion-RecSys",
        "use": "Recall diversity plus rank/blend ensembling; supports low-weight source fusion and robustness checks.",
    },
]


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def changed_rate(preds: list[list[str]], base_preds: list[list[str]], indices: list[int]) -> float:
    if not indices:
        return 0.0
    return sum(preds[i] != base_preds[i] for i in indices) / len(indices)


def top1_changed_rate(preds: list[list[str]], base_preds: list[list[str]], indices: list[int]) -> float:
    if not indices:
        return 0.0
    changed = 0
    for i in indices:
        pred_top = preds[i][0] if preds[i] else ""
        base_top = base_preds[i][0] if base_preds[i] else ""
        changed += int(pred_top != base_top)
    return changed / len(indices)


def make_conservative_configs(args, include_student: bool) -> list[v23.Config]:
    configs: list[v23.Config] = [v23.Config("base", 0, (("base", 1.0),))]
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    if include_student and "student" not in sources:
        sources.append("student")
    weights = parse_floats(args.weights)
    lock_tops = parse_ints(args.lock_tops)

    for lock in lock_tops:
        for src in sources:
            for weight in weights:
                configs.append(v23.Config(f"lock{lock}_base_{src}_{weight:g}", lock, (("base", 1.0), (src, weight))))
        if "group" in sources and "xgb" in sources:
            for gw in weights:
                for xw in weights:
                    if gw + xw <= args.max_combo_weight:
                        configs.append(
                            v23.Config(
                                f"lock{lock}_base_group_{gw:g}_xgb_{xw:g}",
                                lock,
                                (("base", 1.0), ("group", gw), ("xgb", xw)),
                            )
                        )
    unique = {}
    for cfg in configs:
        unique[(cfg.lock_top, cfg.weights)] = cfg
    return list(unique.values())


def mean_score(indices: list[int], preds_by_cfg: dict[str, list[list[str]]], cfg_name: str, targets: list[str]) -> float:
    vals = [v23.ndcg(preds_by_cfg[cfg_name][i], targets[i]) for i in indices]
    return float(np.mean(vals)) if vals else 0.0


def choose_segment_policy(
    segment: str,
    seg_tune: list[int],
    seg_eval: list[int],
    configs: list[v23.Config],
    preds_by_cfg: dict[str, list[list[str]]],
    targets: list[str],
    args,
) -> dict:
    if segment == "fallback":
        return {
            "config": "base",
            "reason": "fallback_segment_locked",
            "tune_n": len(seg_tune),
            "eval_n": len(seg_eval),
        }
    if len(seg_tune) < args.min_tune_n or len(seg_eval) < args.min_eval_n:
        return {
            "config": "base",
            "reason": "insufficient_segment_support",
            "tune_n": len(seg_tune),
            "eval_n": len(seg_eval),
        }

    base_preds = preds_by_cfg["base"]
    seg_base = mean_score(seg_tune, preds_by_cfg, "base", targets)
    candidates = []
    for cfg in configs:
        if cfg.name == "base":
            continue
        preds = preds_by_cfg[cfg.name]
        tune_score = mean_score(seg_tune, preds_by_cfg, cfg.name, targets)
        tune_delta = tune_score - seg_base
        tune_changed = changed_rate(preds, base_preds, seg_tune)
        tune_top1_changed = top1_changed_rate(preds, base_preds, seg_tune)
        candidates.append(
            {
                "config": cfg.name,
                "tune_score": tune_score,
                "tune_delta": tune_delta,
                "tune_changed_rate": tune_changed,
                "tune_top1_changed_rate": tune_top1_changed,
            }
        )

    eligible = [
        c
        for c in candidates
        if c["tune_delta"] >= args.min_tune_delta
        and c["tune_changed_rate"] <= args.max_tune_changed_rate
        and c["tune_top1_changed_rate"] <= args.max_tune_top1_changed_rate
    ]
    eligible.sort(key=lambda c: (c["tune_delta"], -c["tune_changed_rate"]), reverse=True)
    candidates.sort(key=lambda c: c["tune_delta"], reverse=True)
    if not eligible:
        return {
            "config": "base",
            "reason": "no_candidate_passed_lift_and_churn_gate",
            "tune_n": len(seg_tune),
            "eval_n": len(seg_eval),
            "base_tune": seg_base,
            "best_rejected": candidates[0] if candidates else None,
        }
    chosen = eligible[0]
    return {
        "config": chosen["config"],
        "reason": "passed_lift_and_churn_gate",
        "tune_n": len(seg_tune),
        "eval_n": len(seg_eval),
        "base_tune": seg_base,
        **chosen,
    }


def run_seed(train, test, user, item, seed: int, configs: list[v23.Config], args, include_student: bool) -> dict:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(1200, int(len(train) * 0.04))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = _sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")
    empty = sparse_valid[sparse_valid["item_seq_raw"].map(v23.is_empty_history)].reset_index(drop=True)

    source_rows, meta = v23.build_sources(empty, inner, user, item, args.min_support, include_student)
    targets = empty["target_iid"].astype(str).tolist()
    segments = [row["segment"] for row in source_rows]

    preds_by_cfg: dict[str, list[list[str]]] = {}
    for cfg in configs:
        preds_by_cfg[cfg.name] = [v23.apply_config(row["sources"], cfg, 10) for row in source_rows]

    n = len(empty)
    tune_mask = rng.random(n) < 0.5
    tune_idx = [i for i in range(n) if tune_mask[i]]
    eval_idx = [i for i in range(n) if not tune_mask[i]]

    policy = {}
    segment_counts = Counter(segments)
    for seg in sorted(segment_counts):
        seg_tune = [i for i in tune_idx if segments[i] == seg]
        seg_eval = [i for i in eval_idx if segments[i] == seg]
        policy[seg] = choose_segment_policy(seg, seg_tune, seg_eval, configs, preds_by_cfg, targets, args)

    eval_scores = []
    eval_base_scores = []
    tune_scores = []
    tune_base_scores = []
    changed = 0
    top1_changed = 0
    selected_segments = Counter()
    for i in eval_idx:
        cfg_name = policy.get(segments[i], {"config": "base"})["config"]
        pred = preds_by_cfg[cfg_name][i]
        base_pred = preds_by_cfg["base"][i]
        eval_scores.append(v23.ndcg(pred, targets[i]))
        eval_base_scores.append(v23.ndcg(base_pred, targets[i]))
        changed += int(pred != base_pred)
        top1_changed += int((pred[0] if pred else "") != (base_pred[0] if base_pred else ""))
        if cfg_name != "base":
            selected_segments[segments[i]] += 1
    for i in tune_idx:
        cfg_name = policy.get(segments[i], {"config": "base"})["config"]
        tune_scores.append(v23.ndcg(preds_by_cfg[cfg_name][i], targets[i]))
        tune_base_scores.append(v23.ndcg(preds_by_cfg["base"][i], targets[i]))

    eval_delta = float(np.mean(eval_scores) - np.mean(eval_base_scores)) if eval_scores else 0.0
    tune_delta = float(np.mean(tune_scores) - np.mean(tune_base_scores)) if tune_scores else 0.0
    return {
        "seed": seed,
        "n_valid": int(len(sparse_valid)),
        "empty_n": int(n),
        "empty_tune_n": len(tune_idx),
        "empty_eval_n": len(eval_idx),
        "policy_tune": {
            "score": float(np.mean(tune_scores)) if tune_scores else 0.0,
            "base": float(np.mean(tune_base_scores)) if tune_base_scores else 0.0,
            "delta": tune_delta,
        },
        "policy_eval": {
            "score": float(np.mean(eval_scores)) if eval_scores else 0.0,
            "base": float(np.mean(eval_base_scores)) if eval_base_scores else 0.0,
            "delta": eval_delta,
            "changed": int(changed),
            "changed_rate": changed / len(eval_idx) if eval_idx else 0.0,
            "top1_changed": int(top1_changed),
            "top1_changed_rate": top1_changed / len(eval_idx) if eval_idx else 0.0,
        },
        "selected_eval_segments": dict(selected_segments),
        "segments": dict(segment_counts),
        "policy": policy,
        "meta": meta,
    }


def summarize(results: list[dict], args, started: float, status: str) -> dict:
    deltas = [r["policy_eval"]["delta"] for r in results]
    return {
        "mode": "validate",
        "status": status,
        "experiment": "v23b_conservative_empty_history",
        "seeds_done": [r["seed"] for r in results],
        "seeds_requested": parse_ints(args.seeds),
        "student_mode": args.student_mode,
        "min_support": args.min_support,
        "lock_tops": parse_ints(args.lock_tops),
        "weights": parse_floats(args.weights),
        "sources": [s.strip() for s in args.sources.split(",") if s.strip()],
        "min_tune_delta": args.min_tune_delta,
        "max_tune_changed_rate": args.max_tune_changed_rate,
        "max_tune_top1_changed_rate": args.max_tune_top1_changed_rate,
        "mean_empty_base_eval": float(np.mean([r["policy_eval"]["base"] for r in results])) if results else 0.0,
        "mean_empty_policy_eval": float(np.mean([r["policy_eval"]["score"] for r in results])) if results else 0.0,
        "mean_empty_delta": float(np.mean(deltas)) if deltas else 0.0,
        "std_empty_delta": float(np.std(deltas)) if deltas else 0.0,
        "wins": int(sum(d > 0 for d in deltas)),
        "mean_changed_rate": float(np.mean([r["policy_eval"]["changed_rate"] for r in results])) if results else 0.0,
        "mean_top1_changed_rate": float(np.mean([r["policy_eval"]["top1_changed_rate"] for r in results])) if results else 0.0,
        "mean_empty_eval_n": float(np.mean([r["empty_eval_n"] for r in results])) if results else 0.0,
        "runtime_seconds": round(time.time() - started, 3),
    }


def validate(args) -> dict:
    started = time.time()
    dd = v23.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    include_student = args.student_mode != "none"
    configs = make_conservative_configs(args, include_student)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for seed in parse_ints(args.seeds):
        print(f"seed={seed} stage=run configs={len(configs)}", flush=True)
        result = run_seed(train, test, user, item, seed, configs, args, include_student)
        results.append(result)
        partial = {
            "summary": summarize(results, args, started, "running"),
            "external_evidence": EXTERNAL_EVIDENCE,
            "results": results,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        out_path.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"seed": seed, "policy_eval": result["policy_eval"]}, ensure_ascii=False), flush=True)
        print(f"partial_saved={out_path}", flush=True)

    out = {
        "summary": summarize(results, args, started, "complete"),
        "external_evidence": EXTERNAL_EVIDENCE,
        "results": results,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--student-mode", choices=["none", "frozen"], default="none")
    parser.add_argument("--min-support", type=int, default=120)
    parser.add_argument("--min-tune-n", type=int, default=30)
    parser.add_argument("--min-eval-n", type=int, default=30)
    parser.add_argument("--lock-tops", default="7,8,9")
    parser.add_argument("--weights", default="0.02,0.05,0.1,0.2")
    parser.add_argument("--sources", default="group,xgb,lr,pop")
    parser.add_argument("--max-combo-weight", type=float, default=0.25)
    parser.add_argument("--min-tune-delta", type=float, default=0.002)
    parser.add_argument("--max-tune-changed-rate", type=float, default=0.35)
    parser.add_argument("--max-tune-top1-changed-rate", type=float, default=0.0)
    parser.add_argument("--out", default="logs/a2_parallel/a2_empty_conservative_v23b_20260630.json")
    args = parser.parse_args()
    validate(args)


if __name__ == "__main__":
    main()
