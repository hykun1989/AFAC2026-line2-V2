"""A2 v22b short-history co-visitation grid search.

Follow-up to v22:
- v22 was the strongest recent A2 offline signal: short-history co-vis
  improved 5/5 seeds while leaving empty and len4p unchanged.
- This script keeps that premise and searches safer full-data knobs:
  separate len1/len2_3 weights and base top-k locks.

Validation only.  It writes JSON/logs and never modifies submission files.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import a2_covis_multiseed_stability as v22

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    name: str
    len1_weight: float
    len23_weight: float
    keep_top_n: int


def locked_fuse(base: list[str], covis_items: list[str], weight: float, keep_top_n: int, top_k: int = 10) -> list[str]:
    if weight <= 0:
        return base[:top_k]
    locked = [str(x) for x in base[:keep_top_n]]
    scores: dict[str, float] = {}
    for rank, iid in enumerate(base, start=1):
        iid = str(iid)
        if iid in locked:
            continue
        scores[iid] = scores.get(iid, 0.0) + 1.0 / math.log2(rank + 1)
    for rank, iid in enumerate(covis_items, start=1):
        iid = str(iid)
        if iid in locked:
            continue
        scores[iid] = scores.get(iid, 0.0) + weight / math.log2(rank + 1)
    tail = [iid for iid, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]
    out = list(locked)
    for iid in tail + base:
        iid = str(iid)
        if iid not in out:
            out.append(iid)
        if len(out) >= top_k:
            break
    return out[:top_k]


def make_configs(len1_weights: list[float], len23_weights: list[float], keep_top_ns: list[int]) -> list[Config]:
    configs = [Config("base", 0.0, 0.0, 10)]
    for keep_top_n in keep_top_ns:
        for w1 in len1_weights:
            for w23 in len23_weights:
                if w1 <= 0 and w23 <= 0:
                    continue
                configs.append(Config(f"k{keep_top_n}_l1{w1:g}_l23{w23:g}", w1, w23, keep_top_n))
    return configs


def run_seed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    user: pd.DataFrame,
    item: pd.DataFrame,
    seed: int,
    configs: list[Config],
) -> dict:
    rng = np.random.default_rng(seed)
    valid_mask = np.zeros(len(train), dtype=bool)
    valid_size = max(1200, int(len(train) * 0.04))
    valid_mask[rng.choice(len(train), valid_size, replace=False)] = True
    inner = train.loc[~valid_mask].reset_index(drop=True)
    valid = train.loc[valid_mask].reset_index(drop=True)
    sparse_valid = v22._sparsify_validation(valid, test, seed).merge(user, on="uid", how="left")

    models = v22._build_models(inner, user, item)
    bridge = v22._build_item_feature_bridge(inner, item)
    models["feature_bridge"] = v22._build_feature_bridge_index(item, bridge["feature_value_to_target"])
    models["item_lookup"] = bridge["item_lookup"]
    models["item_cols"] = bridge["item_cols"]
    item_index = v22._item_feature_index(item)
    popularity = [str(iid) for iid, _ in models["popularity"].most_common()]
    seen = set(popularity)
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in seen])
    covis = v22.build_covis(inner, set(inner["target_iid"].astype(str)))

    base_preds = []
    covis_preds = []
    for row in sparse_valid.itertuples(index=False):
        base_preds.append(v22._score_user(row, models, item, item_index, popularity, 100, v22.BASE_WEIGHTS))
        covis_preds.append(v22.covis_rank(row, covis, popularity, 100))

    targets = sparse_valid["target_iid"].astype(str).tolist()
    buckets = [v22.bucket(x) for x in sparse_valid["item_seq_raw"].tolist()]
    base_score = v22.score_rows([p[:10] for p in base_preds], targets, buckets)

    candidates = []
    for cfg in configs:
        preds = []
        changed = 0
        top1_changed = 0
        changed_by_bucket = {b: 0 for b in ["empty", "len1", "len2_3", "len4p"]}
        count_by_bucket = {b: 0 for b in ["empty", "len1", "len2_3", "len4p"]}
        for base, cv, b in zip(base_preds, covis_preds, buckets):
            count_by_bucket[b] += 1
            if b == "len1":
                pred = locked_fuse(base, cv, cfg.len1_weight, cfg.keep_top_n)
            elif b == "len2_3":
                pred = locked_fuse(base, cv, cfg.len23_weight, cfg.keep_top_n)
            else:
                pred = base[:10]
            preds.append(pred)
            if pred != base[:10]:
                changed += 1
                changed_by_bucket[b] += 1
            if pred[:1] != base[:1]:
                top1_changed += 1
        score = v22.score_rows(preds, targets, buckets)
        candidates.append(
            {
                "config": asdict(cfg),
                "scores": score,
                "delta_vs_base": score["overall"] - base_score["overall"],
                "changed_rate": changed / len(preds) if preds else 0.0,
                "top1_changed_rate": top1_changed / len(preds) if preds else 0.0,
                "bucket_changed_rate": {
                    b: (changed_by_bucket[b] / count_by_bucket[b] if count_by_bucket[b] else 0.0)
                    for b in changed_by_bucket
                },
            }
        )
    candidates.sort(key=lambda x: x["scores"]["overall"], reverse=True)
    return {"seed": seed, "base": base_score, "best": candidates[0], "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--len1-weights", default="0,0.05,0.1,0.2,0.35,0.5,0.8,1.0")
    parser.add_argument("--len23-weights", default="0,0.05,0.1,0.2,0.35,0.5,0.8,1.0")
    parser.add_argument("--keep-top-ns", default="0,1,2,3,4,5")
    parser.add_argument("--out", default="logs/a2_parallel/a2_covis_v22b_grid_20260630.json")
    args = parser.parse_args()

    started = time.time()
    dd = v22.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    configs = make_configs(
        [float(x) for x in args.len1_weights.split(",") if x.strip()],
        [float(x) for x in args.len23_weights.split(",") if x.strip()],
        [int(x) for x in args.keep_top_ns.split(",") if x.strip()],
    )

    results = []
    for seed in seeds:
        print(f"seed={seed} configs={len(configs)}", flush=True)
        result = run_seed(train, test, user, item, seed, configs)
        print(json.dumps({"seed": seed, "best": result["best"]}, ensure_ascii=False), flush=True)
        results.append(result)
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        partial = summarize(results, seeds, configs, started, status="running")
        out_path.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    out = summarize(results, seeds, configs, started, status="complete")
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


def summarize(results: list[dict], seeds: list[int], configs: list[Config], started: float, status: str) -> dict:
    deltas = [r["best"]["delta_vs_base"] for r in results]
    summary = {
        "mode": "validate",
        "status": status,
        "experiment": "v22b_short_history_covis_grid",
        "seeds_done": [r["seed"] for r in results],
        "seeds_requested": seeds,
        "config_count": len(configs),
        "mean_base": float(np.mean([r["base"]["overall"] for r in results])) if results else 0.0,
        "mean_best": float(np.mean([r["best"]["scores"]["overall"] for r in results])) if results else 0.0,
        "mean_delta": float(np.mean(deltas)) if deltas else 0.0,
        "std_delta": float(np.std(deltas)) if deltas else 0.0,
        "wins": int(sum(d > 0 for d in deltas)),
        "best_configs": [r["best"]["config"] for r in results],
        "mean_changed_rate": float(np.mean([r["best"]["changed_rate"] for r in results])) if results else 0.0,
        "mean_top1_changed_rate": float(np.mean([r["best"]["top1_changed_rate"] for r in results])) if results else 0.0,
        "bucket_mean_delta": {},
        "runtime_seconds": round(time.time() - started, 3),
    }
    for b in ["empty", "len1", "len2_3", "len4p"]:
        summary["bucket_mean_delta"][b] = float(
            np.mean([r["best"]["scores"][b] - r["base"][b] for r in results])
        ) if results else 0.0
    fixed_rows = []
    if results:
        by_key: dict[tuple[int, float, float], list[dict]] = {}
        for result in results:
            for cand in result["candidates"]:
                cfg = cand["config"]
                key = (int(cfg["keep_top_n"]), float(cfg["len1_weight"]), float(cfg["len23_weight"]))
                by_key.setdefault(key, []).append(cand)
        for key, cands in by_key.items():
            if len(cands) != len(results):
                continue
            fixed_rows.append(
                {
                    "config": {
                        "keep_top_n": key[0],
                        "len1_weight": key[1],
                        "len23_weight": key[2],
                    },
                    "mean_delta": float(np.mean([c["delta_vs_base"] for c in cands])),
                    "std_delta": float(np.std([c["delta_vs_base"] for c in cands])),
                    "wins": int(sum(c["delta_vs_base"] > 0 for c in cands)),
                    "mean_changed_rate": float(np.mean([c["changed_rate"] for c in cands])),
                    "mean_top1_changed_rate": float(np.mean([c["top1_changed_rate"] for c in cands])),
                    "bucket_mean_delta": {
                        b: float(np.mean([c["scores"][b] - r["base"][b] for c, r in zip(cands, results)]))
                        for b in ["empty", "len1", "len2_3", "len4p"]
                    },
                }
            )
        fixed_rows.sort(key=lambda x: (x["wins"], x["mean_delta"]), reverse=True)
    summary["best_fixed_config"] = fixed_rows[0] if fixed_rows else None
    summary["best_low_churn_fixed_config"] = next(
        (row for row in fixed_rows if row["mean_changed_rate"] <= 0.30 and row["mean_top1_changed_rate"] <= 0.005),
        None,
    )
    return {"summary": summary, "fixed_config_ranking": fixed_rows[:50], "results": results}


if __name__ == "__main__":
    main()
