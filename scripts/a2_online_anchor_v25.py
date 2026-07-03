"""A2 v25 online-anchor validation and ultra-low-churn search.

Validation only. This script starts from the online-confirmed v20 family and
searches tiny short-history co-vis perturbations. The evaluator is calibrated
against known online anchors so the v22b high-churn candidate is not allowed to
rank above the v20/v21 anchor simply because sparse validation likes it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The validation route below does not train or call XGBoost models, but the
# shared recommendation module imports xgboost at module import time. Some
# remote non-interactive Python environments lack xgboost while still supporting
# the rule-ranker functions we need, so provide a fail-fast placeholder.
if "xgboost" not in sys.modules:
    xgb_stub = types.ModuleType("xgboost")

    class _UnavailableXGB:
        def __init__(self, *args, **kwargs):
            raise ImportError("xgboost is unavailable in this Python environment")

    xgb_stub.XGBClassifier = _UnavailableXGB
    sys.modules["xgboost"] = xgb_stub

import a2_covis_multiseed_stability as v22


ROOT = Path(__file__).resolve().parents[1]

ONLINE_ANCHORS = {
    "v15_current": {
        "online": 0.4947,
        "paths": [
            "submission/A2_v15.csv",
            "online_submissions/2026-06-29/submit_02_a1_noleak_gat_a2_v15/A2.csv",
        ],
    },
    "v20_fusion": {
        "online": 0.5003,
        "paths": [
            "submission/A2_v20_fusion.csv",
            "online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A2.csv",
            "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv",
        ],
    },
    "v21_bucket": {
        "online": 0.5003,
        "paths": [
            "submission/A2_v21_bucket_fusion.csv",
            "online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A2.csv",
        ],
    },
    "v22b_low": {
        "online": 0.5002,
        "paths": [
            "submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv",
            "online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn/A2.csv",
        ],
        "offline_delta": 0.0014391182111923805,
    },
    "v22b_high": {
        "online": 0.4994,
        "paths": [
            "submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv",
            "online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high/A2.csv",
        ],
        "offline_delta": 0.0030748764084249647,
    },
}

EXTERNAL_EVIDENCE = [
    {
        "name": "OTTO 3rd-place solution",
        "url": "https://github.com/TheoViel/kaggle_otto_rs",
        "relevance": "candidate extraction plus reranker; item-item/covisitation coefficients used as features",
    },
    {
        "name": "H&M silver medal solution",
        "url": "https://github.com/Wp-Zhang/H-M-Fashion-RecSys",
        "relevance": "multiple recall strategies, rankers, and ensembling for robustness",
    },
    {
        "name": "GRU4Rec",
        "url": "https://arxiv.org/abs/1511.06939",
        "relevance": "sequence recommendation baseline; keep sequence rank lists as sources, not as uncontrolled reranks",
    },
    {
        "name": "Session-kNN evidence",
        "url": "https://arxiv.org/abs/1807.05739",
        "relevance": "simple KNN/co-occurrence methods can be robust for session-based recommendation",
    },
]


@dataclass(frozen=True)
class Config:
    name: str
    buckets: str
    weight: float
    keep_top_n: int
    tail_lock_n: int
    max_changed_rate: float


def read_rank_csv(path: Path) -> dict[str, list[str]]:
    frame = pd.read_csv(path)
    return {
        str(row.uid): [p.strip() for p in str(row.prediction).split(",") if p.strip()]
        for row in frame.itertuples(index=False)
    }


def resolve_anchor_path(meta: dict) -> Path | None:
    paths = meta.get("paths") or [meta.get("path")]
    for rel in paths:
        if not rel:
            continue
        path = ROOT / rel
        if path.exists():
            return path
    return None


def prediction_diff(base: dict[str, list[str]], cand: dict[str, list[str]], test: pd.DataFrame) -> dict:
    stats = {
        b: {"n": 0, "changed": 0, "top1_changed": 0, "top3_changed": 0}
        for b in ["empty", "len1", "len2_3", "len4p"]
    }
    total = {"n": 0, "changed": 0, "top1_changed": 0, "top3_changed": 0}
    for row in test.itertuples(index=False):
        uid = str(row.uid)
        b = v22.bucket(row.item_seq_raw)
        lhs = base.get(uid, [])[:10]
        rhs = cand.get(uid, [])[:10]
        stats[b]["n"] += 1
        total["n"] += 1
        if lhs != rhs:
            stats[b]["changed"] += 1
            total["changed"] += 1
        if lhs[:1] != rhs[:1]:
            stats[b]["top1_changed"] += 1
            total["top1_changed"] += 1
        if lhs[:3] != rhs[:3]:
            stats[b]["top3_changed"] += 1
            total["top3_changed"] += 1
    for block in list(stats.values()) + [total]:
        n = block["n"] or 1
        block["changed_rate"] = block["changed"] / n
        block["top1_changed_rate"] = block["top1_changed"] / n
        block["top3_changed_rate"] = block["top3_changed"] / n
    return {"total": total, "by_bucket": stats}


def build_anchor_calibration(test: pd.DataFrame) -> dict:
    existing = {}
    resolved_paths = {}
    for name, meta in ONLINE_ANCHORS.items():
        path = resolve_anchor_path(meta)
        if path is not None and path.exists():
            existing[name] = read_rank_csv(path)
            resolved_paths[name] = str(path.relative_to(ROOT))
    base_name = "v20_fusion" if "v20_fusion" in existing else "v21_bucket"
    base = existing.get(base_name)
    diffs = {}
    if base:
        for name, preds in existing.items():
            diffs[name] = prediction_diff(base, preds, test)

    ratios = []
    for name in ["v22b_low", "v22b_high"]:
        meta = ONLINE_ANCHORS[name]
        diff = diffs.get(name, {}).get("total", {})
        changed_rate = float(diff.get("changed_rate", 0.0))
        if changed_rate > 0:
            ratios.append(float(meta["offline_delta"]) / changed_rate)
    churn_penalty = max(ratios + [0.006]) + 0.0005

    anchor_scores = {}
    for name, meta in ONLINE_ANCHORS.items():
        diff = diffs.get(name, {}).get("total", {})
        offline_delta = float(meta.get("offline_delta", 0.0))
        changed_rate = float(diff.get("changed_rate", 0.0))
        top3_changed_rate = float(diff.get("top3_changed_rate", 0.0))
        anchor_scores[name] = {
            "online": meta["online"],
            "path": resolved_paths.get(name),
            "available": name in existing,
            "offline_delta": offline_delta,
            "changed_rate_vs_base": changed_rate,
            "top3_changed_rate_vs_base": top3_changed_rate,
            "calibrated_delta": offline_delta - churn_penalty * changed_rate - 0.01 * top3_changed_rate,
        }

    online_order = sorted(anchor_scores, key=lambda k: anchor_scores[k]["online"], reverse=True)
    calibrated_order = sorted(anchor_scores, key=lambda k: anchor_scores[k]["calibrated_delta"], reverse=True)
    return {
        "base_anchor": base_name,
        "churn_penalty": churn_penalty,
        "anchors": anchor_scores,
        "online_order": online_order,
        "calibrated_order": calibrated_order,
        "passes_minimum_order": (
            anchor_scores.get("v22b_high", {}).get("calibrated_delta", 1.0)
            < anchor_scores.get("v22b_low", {}).get("calibrated_delta", 1.0)
            < anchor_scores.get(base_name, {}).get("calibrated_delta", 0.0) + 1e-12
        ),
    }


def locked_fuse(base: list[str], covis_items: list[str], weight: float, keep_top_n: int, top_k: int = 10) -> list[str]:
    locked = [str(x) for x in base[:keep_top_n]]
    scores: Counter[str] = Counter()
    for rank, iid in enumerate(base, start=1):
        iid = str(iid)
        if iid not in locked:
            scores[iid] += 1.0 / math.log2(rank + 1)
    for rank, iid in enumerate(covis_items, start=1):
        iid = str(iid)
        if iid not in locked:
            scores[iid] += weight / math.log2(rank + 1)
    tail = [iid for iid, _ in scores.most_common(top_k)]
    out = list(locked)
    for iid in tail + base:
        iid = str(iid)
        if iid not in out:
            out.append(iid)
        if len(out) >= top_k:
            break
    return out[:top_k]


def covis_strength(base: list[str], covis_items: list[str], keep_top_n: int) -> float:
    locked = set(str(x) for x in base[:keep_top_n])
    base_pos = {str(iid): rank for rank, iid in enumerate(base[:10], start=1)}
    strength = 0.0
    for rank, iid in enumerate(covis_items[:20], start=1):
        iid = str(iid)
        if iid in locked:
            continue
        old_rank = base_pos.get(iid, 12)
        if old_rank >= keep_top_n + 1:
            strength += (1.0 / math.log2(rank + 1)) * (old_rank / 12.0)
    return strength


def make_configs() -> list[Config]:
    configs = [Config("base", "none", 0.0, 10, 10, 0.0)]
    for buckets in ["len2_3", "len1+len2_3"]:
        for keep_top_n in [5, 7, 8]:
            for tail_lock_n in [3, 5, 7]:
                if tail_lock_n > keep_top_n:
                    continue
                for weight in [0.005, 0.01, 0.02, 0.035, 0.05, 0.08]:
                    for cap in [0.03, 0.05, 0.08, 0.10, 0.15]:
                        name = f"{buckets}_k{keep_top_n}_tail{tail_lock_n}_w{weight:g}_cap{cap:g}"
                        configs.append(Config(name, buckets, weight, keep_top_n, tail_lock_n, cap))
    return configs


def applies_to_bucket(config: Config, bucket: str) -> bool:
    if config.buckets == "len2_3":
        return bucket == "len2_3"
    if config.buckets == "len1+len2_3":
        return bucket in {"len1", "len2_3"}
    return False


def apply_config(base_preds: list[list[str]], covis_preds: list[list[str]], buckets: list[str], config: Config) -> list[list[str]]:
    if config.name == "base":
        return [p[:10] for p in base_preds]
    proposals = []
    out = [p[:10] for p in base_preds]
    for idx, (base, cv, bucket) in enumerate(zip(base_preds, covis_preds, buckets)):
        if not applies_to_bucket(config, bucket):
            continue
        pred = locked_fuse(base, cv, config.weight, config.keep_top_n)
        if pred == base[:10]:
            continue
        if pred[: config.tail_lock_n] != base[: config.tail_lock_n]:
            continue
        proposals.append((covis_strength(base, cv, config.keep_top_n), idx, pred))
    limit = int(math.floor(len(base_preds) * config.max_changed_rate))
    proposals.sort(key=lambda item: (-item[0], item[1]))
    for _, idx, pred in proposals[:limit]:
        out[idx] = pred
    return out


def run_seed(train: pd.DataFrame, test: pd.DataFrame, user: pd.DataFrame, item: pd.DataFrame, seed: int, configs: list[Config], churn_penalty: float) -> dict:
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
        preds = apply_config(base_preds, covis_preds, buckets, cfg)
        score = v22.score_rows(preds, targets, buckets)
        changed = sum(pred != base[:10] for pred, base in zip(preds, base_preds))
        top1_changed = sum(pred[:1] != base[:1] for pred, base in zip(preds, base_preds))
        top3_changed = sum(pred[:3] != base[:3] for pred, base in zip(preds, base_preds))
        by_bucket = {}
        for b in ["empty", "len1", "len2_3", "len4p"]:
            idxs = [i for i, bb in enumerate(buckets) if bb == b]
            by_bucket[b] = {
                "n": len(idxs),
                "changed_rate": (
                    sum(preds[i] != base_preds[i][:10] for i in idxs) / len(idxs) if idxs else 0.0
                ),
            }
        changed_rate = changed / len(preds) if preds else 0.0
        top3_changed_rate = top3_changed / len(preds) if preds else 0.0
        delta = score["overall"] - base_score["overall"]
        candidates.append(
            {
                "config": asdict(cfg),
                "scores": score,
                "delta_vs_base": delta,
                "changed_rate": changed_rate,
                "top1_changed_rate": top1_changed / len(preds) if preds else 0.0,
                "top3_changed_rate": top3_changed_rate,
                "bucket_changed_rate": by_bucket,
                "anchor_adjusted_delta": delta - churn_penalty * changed_rate - 0.01 * top3_changed_rate,
            }
        )
    candidates.sort(key=lambda x: (x["anchor_adjusted_delta"], x["delta_vs_base"]), reverse=True)
    return {"seed": seed, "base": base_score, "best": candidates[0], "candidates": candidates}


def summarize(results: list[dict], configs: list[Config], seeds: list[int], anchor: dict, started: float, status: str) -> dict:
    rows = []
    if results:
        by_name = {}
        for result in results:
            for cand in result["candidates"]:
                by_name.setdefault(cand["config"]["name"], []).append((cand, result))
        for name, pairs in by_name.items():
            if len(pairs) != len(results):
                continue
            cands = [p[0] for p in pairs]
            base_results = [p[1] for p in pairs]
            rows.append(
                {
                    "config": cands[0]["config"],
                    "mean_delta": float(np.mean([c["delta_vs_base"] for c in cands])),
                    "std_delta": float(np.std([c["delta_vs_base"] for c in cands])),
                    "wins": int(sum(c["delta_vs_base"] > 0 for c in cands)),
                    "mean_changed_rate": float(np.mean([c["changed_rate"] for c in cands])),
                    "mean_top1_changed_rate": float(np.mean([c["top1_changed_rate"] for c in cands])),
                    "mean_top3_changed_rate": float(np.mean([c["top3_changed_rate"] for c in cands])),
                    "mean_anchor_adjusted_delta": float(np.mean([c["anchor_adjusted_delta"] for c in cands])),
                    "bucket_mean_delta": {
                        b: float(np.mean([c["scores"][b] - r["base"][b] for c, r in pairs]))
                        for b in ["empty", "len1", "len2_3", "len4p"]
                    },
                }
            )
        rows.sort(key=lambda x: (x["mean_anchor_adjusted_delta"], x["mean_delta"]), reverse=True)
    summary = {
        "mode": "validation_only",
        "status": status,
        "experiment": "v25_online_anchor_ultra_low_churn",
        "seeds_requested": seeds,
        "seeds_done": [r["seed"] for r in results],
        "config_count": len(configs),
        "anchor_churn_penalty": anchor["churn_penalty"],
        "anchor_order_pass": anchor["passes_minimum_order"],
        "best_by_anchor_adjusted": rows[0] if rows else None,
        "best_positive_low_churn": next(
            (
                row for row in rows
                if row["wins"] >= 4
                and row["mean_delta"] > 0
                and row["mean_changed_rate"] <= 0.15
                and row["mean_top1_changed_rate"] == 0.0
                and row["mean_top3_changed_rate"] == 0.0
            ),
            None,
        ),
        "runtime_seconds": round(time.time() - started, 3),
    }
    return {
        "summary": summary,
        "online_anchor_calibration": anchor,
        "external_evidence": EXTERNAL_EVIDENCE,
        "fixed_config_ranking": rows[:80],
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="2026,7,19,42,123")
    parser.add_argument("--out", default="logs/a2_parallel/a2_online_anchor_v25_20260701.json")
    args = parser.parse_args()

    started = time.time()
    dd = v22.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    configs = make_configs()
    anchor = build_anchor_calibration(test)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"anchor": anchor, "config_count": len(configs)}, ensure_ascii=False), flush=True)
    results = []
    for seed in seeds:
        print(f"seed={seed} configs={len(configs)}", flush=True)
        result = run_seed(train, test, user, item, seed, configs, anchor["churn_penalty"])
        print(json.dumps({"seed": seed, "best": result["best"]}, ensure_ascii=False), flush=True)
        results.append(result)
        out_path.write_text(
            json.dumps(summarize(results, configs, seeds, anchor, started, "running"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    final = summarize(results, configs, seeds, anchor, started, "complete")
    out_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
