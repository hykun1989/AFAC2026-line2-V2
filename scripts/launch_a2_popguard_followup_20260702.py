"""A2 follow-up with popularity and anchor-retention guards.

The rejected r1 result showed that small len1 top3 changes can hurt when they
replace hot anchor items with much colder embedding-neighbor items. This script
creates four guarded candidates for later online attribution.
"""
from __future__ import annotations

import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "a2_parallel" / "popguard_followup_20260702"


def first_existing(paths: list[str]) -> Path:
    for rel in paths:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError(paths)


def parse_items(s) -> list[str]:
    return [] if not isinstance(s, str) or not s else [x for x in s.split(",") if x]


def hist_bucket(n: int) -> str:
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def load_inputs():
    base = pd.read_csv(first_existing(["submission/A2_v20_fusion.csv"])).sort_values("uid")
    base["anchor_items"] = base["prediction"].apply(parse_items)
    test = pd.read_csv(first_existing(["data/rec_data/test.csv", "data/A推荐/test.csv"]))
    test["hist_items"] = test["item_seq_dedup"].apply(parse_items)
    test["hist_len"] = test["hist_items"].apply(len)
    test["history_bucket"] = test["hist_len"].apply(hist_bucket)
    train = pd.read_csv(first_existing(["data/rec_data/train.csv", "data/A推荐/train.csv"]))
    return base[["uid", "anchor_items"]].merge(test[["uid", "hist_items", "history_bucket"]], on="uid"), train


def build_sources(train: pd.DataFrame):
    pop = Counter(train["target_iid"].astype(str))
    trans = defaultdict(Counter)
    covis = defaultdict(Counter)
    for _, r in train.iterrows():
        hist = parse_items(r.get("item_seq_dedup", ""))
        target = str(r["target_iid"])
        if hist:
            trans[hist[-1]][target] += 3
            for h in hist[-5:]:
                covis[h][target] += 1
        for a, b in zip(hist[-6:], hist[-5:]):
            trans[a][b] += 1
            covis[a][b] += 1
            covis[b][a] += 1
        for h in hist:
            pop[h] += 1
    sim = {}
    sim_path = ROOT / "data" / "rec_data" / "item_embedding_sim.pkl"
    if sim_path.exists():
        try:
            obj = pickle.loads(sim_path.read_bytes())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sim[str(k)] = [str(x) for x, _ in sorted(v.items(), key=lambda kv: kv[1], reverse=True)[:50]]
                    elif isinstance(v, (list, tuple)):
                        sim[str(k)] = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in v[:50]]
        except Exception:
            sim = {}
    return pop, trans, covis, sim


def unique10(items: list[str]) -> list[str]:
    out = []
    for x in items:
        if x not in out:
            out.append(x)
        if len(out) == 10:
            break
    return out


def source_candidates(hist, mode, trans, covis, sim):
    scores = Counter()
    if not hist:
        return scores
    if mode in {"transition", "hybrid", "agree"}:
        scores.update(trans.get(hist[-1], {}))
    if mode in {"covis", "hybrid", "agree"}:
        for h in hist[-3:]:
            scores.update(covis.get(h, {}))
    if mode in {"embedding", "hybrid", "agree"}:
        for h in hist[-2:]:
            for rank, item in enumerate(sim.get(h, [])[:30]):
                scores[item] += max(1, 30 - rank)
    if mode == "agree":
        allowed = set()
        for h in hist[-2:]:
            allowed |= set(sim.get(h, [])[:30])
        scores = Counter({k: v for k, v in scores.items() if k in allowed and covis.get(hist[-1], {}).get(k, 0) + trans.get(hist[-1], {}).get(k, 0) > 0})
    return scores


def build_variant(df, name, mode, buckets, cap, insert_pos, min_pop_ratio, min_new_pop, max_top3):
    rows = []
    top3_changed = 0
    used = 0
    for _, r in df.iterrows():
        anchor = list(r["anchor_items"])
        items = list(anchor)
        changed = False
        if used < cap and r["history_bucket"] in buckets:
            scores = source_candidates(r["hist_items"], mode, TRANS, COVIS, SIM)
            seen = set(anchor) | set(r["hist_items"])
            removed = anchor[min(insert_pos, len(anchor) - 1)] if anchor else None
            removed_pop = POP.get(removed, 0)
            for cand, score in scores.most_common(80):
                if cand in seen:
                    continue
                cand_pop = POP.get(cand, 0)
                if cand_pop < min_new_pop:
                    continue
                if removed_pop and cand_pop < removed_pop * min_pop_ratio:
                    continue
                pos = min(insert_pos, len(items))
                new_items = unique10(items[:pos] + [cand] + items[pos:])
                would_top3 = new_items[:3] != anchor[:3]
                if would_top3 and top3_changed >= max_top3:
                    continue
                items = new_items
                changed = True
                used += 1
                if would_top3:
                    top3_changed += 1
                break
        rows.append({"uid": r["uid"], "prediction": ",".join(items), "changed": changed})
    pred = pd.DataFrame(rows)
    out = OUT / f"{name}.csv"
    pred[["uid", "prediction"]].to_csv(out, index=False)
    return audit(df, pred, name, out)


def audit(base, pred, name, out):
    tmp = base.merge(pred, on="uid")
    tmp["cand_items"] = tmp["prediction"].apply(parse_items)
    for k in [1, 3, 5, 10]:
        tmp[f"top{k}_changed"] = [int(a[:k] != b[:k]) for a, b in zip(tmp["anchor_items"], tmp["cand_items"])]
    bucket_rows = []
    for bucket, part in [("all", tmp)] + list(tmp.groupby("history_bucket")):
        bucket_rows.append(
            {
                "bucket": bucket,
                "rows": int(len(part)),
                "top1_changed": int(part["top1_changed"].sum()),
                "top3_changed": int(part["top3_changed"].sum()),
                "top5_changed": int(part["top5_changed"].sum()),
                "top10_changed": int(part["top10_changed"].sum()),
                "top3_rate": float(part["top3_changed"].mean()),
                "top10_rate": float(part["top10_changed"].mean()),
            }
        )
    all_row = bucket_rows[0]
    return {"name": name, "csv": str(out.relative_to(ROOT)), "bucket_rows": bucket_rows, "gate": "pass" if all_row["top1_changed"] == 0 and all_row["top3_changed"] <= 80 else "hold"}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    base, train = load_inputs()
    base.to_csv(OUT / "a2_popguard_anchor_matrix_20260702.csv", index=False)
    global POP, TRANS, COVIS, SIM
    POP, TRANS, COVIS, SIM = build_sources(train)
    variants = [
        build_variant(base, "a2_pg1_len1_embedding_agree_popguard", "agree", {"len1"}, 80, 2, 0.35, 1500, 40),
        build_variant(base, "a2_pg2_len23_transition_popguard", "transition", {"len2_3"}, 120, 2, 0.45, 2500, 60),
        build_variant(base, "a2_pg3_len1_len23_hybrid_popguard", "hybrid", {"len1", "len2_3"}, 120, 2, 0.60, 4000, 60),
        build_variant(base, "a2_pg4_len23_tail_popguard", "transition", {"len2_3"}, 180, 5, 0.50, 3000, 0),
    ]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor": "A2 v20/v21 0.5003",
        "r1_lesson": "Avoid replacing hot anchor items with cold embedding neighbors.",
        "candidates": variants,
        "rules": [
            "top1 unchanged",
            "top3 churn capped",
            "new candidate must pass popularity ratio and minimum popularity gates",
            "embedding-only top3 insertion is rejected; require agreement or pop guard",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
