"""A2 multi-recall candidate-pool and bucket ranker exploration.

This is a larger route than top10 micro edits. It builds candidate pools from
multiple recall sources, scores candidates with bucket-specific heuristics, and
generates several complete A2 candidates for online attribution.
"""
from __future__ import annotations

import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "a2_parallel" / "candidate_pool_ranker_20260703"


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


def unique_top(items, k=10):
    out = []
    for x in items:
        if x not in out:
            out.append(x)
        if len(out) >= k:
            break
    return out


def load_data():
    train = pd.read_csv(first_existing(["data/rec_data/train.csv", "data/A推荐/train.csv"]))
    test = pd.read_csv(first_existing(["data/rec_data/test.csv", "data/A推荐/test.csv"]))
    item = pd.read_csv(first_existing(["data/rec_data/item.csv", "data/A推荐/item.csv"]))
    base = pd.read_csv(first_existing(["submission/A2_v20_fusion.csv"])).sort_values("uid")
    base["anchor_items"] = base["prediction"].apply(parse_items)
    test["hist_items"] = test["item_seq_dedup"].apply(parse_items)
    test["hist_len"] = test["hist_items"].apply(len)
    test["bucket"] = test["hist_len"].apply(hist_bucket)
    df = test[["uid", "hist_items", "bucket"]].merge(base[["uid", "anchor_items"]], on="uid", how="left")
    return train, test, item, df


def load_existing_preds():
    paths = {
        "v15": "submission/A2_v15.csv",
        "v20": "submission/A2_v20_fusion.csv",
        "v21": "submission/A2_v21_bucket_fusion.csv",
        "v25": "submission/A2_v25_lowchurn_len23_k8_tail3_w008_cap005.csv",
        "v26": "submission/A2_v26_v1_conservative_len1_len23_k7_tail3_w008_cap003.csv",
        "v27": "submission/A2_v27_v2_covis_k5_l1_005_l23_012.csv",
    }
    preds = {}
    for name, rel in paths.items():
        p = ROOT / rel
        if p.exists():
            tmp = pd.read_csv(p)
            preds[name] = dict(zip(tmp["uid"], tmp["prediction"].apply(parse_items)))
    return preds


def build_sources(train, item):
    pop = Counter(train["target_iid"].astype(str))
    raw_pop = Counter()
    transition = defaultdict(Counter)
    covis = defaultdict(Counter)
    user_targets = defaultdict(Counter)
    for _, r in train.iterrows():
        uid = str(r["uid"])
        target = str(r["target_iid"])
        hist = parse_items(r.get("item_seq_dedup", ""))
        user_targets[uid][target] += 1
        if hist:
            transition[hist[-1]][target] += 5
            for h in hist[-5:]:
                covis[h][target] += 1
                raw_pop[h] += 1
        for a, b in zip(hist[-8:], hist[-7:]):
            transition[a][b] += 1
            covis[a][b] += 1
            covis[b][a] += 1
        for h in hist:
            pop[h] += 1
    cat_items = defaultdict(list)
    meta = item.set_index("iid").to_dict("index")
    for iid, row in meta.items():
        cat_items[(row.get("i_cat_01"), row.get("i_cat_02"), row.get("i_cat_03"))].append(iid)
    for key, arr in list(cat_items.items()):
        arr.sort(key=lambda x: pop.get(x, 0), reverse=True)
    sim = {}
    sim_path = ROOT / "data" / "rec_data" / "item_embedding_sim.pkl"
    if sim_path.exists():
        try:
            obj = pickle.loads(sim_path.read_bytes())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sim[str(k)] = [str(x) for x, _ in sorted(v.items(), key=lambda kv: kv[1], reverse=True)[:80]]
                    elif isinstance(v, (list, tuple)):
                        sim[str(k)] = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in v[:80]]
        except Exception:
            sim = {}
    return pop, transition, covis, sim, meta, cat_items


def add_score(scores, source, item, value):
    scores[item] += value
    source[item][source.current] += value


class SourceScores(defaultdict):
    current = "unknown"


def candidate_scores(uid, hist, anchor, preds, mode):
    seen = set(hist)
    scores = Counter()
    source = SourceScores(Counter)
    # Anchor/model consensus is intentionally strong, but not absolute.
    for model, weight in [("v20", 8.0), ("v21", 5.5), ("v15", 3.5), ("v25", 2.0), ("v26", 2.0), ("v27", 1.5)]:
        arr = preds.get(model, {}).get(uid, [])
        source.current = model
        for rank, iid in enumerate(arr[:20]):
            add_score(scores, source, iid, weight / math.log2(rank + 2))
    if hist:
        last = hist[-1]
        source.current = "transition"
        for iid, val in TRANS[last].most_common(80):
            add_score(scores, source, iid, 4.0 * math.log1p(val))
        source.current = "covis"
        for h in hist[-4:]:
            for iid, val in COVIS[h].most_common(60):
                add_score(scores, source, iid, 1.8 * math.log1p(val))
        source.current = "embedding"
        for h in hist[-3:]:
            for rank, iid in enumerate(SIM.get(h, [])[:50]):
                add_score(scores, source, iid, 1.0 / math.log2(rank + 2))
        source.current = "same_cat_pop"
        for h in hist[-3:]:
            row = META.get(h)
            if not row:
                continue
            key = (row.get("i_cat_01"), row.get("i_cat_02"), row.get("i_cat_03"))
            for rank, iid in enumerate(CAT_ITEMS.get(key, [])[:50]):
                add_score(scores, source, iid, 0.8 / math.log2(rank + 2))
    source.current = "global_pop"
    for rank, (iid, cnt) in enumerate(POP.most_common(250)):
        add_score(scores, source, iid, 1.2 / math.log2(rank + 2))
    # Bucket-specific source scaling.
    if mode == "empty":
        for iid in list(scores):
            scores[iid] = 0.65 * scores[iid] + 3.0 * math.log1p(POP.get(iid, 0))
    elif mode == "len1":
        for iid in list(scores):
            scores[iid] += 2.2 * math.log1p(source[iid].get("transition", 0))
            scores[iid] += 1.4 * math.log1p(source[iid].get("embedding", 0))
    elif mode == "len23":
        for iid in list(scores):
            scores[iid] += 2.4 * math.log1p(source[iid].get("transition", 0))
            scores[iid] += 1.5 * math.log1p(source[iid].get("covis", 0))
    elif mode == "hybrid":
        for iid in list(scores):
            consensus = sum(1 for v in source[iid].values() if v > 0)
            scores[iid] += 1.0 * consensus + 0.5 * math.log1p(POP.get(iid, 0))
    for iid in seen:
        scores.pop(iid, None)
    return scores, source


def build_variant(df, preds, name, policy):
    rows = []
    details = []
    for _, r in df.iterrows():
        uid = r["uid"]
        bucket = r["bucket"]
        anchor = list(r["anchor_items"])
        if bucket not in policy["buckets"]:
            rows.append({"uid": uid, "prediction": ",".join(anchor)})
            continue
        mode = policy.get("mode_by_bucket", {}).get(bucket, policy["mode"])
        scores, source = candidate_scores(uid, r["hist_items"], anchor, preds, mode)
        ranked = []
        for iid, score in scores.most_common(300):
            if policy.get("min_pop", 0) and POP.get(iid, 0) < policy["min_pop"]:
                continue
            ranked.append(iid)
            if len(ranked) >= policy.get("pool_take", 30):
                break
        if policy.get("anchor_lock", 0):
            new_items = unique_top(anchor[: policy["anchor_lock"]] + ranked + anchor, 10)
        else:
            new_items = unique_top(ranked + anchor, 10)
        rows.append({"uid": uid, "prediction": ",".join(new_items)})
        if new_items != anchor:
            details.append({"uid": uid, "bucket": bucket, "anchor_top3": anchor[:3], "new_top3": new_items[:3]})
    pred = pd.DataFrame(rows)
    out = OUT / f"{name}.csv"
    pred.to_csv(out, index=False)
    return audit(df, pred, name, out, details[:200])


def audit(base, pred, name, out, samples):
    tmp = base.merge(pred, on="uid")
    tmp["cand_items"] = tmp["prediction"].apply(parse_items)
    for k in [1, 3, 5, 10]:
        tmp[f"top{k}_changed"] = [int(a[:k] != b[:k]) for a, b in zip(tmp["anchor_items"], tmp["cand_items"])]
    rows = []
    for bucket, part in [("all", tmp)] + list(tmp.groupby("bucket")):
        rows.append(
            {
                "bucket": bucket,
                "rows": int(len(part)),
                "top1_changed": int(part["top1_changed"].sum()),
                "top3_changed": int(part["top3_changed"].sum()),
                "top5_changed": int(part["top5_changed"].sum()),
                "top10_changed": int(part["top10_changed"].sum()),
                "top1_rate": float(part["top1_changed"].mean()),
                "top3_rate": float(part["top3_changed"].mean()),
                "top10_rate": float(part["top10_changed"].mean()),
            }
        )
    all_row = rows[0]
    gate = "pass" if all_row["top1_changed"] <= 250 and all_row["top3_changed"] <= 1800 else "hold"
    return {"name": name, "csv": str(out.relative_to(ROOT)), "gate": gate, "bucket_rows": rows, "samples": samples}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, item, df = load_data()
    preds = load_existing_preds()
    global POP, TRANS, COVIS, SIM, META, CAT_ITEMS
    POP, TRANS, COVIS, SIM, META, CAT_ITEMS = build_sources(train, item)
    policies = [
        ("a2_cp1_empty_pop_cat_ranker", {"buckets": {"empty"}, "mode": "empty", "anchor_lock": 1, "min_pop": 8000, "pool_take": 50}),
        ("a2_cp2_len1_transition_embedding_ranker", {"buckets": {"len1"}, "mode": "len1", "anchor_lock": 1, "min_pop": 1500, "pool_take": 60}),
        ("a2_cp3_len23_multirecall_ranker", {"buckets": {"len2_3"}, "mode": "len23", "anchor_lock": 1, "min_pop": 1000, "pool_take": 80}),
        ("a2_cp4_all_bucket_hybrid_ranker", {"buckets": {"empty", "len1", "len2_3"}, "mode": "hybrid", "mode_by_bucket": {"empty": "empty", "len1": "len1", "len2_3": "len23"}, "anchor_lock": 1, "min_pop": 1200, "pool_take": 80}),
    ]
    candidates = [build_variant(df, preds, name, policy) for name, policy in policies]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor": "A2_v20_fusion 0.5003",
        "route": "multi-recall candidate pool + bucket ranker + anchor-aware audit",
        "candidates": candidates,
        "rules": [
            "This intentionally moves beyond v20 top10 micro-edits.",
            "Anchor first item is locked for initial safety.",
            "Use bucket/top-rank movement and online anchors before packaging.",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
