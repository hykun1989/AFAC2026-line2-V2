"""Launch A2 gated low-churn candidate-source experiments.

This keeps v20/v21 as the anchor and creates bounded candidates that either
add a new recall source or make a very small top3 change. It is a diagnostic
launcher, not an automatic promotion script.
"""
from __future__ import annotations

import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "a2_parallel" / "gated_ranker_20260702"


def first_existing(paths: list[str]) -> Path:
    for rel in paths:
        path = ROOT / rel
        if path.exists():
            return path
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


def load_anchor() -> pd.DataFrame:
    path = first_existing(
        [
            "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv",
            "submission/A2_v20_fusion.csv",
        ]
    )
    df = pd.read_csv(path).sort_values("uid").reset_index(drop=True)
    df["anchor_items"] = df["prediction"].apply(parse_items)
    return df[["uid", "anchor_items"]]


def load_test() -> pd.DataFrame:
    test = pd.read_csv(first_existing(["data/rec_data/test.csv", "data/A推荐/test.csv", "data/A鎺ㄨ崘/test.csv"]))
    test["hist_items"] = test["item_seq_dedup"].apply(parse_items)
    test["hist_len"] = test["hist_items"].apply(len)
    test["history_bucket"] = test["hist_len"].apply(hist_bucket)
    return test[["uid", "hist_items", "hist_len", "history_bucket"]]


def build_sources():
    train = pd.read_csv(first_existing(["data/rec_data/train.csv", "data/A推荐/train.csv", "data/A鎺ㄨ崘/train.csv"]))
    item = pd.read_csv(first_existing(["data/rec_data/item.csv", "data/A推荐/item.csv", "data/A鎺ㄨ崘/item.csv"]))
    pop = Counter(train["target_iid"].dropna().astype(str))
    for s in train["item_seq_dedup"].fillna(""):
        pop.update(parse_items(s))
    top_pop = [x for x, _ in pop.most_common(200)]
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
    sim = {}
    sim_path = ROOT / "data" / "rec_data" / "item_embedding_sim.pkl"
    if sim_path.exists():
        try:
            obj = pickle.loads(sim_path.read_bytes())
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sim[str(k)] = [str(x) for x, _ in sorted(v.items(), key=lambda kv: kv[1], reverse=True)[:30]]
                    elif isinstance(v, (list, tuple)):
                        sim[str(k)] = [str(x[0] if isinstance(x, (list, tuple)) else x) for x in v[:30]]
        except Exception:
            sim = {}
    item_meta = item.set_index("iid").to_dict("index")
    return pop, top_pop, trans, covis, sim, item_meta


def unique10(items: list[str]) -> list[str]:
    out = []
    for x in items:
        if x not in out:
            out.append(x)
        if len(out) >= 10:
            break
    return out


def choose_new(hist: list[str], anchor: list[str], source: str, pop, top_pop, trans, covis, sim) -> str | None:
    seen = set(anchor) | set(hist)
    cands = Counter()
    if source in {"transition", "hybrid"} and hist:
        cands.update(trans.get(hist[-1], {}))
    if source in {"embedding", "hybrid"} and hist:
        for h in hist[-3:]:
            for i, x in enumerate(sim.get(h, [])[:20]):
                cands[x] += 20 - i
    if source in {"covis", "hybrid"} and hist:
        for h in hist[-3:]:
            cands.update(covis.get(h, {}))
    if source == "popular":
        for i, x in enumerate(top_pop[:100]):
            cands[x] += 100 - i
    for x, _ in cands.most_common(80):
        if x not in seen:
            return x
    return None


def apply_variant(df: pd.DataFrame, name: str, mode: str, buckets: set[str], cap: int, insert_pos: int, max_top3: int):
    rows = []
    changed_top3 = 0
    for _, r in df.iterrows():
        items = list(r["anchor_items"])
        changed = False
        if r["history_bucket"] in buckets and cap > 0:
            new_item = choose_new(r["hist_items"], items, mode, POP, TOP_POP, TRANS, COVIS, SIM)
            if new_item:
                pos = min(insert_pos, len(items))
                would_top3 = pos < 3 and items[:3] != unique10(items[:pos] + [new_item] + items[pos:])[:3]
                if (not would_top3) or changed_top3 < max_top3:
                    items = unique10(items[:pos] + [new_item] + items[pos:])
                    changed = True
                    if would_top3:
                        changed_top3 += 1
                    cap -= 1
        rows.append({"uid": r["uid"], "prediction": ",".join(items), "changed": changed})
    pred = pd.DataFrame(rows)
    out_csv = OUT / f"{name}.csv"
    pred[["uid", "prediction"]].to_csv(out_csv, index=False)
    return audit(df, pred, name, out_csv)


def audit(base: pd.DataFrame, pred: pd.DataFrame, name: str, out_csv: Path) -> dict:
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
    gate = "pass" if all_row["top1_changed"] == 0 and all_row["top3_changed"] <= 100 and all_row["top10_changed"] > 0 else "hold"
    return {"name": name, "csv": str(out_csv.relative_to(ROOT)), "gate": gate, "bucket_rows": bucket_rows}


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    base = load_anchor().merge(load_test(), on="uid", how="left")
    base.to_csv(OUT / "a2_anchor_row_matrix_20260702.csv", index=False)
    variants = [
        apply_variant(base, "a2_r1_embedding_len1_top3cap50", "embedding", {"len1"}, 120, 2, 50),
        apply_variant(base, "a2_r2_transition_len23_top3cap80", "transition", {"len2_3"}, 180, 2, 80),
        apply_variant(base, "a2_r3_empty_popular_tail_only", "popular", {"empty"}, 180, 5, 0),
        apply_variant(base, "a2_r4_hybrid_len1_len23_tiny_top3", "hybrid", {"len1", "len2_3"}, 150, 2, 60),
    ]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor": "v20/v21 A2 0.5003",
        "row_matrix": str((OUT / "a2_anchor_row_matrix_20260702.csv").relative_to(ROOT)),
        "candidates": variants,
        "rules": [
            "top1 must stay unchanged",
            "top3 changes are capped under 1 percent",
            "tail-only changes are diagnostic unless a new source later proves online-positive",
            "do not promote co-vis tail-only variants without top-rank evidence",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    POP, TOP_POP, TRANS, COVIS, SIM, ITEM_META = build_sources()
    main()
