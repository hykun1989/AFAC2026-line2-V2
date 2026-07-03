"""A2 strict delta replay against the v20/v21 online anchor.

This is an observability-first experiment. It does not train a new model yet.
It builds a constrained delta surface from online-tested candidates and reports
which history/top-rank change patterns are still permissible.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


ONLINE = {
    "submit04_anchor": ("online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv", 0.5003),
    "submit06_lowchurn": ("online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn/A2.csv", 0.5002),
    "submit07_high": ("online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high/A2.csv", 0.4994),
    "submit09_conservative": ("online_submissions/2026-07-01/submit_09_a1_submit01_a2_v26_conservative/A2.csv", 0.5003),
    "submit10_aggressive": ("online_submissions/2026-07-01/submit_10_a1_submit01_a2_v27_covis_aggressive/A2.csv", 0.5003),
}

PRED_FALLBACK = {
    "online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv": "submission/A2_v20_fusion.csv",
    "online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn/A2.csv": "submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv",
    "online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high/A2.csv": "submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv",
    "online_submissions/2026-07-01/submit_09_a1_submit01_a2_v26_conservative/A2.csv": "submission/A2_v26_v1_conservative_len1_len23_k7_tail3_w008_cap003.csv",
    "online_submissions/2026-07-01/submit_10_a1_submit01_a2_v27_covis_aggressive/A2.csv": "submission/A2_v27_v2_covis_k5_l1_005_l23_012.csv",
}


def resolve_rec_file(name: str) -> Path:
    candidates = [
        ROOT / "data" / "rec_data" / name,
        ROOT / "data" / "A推荐" / name,
        ROOT / "data" / "A鎺ㄨ崘" / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} not found in: {[str(x) for x in candidates]}")


def parse_list(s):
    return [] if not isinstance(s, str) or not s else [x for x in s.split(",") if x]


def hist_bucket(n):
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def load_pred(rel):
    path = ROOT / rel
    if not path.exists() and rel in PRED_FALLBACK:
        path = ROOT / PRED_FALLBACK[rel]
    df = pd.read_csv(path).sort_values("uid").reset_index(drop=True)
    df["items"] = df["prediction"].apply(parse_list)
    return df[["uid", "items"]]


def change_stats(base_items, cand_items):
    return {
        "top1": int(base_items[:1] != cand_items[:1]),
        "top3": int(base_items[:3] != cand_items[:3]),
        "top5": int(base_items[:5] != cand_items[:5]),
        "top10": int(base_items != cand_items),
        "moved": sum(1 for a, b in zip(base_items, cand_items) if a != b),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/a2_parallel/a2_strict_delta_replay_20260702.json")
    args = parser.parse_args()
    started = time.time()
    test = pd.read_csv(resolve_rec_file("test.csv"))
    test["hist_len"] = test["item_seq_dedup"].apply(parse_list).apply(len)
    test["bucket"] = test["hist_len"].apply(hist_bucket)
    base = load_pred(ONLINE["submit04_anchor"][0]).rename(columns={"items": "base_items"})
    rows = []
    pair_rows = []
    for name, (rel, score) in ONLINE.items():
        cand = load_pred(rel).rename(columns={"items": "cand_items"})
        df = base.merge(cand, on="uid").merge(test[["uid", "bucket"]], on="uid", how="left")
        changes = [change_stats(a, b) for a, b in zip(df["base_items"], df["cand_items"])]
        for key in ["top1", "top3", "top5", "top10", "moved"]:
            df[key] = [c[key] for c in changes]
        for bucket, part in [("all", df)] + list(df.groupby("bucket")):
            rows.append(
                {
                    "candidate": name,
                    "online_a2": score,
                    "delta_vs_anchor": score - ONLINE["submit04_anchor"][1],
                    "bucket": bucket,
                    "rows": len(part),
                    "top1_changed": int(part["top1"].sum()),
                    "top3_changed": int(part["top3"].sum()),
                    "top5_changed": int(part["top5"].sum()),
                    "top10_changed": int(part["top10"].sum()),
                    "top1_rate": float(part["top1"].mean()),
                    "top3_rate": float(part["top3"].mean()),
                    "top5_rate": float(part["top5"].mean()),
                    "top10_rate": float(part["top10"].mean()),
                    "avg_moved": float(part["moved"].mean()),
                }
            )
        for _, r in df[df["top10"] == 1].head(2000).iterrows():
            pair_rows.append(
                {
                    "candidate": name,
                    "uid": r["uid"],
                    "bucket": r["bucket"],
                    "base_top3": ",".join(r["base_items"][:3]),
                    "cand_top3": ",".join(r["cand_items"][:3]),
                    "top3_changed": int(r["top3"]),
                    "top10_changed": int(r["top10"]),
                }
            )
    # Hard rules distilled from online-tested anchors.
    rules = [
        "Use submit04/v20-v21 as hard anchor.",
        "Tail-only len2_3 changes at 300-1121 rows tied online; they are neutral, not promotable.",
        "Broad top3 movement in len1/len2_3 dropped online in submit06/07.",
        "Next A2 route must either move a very small top3 subset with stronger evidence, or introduce a new candidate source not equivalent to co-vis tail rewrite.",
    ]
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": rows,
        "sample_changed_pairs": pair_rows,
        "rules": rules,
        "decision": "no_candidate_generated_observability_only",
        "runtime_seconds": round(time.time() - started, 3),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["created_at", "decision", "rules", "runtime_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
