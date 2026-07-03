"""Generate A2 v25 low-churn short-history candidate from the v20 online anchor.

This applies the best config found by a2_online_anchor_v25.py:
- only selected short-history buckets are eligible,
- keep the v20 top N as strong anchors,
- require top K unchanged,
- change at most a configured percentage of all test users,
- rank proposed changes by co-visitation strength.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a2_covis_multiseed_stability as v22  # noqa: E402
import a2_online_anchor_v25 as v25  # noqa: E402


def split_pred(value: object) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="submission/A2_v20_fusion.csv")
    parser.add_argument("--out", default="submission/A2_v25_lowchurn_len23_k8_tail3_w008_cap005.csv")
    parser.add_argument("--log", default="logs/a2_parallel/submit_v25_lowchurn_len23_20260701.json")
    parser.add_argument("--buckets", default="len2_3", choices=["len2_3", "len1+len2_3"])
    parser.add_argument("--weight", type=float, default=0.08)
    parser.add_argument("--keep-top-n", type=int, default=8)
    parser.add_argument("--tail-lock-n", type=int, default=3)
    parser.add_argument("--max-changed-rate", type=float, default=0.05)
    args = parser.parse_args()

    dd = v22.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    base = pd.read_csv(ROOT / args.base)

    popularity = train["target_iid"].astype(str).value_counts().index.tolist()
    seen = set(popularity)
    item = pd.read_csv(dd / "item.csv")
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in seen])
    covis = v22.build_covis(train, set(train["target_iid"].astype(str)))
    test_lookup = {str(row.uid): row for row in test.itertuples(index=False)}

    stats = {
        b: {"n": 0, "changed": 0, "top1_changed": 0, "top3_changed": 0}
        for b in ["empty", "len1", "len2_3", "len4p"]
    }
    rows: list[tuple[str, list[str]]] = []
    proposals: list[tuple[float, int, list[str]]] = []

    for idx, row in enumerate(base.itertuples(index=False)):
        uid = str(row.uid)
        base_items = split_pred(row.prediction)[:10]
        test_row = test_lookup.get(uid)
        bucket = v22.bucket(getattr(test_row, "item_seq_raw", "")) if test_row is not None else "empty"
        stats[bucket]["n"] += 1
        rows.append((uid, base_items))
        applies = bucket == "len2_3" if args.buckets == "len2_3" else bucket in {"len1", "len2_3"}
        if not applies or test_row is None:
            continue
        cv = v22.covis_rank(test_row, covis, popularity, 100)
        pred = v25.locked_fuse(base_items, cv, args.weight, args.keep_top_n)
        if pred == base_items:
            continue
        if pred[: args.tail_lock_n] != base_items[: args.tail_lock_n]:
            continue
        strength = v25.covis_strength(base_items, cv, args.keep_top_n)
        proposals.append((strength, idx, pred))

    limit = int(len(rows) * args.max_changed_rate)
    proposals.sort(key=lambda item: (-item[0], item[1]))
    changed_indices = set()
    for _, idx, pred in proposals[:limit]:
        uid, base_items = rows[idx]
        rows[idx] = (uid, pred[:10])
        changed_indices.add(idx)

    for idx, (_, pred) in enumerate(rows):
        uid = str(base.iloc[idx]["uid"])
        base_items = split_pred(base.iloc[idx]["prediction"])[:10]
        test_row = test_lookup.get(uid)
        bucket = v22.bucket(getattr(test_row, "item_seq_raw", "")) if test_row is not None else "empty"
        if pred != base_items:
            stats[bucket]["changed"] += 1
        if pred[:1] != base_items[:1]:
            stats[bucket]["top1_changed"] += 1
        if pred[:3] != base_items[:3]:
            stats[bucket]["top3_changed"] += 1

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for uid, pred in rows:
            writer.writerow([uid, ",".join(pred[:10])])

    summary = {
        "experiment": "submit_v25_lowchurn_len23",
        "base": args.base,
        "output": args.out,
        "config": {
            "buckets": args.buckets,
            "weight": args.weight,
            "keep_top_n": args.keep_top_n,
            "tail_lock_n": args.tail_lock_n,
            "max_changed_rate": args.max_changed_rate,
        },
        "proposal_count": len(proposals),
        "applied_count": len(changed_indices),
        "total_changed_rate": len(changed_indices) / len(rows) if rows else 0.0,
        "stats": {
            b: {
                **vals,
                "changed_rate": vals["changed"] / vals["n"] if vals["n"] else 0.0,
                "top1_changed_rate": vals["top1_changed"] / vals["n"] if vals["n"] else 0.0,
                "top3_changed_rate": vals["top3_changed"] / vals["n"] if vals["n"] else 0.0,
            }
            for b, vals in stats.items()
        },
    }
    log_path = ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
