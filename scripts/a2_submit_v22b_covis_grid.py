"""Generate full-data A2 v22b co-visitation candidates.

Starts from an existing A2 base CSV and applies co-visitation reranking only to
short-history users:
- len1 uses --len1-weight
- len2_3 uses --len23-weight
- empty and len4p are unchanged
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

import a2_submit_v22_covis_short as v22_submit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.recommendation import _split_seq  # noqa: E402


def bucket(raw_value) -> str:
    n = len(_split_seq(raw_value))
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def split_pred(value) -> list[str]:
    return [part.strip() for part in str(value).split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="submission/A2_v20_fusion.csv")
    parser.add_argument("--out", default="submission/A2_v22b_covis_grid.csv")
    parser.add_argument("--len1-weight", type=float, default=1.0)
    parser.add_argument("--len23-weight", type=float, default=1.0)
    parser.add_argument("--keep-top-n", type=int, default=1)
    parser.add_argument("--log", default="logs/a2_parallel/submit_v22b_covis_grid_20260630.json")
    args = parser.parse_args()

    dd = v22_submit.data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    base = pd.read_csv(ROOT / args.base)

    popularity = train["target_iid"].astype(str).value_counts().index.tolist()
    covis = v22_submit.build_covis(train)
    test_lookup = {str(row.uid): row for row in test.itertuples(index=False)}

    rows = []
    stats = {
        b: {"n": 0, "changed": 0, "top1_changed": 0}
        for b in ["empty", "len1", "len2_3", "len4p"]
    }
    for row in base.itertuples(index=False):
        uid = str(row.uid)
        base_items = split_pred(row.prediction)[:10]
        test_row = test_lookup.get(uid)
        b = bucket(getattr(test_row, "item_seq_raw", "")) if test_row is not None else "empty"
        stats[b]["n"] += 1
        pred = base_items
        if b in {"len1", "len2_3"} and test_row is not None:
            weight = args.len1_weight if b == "len1" else args.len23_weight
            cv = v22_submit.covis_rank(test_row.item_seq_raw, covis, popularity, 100)
            pred = v22_submit.fuse(base_items, cv, weight, 10, args.keep_top_n)
        if pred != base_items:
            stats[b]["changed"] += 1
        if pred[:1] != base_items[:1]:
            stats[b]["top1_changed"] += 1
        rows.append((row.uid, pred))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for uid, pred in rows:
            writer.writerow([uid, ",".join(pred[:10])])

    summary = {
        "base": args.base,
        "output": args.out,
        "len1_weight": args.len1_weight,
        "len23_weight": args.len23_weight,
        "keep_top_n": args.keep_top_n,
        "stats": {
            b: {
                **vals,
                "changed_rate": vals["changed"] / vals["n"] if vals["n"] else 0.0,
                "top1_changed_rate": vals["top1_changed"] / vals["n"] if vals["n"] else 0.0,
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
