"""Generate A2 v22 candidate: conservative short-history co-vis rerank.

This full-data candidate starts from the online-confirmed v20 fusion output and
only changes users with short non-empty histories (`len1`, `len2_3`).

It applies the multi-seed validated co-vis/session-kNN source with a conservative
weight. Empty and len4p users are left unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def split_seq(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def dedup_in_order(items: list[str]) -> list[str]:
    out = []
    last = None
    for item in items:
        if item != last:
            out.append(item)
        last = item
    return out


def data_dir() -> Path:
    for p in [ROOT / "data" / "rec_data", ROOT / "data" / "A推荐", ROOT / "data" / "A鎺ㄨ崘"]:
        if (p / "train.csv").exists() and (p / "test.csv").exists():
            return p
    return next(p for p in (ROOT / "data").iterdir() if (p / "train.csv").exists())


def bucket(raw: object) -> str:
    n = len(split_seq(raw))
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def normalize_counter(counter: Counter[str], limit: int) -> list[tuple[str, float]]:
    if not counter:
        return []
    max_score = max(counter.values())
    return [(iid, float(score) / max_score) for iid, score in counter.most_common(limit)]


def build_covis(train: pd.DataFrame, limit: int = 160) -> dict:
    item_to_target: dict[str, Counter[str]] = defaultdict(Counter)
    sig_to_target: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for row in train.itertuples(index=False):
        target = str(row.target_iid)
        raw = split_seq(row.item_seq_raw)
        dedup = split_seq(row.item_seq_dedup) or dedup_in_order(raw)
        recent = dedup[-20:] if dedup else raw[-20:]
        for pos, iid in enumerate(reversed(recent), start=1):
            item_to_target[str(iid)][target] += 1.0 / math.sqrt(pos)
        for size, weight in [(2, 2.0), (3, 2.5)]:
            if len(recent) >= size:
                sig_to_target[tuple(str(x) for x in recent[-size:])][target] += weight
    return {
        "item": {iid: normalize_counter(counter, limit) for iid, counter in item_to_target.items()},
        "sig": {"|".join(sig): normalize_counter(counter, limit) for sig, counter in sig_to_target.items()},
    }


def covis_rank(raw_value, covis: dict, popularity: list[str], top_k: int = 100) -> list[str]:
    raw = split_seq(raw_value)
    dedup = dedup_in_order(raw)
    scores: Counter[str] = Counter()
    for size, weight in [(3, 2.0), (2, 1.5)]:
        if len(dedup) >= size:
            key = "|".join(str(x) for x in dedup[-size:])
            for iid, score in covis["sig"].get(key, []):
                scores[iid] += weight * score
    for pos, iid in enumerate(reversed(dedup[-10:]), start=1):
        recency = 1.0 / math.sqrt(pos)
        for target, score in covis["item"].get(str(iid), []):
            scores[target] += recency * score
    ranked = [iid for iid, _ in scores.most_common(top_k)]
    seen = set(ranked)
    ranked.extend([iid for iid in popularity if iid not in seen][: max(0, top_k - len(ranked))])
    return ranked[:top_k]


def fuse(base: list[str], covis_items: list[str], weight: float, top_k: int = 10, keep_top_n: int = 3) -> list[str]:
    locked = [str(x) for x in base[:keep_top_n]]
    scores: Counter[str] = Counter()
    for rank, iid in enumerate(base[keep_top_n:], keep_top_n + 1):
        scores[str(iid)] += 1.0 / math.log2(rank + 1)
    for rank, iid in enumerate(covis_items, 1):
        if str(iid) in locked:
            continue
        scores[str(iid)] += weight / math.log2(rank + 1)
    tail = [iid for iid, _ in scores.most_common(top_k)]
    out = locked[:]
    for iid in tail:
        if iid not in out:
            out.append(iid)
        if len(out) == top_k:
            break
    for iid in base:
        if iid not in out:
            out.append(str(iid))
        if len(out) == top_k:
            break
    return out[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="submission/A2_v20_fusion.csv")
    parser.add_argument("--out", default="submission/A2_v22_covis_short_from_v20.csv")
    parser.add_argument("--weight", type=float, default=0.1)
    parser.add_argument("--keep-top-n", type=int, default=3)
    parser.add_argument("--log", default="logs/a2_parallel/submit_v22_covis_short_20260630.json")
    args = parser.parse_args()

    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    item = pd.read_csv(dd / "item.csv")
    base_path = ROOT / args.base
    if not base_path.exists():
        alt = ROOT / "submission" / "A2_v21_bucket_fusion.csv"
        if alt.exists():
            base_path = alt
    base = pd.read_csv(base_path)
    popularity = [str(iid) for iid, _ in Counter(train["target_iid"].astype(str)).most_common()]
    popularity.extend([str(iid) for iid in item["iid"].astype(str).tolist() if str(iid) not in set(popularity)])
    covis = build_covis(train)

    changed = Counter()
    rows = []
    for test_row, base_row in zip(test.itertuples(index=False), base.itertuples(index=False)):
        assert str(test_row.uid) == str(base_row.uid)
        base_items = split_seq(base_row.prediction)
        b = bucket(test_row.item_seq_raw)
        if b in {"len1", "len2_3"}:
            cv = covis_rank(test_row.item_seq_raw, covis, popularity, 100)
            pred = fuse(base_items, cv, args.weight, 10, args.keep_top_n)
        else:
            pred = base_items[:10]
        if pred != base_items[:10]:
            changed[b] += 1
        rows.append((test_row.uid, pred))

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "prediction"])
        for uid, pred in rows:
            writer.writerow([uid, ",".join(pred)])

    bucket_counts = Counter(bucket(x) for x in test["item_seq_raw"].tolist())
    log = {
        "base": str(base_path),
        "output": str(out_path),
        "weight": args.weight,
        "keep_top_n": args.keep_top_n,
        "bucket_counts": dict(bucket_counts),
        "changed": dict(changed),
        "changed_rate": {b: changed[b] / bucket_counts[b] for b in bucket_counts if bucket_counts[b]},
        "rows": len(rows),
    }
    log_path = ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
