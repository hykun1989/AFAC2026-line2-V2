"""Build AFAC online-submission observability and attribution reports.

The report is intentionally descriptive. It does not try to infer hidden
leaderboard labels; it maps each online-tested submission to the rows, graph
buckets, history buckets, and rank positions it actually changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]


SUBMISSION_META = {
    "submit_01_best_start": {
        "version": "submit01",
        "date": "2026-06-29",
        "a1_score": 0.7612,
        "a2_score": 0.4947,
        "a1_route": "submit01 XGB+LGB+LP",
        "a2_route": "v15 production/current",
        "note": "A1 online anchor; A2 old v15 reference.",
    },
    "submit_02_a1_noleak_gat_a2_v15": {
        "version": "submit02",
        "date": "2026-06-29",
        "a1_score": None,
        "a2_score": None,
        "a1_route": "no-leak GAT + XGB/LGB/LP",
        "a2_route": "v15 production/current",
        "note": "No explicit split score found in current records.",
    },
    "submit_03_a1_reweighted_a2_v20_fusion": {
        "version": "submit03",
        "date": "2026-06-29",
        "a1_score": 0.7532,
        "a2_score": 0.5003,
        "a1_route": "no-GAT reweighted XGB/LGB/LP",
        "a2_route": "v20 fusion",
        "note": "A1 rejected online; A2 treated as v20/v21 anchor family.",
    },
    "submit_04_a1_gat_cv180_a2_v20_fusion": {
        "version": "submit04",
        "date": "2026-06-29",
        "a1_score": 0.7554,
        "a2_score": 0.5003,
        "a1_route": "no-leak GAT cv180 + XGB/LGB/LP",
        "a2_route": "v20 fusion",
        "note": "A2 anchor file for attribution.",
    },
    "submit_05_a1_lpheavy_coregate_a2_v21_bucket": {
        "version": "submit05",
        "date": "2026-06-30",
        "a1_score": 0.7430,
        "a2_score": 0.5003,
        "a1_route": "LP-heavy core-gate",
        "a2_route": "v21 bucket fusion",
        "note": "A1 failed; A2 tied anchor.",
    },
    "submit_06_a1_submit01_a2_v22b_lowchurn": {
        "version": "submit06",
        "date": "2026-06-30",
        "a1_score": 0.7612,
        "a2_score": 0.5002,
        "a1_route": "submit01 anchor",
        "a2_route": "v22b low-churn co-vis",
        "note": "A2 slight drop.",
    },
    "submit_07_a1_submit01_a2_v22b_high": {
        "version": "submit07",
        "date": "2026-06-30",
        "a1_score": 0.7612,
        "a2_score": 0.4994,
        "a1_route": "submit01 anchor",
        "a2_route": "v22b high-churn co-vis",
        "note": "A2 larger drop.",
    },
    "submit_08_a1_submit01_a2_v25_lowchurn": {
        "version": "submit08",
        "date": "2026-07-01",
        "a1_score": 0.7612,
        "a2_score": None,
        "a1_route": "submit01 anchor",
        "a2_route": "v25 low-churn len2_3",
        "note": "Online split score not found in current records.",
    },
    "submit_09_a1_submit01_a2_v26_conservative": {
        "version": "submit09",
        "date": "2026-07-01",
        "a1_score": 0.7612,
        "a2_score": 0.5003,
        "a1_route": "submit01 anchor",
        "a2_route": "v26 conservative v25-derived",
        "note": "A2 tied anchor.",
    },
    "submit_10_a1_submit01_a2_v27_covis_aggressive": {
        "version": "submit10",
        "date": "2026-07-01",
        "a1_score": 0.7612,
        "a2_score": 0.5003,
        "a1_route": "submit01 anchor",
        "a2_route": "v27 aggressive co-vis",
        "note": "A2 tied anchor despite 11% row churn.",
    },
}


@dataclass
class Submission:
    name: str
    path: Path
    a1_path: Path
    a2_path: Path
    meta: dict


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)
    if "adj_data" in data:
        adj = sparse.csr_matrix((data["adj_data"], data["adj_indices"], data["adj_indptr"]), shape=data["adj_shape"])
    elif "adj" in data:
        adj = data["adj"].item() if data["adj"].dtype == object else data["adj"]
    else:
        raise KeyError(f"Cannot find adjacency in {path}")
    if "attr_data" in data:
        attr = sparse.csr_matrix((data["attr_data"], data["attr_indices"], data["attr_indptr"]), shape=data["attr_shape"])
    elif "attr" in data:
        attr = data["attr"].item() if data["attr"].dtype == object else data["attr"]
    else:
        attr = None
    labels = data["labels"] if "labels" in data else data["y"]
    train_idx = data["train_idx"]
    test_idx = data["test_idx"]
    return adj.tocsr(), attr, labels, train_idx.astype(int), test_idx.astype(int)


def discover_submissions(root: Path) -> list[Submission]:
    rows = []
    for a1 in sorted((root / "online_submissions").glob("*/*/A1.csv")):
        d = a1.parent
        a2 = d / "A2.csv"
        if not a2.exists():
            continue
        name = d.name
        rows.append(Submission(name=name, path=d, a1_path=a1, a2_path=a2, meta=SUBMISSION_META.get(name, {})))
    return rows


def bucketize_quantile(values: np.ndarray, prefix: str) -> np.ndarray:
    values = np.asarray(values)
    out = np.full(values.shape, f"{prefix}_mid", dtype=object)
    out[values == 0] = f"{prefix}_zero"
    nz = values[values > 0]
    if nz.size:
        q25, q75 = np.quantile(nz, [0.25, 0.75])
        out[(values > 0) & (values <= q25)] = f"{prefix}_low"
        out[values >= q75] = f"{prefix}_high"
    return out


def build_a1_features(root: Path):
    adj, _, labels, train_idx, test_idx = load_npz(root / "data" / "A分类" / "A1.npz")
    graph = (adj + adj.T).astype(np.float32).tocsr()
    graph.data = np.ones_like(graph.data)
    graph.eliminate_zeros()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1.0
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    train_edges = np.asarray(graph @ train_mask).ravel()
    test_edges = np.asarray(graph @ test_mask).ravel()
    _, comp = sparse.csgraph.connected_components(graph, directed=False, return_labels=True)
    comp_size = np.bincount(comp)
    comp_train = np.bincount(comp[train_idx], minlength=len(comp_size))
    base = pd.DataFrame({"test_idx": test_idx.astype(int)})
    idx = base["test_idx"].to_numpy()
    base["degree"] = degree[idx]
    base["in_degree"] = in_degree[idx]
    base["train_edge"] = train_edges[idx]
    base["test_edge"] = test_edges[idx]
    base["component"] = comp[idx]
    base["component_size"] = comp_size[comp[idx]]
    base["component_train"] = comp_train[comp[idx]]
    for col in ["degree", "in_degree", "train_edge", "test_edge", "component_size", "component_train"]:
        base[f"{col}_bucket"] = bucketize_quantile(base[col].to_numpy(), col)
    return base


def parse_list(s) -> list[str]:
    if not isinstance(s, str) or not s:
        return []
    return [x for x in s.split(",") if x]


def history_bucket(n: int) -> str:
    if n == 0:
        return "empty"
    if n == 1:
        return "len1"
    if n <= 3:
        return "len2_3"
    return "len4p"


def build_a2_features(root: Path):
    test = pd.read_csv(root / "data" / "A推荐" / "test.csv")
    train = pd.read_csv(root / "data" / "A推荐" / "train.csv")
    item = pd.read_csv(root / "data" / "A推荐" / "item.csv")
    test["hist_items"] = test["item_seq_dedup"].apply(parse_list)
    test["hist_len"] = test["hist_items"].apply(len)
    test["history_bucket"] = test["hist_len"].apply(history_bucket)

    freq = Counter()
    for col in ["target_iid", "item_seq_dedup"]:
        if col == "target_iid":
            freq.update(train[col].dropna().astype(str).tolist())
        else:
            for s in train[col].fillna(""):
                freq.update(parse_list(s))
    item["item_freq"] = item["iid"].map(freq).fillna(0).astype(int)
    nonzero = item.loc[item["item_freq"] > 0, "item_freq"].to_numpy()
    q25, q75 = (np.quantile(nonzero, [0.25, 0.75]) if nonzero.size else (0, 0))

    def heat(v):
        if v <= 0:
            return "cold"
        if v <= q25:
            return "low"
        if v >= q75:
            return "high"
        return "mid"

    item["heat_bucket"] = item["item_freq"].apply(heat)
    return test[["uid", "hist_len", "history_bucket"]], item[["iid", "item_freq", "heat_bucket", "i_cat_01", "i_cat_02", "i_cat_03", "i_bucket_01"]]


def load_a1(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).sort_values("test_idx").reset_index(drop=True)


def load_a2(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).sort_values("uid").reset_index(drop=True)
    df["items"] = df["prediction"].apply(parse_list)
    return df


def add_rate(num, den):
    return float(num / den) if den else 0.0


def a1_attribution(subs: list[Submission], a1_feat: pd.DataFrame, anchor: Submission):
    anchor_df = load_a1(anchor.a1_path).rename(columns={"label": "anchor_label"})
    base = a1_feat.merge(anchor_df, on="test_idx")
    rows = []
    class_rows = []
    for sub in subs:
        cur = load_a1(sub.a1_path).rename(columns={"label": "label"})
        df = base.merge(cur, on="test_idx")
        changed = df["label"] != df["anchor_label"]
        meta = sub.meta
        score = meta.get("a1_score")
        delta = None if score is None else score - SUBMISSION_META[anchor.name]["a1_score"]
        rows.append(
            {
                "submission": meta.get("version", sub.name),
                "name": sub.name,
                "bucket_type": "all",
                "bucket": "all",
                "a1_score": score,
                "a1_delta_vs_submit01": delta,
                "rows": len(df),
                "changed_rows": int(changed.sum()),
                "changed_rate": add_rate(int(changed.sum()), len(df)),
                "a1_route": meta.get("a1_route"),
                "a1_md5": md5(sub.a1_path),
            }
        )
        for bucket_col in [
            "degree_bucket",
            "in_degree_bucket",
            "train_edge_bucket",
            "test_edge_bucket",
            "component_size_bucket",
            "component_train_bucket",
        ]:
            for bucket, part in df.groupby(bucket_col):
                ch = part["label"] != part["anchor_label"]
                rows.append(
                    {
                        "submission": meta.get("version", sub.name),
                        "name": sub.name,
                        "bucket_type": bucket_col,
                        "bucket": bucket,
                        "a1_score": score,
                        "a1_delta_vs_submit01": delta,
                        "rows": len(part),
                        "changed_rows": int(ch.sum()),
                        "changed_rate": add_rate(int(ch.sum()), len(part)),
                        "a1_route": meta.get("a1_route"),
                    }
                )
        for key, part in df.groupby("anchor_label"):
            ch = part["label"] != part["anchor_label"]
            class_rows.append(
                {
                    "submission": meta.get("version", sub.name),
                    "class_bucket": int(key),
                    "a1_score": score,
                    "a1_delta_vs_submit01": delta,
                    "rows": len(part),
                    "changed_rows": int(ch.sum()),
                    "changed_rate": add_rate(int(ch.sum()), len(part)),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(class_rows)


def row_rank_changes(a_items: list[str], b_items: list[str]):
    top1 = int((a_items[:1] != b_items[:1]))
    top3 = int((a_items[:3] != b_items[:3]))
    top10 = int(a_items != b_items)
    moved_positions = sum(1 for x, y in zip(a_items, b_items) if x != y)
    added = [x for x in b_items if x not in a_items]
    removed = [x for x in a_items if x not in b_items]
    return top1, top3, top10, moved_positions, added, removed


def a2_attribution(subs: list[Submission], a2_feat: pd.DataFrame, item_feat: pd.DataFrame, anchor: Submission):
    anchor_df = load_a2(anchor.a2_path)[["uid", "items"]].rename(columns={"items": "anchor_items"})
    item_heat = item_feat.set_index("iid")["heat_bucket"].to_dict()
    rows = []
    heat_rows = []
    for sub in subs:
        cur = load_a2(sub.a2_path)[["uid", "items"]]
        df = anchor_df.merge(cur, on="uid").merge(a2_feat, on="uid", how="left")
        changes = [row_rank_changes(a, b) for a, b in zip(df["anchor_items"], df["items"])]
        df["top1_changed"] = [x[0] for x in changes]
        df["top3_changed"] = [x[1] for x in changes]
        df["top10_changed"] = [x[2] for x in changes]
        df["moved_positions"] = [x[3] for x in changes]
        added_lists = [x[4] for x in changes]
        removed_lists = [x[5] for x in changes]
        meta = sub.meta
        score = meta.get("a2_score")
        delta = None if score is None else score - SUBMISSION_META[anchor.name]["a2_score"]
        rows.append(
            {
                "submission": meta.get("version", sub.name),
                "name": sub.name,
                "bucket_type": "all",
                "bucket": "all",
                "a2_score": score,
                "a2_delta_vs_anchor": delta,
                "rows": len(df),
                "top1_changed_rows": int(df["top1_changed"].sum()),
                "top3_changed_rows": int(df["top3_changed"].sum()),
                "top10_changed_rows": int(df["top10_changed"].sum()),
                "top1_changed_rate": float(df["top1_changed"].mean()),
                "top3_changed_rate": float(df["top3_changed"].mean()),
                "top10_changed_rate": float(df["top10_changed"].mean()),
                "avg_moved_positions": float(df["moved_positions"].mean()),
                "a2_route": meta.get("a2_route"),
                "a2_md5": md5(sub.a2_path),
            }
        )
        for bucket, part in df.groupby("history_bucket"):
            rows.append(
                {
                    "submission": meta.get("version", sub.name),
                    "name": sub.name,
                    "bucket_type": "history_bucket",
                    "bucket": bucket,
                    "a2_score": score,
                    "a2_delta_vs_anchor": delta,
                    "rows": len(part),
                    "top1_changed_rows": int(part["top1_changed"].sum()),
                    "top3_changed_rows": int(part["top3_changed"].sum()),
                    "top10_changed_rows": int(part["top10_changed"].sum()),
                    "top1_changed_rate": float(part["top1_changed"].mean()),
                    "top3_changed_rate": float(part["top3_changed"].mean()),
                    "top10_changed_rate": float(part["top10_changed"].mean()),
                    "avg_moved_positions": float(part["moved_positions"].mean()),
                    "a2_route": meta.get("a2_route"),
                }
            )
        heat_counter_added = Counter()
        heat_counter_removed = Counter()
        for added, removed in zip(added_lists, removed_lists):
            heat_counter_added.update(item_heat.get(x, "unknown") for x in added)
            heat_counter_removed.update(item_heat.get(x, "unknown") for x in removed)
        for heat in sorted(set(heat_counter_added) | set(heat_counter_removed)):
            heat_rows.append(
                {
                    "submission": meta.get("version", sub.name),
                    "a2_score": score,
                    "a2_delta_vs_anchor": delta,
                    "heat_bucket": heat,
                    "added_items": heat_counter_added.get(heat, 0),
                    "removed_items": heat_counter_removed.get(heat, 0),
                    "a2_route": meta.get("a2_route"),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(heat_rows)


def anchor_matrix(subs: list[Submission], a1_anchor: Submission, a2_anchor: Submission):
    rows = []
    for sub in subs:
        meta = sub.meta
        a1_score = meta.get("a1_score")
        a2_score = meta.get("a2_score")
        rows.append(
            {
                "submission": meta.get("version", sub.name),
                "name": sub.name,
                "date": meta.get("date"),
                "a1_score": a1_score,
                "a2_score": a2_score,
                "a1_delta_vs_anchor": None if a1_score is None else a1_score - SUBMISSION_META[a1_anchor.name]["a1_score"],
                "a2_delta_vs_anchor": None if a2_score is None else a2_score - SUBMISSION_META[a2_anchor.name]["a2_score"],
                "a1_route": meta.get("a1_route"),
                "a2_route": meta.get("a2_route"),
                "a1_md5": md5(sub.a1_path),
                "a2_md5": md5(sub.a2_path),
                "note": meta.get("note"),
                "usable_for_agent": bool(a1_score is not None or a2_score is not None),
            }
        )
    return pd.DataFrame(rows)


def write_summary(out_dir: Path, matrix, a1_overall, a1_class, a2_overall, a2_heat):
    a1_all = a1_overall[a1_overall["bucket_type"].fillna("") == "all"].copy()
    a2_all = a2_overall[a2_overall["bucket_type"] == "all"].copy()
    a1_all["changed_rate"] = pd.to_numeric(a1_all["changed_rate"], errors="coerce")
    a2_all["top10_changed_rate"] = pd.to_numeric(a2_all["top10_changed_rate"], errors="coerce")
    a2_all["top3_changed_rate"] = pd.to_numeric(a2_all["top3_changed_rate"], errors="coerce")
    lines = [
        "# AFAC Observation Attribution Report",
        "",
        "This report is generated from online-tested submission CSVs and known user-reported online scores.",
        "",
        "## Current Anchors",
        "",
        "- A1 anchor: submit01, online A1 0.7612.",
        "- A2 anchor: submit04/v20-v21 family, online A2 0.5003.",
        "",
        "## Immediate Findings",
        "",
    ]
    a1_fail = matrix[matrix["a1_delta_vs_anchor"].notna()].sort_values("a1_delta_vs_anchor").head(3)
    a2_fail = matrix[matrix["a2_delta_vs_anchor"].notna()].sort_values("a2_delta_vs_anchor").head(3)
    lines.append("- A1 failed candidates are measurable and should be analyzed by changed graph buckets, not by CV alone.")
    for _, r in a1_fail.iterrows():
        lines.append(f"  - {r['submission']}: A1 delta {r['a1_delta_vs_anchor']:.4f}, route {r['a1_route']}.")
    for _, r in a1_all[a1_all["a1_score"].notna()].sort_values("changed_rate", ascending=False).head(4).iterrows():
        lines.append(
            f"  - {r['submission']} changed {int(r['changed_rows'])}/{int(r['rows'])} A1 rows "
            f"({float(r['changed_rate']):.2%}), online A1 {r['a1_score']}."
        )
    lines.append("- A2 variants mostly tie or drop even when row churn is nonzero; top-rank movement and history buckets are the first diagnostics.")
    for _, r in a2_fail.iterrows():
        lines.append(f"  - {r['submission']}: A2 delta {r['a2_delta_vs_anchor']:.4f}, route {r['a2_route']}.")
    for _, r in a2_all[a2_all["a2_score"].notna()].sort_values("top10_changed_rate", ascending=False).head(5).iterrows():
        lines.append(
            f"  - {r['submission']} changed top10 for {int(r['top10_changed_rows'])}/{int(r['rows'])} users "
            f"({float(r['top10_changed_rate']):.2%}), top3 rate {float(r['top3_changed_rate']):.2%}, "
            f"online A2 {r['a2_score']}."
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- A1: the dangerous pattern is not simply high total churn. The worst A1 submission changes low-support graph regions heavily, especially degree-zero / train-edge-zero / component-train-zero buckets.",
        "- A1: high-support changes are already mostly absorbed by submit01; future candidates must explicitly report low-support exposure before training.",
        "- A2: v20/v21 is the current anchor. v21 changed many top ranks and tied, v22b top3 changes dropped, while v25/v26/v27 tail-only changes tied. This suggests tail-only edits are too weak and broad top3 edits are risky.",
        "- A2: a future useful route must identify a history bucket where top3 movement is justified, not just rewrite len2_3 tail positions.",
        "",
    ]
    lines += [
        "",
        "## Agent Gate",
        "",
        "No new experiment should run unless it declares:",
        "",
        "- affected task: A1 or A2;",
        "- target bucket from this report;",
        "- expected changed rows/rate;",
        "- nearest online-tested positive/negative anchor;",
        "- veto rule preventing repetition of known failed anchors.",
        "",
    ]
    (out_dir / "OBSERVATION_ATTRIBUTION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="reports/observation_attribution")
    args = parser.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    subs = discover_submissions(ROOT)
    by_name = {s.name: s for s in subs}
    a1_anchor = by_name["submit_01_best_start"]
    a2_anchor = by_name["submit_04_a1_gat_cv180_a2_v20_fusion"]
    a1_feat = build_a1_features(ROOT)
    a2_feat, item_feat = build_a2_features(ROOT)
    matrix = anchor_matrix(subs, a1_anchor, a2_anchor)
    a1_overall, a1_class = a1_attribution(subs, a1_feat, a1_anchor)
    a2_overall, a2_heat = a2_attribution(subs, a2_feat, item_feat, a2_anchor)

    files = {
        "online_anchor_matrix.csv": matrix,
        "a1_graph_bucket_attribution.csv": a1_overall,
        "a1_class_bucket_attribution.csv": a1_class,
        "a2_history_bucket_attribution.csv": a2_overall,
        "a2_item_heat_attribution.csv": a2_heat,
    }
    for name, df in files.items():
        df.to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out_dir / "observation_attribution.xlsx") as writer:
            for name, df in files.items():
                sheet = name.replace(".csv", "")[:31]
                df.to_excel(writer, sheet_name=sheet, index=False)
    except Exception as exc:
        (out_dir / "excel_error.txt").write_text(str(exc), encoding="utf-8")
    write_summary(out_dir, matrix, a1_overall, a1_class, a2_overall, a2_heat)
    payload = {
        "out_dir": str(out_dir),
        "submissions": len(subs),
        "files": list(files) + ["observation_attribution.xlsx", "OBSERVATION_ATTRIBUTION_REPORT.md"],
        "a1_anchor": a1_anchor.name,
        "a2_anchor": a2_anchor.name,
    }
    (out_dir / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
