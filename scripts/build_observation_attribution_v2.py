"""Build cross-project AFAC observation and attribution v2.

This extends the v1 report with the older `line2` project:

- online-tested submissions from the current V2 project;
- legacy submission candidates and their change profiles;
- legacy A2 online-failure audit and anchor-delta gate;
- script/report inventory so the agent can reason from prior assets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_observation_attribution import (  # noqa: E402
    SUBMISSION_META,
    a1_attribution,
    a2_attribution,
    anchor_matrix,
    build_a1_features,
    build_a2_features,
    discover_submissions,
    load_a2,
    md5,
    parse_list,
    row_rank_changes,
)


OLD_ONLINE_META = {
    "submission_tf_sequence": {
        "online_a2": 0.4943,
        "status": "old_anchor",
        "route": "tf sequence fusion",
    },
    "submission_tf_bucket_fusion_conservative_20260619": {
        "online_a2": 0.4930,
        "status": "demoted",
        "route": "broad bucket fusion",
    },
    "submission_meta_consensus_empty_gate_changed_20260619": {
        "online_a2": 0.4940,
        "status": "demoted",
        "route": "meta consensus empty gate",
    },
    "submission_transductive_profile_empty_testr2w12_20260620": {
        "online_a2": 0.4935,
        "status": "demoted",
        "route": "transductive profile empty",
    },
    "submission_anchor_short_xgb_v3_push_20260620": {
        "online_a2": 0.4944,
        "status": "old_online_best",
        "route": "short-history XGB delta",
    },
}


def classify_family(text: str) -> str:
    t = text.lower()
    rules = [
        ("a1_graph", ["a1", "classification", "gat", "label_propagation", "lp", "gcn", "node"]),
        ("a2_empty", ["empty", "cold", "profile", "asrep", "prototype"]),
        ("a2_short", ["short", "len23", "len2", "len1", "xgb", "pairwise", "target_vocab"]),
        ("a2_sequence", ["gru", "tf", "transformer", "sequence", "sas", "reppad", "tifu"]),
        ("a2_ranker", ["ranker", "lambdarank", "catboost", "rerank", "listwise", "yeti"]),
        ("a2_fusion", ["fusion", "ensemble", "consensus", "stack", "gate"]),
    ]
    hits = []
    for family, keys in rules:
        if any(k in t for k in keys):
            hits.append(family)
    return "|".join(hits) if hits else "unknown"


def read_json_safe(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        try:
            return json.loads(path.read_text(encoding="gbk"))
        except Exception:
            return None


def flatten_numbers(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_numbers(v, key))
    elif isinstance(obj, list):
        nums = [x for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if nums:
            out[f"{prefix}.mean"] = float(np.mean(nums))
            out[f"{prefix}.max"] = float(np.max(nums))
            out[f"{prefix}.min"] = float(np.min(nums))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def best_metric_from_json(obj):
    if obj is None:
        return {}
    flat = flatten_numbers(obj)
    preferred = [
        "online_like_score",
        "mean_delta",
        "mean_raw_gain",
        "local_raw",
        "local_test_weighted",
        "best_score",
        "score",
        "ndcg",
        "ndcg_at_10",
    ]
    found = {}
    for key, val in flat.items():
        lk = key.lower()
        if any(p in lk for p in preferred):
            found[key] = val
    top = sorted(found.items(), key=lambda x: abs(x[1]), reverse=True)[:12]
    return {k: v for k, v in top}


def discover_legacy_submission_dirs(old_root: Path):
    rows = []
    for d in sorted(old_root.glob("submission*")):
        if not d.is_dir():
            continue
        a1 = d / "A1.csv"
        a2 = d / "A2.csv"
        if not a1.exists() and not a2.exists():
            continue
        manifest = read_json_safe(d / "manifest.json") if (d / "manifest.json").exists() else None
        route = ""
        parent = ""
        if isinstance(manifest, dict):
            route = str(manifest.get("route") or manifest.get("version") or manifest.get("recommendation", {}).get("best_config", {}).get("predictor") or "")
            parent = str(manifest.get("parent") or manifest.get("base_dir") or "")
        meta = OLD_ONLINE_META.get(d.name, {})
        rows.append(
            {
                "project": "line2",
                "name": d.name,
                "path": str(d),
                "has_a1": a1.exists(),
                "has_a2": a2.exists(),
                "a1_md5": md5(a1) if a1.exists() else "",
                "a2_md5": md5(a2) if a2.exists() else "",
                "route": route or meta.get("route", ""),
                "parent": parent,
                "online_a2": meta.get("online_a2"),
                "online_status": meta.get("status"),
                "family": classify_family(" ".join([d.name, route, parent])),
                "manifest_json": str(d / "manifest.json") if (d / "manifest.json").exists() else "",
            }
        )
    return pd.DataFrame(rows)


def legacy_a2_attribution(old_root: Path, current_anchor_a2: Path, a2_feat: pd.DataFrame):
    dirs = discover_legacy_submission_dirs(old_root)
    rows = []
    old_anchor = old_root / "submission_tf_sequence" / "A2.csv"
    anchors = []
    if old_anchor.exists():
        anchors.append(("old_tf_sequence", old_anchor))
    anchors.append(("current_v20_anchor", current_anchor_a2))
    for anchor_name, anchor_path in anchors:
        anchor_df = load_a2(anchor_path)[["uid", "items"]].rename(columns={"items": "anchor_items"})
        for _, r in dirs[dirs["has_a2"]].iterrows():
            path = Path(r["path"]) / "A2.csv"
            cur = load_a2(path)[["uid", "items"]]
            df = anchor_df.merge(cur, on="uid").merge(a2_feat, on="uid", how="left")
            changes = [row_rank_changes(a, b) for a, b in zip(df["anchor_items"], df["items"])]
            df["top1_changed"] = [x[0] for x in changes]
            df["top3_changed"] = [x[1] for x in changes]
            df["top10_changed"] = [x[2] for x in changes]
            df["moved_positions"] = [x[3] for x in changes]
            base = {
                "project": "line2",
                "anchor": anchor_name,
                "submission": r["name"],
                "family": r["family"],
                "route": r["route"],
                "online_a2": r["online_a2"],
                "online_status": r["online_status"],
            }
            for bucket, part in [("all", df)] + list(df.groupby("history_bucket")):
                rows.append(
                    {
                        **base,
                        "bucket": bucket,
                        "rows": len(part),
                        "top1_changed_rows": int(part["top1_changed"].sum()),
                        "top3_changed_rows": int(part["top3_changed"].sum()),
                        "top10_changed_rows": int(part["top10_changed"].sum()),
                        "top1_changed_rate": float(part["top1_changed"].mean()),
                        "top3_changed_rate": float(part["top3_changed"].mean()),
                        "top10_changed_rate": float(part["top10_changed"].mean()),
                        "avg_moved_positions": float(part["moved_positions"].mean()),
                    }
                )
    return dirs, pd.DataFrame(rows)


def inventory_reports_and_scripts(old_root: Path, current_root: Path):
    rows = []
    for project, root in [("line2", old_root), ("line2-v2", current_root)]:
        for sub in ["reports", "logs", "scripts", "data"]:
            base = root / sub
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in {".json", ".md", ".py", ".txt"}:
                    continue
                rel = path.relative_to(root)
                text = str(rel)
                family = classify_family(text)
                row = {
                    "project": project,
                    "kind": sub,
                    "path": str(path),
                    "relative_path": str(rel),
                    "suffix": path.suffix.lower(),
                    "size": path.stat().st_size,
                    "family": family,
                }
                if path.suffix.lower() == ".json":
                    obj = read_json_safe(path)
                    metrics = best_metric_from_json(obj)
                    for i, (k, v) in enumerate(metrics.items()):
                        if i >= 8:
                            break
                        row[f"metric_{i}_name"] = k
                        row[f"metric_{i}_value"] = v
                rows.append(row)
    return pd.DataFrame(rows)


def parse_old_registry(old_root: Path):
    path = old_root / "SUBMISSION_REGISTRY.md"
    if not path.exists():
        return pd.DataFrame()
    text = path.read_text(encoding="utf-8", errors="ignore")
    rows = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("| `") and "Directory" not in line:
            parts = [p.strip().strip("`") for p in line.strip("|").split("|")]
            if len(parts) >= 8:
                rows.append(
                    {
                        "version": parts[0],
                        "directory": parts[1],
                        "parent": parts[2],
                        "online_a2": parts[3],
                        "local_evidence": parts[4],
                        "changed_vs_parent": parts[5],
                        "status": parts[6],
                        "fusion_use": parts[7],
                    }
                )
    return pd.DataFrame(rows)


def make_v2_summary(out_dir: Path, legacy_dirs, legacy_attr, asset_inventory, registry):
    lines = [
        "# AFAC Observation Attribution V2",
        "",
        "Scope: current `line2 - V2` plus legacy `line2` project.",
        "",
        "## What V2 Adds",
        "",
        "- Pulls old `SUBMISSION_REGISTRY.md`, legacy submission directories, reports, scripts, and JSON metrics into one matrix.",
        "- Compares legacy A2 packages both to the old `submission_tf_sequence` anchor and to the current v20/v21 anchor.",
        "- Keeps online-tested results separate from offline-only assets.",
        "",
        "## Cross-Project A2 Lessons",
        "",
        "- Legacy line2 already found a calibrated A2 anchor-delta gate: broad empty/profile rewrites and broad bucket fusion failed online.",
        "- The old best online A2 only moved from 0.4943 to 0.4944 via short-history XGB, a +0.0001 improvement.",
        "- V2 moved the A2 anchor to 0.5003 via v20/v21 fusion, but later co-vis/tail rewrites only tied or dropped.",
        "- Therefore the repeated pattern across both projects is: local offline gains overestimate online transfer, especially for broad empty and tail rewrites.",
        "",
        "## Asset Counts",
        "",
        f"- Legacy submission dirs with A2: {int(legacy_dirs['has_a2'].sum())}.",
        f"- Inventory files indexed: {len(asset_inventory)}.",
        f"- Registry rows parsed: {len(registry)}.",
        "",
        "## Required Agent Behavior",
        "",
        "- Before proposing a new A2 experiment, the agent must first cite whether a similar legacy route exists in `legacy_submission_inventory.csv` or `asset_inventory.csv`.",
        "- If similar route exists and failed online, the proposal must explain the changed bucket shape difference.",
        "- Offline-only legacy candidates are reusable as fusion assets, not as direct submission baselines.",
        "",
    ]
    (out_dir / "OBSERVATION_ATTRIBUTION_V2_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-root", default=r"D:\我的比赛和项目\AFAC2026\line2")
    parser.add_argument("--out-dir", default="reports/observation_attribution_v2")
    args = parser.parse_args()
    old_root = Path(args.old_root)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse v1 current online tables.
    subs = discover_submissions(ROOT)
    by_name = {s.name: s for s in subs}
    a1_anchor = by_name["submit_01_best_start"]
    a2_anchor = by_name["submit_04_a1_gat_cv180_a2_v20_fusion"]
    a1_feat = build_a1_features(ROOT)
    a2_feat, item_feat = build_a2_features(ROOT)
    current_matrix = anchor_matrix(subs, a1_anchor, a2_anchor)
    current_a1_graph, current_a1_class = a1_attribution(subs, a1_feat, a1_anchor)
    current_a2_hist, current_a2_heat = a2_attribution(subs, a2_feat, item_feat, a2_anchor)

    legacy_dirs, legacy_a2 = legacy_a2_attribution(old_root, a2_anchor.a2_path, a2_feat)
    asset_inventory = inventory_reports_and_scripts(old_root, ROOT)
    registry = parse_old_registry(old_root)

    outputs = {
        "current_online_anchor_matrix.csv": current_matrix,
        "current_a1_graph_bucket_attribution.csv": current_a1_graph,
        "current_a2_history_bucket_attribution.csv": current_a2_hist,
        "legacy_submission_inventory.csv": legacy_dirs,
        "legacy_a2_cross_anchor_attribution.csv": legacy_a2,
        "legacy_registry_parsed.csv": registry,
        "asset_inventory.csv": asset_inventory,
    }
    for name, df in outputs.items():
        df.to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_dir / "observation_attribution_v2.xlsx") as writer:
        for name, df in outputs.items():
            df.to_excel(writer, sheet_name=name.replace(".csv", "")[:31], index=False)
    make_v2_summary(out_dir, legacy_dirs, legacy_a2, asset_inventory, registry)
    payload = {
        "out_dir": str(out_dir),
        "old_root": str(old_root),
        "legacy_submissions": int(len(legacy_dirs)),
        "legacy_a2_attribution_rows": int(len(legacy_a2)),
        "asset_inventory_rows": int(len(asset_inventory)),
        "files": list(outputs) + ["observation_attribution_v2.xlsx", "OBSERVATION_ATTRIBUTION_V2_REPORT.md"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
