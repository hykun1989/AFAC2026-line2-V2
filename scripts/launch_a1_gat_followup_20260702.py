"""A1 follow-up around the online-positive A1_gat.csv.

No online submission is created here. The goal is to generate four small,
attributable A1 candidates that explain or extend the 21-row A1_gat gain.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "a1_parallel" / "gat_followup_20260702"


def first_existing(paths: list[str]) -> Path:
    for rel in paths:
        p = ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError(paths)


def load_label(paths: list[str], name: str) -> pd.DataFrame:
    return pd.read_csv(first_existing(paths)).sort_values("test_idx").rename(columns={"label": name})


def summarize(df: pd.DataFrame, label_col: str, name: str, csv_path: Path) -> dict:
    ch = df[df[label_col] != df["submit01"]].copy()
    low = ch[
        (ch["degree_bucket"] == "degree_zero")
        | (ch["train_edge_bucket"] == "train_edge_zero")
        | (ch["component_train_bucket"] == "component_train_zero")
    ]
    same05 = int((ch[label_col] == ch["submit05"]).sum()) if len(ch) else 0
    return {
        "name": name,
        "csv": str(csv_path.relative_to(ROOT)),
        "changed": int(len(ch)),
        "low_support_changed": int(len(low)),
        "low_support_rate": float(len(low) / len(ch)) if len(ch) else 0.0,
        "same_submit03": int((ch[label_col] == ch["submit03"]).sum()) if len(ch) else 0,
        "same_submit04": int((ch[label_col] == ch["submit04"]).sum()) if len(ch) else 0,
        "same_submit05": same05,
        "submit05_same_rate": float(same05 / len(ch)) if len(ch) else 0.0,
        "in_degree_high_changed": int((ch["in_degree_bucket"] == "in_degree_high").sum()) if len(ch) else 0,
        "degree_bucket": ch["degree_bucket"].value_counts().to_dict(),
        "train_edge_bucket": ch["train_edge_bucket"].value_counts().to_dict(),
        "component_train_bucket": ch["component_train_bucket"].value_counts().to_dict(),
    }


def write_candidate(df: pd.DataFrame, name: str, label_col: str) -> dict:
    out = OUT / f"{name}.csv"
    df[["test_idx", label_col]].rename(columns={label_col: "label"}).to_csv(out, index=False)
    return summarize(df, label_col, name, out)


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    risk = pd.read_csv(first_existing(["logs/a1_parallel/gated_micro_20260702/a1_row_risk_table_20260702.csv"]))
    submit01 = load_label(
        ["online_submissions/2026-06-29/submit_01_best_start/A1.csv", "submission/A1_baseline.csv"],
        "submit01",
    )
    gat = load_label(["submission/A1_gat.csv", "submission/A1.csv"], "gat")
    submit03 = load_label(
        ["online_submissions/2026-06-29/submit_03_a1_reweighted_a2_v20_fusion/A1.csv", "submission/A1_reweighted_xgb_lgb_lp_alpha098.csv"],
        "submit03",
    )
    submit04 = load_label(
        ["online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A1.csv", "submission/A1_noleak_gat_cv180_alpha098.csv"],
        "submit04",
    )
    submit05 = load_label(
        ["online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/A1.csv", "submission/A1_lp_heavy_coregate_a090_x004_l002_lp094.csv"],
        "submit05",
    )
    df = submit01.merge(gat).merge(submit03).merge(submit04).merge(submit05).merge(risk, on="test_idx", how="left")
    gat_changed = df["gat"] != df["submit01"]
    low_support = (
        (df["degree_bucket"] == "degree_zero")
        | (df["train_edge_bucket"] == "train_edge_zero")
        | (df["component_train_bucket"] == "component_train_zero")
    )
    out_rows = []

    c = df.copy()
    c["a1_gat_low_support_only"] = c["submit01"]
    c.loc[gat_changed & low_support, "a1_gat_low_support_only"] = c.loc[gat_changed & low_support, "gat"]
    out_rows.append(write_candidate(c, "a1_gat_low_support_only_11rows", "a1_gat_low_support_only"))

    c = df.copy()
    c["a1_gat_high_support_only"] = c["submit01"]
    c.loc[gat_changed & ~low_support, "a1_gat_high_support_only"] = c.loc[gat_changed & ~low_support, "gat"]
    out_rows.append(write_candidate(c, "a1_gat_high_support_only_10rows", "a1_gat_high_support_only"))

    c = df.copy()
    c["a1_gat_no_submit05_overlap"] = c["submit01"]
    mask = gat_changed & (c["gat"] != c["submit05"])
    c.loc[mask, "a1_gat_no_submit05_overlap"] = c.loc[mask, "gat"]
    out_rows.append(write_candidate(c, "a1_gat_no_submit05_overlap", "a1_gat_no_submit05_overlap"))

    c = df.copy()
    c["a1_gat_plus_sub04_micro"] = c["gat"]
    extra = c[
        (~gat_changed)
        & (c["submit04"] != c["submit01"])
        & (c["submit04"] != c["submit05"])
        & (c["component_train_bucket"] == "component_train_high")
    ].copy()
    extra["score"] = (
        (extra["in_degree_bucket"] == "in_degree_high").astype(int) * 3
        + (extra["degree_bucket"] == "degree_high").astype(int) * 2
        + (extra["train_edge_bucket"] == "train_edge_high").astype(int) * 2
        + extra["neighbor_train_edges"].fillna(0)
    )
    extra = extra.sort_values("score", ascending=False).head(10)
    c.loc[c["test_idx"].isin(extra["test_idx"]), "a1_gat_plus_sub04_micro"] = c.loc[
        c["test_idx"].isin(extra["test_idx"]), "submit04"
    ]
    out_rows.append(write_candidate(c, "a1_gat_plus_sub04_micro", "a1_gat_plus_sub04_micro"))

    changed_rows = df[gat_changed].copy()
    changed_rows.to_csv(OUT / "a1_gat_21row_attribution.csv", index=False)
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "anchor": "A1_gat.csv online A1 0.7630 candidate",
        "baseline_submit01": "online A1 0.7612",
        "attribution_table": str((OUT / "a1_gat_21row_attribution.csv").relative_to(ROOT)),
        "candidates": out_rows,
        "rules": [
            "These are follow-up candidates, not baselines.",
            "Use online tests to isolate whether A1_gat gain comes from low-support or high-support rows.",
            "Do not combine with A2 experimental candidates in first online test.",
        ],
        "runtime_seconds": round(time.time() - started, 3),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
