"""Launch A2 deep exploration versions on the remote server.

One parent process runs four A2 explorations sequentially, using the v20/v21
online anchor and v25 calibrated gate as the main promotion filter.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "a2_parallel"
OUT = LOG_DIR / "a2_deep_explore_20260701.json"


def data_dir() -> Path:
    for rel in ["data/rec_data", "data/A推荐"]:
        path = ROOT / rel
        if (path / "train.csv").exists():
            return path
    raise FileNotFoundError("A2 data directory not found")


def seq_len(value: object) -> int:
    text = "" if pd.isna(value) else str(value).strip()
    return 0 if not text else len([p for p in text.split(",") if p.strip()])


def eda() -> dict:
    dd = data_dir()
    train = pd.read_csv(dd / "train.csv")
    test = pd.read_csv(dd / "test.csv")
    user = pd.read_csv(dd / "user.csv")
    item = pd.read_csv(dd / "item.csv")
    lengths = test["item_seq_raw"].map(seq_len)
    buckets = {
        "empty": int((lengths == 0).sum()),
        "len1": int((lengths == 1).sum()),
        "len2_3": int(((lengths >= 2) & (lengths <= 3)).sum()),
        "len4p": int((lengths >= 4).sum()),
    }
    return {
        "train_users": int(len(train)),
        "test_users": int(len(test)),
        "items": int(len(item)),
        "user_feature_cols": int(max(len(user.columns) - 1, 0)),
        "item_feature_cols": int(max(len(item.columns) - 1, 0)),
        "target_item_coverage": float(train["target_iid"].astype(str).nunique() / max(item["iid"].astype(str).nunique(), 1)),
        "test_history_buckets": buckets,
        "short_history_ratio": float((buckets["empty"] + buckets["len1"] + buckets["len2_3"]) / max(len(test), 1)),
        "median_test_history_len": float(lengths.median()),
    }


def write_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(step: dict, state: dict) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    log_path = ROOT / step["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            step["cmd"],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        step["pid"] = proc.pid
        step["status"] = "running"
        step["started_unix"] = int(started)
        write_state(state)
        rc = proc.wait()
    step["returncode"] = rc
    step["status"] = "complete" if rc == 0 else "failed"
    step["runtime_seconds"] = round(time.time() - started, 3)
    write_state(state)
    return step


def main() -> None:
    state = {
        "experiment": "a2_deep_explore_20260701",
        "status": "running",
        "started_unix": int(time.time()),
        "launch_mode": "CPU low-priority; A1/GPU7 untouched",
        "eda": eda(),
        "failed_route_diagnosis": [
            "v20/v21 fusion is the online-confirmed anchor at 0.5003.",
            "v22b low-churn looked positive offline but scored 0.5002 online.",
            "v22b high-churn looked stronger offline but scored 0.4994 online.",
            "Therefore old sparse validation is insufficient; use v25 online-anchor calibration and churn gates.",
        ],
        "external_evidence": [
            {
                "method": "OTTO co-visitation / candidate generation",
                "source": "https://github.com/TheoViel/kaggle_otto_rs",
                "adaptation": "use co-vis/session-KNN only as low-churn candidate source",
            },
            {
                "method": "candidate generation plus GBDT reranker",
                "source": "https://www.leoniemonigatti.com/blog/recommender-system-ml.html",
                "adaptation": "evaluate rerankers under top-rank lock and anchor-adjusted penalty",
            },
            {
                "method": "H&M multi-recall ensemble",
                "source": "https://github.com/Wp-Zhang/H-M-Fashion-RecSys",
                "adaptation": "prefer conservative fusion over single aggressive reranker",
            },
            {
                "method": "ColdRec cold-start recommendation",
                "source": "https://github.com/YuanchenBei/ColdRec",
                "adaptation": "treat empty-history changes as high-risk until segment support is strong",
            },
        ],
        "steps": [
            {
                "name": "v1_online_anchor_v25_broader_seeds",
                "cmd": [
                    sys.executable,
                    "scripts/a2_online_anchor_v25.py",
                    "--seeds",
                    "2026,7,19,42,123,314,2718",
                    "--out",
                    "logs/a2_parallel/a2_deep_v1_online_anchor_v25_20260701.json",
                ],
                "log": "logs/a2_parallel/a2_deep_v1_online_anchor_v25_20260701.log",
            },
            {
                "name": "v2_covis_low_churn_grid",
                "cmd": [
                    sys.executable,
                    "scripts/a2_covis_v22b_grid.py",
                    "--seeds",
                    "2026,7,19,42,123",
                    "--len1-weights",
                    "0,0.02,0.05,0.08",
                    "--len23-weights",
                    "0,0.02,0.05,0.08,0.12",
                    "--keep-top-ns",
                    "5,7,8,9",
                    "--out",
                    "logs/a2_parallel/a2_deep_v2_covis_lowchurn_20260701.json",
                ],
                "log": "logs/a2_parallel/a2_deep_v2_covis_lowchurn_20260701.log",
            },
            {
                "name": "v3_empty_segment_conservative",
                "cmd": [
                    sys.executable,
                    "scripts/a2_empty_segment_conservative_v23b.py",
                    "--seeds",
                    "2026,7,19,42,123",
                    "--student-mode",
                    "frozen",
                    "--min-tune-delta",
                    "0.05",
                    "--out",
                    "logs/a2_parallel/a2_deep_v3_empty_conservative_20260701.json",
                ],
                "log": "logs/a2_parallel/a2_deep_v3_empty_conservative_20260701.log",
            },
            {
                "name": "v4_candidate_pool_reranker_low_churn",
                "cmd": [
                    sys.executable,
                    "scripts/a2_candidate_reranker_v24.py",
                    "--seeds",
                    "2026,7,19",
                    "--apply-buckets",
                    "len2_3",
                    "--model",
                    "sklearn",
                    "--train-rows",
                    "6000",
                    "--max-candidates",
                    "35",
                    "--keep-top-n",
                    "8",
                    "--covis-weight",
                    "0.08",
                    "--out",
                    "logs/a2_parallel/a2_deep_v4_reranker_lowchurn_20260701.json",
                ],
                "log": "logs/a2_parallel/a2_deep_v4_reranker_lowchurn_20260701.log",
            },
        ],
    }
    write_state(state)
    for step in state["steps"]:
        run_step(step, state)
    state["status"] = "complete" if all(s.get("returncode") == 0 for s in state["steps"]) else "failed_or_partial"
    state["runtime_seconds"] = round(time.time() - state["started_unix"], 3)
    write_state(state)


if __name__ == "__main__":
    main()
