"""Launch A1 deep exploration versions on the remote server.

One parent process runs four A1 explorations sequentially on GPU7 and records:
EDA, failed-route diagnosis, external evidence, child commands, and statuses.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "a1_parallel"
OUT = LOG_DIR / "a1_deep_explore_20260701.json"


def resolve_a1_path() -> Path:
    for rel in ["data/cls/A1.npz", "data/A分类/A1.npz"]:
        path = ROOT / rel
        if path.exists():
            return path
    raise FileNotFoundError("A1.npz not found")


def eda() -> dict:
    data = np.load(resolve_a1_path())
    adj = sparse.csr_matrix(
        (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
        shape=tuple(data["adj_shape"]),
    )
    labels = data["labels"]
    train_idx = data["train_idx"].astype(int)
    test_idx = data["test_idx"].astype(int)
    sym = (adj + adj.T).tocsr()
    degree = np.asarray(sym.sum(axis=1)).ravel()
    train_mask = np.zeros(adj.shape[0], dtype=np.float32)
    train_mask[train_idx] = 1.0
    train_edges = np.asarray(sym @ train_mask).ravel()
    known = labels[train_idx].astype(int)
    label_counts = {str(k): int(v) for k, v in zip(*np.unique(known, return_counts=True))}
    return {
        "nodes": int(adj.shape[0]),
        "edges": int(adj.nnz),
        "features": int(data["attr_shape"][1]),
        "train_nodes": int(len(train_idx)),
        "test_nodes": int(len(test_idx)),
        "classes": int(known.max()) + 1,
        "test_isolated_ratio": float(np.mean(degree[test_idx] == 0)),
        "test_low_degree_ratio": float(np.mean(degree[test_idx] <= 1)),
        "test_no_train_neighbor_ratio": float(np.mean(train_edges[test_idx] == 0)),
        "median_test_degree": float(np.median(degree[test_idx])),
        "label_counts": label_counts,
    }


def write_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def run_step(step: dict, state: dict) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "7"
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
        "experiment": "a1_deep_explore_20260701",
        "status": "running",
        "started_unix": int(time.time()),
        "gpu": "CUDA_VISIBLE_DEVICES=7",
        "eda": eda(),
        "failed_route_diagnosis": [
            "submit03 reweighted won random CV but dropped online to 0.7532, so random splits over-reward LP/GBDT weight changes.",
            "submit04 no-leak GAT had positive CV but dropped online to 0.7554, so GAT/self-train signals were not robust.",
            "submit05 LP-heavy core gate dropped online to 0.7430, so the first degree/test-edge gate overfit fragile buckets.",
            "submit01 remains the only online-confirmed A1 anchor at 0.7612.",
        ],
        "external_evidence": [
            {
                "method": "Correct and Smooth",
                "source": "https://arxiv.org/abs/2010.13993",
                "adaptation": "test only gated postprocess around submit01, not broad relabeling",
            },
            {
                "method": "SIGN shallow propagated features",
                "source": "https://github.com/twitter-research/sign",
                "adaptation": "precompute multi-hop feature/label blocks for GBDT under 2h budget",
            },
            {
                "method": "anchor-safe validation",
                "source": "known Tianchi online anchors",
                "adaptation": "candidate must not repeat submit03/04/05 failure pattern",
            },
        ],
        "steps": [
            {
                "name": "v1_four_anchor_alignment",
                "cmd": [
                    sys.executable,
                    "scripts/a1_four_anchor_alignment.py",
                    "--gpu",
                    "--out",
                    "logs/a1_parallel/a1_deep_v1_four_anchor_20260701.json",
                ],
                "log": "logs/a1_parallel/a1_deep_v1_four_anchor_20260701.log",
            },
            {
                "name": "v2_bucket_aware_conservative",
                "cmd": [
                    sys.executable,
                    "scripts/a1_bucket_aware_conservative.py",
                    "--gpu",
                    "--max-splits",
                    "8",
                    "--out",
                    "logs/a1_parallel/a1_deep_v2_bucket_aware_20260701.json",
                    "--candidate-csv",
                    "logs/a1_parallel/a1_deep_v2_bucket_aware_candidate_20260701.csv",
                ],
                "log": "logs/a1_parallel/a1_deep_v2_bucket_aware_20260701.log",
            },
            {
                "name": "v3_anchor_safe_sign_meta",
                "cmd": [
                    sys.executable,
                    "scripts/a1_anchor_safe_sign_meta.py",
                    "--gpu",
                    "--max-splits",
                    "8",
                    "--out",
                    "logs/a1_parallel/a1_deep_v3_sign_meta_20260701.json",
                    "--candidate-csv",
                    "logs/a1_parallel/a1_deep_v3_sign_meta_candidate_20260701.csv",
                ],
                "log": "logs/a1_parallel/a1_deep_v3_sign_meta_20260701.log",
            },
            {
                "name": "v4_core_gate_correct_smooth",
                "cmd": [
                    sys.executable,
                    "scripts/a1_core_gate_cs_search.py",
                    "--gpu",
                    "--out",
                    "logs/a1_parallel/a1_deep_v4_core_gate_cs_20260701.json",
                ],
                "log": "logs/a1_parallel/a1_deep_v4_core_gate_cs_20260701.log",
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
