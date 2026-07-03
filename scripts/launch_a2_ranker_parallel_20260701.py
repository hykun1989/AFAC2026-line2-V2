"""Parallel A2 candidate-pool ranker exploration launcher."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "a2_parallel"
STATE = LOG_DIR / "a2_ranker_parallel_20260701.json"


def write_state(payload: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    jobs = [
        (
            "len23_lgbm_k8",
            [
                "scripts/a2_candidate_reranker_v24.py",
                "--seeds", "2026,7,19",
                "--apply-buckets", "len2_3",
                "--model", "lgbm",
                "--train-rows", "12000",
                "--max-candidates", "70",
                "--source-limit", "140",
                "--keep-top-n", "8",
                "--covis-weight", "0.08",
                "--out", "logs/a2_parallel/a2_ranker_len23_lgbm_k8_20260701.json",
            ],
        ),
        (
            "len23_xgb_k8",
            [
                "scripts/a2_candidate_reranker_v24.py",
                "--seeds", "2026,7,19",
                "--apply-buckets", "len2_3",
                "--model", "xgb",
                "--train-rows", "12000",
                "--max-candidates", "70",
                "--source-limit", "140",
                "--keep-top-n", "8",
                "--covis-weight", "0.08",
                "--out", "logs/a2_parallel/a2_ranker_len23_xgb_k8_20260701.json",
            ],
        ),
        (
            "len1_len23_lgbm_k5",
            [
                "scripts/a2_candidate_reranker_v24.py",
                "--seeds", "2026,7,19",
                "--apply-buckets", "len1,len2_3",
                "--model", "lgbm",
                "--train-rows", "12000",
                "--max-candidates", "70",
                "--source-limit", "140",
                "--keep-top-n", "5",
                "--covis-weight", "0.12",
                "--out", "logs/a2_parallel/a2_ranker_len1_len23_lgbm_k5_20260701.json",
            ],
        ),
        (
            "empty_len1_len23_sklearn_k5",
            [
                "scripts/a2_candidate_reranker_v24.py",
                "--seeds", "2026,7,19",
                "--apply-buckets", "empty,len1,len2_3",
                "--model", "sklearn",
                "--train-rows", "10000",
                "--max-candidates", "55",
                "--source-limit", "120",
                "--keep-top-n", "5",
                "--covis-weight", "0.12",
                "--out", "logs/a2_parallel/a2_ranker_empty_len1_len23_sklearn_k5_20260701.json",
            ],
        ),
        (
            "len23_sklearn_k7",
            [
                "scripts/a2_candidate_reranker_v24.py",
                "--seeds", "2026,7,19,42,123",
                "--apply-buckets", "len2_3",
                "--model", "sklearn",
                "--train-rows", "8000",
                "--max-candidates", "50",
                "--source-limit", "120",
                "--keep-top-n", "7",
                "--covis-weight", "0.12",
                "--out", "logs/a2_parallel/a2_ranker_len23_sklearn_k7_20260701.json",
            ],
        ),
    ]
    state = {
        "experiment": "a2_ranker_parallel_20260701",
        "status": "running",
        "started_unix": int(time.time()),
        "launch_mode": "parallel candidate-pool rankers; no direct submission generation",
        "baseline": "v20/v21 A2 online anchor 0.5003",
        "promotion_gate": "must beat base offline and pass v20/v22b/v25 anchor/churn checks before packaging",
        "jobs": [],
    }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    procs = []
    for name, cmd in jobs:
        log = LOG_DIR / f"a2_ranker_parallel_{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        f = log.open("w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        procs.append((name, proc, f, str(log), cmd))
        state["jobs"].append({"name": name, "pid": proc.pid, "status": "running", "cmd": cmd, "log": str(log)})
    write_state(state)

    while procs:
        remaining = []
        for name, proc, f, log, cmd in procs:
            rc = proc.poll()
            if rc is None:
                remaining.append((name, proc, f, log, cmd))
                continue
            f.close()
            for job in state["jobs"]:
                if job["name"] == name:
                    job["returncode"] = rc
                    job["status"] = "complete" if rc == 0 else "failed"
                    job["finished_unix"] = int(time.time())
        procs = remaining
        write_state(state)
        time.sleep(20)
    state["status"] = "complete" if all(j.get("returncode") == 0 for j in state["jobs"]) else "failed_or_partial"
    state["runtime_seconds"] = round(time.time() - state["started_unix"], 3)
    write_state(state)


if __name__ == "__main__":
    main()
