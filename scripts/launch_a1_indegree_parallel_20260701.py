"""Parallel A1 in_degree_high exploration launcher."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs" / "a1_parallel"
STATE = LOG_DIR / "a1_indegree_parallel_20260701.json"


def write_state(payload: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    jobs = [
        ("frac012", ["scripts/a1_indegree_core_search.py", "--gpu", "--frac", "0.12", "--out", "logs/a1_parallel/a1_indegree_core_frac012_20260701.json"]),
        ("frac018", ["scripts/a1_indegree_core_search.py", "--gpu", "--frac", "0.18", "--out", "logs/a1_parallel/a1_indegree_core_frac018_20260701.json"]),
        ("frac024", ["scripts/a1_indegree_core_search.py", "--gpu", "--frac", "0.24", "--out", "logs/a1_parallel/a1_indegree_core_frac024_20260701.json"]),
        ("cs_frac012", ["scripts/a1_core_gate_cs_search.py", "--gpu", "--frac", "0.12", "--out", "logs/a1_parallel/a1_core_gate_cs_frac012_20260701.json"]),
    ]
    state = {
        "experiment": "a1_indegree_parallel_20260701",
        "status": "running",
        "started_unix": int(time.time()),
        "gpu": "CUDA_VISIBLE_DEVICES=7",
        "idea": "Use in_degree_high as required A1 online-alignment gate, with submit01 as anchor.",
        "jobs": [],
    }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "7"
    procs = []
    for name, cmd in jobs:
        log = LOG_DIR / f"a1_indegree_parallel_{name}.log"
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
