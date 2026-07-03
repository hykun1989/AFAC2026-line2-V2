"""A1 in_degree_high anchored search.

This is a validation-only A1 experiment. It adds `in_degree_high` to the core
gate because that slice partially matches known A-board online feedback better
than random CV. A candidate is promoted only if it does not lose to submit01 on:

- in_degree_high
- degree_high
- degree_low
- test_edge_high
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import a1_core_gate_search as gate  # noqa: E402
from afac2026.classification import _class_count, _load_npz  # noqa: E402


def resolve_a1_path() -> Path:
    for rel in ["data/cls/A1.npz", "data/A分类/A1.npz"]:
        path = ROOT / rel
        if path.exists():
            return path
    raise FileNotFoundError("A1.npz not found")


def gated_splits(adj, labels, train_idx, test_idx, frac):
    graph = (adj + adj.T).tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    in_degree = np.asarray(adj.sum(axis=0)).ravel()
    test_mask = np.zeros(adj.shape[0], dtype=np.float32)
    test_mask[test_idx] = 1.0
    test_edges = np.asarray(graph @ test_mask).ravel()
    yield "in_degree_high", gate.stratified_extreme_split(train_idx, labels, in_degree, frac, "high")
    yield "degree_high", gate.stratified_extreme_split(train_idx, labels, degree, frac, "high")
    yield "degree_low", gate.stratified_extreme_split(train_idx, labels, degree, frac, "low")
    yield "test_edge_high", gate.stratified_extreme_split(train_idx, labels, test_edges, frac, "high")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frac", type=float, default=0.18)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--out", default="logs/a1_parallel/a1_indegree_core_search_20260701.json")
    args = parser.parse_args()

    adj, attr, labels, train_idx, test_idx = _load_npz(resolve_a1_path())
    class_count = _class_count(labels, train_idx)
    split_results = {}
    for split_name, (inner, valid) in gated_splits(adj, labels, train_idx, test_idx, args.frac):
        split_results[split_name] = gate.evaluate_split(
            adj, attr, labels, class_count, split_name, inner, valid, args.gpu
        )

    names = sorted(next(iter(split_results.values())).keys())
    baseline_scores = {s: split_results[s][gate.BASELINE["name"]]["score"] for s in split_results}
    rows = []
    for name in names:
        cfg = next(iter(split_results.values()))[name]["config"]
        scores = {s: split_results[s][name]["score"] for s in split_results}
        deltas = {s: scores[s] - baseline_scores[s] for s in split_results}
        rows.append(
            {
                "name": name,
                "config": cfg,
                "scores": scores,
                "deltas_vs_submit01": deltas,
                "mean_delta": float(np.mean(list(deltas.values()))),
                "min_delta": float(np.min(list(deltas.values()))),
                "wins": int(sum(v > 0 for v in deltas.values())),
                "passes_indegree_core_gate": bool(
                    all(v >= 0 for v in deltas.values()) and any(v > 0 for v in deltas.values())
                ),
            }
        )
    rows.sort(key=lambda r: (r["passes_indegree_core_gate"], r["mean_delta"], r["min_delta"]), reverse=True)
    payload = {
        "experiment": "a1_indegree_core_search",
        "frac": args.frac,
        "gate": ["in_degree_high", "degree_high", "degree_low", "test_edge_high"],
        "baseline": gate.BASELINE,
        "failed_reweighted": gate.FAILED_REWEIGHTED,
        "baseline_scores": baseline_scores,
        "best": rows[0],
        "passing": [r for r in rows if r["passes_indegree_core_gate"]][:20],
        "top20": rows[:20],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
