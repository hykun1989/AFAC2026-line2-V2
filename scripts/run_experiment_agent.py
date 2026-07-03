from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.repro_agent import AgentRunConfig, ReproducibleExperimentAgent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the reproducible AFAC2026 experiment-control agent."
    )
    parser.add_argument("--classification-npz", default="data/A分类/A1.npz")
    parser.add_argument("--classification-sample", default="data/A分类/sample_submission.csv")
    parser.add_argument("--recommendation-dir", default="data/A推荐")
    parser.add_argument("--output-dir", default="submission_agent")
    parser.add_argument("--log-dir", default="logs_agent")
    parser.add_argument("--prefix", default="A", choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-runtime-seconds", type=int, default=7200)
    parser.add_argument("--task-budget-rounds", type=int, default=6)
    parser.add_argument("--recommendation-only", action="store_true")
    parser.add_argument(
        "--disable-online-anchors",
        action="store_true",
        help="Do not use locally stored A-board online-confirmed anchor submissions.",
    )
    parser.add_argument(
        "--no-qwen",
        action="store_true",
        help="Disable Qwen advisor calls and use deterministic fallback.",
    )
    args = parser.parse_args()

    cls_npz = None if args.recommendation_only else Path(args.classification_npz)
    cls_sample = None if args.recommendation_only else Path(args.classification_sample)
    config = AgentRunConfig(
        classification_npz=cls_npz,
        classification_sample=cls_sample,
        recommendation_dir=Path(args.recommendation_dir),
        output_dir=Path(args.output_dir),
        log_dir=Path(args.log_dir),
        prefix=args.prefix,
        seed=args.seed,
        max_runtime_seconds=args.max_runtime_seconds,
        task_budget_rounds=args.task_budget_rounds,
        use_qwen=not args.no_qwen,
        use_online_anchors=not args.disable_online_anchors,
    )
    manifest = ReproducibleExperimentAgent(config).run()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
