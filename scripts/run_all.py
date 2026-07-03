from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afac2026.agent import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AFAC2026 A/B submission pipeline.")
    parser.add_argument("--classification-npz", default="data/A分类/A1.npz")
    parser.add_argument("--classification-sample", default="data/A分类/sample_submission.csv")
    parser.add_argument("--recommendation-dir", default="data/A推荐")
    parser.add_argument("--output-dir", default="submission")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--prefix", default="A", choices=["A", "B"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--recommendation-only",
        action="store_true",
        help="Skip classification, run only recommendation",
    )
    args = parser.parse_args()

    if args.recommendation_only:
        from afac2026.recommendation import run_recommendation

        result = run_recommendation(
            data_dir=args.recommendation_dir,
            output_csv=Path(args.output_dir) / f"{args.prefix}2.csv",
            log_path=Path(args.log_dir) / f"trajectory_{args.prefix}2.json",
            seed=args.seed,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    manifest = run_all(
        classification_npz=args.classification_npz,
        classification_sample=args.classification_sample,
        recommendation_dir=args.recommendation_dir,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        seed=args.seed,
        prefix=args.prefix,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

