from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


DEFAULT_INCLUDE = [
    "README.md",
    "MATERIALS.md",
    "AGENT_SYSTEM_DESIGN.md",
    "CURRENT_BASELINE.md",
    "research/agent_dynamic_strategy_research_2026-07-01.md",
    "requirements.txt",
    "config/agent_config.json",
    "src/afac2026/__init__.py",
    "src/afac2026/agent.py",
    "src/afac2026/repro_agent.py",
    "src/afac2026/experiment_agent.py",
    "src/afac2026/classification.py",
    "src/afac2026/recommendation.py",
    "scripts/run_all.py",
    "scripts/run_experiment_agent.py",
    "scripts/validate_submission.py",
    "scripts/package_code.py",
    "logs/trajectory_A1.json",
    "logs/trajectory_A2.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Package reproducible code materials.")
    parser.add_argument("--output", default="submission/code_materials.zip")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in DEFAULT_INCLUDE:
            path = Path(rel)
            if path.exists():
                zf.write(path, arcname=rel)

    print(f"created {output}")


if __name__ == "__main__":
    main()
