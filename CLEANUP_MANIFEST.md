# Cleanup Manifest

Updated: 2026-07-01

Purpose: reduce redundant local artifacts and remove files that could confuse
submission/code review.

Removed artifact classes:

- Python bytecode caches: `__pycache__/`, `*.pyc`.
- Temporary prediction files: `submission/A2_tmp.csv`, `submission/tmp_A2.csv`.
- Rejected/obsolete A2 candidate CSVs from `submission/`.
- Obsolete prediction zip snapshots from `submission/`.
- Auto-version snapshots under `versions/`.
- Local remote-monitor pull logs and pid files.
- Exploration-only local `logs/a1_parallel/` and `logs/a2_parallel/`.
- Early verification/test trajectories and old `submission/manifest.json`.
- Duplicate official raw archives/docs after confirming extracted data and text
  references remain available.

Preserved for reproducibility and review:

- `data/`
- `src/afac2026/`
- `scripts/run_experiment_agent.py`
- `scripts/run_all.py`
- `scripts/validate_submission.py`
- `config/agent_config.json`
- `AGENT_SYSTEM_DESIGN.md`
- `CURRENT_BASELINE.md`
- `A1_ENHANCEMENT_PLAN.md`
- `A2_ENHANCEMENT_PLAN.md`
- `online_submissions/`
- `logs/trajectory_A1.json`
- `logs/trajectory_A2.json`
- `submission/A1.csv`
- `submission/A2.csv`
- `submission/A2_v15.csv`
- `submission/prediction.zip`
- `submission/prediction_v15.zip`

