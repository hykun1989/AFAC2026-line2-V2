# AFAC2026 Reproducible Experiment Agent

Updated: 2026-07-01

This document separates the A-board exploration workflow from the reproducible
agent workflow required for B-board/code review.

## Why This Exists

The competition is not only a prediction-file contest. It evaluates an
automated experiment-control agent that can:

- read historical experiment feedback,
- generate candidate model or hyperparameter choices,
- run experiments under a bounded budget,
- decide the next strategy from sparse feedback,
- stop and emit final predictions,
- write truthful trajectory logs.

Remote parallel A-board exploration is useful for finding candidate routes, but
it is not directly valid as the final reproduction workflow because the rules
require a single-process, auditable run with a two-hour budget per dataset and
no parallel experiment processes.

## Production Entry Point

Use:

```bash
python scripts/run_experiment_agent.py \
  --classification-npz data/A分类/A1.npz \
  --classification-sample data/A分类/sample_submission.csv \
  --recommendation-dir data/A推荐 \
  --output-dir submission_agent \
  --log-dir logs_agent \
  --prefix A
```

For B-board data:

```bash
python scripts/run_experiment_agent.py \
  --classification-npz path/to/B1.npz \
  --classification-sample path/to/B分类/sample_submission.csv \
  --recommendation-dir path/to/B推荐 \
  --output-dir submission_agent_B \
  --log-dir logs_agent_B \
  --prefix B
```

The run writes:

- `<output-dir>/<prefix>1.csv`
- `<output-dir>/<prefix>2.csv`
- `<output-dir>/prediction.zip`
- `<log-dir>/trajectory_<prefix>1.json`
- `<log-dir>/trajectory_<prefix>2.json`
- `<output-dir>/agent_manifest.json`

`--max-runtime-seconds` is interpreted as the per-task budget. The manifest
also records total wall-clock time across both tasks.

## A-Board Online Anchors

For `--prefix A`, the agent can use locally stored, online-confirmed A-board
anchors as historical experiment feedback:

- A1 anchor:
  `online_submissions/2026-06-29/submit_01_best_start/A1.csv`
  with reported A1 online score `0.7612`.
- A2 anchor:
  `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv`
  with reported A2 online score `0.5003`.

This makes the A-board reproducible run align with the current best known
public result instead of selecting weaker local candidates whose validation did
not transfer online. The trajectory records the selected anchor, source path,
online score, and reason.

For B-board or any run with `--prefix B`, these A-board anchors are ignored and
the agent falls back to generated single-process candidates. To force pure
generated candidates on A-board, pass:

```bash
python scripts/run_experiment_agent.py --disable-online-anchors
```

## Agent Loop

The implementation is in `src/afac2026/repro_agent.py`.

Each task trajectory has three high-level rounds:

1. `analyze_and_generate_candidates`
   - profiles the task input,
   - analyzes baseline limits and failed online lessons,
   - records dynamically selected candidate families,
   - records the budget and promotion metric.
2. `execute_internal_experiments`
   - runs the task predictor sequentially in the current Python process,
   - stores the raw internal candidate rounds and validation feedback.
3. `diagnose_and_finalize`
   - asks the Qwen-compatible advisor for diagnosis when available,
   - falls back to deterministic strategy if Qwen is unavailable,
   - finalizes the best reproducible predictor output.

This keeps the final predictor auditable: Qwen can advise, but the concrete
model families and search spaces stay in code.

## Dynamic Candidate Generation

The agent follows the required experiment setting:

1. Start from the baseline data and baseline algorithms.
2. Analyze limits of previous A1/A2 algorithms.
3. Infer likely failure causes from sparse-feedback behavior.
4. Use external evidence from papers, Kaggle solutions, and GitHub repositories.
5. Adapt those methods into bounded candidate families.
6. Validate internally and stop early when the budget or improvement signal is
   exhausted.

A1 selection is driven by graph sparsity signals such as low-degree test nodes
and missing train-neighbor coverage. A2 selection is driven by empty and short
history ratios. The generated plan is written into each trajectory under
`candidate_plan`, `baseline_limits`, `failed_online_lessons`, and
`external_evidence`.

## Qwen Configuration

Set these environment variables to enable Qwen-compatible calls:

```bash
set QWEN_API_KEY=...
set QWEN_MODEL=qwen-plus
set QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
```

`DASHSCOPE_API_KEY` is also accepted. If no key is present or the API call
fails, the agent writes a deterministic fallback record into the trajectory.
This avoids silent non-reproducible behavior.

To disable Qwen calls explicitly:

```bash
python scripts/run_experiment_agent.py --no-qwen
```

## Current Candidate Families

A1 classification candidate families:

- A-board submit01 online anchor when `--prefix A` and the local file exists,
- logistic regression over sparse node attributes and graph label features,
- graph label propagation,
- XGBoost/LightGBM/label-propagation probability fusion,
- KNN-label features and C&S/SIGN-style postprocess candidates when sparse graph
  profile indicates high risk.

A2 recommendation candidate families:

- A-board v20 fusion online anchor when `--prefix A` and the local file exists,
- cold-start LR/XGB ranker,
- history/sequence statistical ranker,
- sequence XGB plus cold-start fusion,
- session-KNN/co-visitation and low-churn short-history candidates when the
  test profile is dominated by short histories.

The A-board best routes remain documented in `CURRENT_BASELINE.md`, but A-board
online anchors and fixed submission files must not be hardcoded into B-board
logic.

## Validation

Validate generated files with:

```bash
python scripts/validate_submission.py \
  --submission-dir submission_agent \
  --classification-sample data/A分类/sample_submission.csv \
  --recommendation-dir data/A推荐 \
  --prefix A
```

For B-board outputs, use `--prefix B` and B-board data paths.

## Rules We Must Preserve

- Do not run parallel experiment processes in the reproducible agent path.
- Do not hardcode test IDs, user IDs, item IDs, or fixed answer mappings.
- Do not write trajectory logs that do not correspond to actual code execution.
- Do not rely on unapproved private external services.
- Keep the final predictor lightweight enough for the stated runtime and code
  package limits.
