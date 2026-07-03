# AFAC Observation Attribution V2

Scope: current `line2 - V2` plus legacy `line2` project.

## What V2 Adds

- Pulls old `SUBMISSION_REGISTRY.md`, legacy submission directories, reports, scripts, and JSON metrics into one matrix.
- Compares legacy A2 packages both to the old `submission_tf_sequence` anchor and to the current v20/v21 anchor.
- Keeps online-tested results separate from offline-only assets.

## Cross-Project A2 Lessons

- Legacy line2 already found a calibrated A2 anchor-delta gate: broad empty/profile rewrites and broad bucket fusion failed online.
- The old best online A2 only moved from 0.4943 to 0.4944 via short-history XGB, a +0.0001 improvement.
- V2 moved the A2 anchor to 0.5003 via v20/v21 fusion, but later co-vis/tail rewrites only tied or dropped.
- Therefore the repeated pattern across both projects is: local offline gains overestimate online transfer, especially for broad empty and tail rewrites.

## Asset Counts

- Legacy submission dirs with A2: 19.
- Inventory files indexed: 496.
- Registry rows parsed: 14.

## Required Agent Behavior

- Before proposing a new A2 experiment, the agent must first cite whether a similar legacy route exists in `legacy_submission_inventory.csv` or `asset_inventory.csv`.
- If similar route exists and failed online, the proposal must explain the changed bucket shape difference.
- Offline-only legacy candidates are reusable as fusion assets, not as direct submission baselines.
