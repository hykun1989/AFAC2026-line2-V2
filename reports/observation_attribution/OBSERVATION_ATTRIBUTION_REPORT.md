# AFAC Observation Attribution Report

This report is generated from online-tested submission CSVs and known user-reported online scores.

## Current Anchors

- A1 anchor: submit01, online A1 0.7612.
- A2 anchor: submit04/v20-v21 family, online A2 0.5003.

## Immediate Findings

- A1 failed candidates are measurable and should be analyzed by changed graph buckets, not by CV alone.
  - submit05: A1 delta -0.0182, route LP-heavy core-gate.
  - submit03: A1 delta -0.0080, route no-GAT reweighted XGB/LGB/LP.
  - submit04: A1 delta -0.0058, route no-leak GAT cv180 + XGB/LGB/LP.
  - submit05 changed 271/2751 A1 rows (9.85%), online A1 0.743.
  - submit04 changed 171/2751 A1 rows (6.22%), online A1 0.7554.
  - submit03 changed 154/2751 A1 rows (5.60%), online A1 0.7532.
  - submit01 changed 0/2751 A1 rows (0.00%), online A1 0.7612.
- A2 variants mostly tie or drop even when row churn is nonzero; top-rank movement and history buckets are the first diagnostics.
  - submit01: A2 delta -0.0056, route v15 production/current.
  - submit07: A2 delta -0.0009, route v22b high-churn co-vis.
  - submit06: A2 delta -0.0001, route v22b low-churn co-vis.
  - submit01 changed top10 for 8518/10000 users (85.18%), top3 rate 31.66%, online A2 0.4947.
  - submit05 changed top10 for 7250/10000 users (72.50%), top3 rate 34.03%, online A2 0.5003.
  - submit07 changed top10 for 5218/10000 users (52.18%), top3 rate 26.86%, online A2 0.4994.
  - submit06 changed top10 for 3067/10000 users (30.67%), top3 rate 3.50%, online A2 0.5002.
  - submit10 changed top10 for 1121/10000 users (11.21%), top3 rate 0.00%, online A2 0.5003.

## Interpretation

- A1: the dangerous pattern is not simply high total churn. The worst A1 submission changes low-support graph regions heavily, especially degree-zero / train-edge-zero / component-train-zero buckets.
- A1: high-support changes are already mostly absorbed by submit01; future candidates must explicitly report low-support exposure before training.
- A2: v20/v21 is the current anchor. v21 changed many top ranks and tied, v22b top3 changes dropped, while v25/v26/v27 tail-only changes tied. This suggests tail-only edits are too weak and broad top3 edits are risky.
- A2: a future useful route must identify a history bucket where top3 movement is justified, not just rewrite len2_3 tail positions.


## Agent Gate

No new experiment should run unless it declares:

- affected task: A1 or A2;
- target bucket from this report;
- expected changed rows/rate;
- nearest online-tested positive/negative anchor;
- veto rule preventing repetition of known failed anchors.
