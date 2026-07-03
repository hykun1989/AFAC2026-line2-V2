# AFAC Agent Experiment Gate

This gate must be satisfied before launching new A1/A2 performance experiments.

## Required Proposal Fields

Every proposed experiment must state:

- task: `A1` or `A2`;
- online anchor being challenged;
- nearest positive or neutral anchor;
- nearest negative anchor;
- target bucket from `observation_attribution.xlsx`;
- expected changed rows and changed rate;
- expected top position movement for A2 or graph-bucket movement for A1;
- veto rule that prevents repeating a known failed anchor;
- offline check that can falsify the hypothesis before packaging.

## A1 Gate

Current A1 anchor:

- `submit01`, online A1 `0.7612`.

Known negative anchors:

- `submit03`: no-GAT reweighted, online A1 `0.7532`.
- `submit04`: GAT cv180, online A1 `0.7554`.
- `submit05`: LP-heavy, online A1 `0.7430`.

Required A1 checks:

- Report changes by `degree`, `in_degree`, `train_edge`, `test_edge`,
  `component_size`, `component_train`, and class bucket.
- Reject if changes concentrate in `degree_zero`, `train_edge_zero`, or
  `component_train_zero` unless the proposal explicitly targets those rows and
  explains why submit05 will not repeat.
- Reject if the changed-row label pattern is submit05-like.
- `in_degree_high` is a necessary diagnostic, not a sufficient promotion rule.

## A2 Gate

Current A2 anchor:

- `submit04` / v20-v21 family, online A2 `0.5003`.

Known negative anchors:

- `submit01`: v15, online A2 `0.4947`.
- `submit06`: v22b low-churn, online A2 `0.5002`.
- `submit07`: v22b high-churn, online A2 `0.4994`.

Neutral anchors:

- `submit05`: v21 bucket, online A2 `0.5003`.
- `submit09`: v26 conservative, online A2 `0.5003`.
- `submit10`: v27 aggressive, online A2 `0.5003`.

Required A2 checks:

- Report changes by `empty`, `len1`, `len2_3`, and `len4p`.
- Report top1, top3, and top10 changed rows.
- Report added/removed item heat buckets.
- Reject tail-only rewrites unless they explain why prior tail-only submit09
  and submit10 tied rather than improved.
- Reject broad top3 changes unless they explain why submit06/submit07 dropped.

## Practical Rule

No new route should run only because it is a plausible model idea. It must
target a specific bucket exposed by the observation matrix and declare what
online-tested anchor it expects to differ from.
