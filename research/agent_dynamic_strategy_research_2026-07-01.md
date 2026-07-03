# Dynamic Agent Strategy Research

Updated: 2026-07-01

Objective: convert previous A1/A2 exploration into a reproducible autonomous
experiment-control agent under sparse feedback, finite budget, and no-parallel
constraints.

## Search Protocol

Queries used:

- `Kaggle graph node classification label propagation Correct and Smooth SIGN winning solution`
- `Kaggle recommender systems cold start short history session kNN co-visitation winning solution GitHub`
- `OTTO recommender system Kaggle 3rd place co-visitation reranker GitHub short sessions`
- `H&M personalized fashion recommendations Kaggle winning solution cold start GitHub`

Source tiers:

- Primary papers / official repositories for algorithm claims.
- Kaggle/GitHub solution repositories for implementation patterns.
- Blogs and discussions only as supporting implementation context.

## A1 Evidence And Adaptation

Baseline limitation:

- Random CV and old core gates promoted candidates that failed online.
- LP-heavy and GAT pseudo-label routes over-shifted fragile low-degree /
  low-train-neighbor test nodes.

Likely cause:

- Public test nodes are structurally sparse; validation splits that do not
  stress low-degree/no-train-neighbor buckets overestimate graph-smoothing
  gains.

External methods:

- Correct and Smooth: shallow models plus LP-style error correction and
  prediction smoothing can match or exceed heavier GNNs on transductive node
  classification with much lower compute.
  Source: https://arxiv.org/abs/2010.13993
- SIGN-style shallow graph feature propagation: precompute propagated graph
  features and train simple models instead of expensive end-to-end GNNs.
  Source: https://github.com/twitter-research/sign

Agent adaptation:

- Keep XGB/LGB/LP as the base candidate family.
- Add C&S/SIGN/KNN-label features only as candidate families selected by data
  profile, especially when test low-degree/no-train-neighbor ratios are high.
- Use validation gates that explicitly track fragile sparse buckets.
- Apply early stop when candidate rounds stop improving.

## A2 Evidence And Adaptation

Baseline limitation:

- v20/v21 online A2 `0.5003` remains strongest.
- v22b co-vis short-history looked good offline but failed online, especially
  high-churn reranking.
- Empty-history segmented calibration was unstable.

Likely cause:

- Offline validation over-rewarded row churn and short-history reranking.
- Public feedback is sensitive to preserving top ranks in a strong baseline.

External methods:

- OTTO 3rd-place solution uses classical candidate extraction plus reranking.
  Source: https://github.com/TheoViel/kaggle_otto_rs
- OTTO rule/co-visitation solutions show session co-visitation is a strong
  short-session candidate source, but it must be validated carefully.
  Source: https://www.kaggle.com/competitions/otto-recommender-system/discussion/383013
- H&M silver solution combines multiple recall strategies and multiple rankers;
  ensemble improves robustness versus a single recall/ranker.
  Source: https://github.com/Wp-Zhang/H-M-Fashion-RecSys
- ColdRec collects cold-start recommendation methods and emphasizes side
  information for cold users/items.
  Source: https://github.com/YuanchenBei/ColdRec

Agent adaptation:

- Profile empty/len1/len2_3/len4p test users before selecting candidates.
- Prefer sparse-history validation over random-history validation.
- Treat co-vis/session-KNN as a gated short-history candidate, not an automatic
  promotion.
- Protect top ranks and reject high-churn candidates unless anchor-adjusted
  validation improves.
- Preserve cold-start side-feature rankers for empty-history users.

## Implemented Agent Changes

- `src/afac2026/repro_agent.py`
  - profiles A1 graph sparsity and A2 history/cold-start structure;
  - generates candidate plans from profile + failure lessons + evidence;
  - asks Qwen-compatible advisor to refine plan priority;
  - records baseline limits, failed online lessons, and source evidence in
    trajectory logs.
- `src/afac2026/classification.py`
  - accepts `agent_plan`;
  - records agent plan in raw log;
  - supports time-budget and no-improvement early stop.
- `src/afac2026/recommendation.py`
  - accepts `agent_plan`;
  - records agent plan in raw log;
  - supports sparse-validation early stop.

