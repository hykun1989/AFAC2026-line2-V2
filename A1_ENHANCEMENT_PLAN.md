# A1 Enhancement Plan

## 2026-07-01 Deep Exploration Relaunch

Purpose:

- Continue A1 exploration without changing the current online anchor
  `submit01_baseline = 0.7612`.
- First run EDA and failure diagnosis, then test four bounded versions on the
  remote server.
- Use GPU7 but run A1 versions sequentially inside one parent process to avoid
  GPU contention.

External evidence used:

- Correct and Smooth:
  `https://arxiv.org/abs/2010.13993`
  - Shallow predictors plus label-propagation-style correction/smoothing can
    match strong GNNs on transductive node classification.
  - Adaptation: use only as gated postprocess around submit01.
- SIGN:
  `https://github.com/twitter-research/sign`
  - Precomputed multi-hop propagated features are a lightweight alternative to
    heavy GNN training.
  - Adaptation: use shallow GBDT over multi-hop graph/label features.

Failure diagnosis:

- submit03 reweighted XGB/LGB/LP won random CV but online A1 dropped to
  `0.7532`.
- submit04 no-leak GAT had positive CV but online A1 dropped to `0.7554`.
- submit05 LP-heavy core gate online A1 dropped to `0.7430`.
- Therefore random CV and the first degree/test-edge gate are not sufficient;
  any candidate must be checked against known online anchors and fragile
  low-degree/no-train-neighbor buckets.

Remote parent process:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a1_deep_explore_20260701.py`
- Parent PID:
  `3867644`
- State JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_deep_explore_20260701.json`
- Parent log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_deep_explore_parent_20260701.log`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`

Four versions:

1. `v1_four_anchor_alignment`
   - Script: `scripts/a1_four_anchor_alignment.py`
   - Output: `logs/a1_parallel/a1_deep_v1_four_anchor_20260701.json`
2. `v2_bucket_aware_conservative`
   - Script: `scripts/a1_bucket_aware_conservative.py`
   - Output: `logs/a1_parallel/a1_deep_v2_bucket_aware_20260701.json`
   - Candidate CSV:
     `logs/a1_parallel/a1_deep_v2_bucket_aware_candidate_20260701.csv`
3. `v3_anchor_safe_sign_meta`
   - Script: `scripts/a1_anchor_safe_sign_meta.py`
   - Output: `logs/a1_parallel/a1_deep_v3_sign_meta_20260701.json`
   - Candidate CSV:
     `logs/a1_parallel/a1_deep_v3_sign_meta_candidate_20260701.csv`
4. `v4_core_gate_correct_smooth`
   - Script: `scripts/a1_core_gate_cs_search.py`
   - Output: `logs/a1_parallel/a1_deep_v4_core_gate_cs_20260701.json`

Initial status:

- Parent running.
- Current child:
  `v1_four_anchor_alignment`, PID `3868007`.

Completion summary:

- All four A1 versions completed.
- No A1 candidate is promoted over submit01.
- V1 useful finding:
  - `in_degree_high` is the most useful offline-alignment diagnostic split.
  - It ranks submit01 above submit03 and submit05:
    - submit01: `0.8737373737373737`
    - submit03: `0.8691919191919192`
    - submit05: `0.8727272727272727`
  - Pairwise match rate: `2/3`.
  - It does not fully reproduce the online order because submit05 is not the
    offline bottom, so it is not sufficient alone.
- V2 finding:
  - APPNP smoothing has tiny positive diagnostics, but the full candidate
    changed only `3` test rows and failed the four-anchor safety screen.
- V3 finding:
  - C&S-on-submit01 has tiny positive diagnostics, but the full candidate
    changed only `1` row and failed the anchor safety screen.
- V4 finding:
  - Correct-and-Smooth gained on `degree_high` and `degree_low`, but lost on
    `test_edge_high`; `passes_core_gate = false`.

Meaning of `in_degree_high`:

- It is not a model route. It is a validation slice.
- It selects validation nodes with high incoming graph degree.
- This slice is useful because it partially matches the known A-board online
  behavior: the current submit01 baseline stays ahead of failed alternatives
  that random CV over-promoted.
- Direct optimization implication:
  - future A1 candidates must not lose on `in_degree_high`;
  - candidate changes should be tiny and preferably restricted to nodes where
    submit01 has low confidence but graph support is strong;
  - do not promote any A1 route that wins random CV but loses or is untested on
    `in_degree_high` plus the existing core gates.

Persistent A1 memory:

- `in_degree_high` is now a required A1 validation clue.
- Treat it as one of the strongest known online-alignment signals for A1.
- Future A1 work should use submit01 as anchor and test local corrections
  against `in_degree_high` before any Tianchi package is generated.

## 2026-07-01 A1 In-Degree Parallel Search

Purpose:

- Directly optimize around the `in_degree_high` finding.
- Use `in_degree_high` as a required gate together with:
  - `degree_high`
  - `degree_low`
  - `test_edge_high`
- Submit01 remains the hard anchor.

Remote launcher:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a1_indegree_parallel_20260701.py`
- Parent PID:
  `497328`
- State JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_indegree_parallel_20260701.json`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`

Parallel jobs:

1. `frac012`
   - PID: `497331`
   - Output: `logs/a1_parallel/a1_indegree_core_frac012_20260701.json`
2. `frac018`
   - PID: `497333`
   - Output: `logs/a1_parallel/a1_indegree_core_frac018_20260701.json`
3. `frac024`
   - PID: `497335`
   - Output: `logs/a1_parallel/a1_indegree_core_frac024_20260701.json`
4. `cs_frac012`
   - PID: `497337`
   - Output: `logs/a1_parallel/a1_core_gate_cs_frac012_20260701.json`

Initial status:

- All four jobs running.
- GPU7 active.

Updated: 2026-06-30

Current A1 baseline is documented in `CURRENT_BASELINE.md`.

## Baseline

Current best A1:

- File: `submission/A1.csv`
- Method: XGBoost + LightGBM + Label Propagation graph node classification fusion.
- Internal validation accuracy: `0.7708228167592125`.
- Fusion weights: `xgb=0.16`, `lgbm=0.06`, `label_propagation=0.78`.

## External Evidence Used

The selected enhancement directions are based on graph node classification practices from:

- Correct and Smooth / C&S: shallow models plus error and prediction propagation can match or outperform GNNs on transductive node classification benchmarks. Source: https://arxiv.org/abs/2010.13993 and https://github.com/CUAI/CorrectAndSmooth
- SIGN: precompute multi-scale graph filters/features, then train fast downstream models. This matches our current SGC-style feature direction. Source: https://arxiv.org/abs/2004.11198
- GRAND: graph random propagation and consistency regularization for semi-supervised graph learning, motivating pseudo-label and perturbation-style experiments. Source: https://arxiv.org/abs/2005.11079
- OGB node property leaderboards and examples emphasize label propagation, feature propagation, post-processing, and ensemble-style node classification pipelines. Source: https://ogb.stanford.edu/docs/leader_nodeprop/

## Candidate Routes

### Route A: LP / C&S-Style Post-Processing Sweep

Goal:

- Improve the current dominant Label Propagation component.

Experiment:

- Sweep `alpha` and XGB/LGB/LP fusion weights.
- Test graph augmentation for isolated/sparse nodes.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_lp_alpha_sweep.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/lp_alpha_sweep_20260629.log`

Expected decision:

- If validation accuracy beats `0.7708228`, port the best alpha/fusion weights into final A1 generation.

### Route B: Pseudo-Label Self-Training

Goal:

- Use high-confidence predictions to extend training labels, then retrain the XGB/LGB/LP fusion.

Experiment:

- Iteratively add high-confidence pseudo labels.
- Rebuild graph label features and refit XGB/LGB/LP per round.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_self_train_v2.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/self_train_v2_20260629.log`

Expected decision:

- Accept only if improvement is stable and not caused by validation leakage. If accepted, generate final test predictions using pseudo labels from train+unlabeled with conservative confidence thresholds.

### Route C: Stacking / Meta-Fusion

Goal:

- Replace fixed linear fusion with a meta-model over XGB/LGB/LP probabilities.

Experiment:

- Build out-of-fold predictions for XGB, LightGBM, and LP.
- Train LightGBM meta-classifier on probability features.
- Compare against weighted-average baseline on the same split.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_stacking.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/stacking_20260629.log`

Expected decision:

- Use only if meta-model beats weighted fusion under out-of-fold validation; otherwise keep fixed weights.

### Route D: GAT / GNN Diversity Fusion

Goal:

- Add a genuinely different graph model as a low-weight ensemble member.

Experiment:

- Train GAT with self-training.
- Fuse GAT probability with XGB/LGB/LP probabilities.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_final_ensemble.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/final_ensemble_gat_20260629.log`

Leakage finding:

- The first `test_final_ensemble.py` run produced validation `0.7814`, but that run is not valid.
- It added validation nodes during self-training and then trained with `labels[valid]`, which leaks validation labels.
- Do not promote that result.

No-leak rerun:

- Script: `/home/huangyk/AFAC2026/scripts/test_final_ensemble_noleak.py`
- Log: `/home/huangyk/AFAC2026/logs/a1_parallel/final_ensemble_gat_noleak_20260629.log`
- Fix: pseudo-labeled nodes train with predicted labels stored in `train_y`, never with `labels[valid]`.

Expected decision:

- Use GAT only as a low-weight diversity signal if the no-leak rerun confirms improvement. Previous local/remote exploration suggests pure GNN is weaker than the current propagation-heavy baseline.

## Parallel Run Status

Launched on remote server `/home/huangyk/AFAC2026`:

- `test_lp_alpha_sweep.py`
- `test_self_train_v2.py`
- `test_stacking.py`
- `test_final_ensemble.py`

All are validation experiments and should not overwrite current `submission/A1.csv`.

Monitoring:

- See `EXPERIMENT_MONITORING.md`.
- Remote monitor log: `/home/huangyk/AFAC2026/logs/monitor/monitor_a1_a2_20260629.log`

## Robust Validation Protocol

The 2026-06-29 online result showed that a single-split A1 improvement did not
generalize:

- `submit_01_best_start`: online `0.7612`
- `submit_02_a1_noleak_gat_a2_v15`: online `0.7601`
- A2 was byte-identical between the two packages, so the regression came from
  the A1 no-leak GAT candidate.
- The no-leak GAT route improved the fixed validation split by only `+0.0025`,
  which was not robust enough for promotion.

Score interpretation update:

- `赛题与数据.txt` defines final score as
  `0.5 * Score_cls + 0.5 * Score_ndcg`.
- Because submit01 used A2 v15/current with known A2 online reference `0.4947`,
  the recorded `0.7612` cannot be the final total. Treat it as submit01 A1
  online score unless Tianchi exports a different split record.
- Inferred submit01 final score under A2=`0.4947` is `0.62795`.

Use multi-split validation before promoting any future A1 candidate:

- Script: `/home/huangyk/AFAC2026/scripts/a1_robust_cv.py`
- Local script: `scripts/a1_robust_cv.py`
- Default split seeds: `2026, 7, 19, 42, 123`
- Split protocol:
  `train_test_split(train_idx, test_size=0.18, random_state=seed, stratify=labels[train_idx])`
- Primary metric: fixed-config mean validation accuracy across splits.
- Secondary metrics: fixed-config delta vs baseline, delta standard deviation,
  and win count.

Baseline to beat:

- `0.7708228167592125`

Promotion rule:

- Do not promote from one split.
- Require at least 5 split CV.
- Require fixed-config mean delta vs baseline to be clearly positive.
- Require win count at least `4/5`.
- Do not use per-split tuned scores for submission weights; they are only an
  optimism / overfitting diagnostic.
- Prefer routes that improve across splits and do not depend on validation
  labels during final prediction.
- Final candidate must be packaged with current best A2 v15 unless A2 is intentionally changed later.
- As of submit04, A2 v20 fusion is online-effective, so future A1 candidates
  should preferably be tested with A2 v20 fusion while isolating A1 changes.

Server execution note:

- GPU 7 is available and can be used for A1/A2 experiments:
  `CUDA_VISIBLE_DEVICES=7`.

## Robust CV Results

## 2026-06-30 Parallel A1 Route: Four-Anchor Bucket-Aware Conservative Calibration

New experiment:

- Local script: `scripts/a1_bucket_aware_conservative.py`
- Remote script: `/home/huangyk/AFAC2026/scripts/a1_bucket_aware_conservative.py`
- Remote PID: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.pid`
- Remote log: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.log`
- Remote launch JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.launch.json`
- Remote result JSON: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.json`
- Remote candidate CSV, if completed: `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_candidate_gpu7_20260630.csv`

Protocol:

- Treat submit01 as the fallback prediction surface.
- Screen with the known A1 online order:
  `submit01 (0.7612) > submit04 GAT (0.7554) > submit03 reweighted (0.7532) > submit05 LP-heavy (0.7430)`.
- Use cheap validation anchors for split alignment:
  `submit01 > submit03 > submit05`.
- Enforce submit04 through test-submission disagreement, because submit04 is an existing prediction anchor rather than a cheap validation configuration in this script.
- Only allow changes in conservative buckets:
  degree at least 2, train-neighborhood support at least 3, not near the high-risk degree-balance bucket, and not in the bottom feature-similarity quartile.
- Candidate ideas tested:
  small XGB/LGB/LP weight shifts, APPNP-style smoothing, and Correct-and-Smooth-style residual/prediction propagation.
- Rows outside the conservative bucket always fall back to submit01-style predictions.

Promotion guard:

- This is not a submit-ready route unless the final JSON shows the four-anchor safety screen passes and gains are not concentrated in split families already rejected by online anchors.
- The current four-anchor alignment audit found no fully reliable validation family, so any positive validation delta is diagnostic only until it also passes the disagreement screen against submit04/submit03/submit05.

Final result:

- Status: complete.
- Result JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.json`
- Number of evaluated splits: `6`
- Fully aligned cheap splits:
  none.
- Best diagnostic config:
  `appnp_smooth_a0.20_i20`, `min_conf=0.48`, `min_gain=0.03`
- Best diagnostic mean delta when seen:
  `+0.001009591115598174`
- Best diagnostic changed rate when seen:
  `0.0010095911155981827`
- Important split findings:
  - random splits still rank `submit03 > submit01 > submit05`, which is
    inconsistent with online A1.
  - `in_degree_proxy_high` even ranked LP-heavy submit05 highest, so it is
    explicitly unsafe as a promotion gate.
- Decision:
  reject for submission. This run is useful evidence that ultra-conservative
  smoothing changes only 1-3 rows and avoids obvious damage, but no validation
  family passed the anchor-order screen. Keep submit01 A1 (`0.7612`) as the
  online-confirmed A1 baseline.

### 2026-06-29 no-GAT 5 split CV

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_robust_cv_nogat_20260629.log`

Remote JSON:

- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_robust_cv_nogat_20260629.json`

Result:

- Baseline fixed config:
  - `alpha=0.98, xgb=0.16, lgb=0.06, lp=0.78`
  - mean accuracy: `0.7463907117617364`
- Reweighted XGB/LGB/LP config:
  - `alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50`
  - mean accuracy: `0.7527511357900051`
- Mean delta: `+0.006360424028268552`
- Delta std: `0.003164548817497684`
- Wins: `5/5`

Interpretation:

- This run was launched without GAT (`--with-gat=false`), so the reported
  `noleak_gat_fixed` field is effectively the reweighted XGB/LGB/LP route.
- The result suggests the robust part of the previous A1 improvement may be
  the less LP-heavy fusion weights, not the GAT pseudo-label component.
- Do not confuse this with the failed online submit02, which used full-data
  no-leak GAT pseudo-label generation and scored lower online.
- Online result update:
  - submit03 used this no-GAT reweighted A1 with A2 v20 fusion.
  - User-reported submit03 A1 score on 2026-06-30: `0.7532`.
  - Decision: do not promote this A1 route. The 5 split CV improvement did not
    transfer to the online leaderboard.

### 2026-06-29 no-leak GAT 5 split CV

Remote log:

- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_robust_cv_gat_resume_20260629.log`

Remote JSON:

- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_robust_cv_gat_resume_20260629.json`

Fixed config:

- `alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50, gat=0.08`
- `gat_epochs=180`
- `gat_pseudo_rounds=3`

Result:

- Baseline fixed mean: `0.7463907117617364`
- No-leak GAT fixed mean: `0.7582029278142353`
- Mean delta: `+0.01181221605249876`
- Delta std: `0.0055251482251436656`
- Wins: `5/5`

Per split deltas:

- seed `2026`: `+0.010600706713780994`
- seed `7`: `+0.010095911155981852`
- seed `19`: `+0.005047955577990981`
- seed `42`: `+0.020191822311963592`
- seed `123`: `+0.013124684502776374`

Interpretation:

- This was the strongest A1 robust-CV candidate before online testing.
- It satisfied the 5 split promotion rule, but submit04 showed the online
  public leaderboard still rejected it.
- submit04 package:
  `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/prediction_2026-06-29_submit04_a1_gat_cv180_a2_v20_fusion.zip`
- User-reported submit04 split scores on 2026-06-30:
  - A1: `0.7554`
  - A2: `0.5003`
- Decision:
  - Do not promote no-leak GAT cv180 for A1.
  - Do not promote no-GAT reweighted XGB/LGB/LP either; submit03 online A1 was
    `0.7532`.
  - Treat the GAT pseudo-label/full-data route as validation-mismatched until
    proven otherwise by a stricter holdout or a safer generation method.
  - Current A1 should fall back to the original submit01 baseline until a new
    validation protocol explains why submit03/submit04 failed online.

## Online Rejection Summary

As of 2026-06-30, both positive A1 enhancement candidates failed online:

- submit03 no-GAT reweighted XGB/LGB/LP:
  - CV: mean delta `+0.006360424028268552`, wins `5/5`
  - online A1: `0.7532`
- submit04 no-leak GAT cv180:
  - CV: mean delta `+0.01181221605249876`, wins `5/5`
  - online A1: `0.7554`

Implication:

- The current A1 validation protocol is not sufficiently leaderboard-aligned.
- Next A1 work should focus on validation alignment, temporal/graph split
  stress tests, and conservative changes around the original submit01 baseline.
- Do not resubmit these exact A1 files.

## Rebuilt Online-Aligned Evaluation

### 2026-06-30 A1 stress validation diagnostic

Anchor scores:

- submit01 baseline A1 online: `0.7612`
- submit03 no-GAT reweighted A1 online: `0.7532`
- submit04 no-leak GAT cv180 A1 online: `0.7554`

Purpose:

- Rebuild the A1 offline evaluation around the online direction, not only
  random 5 split mean accuracy.
- First target: identify validation splits where submit03 reweighted is lower
  than submit01 baseline, matching the online result.

New local / remote script:

- `scripts/a1_online_aligned_eval.py`
- Remote copy:
  `/home/huangyk/AFAC2026/scripts/a1_online_aligned_eval.py`

Split suite:

- stratified random seeds: `2026, 7, 19, 42, 123`
- high-degree train-node holdout
- low-degree train-node holdout
- train nodes with many direct edges to test nodes
- train nodes with few direct edges to test nodes
- train nodes with high feature similarity to test nodes

Remote execution:

- PID: `1090977`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_20260630.log`
- JSON output:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_20260630.json`

GPU7 rerun:

- Script: `/home/huangyk/AFAC2026/scripts/a1_online_aligned_eval_gpu7.py`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_gpu7_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_online_aligned_eval_gpu7_20260630.json`
- Status: completed.

GPU7 result:

- Known online delta, submit03 reweighted minus submit01 baseline:
  `-0.008000000000000007`
- All random splits failed to match online direction:
  - `random_seed_2026`: delta `+0.004038364462392696`
  - `random_seed_7`: delta `+0.005552751135790013`
  - `random_seed_19`: delta `+0.007571933366986361`
  - `random_seed_42`: delta `+0.010600706713780883`
  - `random_seed_123`: delta `+0.007067137809187218`
- Stress splits:
  - `degree_high`: delta `-0.03585858585858581`, direction match `true`
  - `degree_low`: delta `-0.04898989898989897`, direction match `true`
  - `test_edge_high`: delta `-0.0015151515151515804`, direction match `true`
  - `test_edge_low`: delta `+0.01565656565656559`, direction match `false`
  - `feature_sim_to_test_high`: delta `+0.006565656565656552`,
    direction match `false`
- Overall direction match rate: `0.3`
- Stress direction match rate: `0.6`
- Stress mean delta: `-0.012828282828282845`

Decision rule:

- A new A1 validation system is useful only if it ranks submit01 baseline above
  the known failed candidates on stress splits.
- Do not promote a future A1 candidate unless it beats submit01 under the
  online-aligned stress suite, not only under random CV.

Current interpretation:

- Random CV is confirmed misleading for A1.
- The promising online-aligned splits are `degree_high`, `degree_low`, and
  `test_edge_high`.
- Do not use `test_edge_low` or `feature_sim_to_test_high` as promotion gates
  until more online examples justify them.
- The next A1 evaluation should use a weighted stress gate centered on
  `degree_high`, `degree_low`, and `test_edge_high`, calibrated so submit01
  beats submit03.

## Core Gate Promotion System

### 2026-06-30 core gate search

Core promotion gate:

- `degree_high`
- `degree_low`
- `test_edge_high`

Rationale:

- These three splits correctly ranked submit01 baseline above submit03
  reweighted, matching online A1.
- Random splits all incorrectly favored submit03.

External method evidence:

- Correct and Smooth / C&S combines shallow predictors with error propagation
  and prediction smoothing, and its authors report that smoothing almost always
  helps while correction is especially useful for Linear/MLP-style predictors.
  Source: https://github.com/CUAI/CorrectAndSmooth
- OGB node property prediction leaderboards use classification accuracy for
  datasets such as ogbn-products and ogbn-arxiv, reinforcing the relevance of
  transductive node-classification protocols rather than generic random CV.
  Source: https://snap-stanford.github.io/ogb-web/docs/leader_nodeprop/
- The C&S paper argues that shallow models plus label-propagation style
  correction/smoothing can match or exceed GNNs on transductive node
  classification. Source: https://openreview.net/forum?id=8E1-f3VhX1o

Adaptation to A1:

- The failed submit03 raised XGB/LGB weight and reduced LP weight. Core gate
  shows this damages high/low degree and test-neighborhood behavior.
- First search should therefore be conservative and LP-heavy, not a bigger
  GBDT/GAT model.
- Candidate must beat submit01 baseline on all three core gates; random CV is
  only diagnostic.

New script:

- Local: `scripts/a1_core_gate_search.py`
- Remote: `/home/huangyk/AFAC2026/scripts/a1_core_gate_search.py`

Remote execution:

- PID: `2126510`
- GPU: `CUDA_VISIBLE_DEVICES=7`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_search_gpu7_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_search_gpu7_20260630.json`

Search space:

- Compare submit01 baseline and submit03 failed reweighted.
- Sweep LP-heavy XGB/LGB/LP configurations:
  - alpha in `0.90, 0.92, 0.95, 0.96, 0.98, 0.99`
  - XGB weight up to `0.30`
  - LGB weight up to `0.16`
  - require LP weight at least `0.60`

Promotion rule:

- Pass only if candidate delta vs submit01 baseline is non-negative on all
  three core gates and positive on at least one.
- If no candidate passes, keep submit01 A1 unchanged and move to C&S-style
  post-processing experiments under the same core gate.

Result:

- Status: completed.
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_search_gpu7_20260630.json`
- Best passing candidate:
  - name: `grid_a0.90_x0.04_l0.02`
  - alpha: `0.90`
  - xgb: `0.04`
  - lgb: `0.02`
  - lp: `0.94`
  - mean core-gate delta: `+0.0148148148148148`
  - min core-gate delta: `+0.0010101010101010166`
  - wins: `3/3`
  - deltas:
    - `degree_high`: `+0.028282828282828243`
    - `degree_low`: `+0.015151515151515138`
    - `test_edge_high`: `+0.0010101010101010166`
- Interpretation:
  - This is the first A1 candidate that passes the online-aligned core gate
    cleanly.
  - It is much more LP-heavy than both submit01 and the failed submit03,
    which matches the core-gate diagnosis that reducing LP weight hurt online.

Full-data generation:

- Script:
  `scripts/a1_submit_lp_heavy_coregate.py`
- Remote output:
  `/home/huangyk/AFAC2026/submission/A1_lp_heavy_coregate_a090_x004_l002_lp094.csv`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_submit_lp_heavy_coregate_gpu7_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_submit_lp_heavy_coregate_gpu7_20260630.json`
- Output rows:
  `2752` including header.
- MD5:
  `e1d87af799cc51f32f30db19be204817`

Online result:

- Packaged in:
  `online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- User-reported Tianchi A1 score:
  `0.7430`
- Decision:
  - Reject this A1 route.
  - The current core gate (`degree_high`, `degree_low`, `test_edge_high`)
    was not sufficient: it ranked the LP-heavy candidate strongly positive
    offline, but online A1 dropped from the submit01 anchor `0.7612` to
    `0.7430`.
  - The A1 offline alignment system must now use submit05 as an additional
    negative calibration sample, not only submit03/submit04.

Updated calibration set:

- submit01 baseline: A1 `0.7612`
- submit03 no-GAT reweighted: A1 `0.7532`
- submit04 no-leak GAT cv180: A1 `0.7554`
- submit05 LP-heavy core-gate: A1 `0.7430`

Implication:

- Old random CV failed because it promoted submit03/submit04.
- The first core-gate system failed because it promoted submit05.
- Next evaluation work must find splits/features that rank all three failed
  A1 variants below submit01, especially submit05.

### 2026-06-30 C&S core gate search

External search and adaptation conclusion:

- Correct & Smooth is the most compatible first enhancement because it keeps
  the current shallow A1 baseline structure and only changes the graph
  post-processing layer.
- The experiment must not use validation labels during correction or
  smoothing. Only the inner-train labels are allowed to anchor propagation.
- Promotion remains tied to the online-aligned core gate:
  `degree_high`, `degree_low`, `test_edge_high`.

New script:

- Local: `scripts/a1_core_gate_cs_search.py`
- Remote: `/home/huangyk/AFAC2026/scripts/a1_core_gate_cs_search.py`

Remote execution:

- Python PID: `2347530`
- GPU: `CUDA_VISIBLE_DEVICES=7`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_cs_search_gpu7_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_cs_search_gpu7_20260630.json`

Search space:

- Start from submit01-style raw XGB/LGB/LP probabilities.
- Test APPNP-style smoothing only:
  - alpha in `0.05, 0.10, 0.20, 0.30`
  - iterations in `10, 20, 50`
- Test Correct & Smooth:
  - alpha in `0.50, 0.70, 0.80, 0.90`
  - iterations in `20, 50, 100`

Promotion rule:

- Pass only if candidate delta vs submit01 baseline is non-negative on all
  three core gates and positive on at least one.
- Prefer candidates with at least two positive gates and mean core-gate delta
  `>= +0.0015`.

Result:

- Status: completed.
- JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_core_gate_cs_search_gpu7_20260630.json`
- Best candidate:
  - name: `correct_smooth_a0.9_i100`
  - mean core-gate delta: `+0.009764309764309734`
  - min core-gate delta: `-0.005555555555555647`
  - wins: `2/3`
  - deltas:
    - `degree_high`: `+0.01717171717171717`
    - `degree_low`: `+0.01767676767676768`
    - `test_edge_high`: `-0.005555555555555647`
- Passing candidates: `0`
- Interpretation:
  - C&S improves degree gates but hurts `test_edge_high`, so it does not pass
    the current online-aligned promotion rule.
  - Do not package this C&S route unless a later bucket-specific version
    protects `test_edge_high`.

## Four-Anchor Alignment Rebuild

### 2026-06-30 submit05 calibration update

New online fact:

- submit05 (`alpha=0.90, xgb=0.04, lgb=0.02, lp=0.94`) scored A1 `0.7430`.
- This is worse than submit01 by `-0.0182`, worse than submit03 by `-0.0102`,
  and worse than submit04 by `-0.0124`.

Old gate decisions now invalidated:

- Random CV / random 5 split is rejected as a promotion gate because it
  promoted submit03 and submit04 while online A1 dropped.
- The first core gate (`degree_high`, `degree_low`, `test_edge_high`) is also
  rejected as a promotion gate because it promoted submit05 with mean delta
  `+0.0148148148148148` and wins `3/3`, while online A1 collapsed to `0.7430`.
- C&S under the same old core gate remains rejected; it had no passing
  candidate and the gate itself is now insufficient.

New alignment script:

- Local: `scripts/a1_four_anchor_alignment.py`
- Purpose:
  - Treat A1 validation as a four-anchor ranking problem:
    `submit01 > submit04 > submit03 > submit05` by online A1.
  - Audit archived A1 submissions on test-node structural buckets.
  - Evaluate cheap XGB/LGB/LP anchors (`submit01`, `submit03`, `submit05`)
    over a broader split suite and score each split by pairwise direction
    match, Spearman/Pearson correlation, `submit01` top, and submit05 bottom.
  - Keep submit04 as a required negative online anchor and recorded GAT
    failure unless a later run explicitly recomputes GAT.

Local audit-only run:

- Command:
  `python scripts\a1_four_anchor_alignment.py --audit-only --out logs/a1_parallel/a1_four_anchor_alignment_audit_20260630.json`
- JSON:
  `logs/a1_parallel/a1_four_anchor_alignment_audit_20260630.json`
- Overall test prediction disagreement vs submit01:
  - submit03: `0.05597964376590331`
  - submit04: `0.062159214830970554`
  - submit05: `0.0985096328607779`
- Highest submit05 disagreement buckets:
  - `degree_balance` bucket `1` (`-0.1823` to `0.0`): `0.31017369727047145`
  - `degree` bucket `0` (`0` to `1`): `0.2350187265917603`
  - `train_edges` bucket `0` (`0` to `2`): `0.15574263379434755`
  - `test_edges` bucket `0` (`0` to `1`): `0.1175430844012373`

Interpretation:

- submit05 changed far more test predictions than submit03/submit04, mainly
  on low-degree or weakly train-connected test nodes.
- The old core gate focused on train-node `degree_high`, `degree_low`, and
  `test_edge_high`; it did not explicitly protect the low test-degree /
  low train-edge region where submit05 deviated most.
- Future A1 gates should include split families or bucket penalties that
  stress low-degree, low-train-edge, low-test-edge, and near-balanced
  in/out-degree nodes, and should only be trusted if they rank the known
  anchors in the online order.

Remote full split audit:

- Remote script: `/home/huangyk/AFAC2026/scripts/a1_four_anchor_alignment.py`
- PID: `2901690`
- GPU: `CUDA_VISIBLE_DEVICES=7`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_four_anchor_alignment_gpu7_20260630.log`
- PID file:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_four_anchor_alignment_gpu7_20260630.pid`
- JSON target:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_four_anchor_alignment_gpu7_20260630.json`
- Status when launched: running; first split `random_seed_2026` started.

Proposed promotion protocol:

- Do not promote from random CV, robust 5 split, or the old three-way core
  gate alone.
- First require the chosen split family to reproduce the known anchor ordering:
  submit01 must be top, submit05 must be bottom, and pairwise direction match
  should be perfect or near-perfect for cheap anchors.
- Then evaluate any new candidate against submit01 on the aligned split
  families only, with a veto if the candidate creates large prediction shifts
  in the fragile buckets identified above.
- Until the full audit produces an aligned family, the safest A1 remains
  submit01 baseline.

## 2026-06-30 A1 Anchor-Safe SIGN/Meta Experiment

Failure diagnosis:

- Random CV is no longer a valid A1 promotion gate: it promoted submit03 and
  submit04, both below submit01 online.
- The first online-aligned core gate is also invalid: it promoted submit05,
  which dropped to A1 `0.7430`.
- The four-anchor disagreement audit shows submit05 differs most from
  submit01 in low-support / fragile regions:
  low degree, low train edges, low test edges, and `degree_balance` near zero.
- Therefore the next experiment treats submit01 as the hard fallback surface
  and uses submit03/04/05 disagreement to define no-change regions.

New script:

- Local: `scripts/a1_anchor_safe_sign_meta.py`
- Remote: `/home/huangyk/AFAC2026/scripts/a1_anchor_safe_sign_meta.py`

Remote execution:

- PID: `3330288`
- GPU: `CUDA_VISIBLE_DEVICES=7`
- Log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.log`
- PID file:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.pid`
- Launch JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.launch.json`
- Result JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.json`
- Candidate CSV, diagnostic only:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_safe_sign_meta_candidate_gpu7_20260630.csv`

Experiment idea:

- SIGN-style multi-hop graph features:
  1/2/3-hop feature propagation plus directed and undirected multi-hop label
  distributions are fed to XGB/LGB.
- LP/C&S-style candidates:
  APPNP smoothing and C&S post-processing are tested only as gated probability
  candidates, never as direct submissions.
- Anchor-safe candidate construction:
  rows where any failed anchor differs from submit01, or where graph support is
  fragile, are forced to keep submit01-style predictions. Candidate changes are
  allowed only inside the intersection where submit03/04/05 all agree with
  submit01 and support buckets are not fragile.

晋级规则:

- Do not promote from random split gains.
- Prefer configs that appear in top diagnostics on fully aligned cheap-anchor
  splits if any exist.
- Full test candidate must change zero fragile rows.
- Full candidate overall disagreement from submit01 must be below the closest
  failed anchor disagreement from submit01.
- Reject if it changes no rows, or if it becomes as globally different from
  submit01 as submit05.
- Even if the screen passes, only a logs candidate is produced; no
  `submission/A1.csv` or Tianchi package is generated by this run.

## 2026-07-01 A1 Positive-Signal Safety Screen

Context:

- The new `in_degree_high` + core-gate search produced apparently strong
  offline positives for LP-heavy configurations around `alpha=0.90`.
- Because submit05 was also an LP-heavy route and failed online with A1
  `0.7430`, these positives were screened against submit01 and failed anchors
  submit03, submit04, and submit05 before any package promotion.

Generated diagnostic candidates:

- Remote generation log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_safety_candidate_generation_20260701.json`
- Remote safety screen:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_positive_signal_safety_screen_20260701.json`
- Candidate CSVs:
  `/home/huangyk/AFAC2026/logs/a1_parallel/safety_candidates_20260701/`

Screened configs:

- `frac012_best`: `alpha=0.90, xgb=0.04, lgb=0.12, lp=0.84`
- `frac018_best`: `alpha=0.90, xgb=0.02, lgb=0.04, lp=0.94`
- `frac024_best`: `alpha=0.90, xgb=0.04, lgb=0.00, lp=0.96`

Safety result:

- All three configs pass the local `in_degree_high`, `degree_high`,
  `degree_low`, and `test_edge_high` gates.
- All three are rejected or held because their full-test predictions closely
  reproduce the failed submit05 LP-heavy online pattern.
- The strongest-looking offline config, `frac024_best`, changes `10.07%` of
  rows vs submit01, but has only `0.58%` disagreement vs submit05 and `95.67%`
  of changed rows use the same label as submit05.
- The changes concentrate in fragile low-support nodes:
  `degree_low` change rate `23.88%`, `train_edge_zero` `36.32%`, and
  `degree_zero` `43.18%`.

Decision:

- Do not package these A1 LP-heavy positive-signal configs.
- Treat the old core gates plus `in_degree_high` as useful diagnostics but not
  sufficient promotion rules.
- Keep submit01 as the A1 online anchor.
- Future A1 improvements should be tiny submit01-local corrections and must
  avoid following submit05 labels on changed rows.

## 2026-07-01 A1 Train/Test EDA and Next Routes

Remote EDA:

- Result JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_train_test_eda_20260701.json`

Key data facts:

- Nodes: `13752`; train: `11001`; test: `2751`.
- Directed edges: `27995`; undirected graph nnz: `55194`.
- Train graph homophily on labeled-labeled undirected edges: `0.789996`.
- Train 1-hop neighbor-majority label accuracy: `0.848263`.
- Test graph support is highly uneven:
  - degree zero rate: `21.05%`;
  - in-degree zero rate: `51.47%`;
  - train-neighbor zero rate: `25.52%`;
  - test-edge zero rate: `56.85%`.

Anchor disagreement diagnosis:

- Failed anchors differ from submit01 mainly on low-support rows:
  - submit05 all-row diff vs submit01: `9.85%`;
  - submit05 `degree_low` diff: `23.35%`;
  - submit05 `train_edge_zero` diff: `35.76%`;
  - submit05 `degree_zero` diff: `42.49%`.
- In high-support rows the failed anchors are much closer to submit01:
  - submit05 `in_degree_high` diff: `1.13%`;
  - submit05 `test_edge_high` diff: `1.52%`.

Interpretation:

- A1 has strong graph homophily, so graph information is valuable.
- The online failures are not proof that LP/graph smoothing is useless; they
  show that global LP-heavy reweighting changes too many fragile low-support
  nodes.
- Future A1 candidates should not be global reweights. They should be
  submit01-local corrections with strict no-change rules on `degree_low`,
  `train_edge_zero`, and `degree_zero` unless confidence is extremely high.

Next route design:

1. `A1_local_high_support_correction`
   - Keep submit01 for all rows by default.
   - Allow changes only when:
     `in_degree_high` or `test_edge_high` is true,
     train-neighbor majority is strong,
     and LP/GBDT alternatives agree with high margin.
   - Target churn: below `1%`.

2. `A1_low_support_freeze_plus_calibration`
   - Explicitly freeze `degree_zero`, `train_edge_zero`, and extreme
     `degree_low` rows to submit01.
   - Search only calibration thresholds on medium/high support rows.
   - This directly prevents repeating submit05.

3. `A1_anchor_disagreement_meta_gate`
   - Use submit03/04/05 disagreement as a risk feature.
   - Penalize any candidate row whose proposed label equals submit05 while
     differing from submit01.
   - Promote only changes that are unlike all failed anchors.

4. `A1_component_homophily_micro_fix`
   - For nodes in large train-connected components, use component-local label
     statistics and neighbor purity.
   - Do not alter tiny components with no or few training labels.
   - This uses the strong homophily signal without applying global smoothing.

Promotion gates for all next A1 routes:

- Changed rate vs submit01 should usually be below `1%` to `2%`.
- Changed rows equal to submit05 labels should be low, preferably below `30%`.
- No large concentration of changes in `degree_low`, `train_edge_zero`, or
  `degree_zero`.
- Candidate must not lose on `in_degree_high`, but this is only a necessary
  condition, not sufficient.

Remote execution launched:

- Script:
  `/home/huangyk/AFAC2026/scripts/a1_local_route_explore.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`
- Routes:
  - `local_high_support`
    - PID: `724831`
    - log:
      `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/local_high_support.log`
  - `low_support_freeze`
    - PID: `724833`
    - log:
      `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/low_support_freeze.log`
  - `anchor_disagreement_meta`
    - PID: `724835`
    - log:
      `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/anchor_disagreement_meta.log`
  - `component_homophily_micro`
    - PID: `724837`
    - log:
      `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/component_homophily_micro.log`

Initial status:

- All four processes running.
- GPU7 observed utilization: `99%`.
- Current stage: first validation split `in_degree_high`.

Completion result:

- All four jobs completed on GPU7.
- Result JSONs:
  - `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/a1_local_high_support_result.json`
  - `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/a1_low_support_freeze_result.json`
  - `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/a1_anchor_disagreement_meta_result.json`
  - `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_20260701/a1_component_homophily_micro_result.json`

Observed results:

- `local_high_support`: hold; changed rows vs submit01 `0`; mean delta `0`.
- `low_support_freeze`: hold; changed rows vs submit01 `0`; mean delta `0`.
- `anchor_disagreement_meta`: hold; changed rows vs submit01 `0`; mean delta `0`.
- `component_homophily_micro`: hold; changed rows vs submit01 `0`; mean delta `0`.

Interpretation:

- The safety design worked in the sense that it avoided submit05-like risky
  changes.
- The thresholds were too conservative: every route collapsed to submit01 and
  therefore cannot improve online.
- This is still useful because it brackets the search space:
  global LP-heavy is too risky, while the first local correction gate is too
  strict.

Next adjustment:

- Keep the low-support freeze rule.
- Relax only one condition at a time:
  - margin advantage threshold from `0.02` to `0.005`;
  - neighbor purity from `0.80/0.82` to `0.70`;
  - allow `seed_edges >= 1` for high in-degree rows.
- Target changed rate should be `0.3%` to `1.0%`, not `0%` and not `10%`.
- Continue vetoing rows that match submit05 labels when they differ from
  submit01.

## 2026-07-01 A1 EDA-Driven Local Routes v2

Purpose:

- Use the EDA facts directly instead of generic local gates.
- Preserve submit01 as the default prediction surface.
- Force changed rate into a small capped region so candidates do not collapse
  to `0%` changes or expand to submit05-like `10%` changes.

Routes:

- `eda_high_support_cap`
  - high `in_degree`, high `test_edge`, or high degree;
  - relaxed margin gain `>=0.005`;
  - neighbor purity `>=0.70`;
  - cap changed rate around `0.6%`.
- `eda_neighbor_purity_cap`
  - neighbor-majority override only when local purity is strong;
  - cap changed rate around `0.5%`.
- `eda_medium_support_cap`
  - medium/high support rows, not fragile low-support rows;
  - cap changed rate around `0.4%`.
- `eda_antifail_cap`
  - relaxed alternative-model correction with submit05-label veto;
  - cap changed rate around `0.8%`.

Remote execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/a1_local_route_explore.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_v2_20260701`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`
- PIDs:
  - `eda_high_support_cap`: `787618`
  - `eda_neighbor_purity_cap`: `787620`
  - `eda_medium_support_cap`: `787622`
  - `eda_antifail_cap`: `787624`
- Initial status:
  all four running, GPU7 utilization observed at `99%`, first split
  `in_degree_high`.

## 2026-07-02 A1 Submit01 Anchor Replay Gate

Purpose:

- Stop treating random offline-positive A1 routes as candidates.
- Explain why submit03/submit04/submit05 all failed online compared with
  submit01.
- Convert the explanation into hard gates before any new A1 experiment.

Server artifact:

- Script:
  `/home/huangyk/AFAC2026/scripts/a1_anchor_bucket_replay.py`
- Result:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_bucket_replay_20260702.json`

Findings:

- `submit03_reweighted`:
  - changed rows vs submit01: `154`
  - low-support changed share: `85.7%`
  - submit05-label overlap among changed rows: `81.8%`
  - online A1: `0.7532`
- `submit04_gat_cv180`:
  - changed rows vs submit01: `171`
  - low-support changed share: `86.5%`
  - submit05-label overlap among changed rows: `64.9%`
  - online A1: `0.7554`
- `submit05_lp_heavy`:
  - changed rows vs submit01: `271`
  - low-support changed share: `92.6%`
  - online A1: `0.7430`

Decision:

- Current A1 anchor remains submit01 `0.7612`.
- Do not launch another global-weight / LP-heavy / GAT-blend route unless it
  shows a changed-bucket shape that is explicitly different from submit03/04/05.
- Required A1 gates before packaging:
  - changed rows are not dominated by `degree_zero`, `train_edge_zero`, or
    `component_train_zero`;
  - `in_degree_high` is reported separately;
  - changed labels do not heavily overlap submit05 failed labels;
  - the experiment states which high-support bucket it expects to improve.

## 2026-07-02 A1 Gated Micro-Correction Run

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a1_gated_micro_20260702.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gated_micro_20260702`
- Row-risk matrix:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gated_micro_20260702/a1_row_risk_table_20260702.csv`
- Summary:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gated_micro_20260702/summary.json`

Candidates:

- `a1_s1_indegree_train_neighbor_top40`
  - changed rows: `0`
  - gate: `hold`
- `a1_s2_component_majority_top40`
  - changed rows: `0`
  - gate: `hold`
- `a1_s3_failed_disagree_graph_supported_top30`
  - changed rows: `7`
  - low-support changed rows: `0`
  - submit05 overlap among changed rows: `0.0`
  - `in_degree_high` changed rows: `2`
  - gate: `pass`
  - candidate CSV:
    `/home/huangyk/AFAC2026/logs/a1_parallel/gated_micro_20260702/a1_s3_failed_disagree_graph_supported_top30.csv`
- `a1_s4_safe_cs_like_top60`
  - changed rows: `0`
  - gate: `hold`

Decision:

- This run found one safe but extremely small A1 candidate.
- It is not enough to replace the A1 anchor by itself.
- If packaged, it should be tested as `submit01 + 7-row safe correction`,
  with A2 fixed to the current anchor, so the online attribution remains clean.

Online result:

- `submit_11_a1_s3_7row_a2_v20_anchor`
  - A1: `0.7605`
  - A2: `0.5003`
  - Decision: reject `a1_s3_failed_disagree_graph_supported_top30`.
  - Reason: even though it changed only `7` high-support rows and avoided
    submit05 labels, it hurt submit01 by `-0.0007`.

Important follow-up from `submit_12`:

- `submit_12_a1_submit01_a2_r1_embedding_len1` unexpectedly reported A1
  `0.7630`.
- Root cause:
  - The package used server `submission/A1.csv`, which is identical to
    `submission/A1_gat.csv`, not original submit01.
  - MD5: `c247d7225ee0069d5eb418f84d70e6a0`.
  - It differs from original submit01 by `21` rows.
- Attribution vs submit01:
  - changed rows: `21`
  - online A1 delta: `+0.0018`
  - low-support changed rows: `11`
  - overlap with submit03 / submit04 / submit05 labels among changed rows:
    `5 / 7 / 12`
  - changed buckets:
    - degree: `degree_zero=9`, `degree_low=5`, `degree_mid=3`,
      `degree_high=4`
    - in-degree: `in_degree_zero=14`, `in_degree_low=2`,
      `in_degree_mid=3`, `in_degree_high=2`
    - train-edge: `train_edge_zero=11`, `train_edge_mid=8`,
      `train_edge_high=2`
    - component-train: `component_train_zero=9`,
      `component_train_high=12`
- Revised A1 lesson:
  - The old rule "never touch low-support rows" is too strict.
  - What failed was large low-support / submit05-like movement.
  - A tiny GAT-style correction can improve online even when some rows are
    low-support.
  - New gate should allow small low-support movement if total changed rows are
    very low and the pattern is not a broad submit05-like rewrite.

Updated A1 status:

- New strongest online-confirmed A1 file:
  `/home/huangyk/AFAC2026/submission/A1_gat.csv`
- Online A1:
  `0.7630`

## 2026-07-02 A1 GAT Follow-Up Parallel Exploration

Purpose:

- Use the new online-positive `A1_gat.csv` as the analysis center.
- Generate four attributable candidates to isolate whether the gain comes from
  low-support rows, high-support rows, non-submit05 rows, or small expansion.
- No package was submitted; these are candidates for later single-variable
  online tests.

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a1_gat_followup_20260702.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gat_followup_20260702`
- Summary:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gat_followup_20260702/summary.json`
- Attribution table:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gat_followup_20260702/a1_gat_21row_attribution.csv`

Candidates:

- `a1_gat_low_support_only_11rows`
  - changed rows: `11`
  - low-support changed rows: `11`
  - submit05 overlap rate: `0.273`
  - purpose: isolate whether `A1_gat` gain mainly comes from low-support rows.
- `a1_gat_high_support_only_10rows`
  - changed rows: `10`
  - low-support changed rows: `0`
  - submit05 overlap rate: `0.900`
  - purpose: isolate high-support rows; risk is very high submit05 overlap.
- `a1_gat_no_submit05_overlap`
  - changed rows: `9`
  - low-support changed rows: `8`
  - submit05 overlap rate: `0.000`
  - purpose: test whether the non-submit05 part of `A1_gat` carries the gain.
- `a1_gat_plus_sub04_micro`
  - changed rows: `31`
  - low-support changed rows: `11`
  - submit05 overlap rate: `0.387`
  - `in_degree_high` changed rows: `6`
  - purpose: small extension of `A1_gat` using submit04-supported rows.

Current preference before online testing:

- Most diagnostic: `a1_gat_low_support_only_11rows` and
  `a1_gat_no_submit05_overlap`.
- Higher risk: `a1_gat_high_support_only_10rows` due to `90%` submit05 overlap.
- Expansion candidate: `a1_gat_plus_sub04_micro`, but only after ablations
  clarify which part of `A1_gat` is positive.

Completion result:

- All four direct EDA routes completed; GPU7 returned idle.
- Result directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_direct_20260701`
- Split-level signals:
  - `direct_component_top05`: mean delta `+0.000505`, wins `2/3`.
  - `direct_high_support_neighbor`: mean delta `+0.000337`, wins `2/3`.
  - `direct_neighbor_top03`: mean delta `+0.000168`, wins `1/3`.
  - `direct_neighbor_top06`: mean delta `+0.000168`, wins `1/3`.
- Full-test safety:
  - All four full CSVs changed `0` rows vs submit01.
  - All four MD5s are `305e07ebf5015a4641f10479556ea2f3`, identical to
    submit01-equivalent output.

Decision:

- Do not package these candidates despite `package_candidate_ok` appearing in
  the JSON. The decisive safety metric is `changed_vs_submit01 = 0`.
- Direct EDA does show tiny aligned validation gains, especially on
  `test_edge_high`, but the test-time rules still produce no real submission
  changes.
- Next A1 attempt should first audit candidate availability on the test set:
  count rows satisfying each EDA rule before requiring veto/cap. Then relax the
  row-generation rule, not only the cap.

## 2026-07-02 A1 Direct EDA Candidate Availability Audit

Remote audit files:

- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_direct_eda_candidate_availability_20260702.json`
- `/home/huangyk/AFAC2026/logs/a1_parallel/a1_direct_eda_non_submit05_candidate_audit_20260702.json`

Findings:

- Strict high-support neighbor rules produce no useful full-test candidates:
  neighbor majority already equals submit01 in those regions.
- The first relaxed rules find at most `1-2` rows, but all such rows equal
  submit05 labels and were removed by the submit05 veto.
- There are `798` neighbor-majority candidates that differ from both submit01
  and submit05, but they are mostly very fragile:
  - `72.43%` are degree-zero;
  - `87.59%` have zero train edges;
  - `86.59%` have zero in-degree;
  - neighbor purity max is only `0.5`.

Interpretation:

- High-support graph evidence is already largely absorbed by submit01.
- The remaining non-submit05 neighbor candidates are mostly low-support and
  risky.
- The only defensible next trial is a tiny no-veto micro-change route using
  the earlier split-positive rules, plus a very small sparse top-k diagnostic.

## 2026-07-02 A1 Direct EDA v3

Routes:

- `direct_component_top05_noveto`
  - component/neighbor route without submit05 veto;
  - expected full changes around `1-2` rows.
- `direct_high_support_neighbor_noveto`
  - high-support neighbor route without submit05 veto;
  - expected full changes around `1` row.
- `direct_relaxed_sparse_top05`
  - non-submit05 sparse top-k diagnostic;
  - cap around `0.2%`.
- `direct_relaxed_sparse_top10`
  - non-submit05 sparse top-k diagnostic;
  - cap around `0.4%`.

Remote execution:

- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_direct_v3_20260702`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`
- PIDs:
  - `direct_component_top05_noveto`: `2867650`
  - `direct_high_support_neighbor_noveto`: `2867654`
  - `direct_relaxed_sparse_top05`: `2867658`
  - `direct_relaxed_sparse_top10`: `2867662`
- Initial status:
  all four running, GPU7 utilization observed at `99%`.

Completion result:

- All four v3 jobs completed; GPU7 returned idle.
- Result directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_direct_v3_20260702`
- `direct_component_top05_noveto`
  - mean delta `+0.000337`, wins `1/3`;
  - full changes vs submit01: `2` rows (`0.073%`);
  - changed rows equal submit05: `100%`;
  - decision: hold.
- `direct_high_support_neighbor_noveto`
  - mean delta `+0.000337`, wins `1/3`;
  - full changes vs submit01: `1` row (`0.036%`);
  - changed rows equal submit05: `100%`;
  - decision: hold.
- `direct_relaxed_sparse_top05`
  - mean delta `-0.000337`, wins `0/3`;
  - full changes vs submit01: `6` rows (`0.218%`);
  - changed rows equal submit05: `0%`;
  - decision: hold.
- `direct_relaxed_sparse_top10`
  - mean delta `0.0`, wins `1/3`;
  - full changes vs submit01: `11` rows (`0.400%`);
  - changed rows equal submit05: `0%`;
  - decision: hold.

Interpretation:

- The only positive direct-neighbor signals are exactly submit05-like, even
  when they touch just `1-2` rows.
- Non-submit05 sparse neighbor changes are safer but have negative or unstable
  validation deltas.
- A1 EDA-neighbor correction is not ready for packaging.
- Current best A1 remains submit01.

Completion result:

- All four v2 jobs completed; GPU7 returned idle.
- Result directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_v2_20260701`
- `eda_antifail_cap`:
  - mean delta `0`;
  - split changed rates up to `0.1515%`;
  - full candidate changed rows vs submit01: `0`.
- `eda_high_support_cap`:
  - mean delta `0`;
  - split changed rates up to `0.1010%`;
  - full candidate changed rows vs submit01: `0`.
- `eda_medium_support_cap`:
  - mean delta `0`;
  - full candidate changed rows vs submit01: `0`.
- `eda_neighbor_purity_cap`:
  - mean delta `+0.000168`;
  - wins `1/3`;
  - only `test_edge_high` improved by `+0.000505`;
  - full candidate changed rows vs submit01: `0`.

Decision:

- No v2 candidate is useful for submission because all full CSVs are identical
  to submit01 (`changed_vs_submit01 = 0`).
- The weak positive `eda_neighbor_purity_cap` split signal is diagnostic only.
- Next route should not rely only on probability-model disagreement, because
  the submit01 full-data surface already absorbs those changes.
- To make EDA useful, the next experiment should directly generate candidate
  rows from neighbor-purity/component evidence on the test set, then apply a
  fixed top-k cap, instead of requiring alternative LP/GBDT predictions to
  already differ from submit01.

## 2026-07-01 A1 Direct EDA Candidate Routes

Purpose:

- Test the EDA signal directly.
- Do not require LP/GBDT alternatives to differ from submit01 first.
- Generate candidate labels from graph-neighbor majority / component evidence.
- Keep submit01 as fallback and apply fixed top-k caps.
- Continue vetoing submit05-like labels.

Routes:

- `direct_neighbor_top03`
  - high-confidence neighbor-majority correction;
  - purity `>=0.82`, seed edges `>=2`;
  - cap changed rate around `0.3%`.
- `direct_neighbor_top06`
  - relaxed neighbor-majority correction;
  - purity `>=0.76`, seed edges `>=1`;
  - cap changed rate around `0.6%`.
- `direct_component_top05`
  - neighbor-majority correction only in sufficiently large components with
    enough train labels;
  - cap changed rate around `0.5%`.
- `direct_high_support_neighbor`
  - high in-degree / high test-edge / high-degree neighbor correction;
  - cap changed rate around `0.7%`.

Remote execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/a1_local_route_explore.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a1_parallel/local_routes_direct_20260701`
- GPU:
  `CUDA_VISIBLE_DEVICES=7`
- PIDs:
  - `direct_neighbor_top03`: `849204`
  - `direct_neighbor_top06`: `849206`
  - `direct_component_top05`: `849208`
  - `direct_high_support_neighbor`: `849210`
- Initial status:
  all four running, GPU7 utilization observed at `99%`, first split
  `in_degree_high`.
