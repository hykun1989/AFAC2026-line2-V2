# Current Baseline

Updated: 2026-07-01

This file is the source of truth for the current best A-board starting point.

## Agent A-Board Anchor Policy

`scripts/run_experiment_agent.py` now treats current online-confirmed A-board
best files as historical experiment anchors when `--prefix A`.

- A1 anchor: `online_submissions/2026-06-29/submit_01_best_start/A1.csv`,
  reported online A1 `0.7612`.
- A2 anchor:
  `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/A2.csv`,
  reported online A2 `0.5003`.
- The selected anchor, source path, online score, and reason are written to
  `trajectory_A1/A2.json` and `agent_manifest.json`.
- B-board runs ignore these A-board anchors and use generated single-process
  candidates. Use `--disable-online-anchors` to force generated candidates on
  A-board as well.

## Persistent Validation Lessons

A1:

- `in_degree_high` is a high-value online-alignment validation slice.
- It is not a model route; it is a gate for judging whether A1 candidates are
  safer than the failed submit03/submit04/submit05 routes.
- Future A1 candidates must be checked against `in_degree_high` before
  packaging.

## Submission Package

Current starting package:

- `online_submissions/2026-06-29/submit_01_best_start/prediction_2026-06-29_submit01_best_start.zip`

The package contains:

- `A1.csv`
- `A2.csv`

Both files passed local format validation.

## A1 Best Method

Current file:

- `submission/A1.csv`

Task:

- Product classification / graph node classification.

Technical route:

- Sparse node attributes.
- Graph label distribution features.
- Multi-hop / SGC-style graph propagated features.
- XGBoost multi-class classifier, multi-seed.
- LightGBM multi-class classifier, multi-seed.
- Label Propagation on the graph.
- Final probability fusion: XGBoost + LightGBM + Label Propagation.

Best recorded internal validation:

- Accuracy: `0.7708228167592125`

Best recorded fusion:

- `xgb_weight = 0.16`
- `lgbm_weight = 0.06`
- `label_propagation_weight = 0.78`
- Seeds: `[2026, 7, 19]`

Important references:

- Local result log: `logs/trajectory_A1.json`
- Local manifest: `submission/manifest.json`

## A2 Best Method

Current online-effective A2 candidate:

- File: `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- MD5: `f0a02d7fce490679543ee5fe3a18c86f`
- Generator: `/home/huangyk/AFAC2026/scripts/submit_v20_fusion.py`
- Method: v15/current production ranker fused with base, cold student, GRU,
  and two-stage rank lists.
- Fusion weights: `v15=0.8`, `base=0.2`, `student=8.0`, `gru=0.1`,
  `two_stage=0.8`.
- Online submit04 A2 score reported on 2026-06-30: `0.5003`.
- Status: promote as the current best A2 route for the next package, unless a
  later online submission disproves it.

Previous packaged A2 baseline:

Current file:

- `submission/A2.csv`
- Same content as `submission/A2_v15.csv`

MD5:

- `beb2b23a389f928bf4412ab4e5ac39ac`

Remote source:

- Script: `/home/huangyk/AFAC2026/scripts/submit_v15.py`
- Run log: `/home/huangyk/AFAC2026/logs/v15_run.log`
- Evaluation log: `/home/huangyk/AFAC2026/logs/eval_v15.log`

Technical route:

- Production statistical/rule ranker.
- Cold-start LR and cold-start XGB.
- Sequence XGB with sparse-history augmentation.
- Cold-start knowledge distillation student model.
- GRU4Rec for users with history.
- Bucket-adaptive rank fusion.

Detailed pipeline:

1. Production pipeline generates base predictions for all users.
2. Empty-history users:
   - Load PyTorch student model: `models/cold_student.pt`.
   - Input: one-hot user profile features.
   - Output: target item scores over 235 target items.
   - Fuse base ranking and student ranking with student weight `5.0`.
3. Non-empty-history users:
   - Train GRU4Rec using augmented sparse-history training.
   - Architecture: item embedding + BiGRU + user feature dense layers + dense item scorer.
   - Fuse base ranking and GRU ranking with adaptive weights:
     - `len1 = 1.5`
     - `len2_3 = 1.0`
     - `len4p = 0.8`
4. Output top-10 item IDs per user.

Base production weights in v15:

- Cold users:
  - `user = 0.05`
  - `user_pair = 0.2`
  - `user_group = 5.0`
  - `pop = 0.4`
  - `group_pop = 1.0`
- History users:
  - `last = 3.0`
  - `seq = 1.2`
  - `count = 0.7`
  - `seen_self = 12.0`
  - `user = 0.25`
  - `user_pair = 0.1`
  - `user_group = 0.15`
  - `item_feature = 0.02`
  - `pop = 0.4`
  - `signature = 5.5`

Known validation / online references:

- `logs/eval_v15.log` reports V7-style offline NDCG `0.5053` and known V7 online `0.4947`.
- `A2_v15.csv` is the current best packaged A2 output used as the starting baseline.

Packaging note:

- Remote `submission/prediction_v15.zip` is only 22 bytes because the remote run failed while zipping due to missing remote `submission/A1.csv`.
- Remote `submission/A2_v15.csv` was generated successfully.
- Local package combines local best `A1.csv` with matching v15 `A2.csv`.

## Online Results And Candidate Status

Latest packaged candidate:

- Version:
  `submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- Local directory:
  `online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket`
- Zip:
  `online_submissions/2026-06-30/submit_05_a1_lpheavy_coregate_a2_v21_bucket/prediction_2026-06-30_submit05_a1_lpheavy_coregate_a2_v21_bucket.zip`
- Package MD5:
  `d6df17c16676b20972f2f7d4186266de`
- A1:
  - `A1_lp_heavy_coregate_a090_x004_l002_lp094.csv`
  - MD5: `e1d87af799cc51f32f30db19be204817`
  - Method: LP-heavy XGB/LGB/LP core-gate candidate.
  - Config: `alpha=0.90, xgb=0.04, lgb=0.02, lp=0.94`
  - Core-gate mean delta: `+0.0148148148148148`, wins `3/3`.
- A2:
  - `A2_v21_bucket_fusion.csv`
  - MD5: `a1fe68595438ca07786b51f5c1055de3`
  - Method: v21 bucket-specific fusion over v15/base/student/GRU/two-stage
    rank lists.
  - Validation best: `0.5088177135441782`.
- Local format validation: passed.
- Online result reported by user:
  - A1: `0.7430`
  - A2: `0.5003`
- Decision:
  - A1 rejected. The LP-heavy core-gate candidate underperformed the submit01
    A1 anchor `0.7612` by `-0.0182`.
  - A2 neutral. v21 bucket fusion matched v20 online A2 `0.5003` but did not
    improve it.
  - Do not promote submit05 as a new baseline.

Latest A2-only candidate:

- Version:
  `A2_v22_covis_short_w010_top3`
- Remote file:
  `/home/huangyk/AFAC2026/submission/A2_v22_covis_short_w010_top3.csv`
- Local file:
  `submission/A2_v22_covis_short_w010_top3.csv`
- MD5:
  `9b41862a10bdab0815f25e6c681a9881`
- Method:
  v20 fusion output plus conservative co-visitation/session-kNN rerank for
  `len1` and `len2_3` only.
- Config:
  - protect v20 top 3
  - co-vis weight `0.1`
  - do not change `empty` or `len4p`
- Multi-seed validation:
  - mean delta `+0.0033240672908027903`
  - wins `5/5`
  - `len1 +0.0032932993388712474`
  - `len2_3 +0.006795778787596407`
  - `empty 0.0`
  - `len4p 0.0`
- Online result:
  pending.

Online confirmed best A1 baseline:

- `submit_01_best_start`: A1 online score appears to be `0.7612`.
- Evidence:
  - `赛题与数据.txt` defines final score as
    `0.5 * Score_cls + 0.5 * Score_ndcg`.
  - submit01 uses A2 v15/current, whose recorded A2 online reference is
    `0.4947`.
  - Therefore `0.7612` cannot be the final total score; it is best treated as
    the A1 split score.
- Inferred submit01 final score, if A2=`0.4947`:
  `(0.7612 + 0.4947) / 2 = 0.62795`.

Failed online candidate:

- `submit_02_a1_noleak_gat_a2_v15`: online score `0.7601`
- A2 was byte-identical to v15/current, so the regression came from A1.
- Cause assessment: the single-split no-leak GAT A1 improvement did not
  generalize online. The full-data submit script used test pseudo-label GAT,
  which is riskier than the validation route.
- Do not promote submit02.

Rejected A1 enhancement candidate from submit03:

- File generated on remote:
  `/home/huangyk/AFAC2026/submission/A1_reweighted_xgb_lgb_lp_alpha098.csv`
- MD5: `62ab1a9c14354d58dcbce58a19a2f407`
- Method: XGBoost + LightGBM + Label Propagation, no GAT.
- Config:
  - `alpha = 0.98`
  - `xgb = 0.34`
  - `lgb = 0.08`
  - `lp = 0.50`
- Robust 5 split CV:
  - mean baseline fixed: `0.7463907117617364`
  - mean candidate fixed: `0.7527511357900051`
  - mean delta: `+0.006360424028268552`
  - delta std: `0.003164548817497684`
  - wins: `5/5`
- Online A1 score reported by user on 2026-06-30: `0.7532`.
- Status: do not promote. Despite 5 split wins, the online A1 score was lower
  than the current baseline and lower than expected from CV.

Rejected aggressive A1 candidate:

- Method: no-leak GAT + XGB/LGB/LP.
- Full 5 split robust CV:
  - mean baseline fixed: `0.7463907117617364`
  - mean no-leak GAT fixed: `0.7582029278142353`
  - mean delta: `+0.01181221605249876`
  - delta std: `0.0055251482251436656`
  - wins: `5/5`
- Per split deltas:
  - split `2026`: delta `+0.010600706713780994`
  - split `7`: delta `+0.010095911155981852`
  - split `19`: delta `+0.005047955577990981`
  - split `42`: delta `+0.020191822311963592`
  - split `123`: delta `+0.013124684502776374`
- Packaged in submit04 as:
  `/home/huangyk/AFAC2026/submission/A1_noleak_gat_cv180_alpha098.csv`
- Online submit04 A1 score reported on 2026-06-30: `0.7554`.
- Status: do not promote. Despite strong 5 split CV, the online score dropped.
  The GAT pseudo-label/full-data distribution path is still not robust enough
  for the public leaderboard.

Current A2 enhancement candidate for submit03:

- Target output:
  `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- Generator:
  `/home/huangyk/AFAC2026/scripts/submit_v20_fusion.py`
- Validation fusion result:
  - v15 rerun NDCG: `0.5030803113387331`
  - fusion NDCG: `0.5071491391697038`
  - delta: `+0.004068827830970734`
- Fusion weights:
  - `v15 = 0.8`
  - `base = 0.2`
  - `student = 8.0`
  - `gru = 0.1`
  - `two_stage = 0.8`
- Status: positive offline candidate, generation in progress at last update.

Online confirmation:

- submit04 used `A2_v20_fusion.csv` and the user reported A2 online score
  `0.5003`.
- This confirms the A2 fusion direction is effective online. Future packages
  should keep this A2 route while A1 is rolled back or improved separately.

## Current Strongest Offline Package Candidate

Submit04:

- Directory:
  `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion`
- Zip:
  `online_submissions/2026-06-29/submit_04_a1_gat_cv180_a2_v20_fusion/prediction_2026-06-29_submit04_a1_gat_cv180_a2_v20_fusion.zip`
- Package MD5: `79671ec9925ff103aeafa9088a62e30c`
- Local format validation: passed.

Contents:

- A1:
  `/home/huangyk/AFAC2026/submission/A1_noleak_gat_cv180_alpha098.csv`
  - MD5: `3bcd59648b80b5ef494f72edeb95786f`
  - Method: no-leak GAT + XGB/LGB/LP.
  - Config: `alpha=0.98, xgb=0.34, lgb=0.08, lp=0.50, gat=0.08`.
  - GAT config: `gat_epochs=180`, `gat_pseudo_rounds=3`.
  - 5 split CV mean delta: `+0.01181221605249876`, wins `5/5`.
- A2:
  `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
  - MD5: `f0a02d7fce490679543ee5fe3a18c86f`
  - Method: focused fusion with weights `v15=0.8`, `base=0.2`,
    `student=8.0`, `gru=0.1`, `two_stage=0.8`.
  - Validation delta vs v15 rerun: `+0.004068827830970734`.

Status:

- Online split score reported on 2026-06-30:
  - A1: `0.7554`
  - A2: `0.5003`
- Decision:
  - A1 no-leak GAT cv180 is rejected for promotion because it reduced online
    A1.
  - A1 no-GAT reweighted XGB/LGB/LP is also rejected after submit03 online A1
    score `0.7532`.
  - A2 v20 fusion is promoted as the current effective A2 route because it
    improved online A2.
  - A1 confirmed best remains submit01 A1 until a package combines a safe A1
    with A2 v20 fusion and beats the corresponding split / final score.

## A1 Online Learning From Submit03/Submit04

Two A1 enhancements that looked positive offline failed online:

- submit03 A1 no-GAT reweighted XGB/LGB/LP:
  - 5 split mean delta: `+0.006360424028268552`
  - online A1: `0.7532`
- submit04 A1 no-leak GAT cv180:
  - 5 split mean delta: `+0.01181221605249876`
  - online A1: `0.7554`

Conclusion:

- Current best A1 should remain the original packaged baseline in
  `submit_01_best_start`.
- The existing 5 split CV is useful for filtering obvious failures but is not
  aligned enough to promote A1 candidates by itself.
- Future A1 work must first improve validation alignment or use online-tested
  conservative changes. Do not spend submission slots on these two A1 variants
  again without a materially different validation protocol.

## A1 Four-Anchor Alignment Status

Latest A1 calibration set after submit05:

- submit01 baseline: A1 `0.7612`
- submit04 no-leak GAT cv180: A1 `0.7554`
- submit03 no-GAT reweighted: A1 `0.7532`
- submit05 LP-heavy core-gate: A1 `0.7430`

Rejected offline gates:

- Random CV / random 5 split: rejected because it promoted submit03 and
  submit04 despite online A1 regressions.
- Old core gate (`degree_high`, `degree_low`, `test_edge_high`): rejected
  because it promoted submit05 with core-gate mean delta
  `+0.0148148148148148`, but submit05 online A1 fell to `0.7430`.
- C&S under the old core gate: no passing candidate, and the gate is now
  insufficient anyway.

New diagnostic script:

- Local: `scripts/a1_four_anchor_alignment.py`
- Local audit JSON:
  `logs/a1_parallel/a1_four_anchor_alignment_audit_20260630.json`
- Remote: `/home/huangyk/AFAC2026/scripts/a1_four_anchor_alignment.py`
- Remote full audit PID: `2901690`
- Remote log:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_four_anchor_alignment_gpu7_20260630.log`
- Remote JSON target:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_four_anchor_alignment_gpu7_20260630.json`

Local audit finding:

- Test prediction disagreement vs submit01:
  - submit03: `0.05597964376590331`
  - submit04: `0.062159214830970554`
  - submit05: `0.0985096328607779`
- submit05 disagreement is concentrated on low-degree / weak train-connected
  buckets:
  - `degree_balance` near zero: `0.31017369727047145`
  - test `degree` 0-1: `0.2350187265917603`
  - `train_edges` 0-2: `0.15574263379434755`
  - `test_edges` 0-1: `0.1175430844012373`

Current A1 decision:

- Keep submit01 A1 as the safe baseline.
- Do not package any A1 candidate until a split family ranks the known anchors
  in online order and protects the fragile low-degree / low-train-edge
  buckets where submit05 shifted predictions.

## A2 v23/v24 Status After Parallel Runs

A2 v23 empty-history segmented calibration:

- It did execute on the server despite the earlier agent handle becoming
  unavailable.
- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_calibration_gpu3_20260630.json`
- Mean empty-history delta: `+0.005307338939033323`
- Wins: `2/5`
- Delta std: `0.021386587452883844`
- Mean changed rate: `0.9944944231546758`
- Decision:
  not safe for submission as-is. Keep the idea, but the next version should be
  conservative v23b with much lower empty-row churn and segment policies that
  win across seeds.

A2 v24 candidate-pool reranker:

- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_candidate_reranker_v24_20260630.json`
- Model actually used:
  `sklearn_hgb_classifier`; LightGBM/XGBoost were unavailable in that run.
- Mean delta vs base: `-0.010107486574512691`
- Wins vs base: `0/5`
- Bucket deltas:
  - `len1`: `-0.016512106167733444`
  - `len2_3`: `-0.019374768711365765`
- Decision:
  reject current v24. The co-vis source itself remains useful, but this
  reranker implementation should not be submitted.

Current A2 decision:

- Keep online-confirmed A2 v20/v21 family as the effective baseline
  (`0.5003` online).
- v22 co-vis short-history is the best offline positive candidate to confirm
  next if a submission slot is available.
- v23 needs a conservative follow-up before packaging.
- v24 is rejected until reranker environment and validation are fixed.

## 2026-06-30 Parallel Enhancement Results

A1 bucket-aware conservative calibration:

- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_bucket_aware_conservative_gpu7_20260630.json`
- Evaluated splits: `6`
- Fully aligned cheap splits: none.
- Best diagnostic config:
  `appnp_smooth_a0.20_i20`, mean delta when seen
  `+0.001009591115598174`, changed rate `0.0010095911155981827`.
- Decision:
  reject for submission. Keep submit01 A1 `0.7612` as the A1 baseline.

A2 v23b conservative empty-history calibration:

- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_gpu7_20260630.json`
- mean empty delta: `+0.0005950134028709142`
- wins: `2/5`
- mean changed rate: `0.05261707055301361`
- top1 changed rate: `0.0`
- Decision:
  reject for submission. It controlled churn but did not preserve enough lift.

Current next A2 direction:

- Do not spend the next submit slot on empty-history v23b.
- Prioritize v22b short-history co-vis/session-kNN reinforcement because v22
  was the only recent A2 candidate with `5/5` offline wins and controlled
  buckets.

## A2 v22b Candidate Status

The v22b short-history co-vis grid produced a stronger offline A2 signal than
v22 while keeping `empty` and `len4p` unchanged.

Best fixed config:

- `keep_top_n=1`, `len1_weight=1.0`, `len23_weight=1.0`
- mean delta: `+0.0030748764084249647`
- wins: `5/5`
- mean top1 changed rate: `0.0`
- output:
  `submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv`
- MD5:
  `43be573c1f5eb0de6b30fe7867b2a749`

Best low-churn fixed config:

- `keep_top_n=2`, `len1_weight=0.35`, `len23_weight=0.2`
- mean delta: `+0.0014391182111923805`
- wins: `5/5`
- mean top1 changed rate: `0.0`
- output:
  `submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv`
- MD5:
  `71352ec849993790167a8b47c775be10`

Both CSVs passed local format checks: `10000` rows, 10 recommendations per row,
and no duplicate recommendations within a row.

Decision:

- If packaging a conservative A2 check, use low-churn v22b.
- If spending an aggressive A2-only slot, use high-lift v22b.
- Do not replace A1; current A1 remains submit01 `0.7612` unless the running
  A1 anchor-safe SIGN/meta experiment produces a valid candidate.

## Submit06 Candidate

Purpose:

- Isolate A2 v22b low-churn online validation while keeping A1 fixed to the
  online-confirmed submit01 baseline.

Package:

- Directory:
  `online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn`
- Zip:
  `online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn/prediction.zip`
- Named copy:
  `online_submissions/2026-06-30/submit_06_a1_submit01_a2_v22b_lowchurn/prediction_2026-06-30_submit06_a1_submit01_a2_v22b_lowchurn.zip`
- Zip MD5:
  `4b6aeed855862c84d3c4289e2b4f1b1c`

Contents:

- A1:
  `online_submissions/2026-06-29/submit_01_best_start/A1.csv`
  - MD5: `21205bc10ba890e6d225283ffad73d2d`
  - Known online A1 anchor: `0.7612`
- A2:
  `submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv`
  - MD5: `71352ec849993790167a8b47c775be10`
  - Offline fixed-config mean delta: `+0.0014391182111923805`
  - wins: `5/5`
  - top1 changed rate: `0.0`

Format check:

- Zip contains exactly `A1.csv` and `A2.csv`.
- A1: `2751` rows, columns `test_idx,label`.
- A2: `10000` rows, columns `uid,prediction`, 10 items per row, no duplicate
  recommendations within a row.

Online result:

- User-reported A2 online score: `0.5002`.
- Decision:
  reject as an A2 improvement. It is slightly below the online-confirmed
  v20/v21 A2 anchor `0.5003`.

## Submit07 Candidate

Purpose:

- Aggressive A2 v22b online validation while keeping A1 fixed to submit01.

Package:

- Directory:
  `online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high`
- Zip:
  `online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high/prediction.zip`
- Named copy:
  `online_submissions/2026-06-30/submit_07_a1_submit01_a2_v22b_high/prediction_2026-06-30_submit07_a1_submit01_a2_v22b_high.zip`
- Zip MD5:
  `4cbb055fa235c0d248f187d3dfbbef4f`

Contents:

- A1:
  `online_submissions/2026-06-29/submit_01_best_start/A1.csv`
  - MD5: `21205bc10ba890e6d225283ffad73d2d`
  - Known online A1 anchor: `0.7612`
- A2:
  `submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv`
  - MD5: `43be573c1f5eb0de6b30fe7867b2a749`
  - Offline fixed-config mean delta: `+0.0030748764084249647`
  - wins: `5/5`
  - top1 changed rate: `0.0`

Format check:

- Zip contains exactly `A1.csv` and `A2.csv`.
- A1: `2751` rows.
- A2: `10000` rows, 10 recommendations per row, no duplicate
  recommendations within a row.

Online result:

- User-reported A2 online score: `0.4994`.
- Decision:
  reject. The aggressive high-churn v22b config does not transfer online and
  performs worse than both submit06 and the v20/v21 A2 anchor.

Current A2 online decision after submit06/submit07:

- Keep A2 v20/v21 family as the online-confirmed A2 baseline: `0.5003`.
- Downgrade v22b from "strongest offline candidate" to "offline overfit /
  online rejected".
- Future A2 work should avoid high-churn short-history reranking unless a new
  validation protocol aligns with online scores.

## 2026-07-01 A1 Safety Screen Update

Current A1 anchor remains:

- `online_submissions/2026-06-29/submit_01_best_start/A1.csv`
- Online A1: `0.7612`
- Route: XGBoost + LightGBM + Label Propagation graph fusion.

New A1 safety result:

- The `in_degree_high` + core-gate search found LP-heavy candidates with
  positive offline gate deltas.
- Full-test safety screening rejected or held all three positive candidates:
  `frac012_best`, `frac018_best`, and `frac024_best`.
- Reason: they closely reproduce the failed submit05 LP-heavy online pattern.
  The strongest offline candidate `frac024_best` changes `10.07%` vs submit01
  but disagrees from submit05 by only `0.58%`, and `95.67%` of its changed rows
  follow submit05 labels.
- The changed rows are concentrated in fragile low-support regions:
  `degree_low`, `train_edge_zero`, and `degree_zero`.

Promotion rule:

- `in_degree_high` remains a valuable validation slice, but it is not enough
  to promote an A1 candidate.
- Reject A1 candidates that pass gates by becoming submit05-like.
- Future A1 candidates should stay close to submit01 and only apply tiny,
  anchor-safe corrections on high-confidence graph-supported rows.

## 2026-07-02 A2 Submit10 Update

Submit10:

- Package:
  `online_submissions/2026-07-01/submit_10_a1_submit01_a2_v27_covis_aggressive/prediction.zip`
- A2 route:
  v27 aggressive co-vis short-history fusion.
- Online A2 reported by user:
  `0.5003`.

Decision:

- Reject as an improvement. It ties, but does not beat, the v20/v21 A2 anchor.
- A2 current online anchor remains v20/v21 at `0.5003`.
- The v27 result weakens the hypothesis that short-history co-vis tail
  rewrites alone can move A2 online.

Process lesson:

- A1/A2 exploration has reached the limit of weight-search and small-rule
  probing.
- Further work should start from observability and error attribution:
  what rows/items/classes are actually affected, which online-tested changes
  moved scores, and which validation gates reproduce those movements.

## 2026-07-02 Observation Attribution System

Generated artifacts:

- Script:
  `scripts/build_observation_attribution.py`
- Report directory:
  `reports/observation_attribution`
- Main workbook:
  `reports/observation_attribution/observation_attribution.xlsx`
- Summary:
  `reports/observation_attribution/OBSERVATION_ATTRIBUTION_REPORT.md`
- Agent gate:
  `reports/observation_attribution/AGENT_EXPERIMENT_GATE.md`

Included tables:

- `online_anchor_matrix.csv`
  - online-tested A1/A2 scores, anchors, routes, MD5s, and deltas.
- `a1_graph_bucket_attribution.csv`
  - A1 changes by degree, in-degree, train-edge, test-edge, component-size,
    and component-train buckets.
- `a1_class_bucket_attribution.csv`
  - A1 changes by submit01 class bucket.
- `a2_history_bucket_attribution.csv`
  - A2 changes by empty / len1 / len2_3 / len4p plus top1/top3/top10
    movement.
- `a2_item_heat_attribution.csv`
  - added/removed recommendation items by train-frequency heat bucket.

Process rule:

- Future A1/A2 experiments must cite a target bucket from this report before
  running.
- Experiments without a clear affected bucket, expected changed rate, nearest
  online-tested positive/negative anchor, and veto rule should not be launched.

## 2026-07-02 Observation Attribution System V2

Scope:

- Current project:
  `D:\我的比赛和项目\AFAC2026\line2 - V2`
- Legacy project:
  `D:\我的比赛和项目\AFAC2026\line2`

Generated artifacts:

- Script:
  `scripts/build_observation_attribution_v2.py`
- Report directory:
  `reports/observation_attribution_v2`
- Main workbook:
  `reports/observation_attribution_v2/observation_attribution_v2.xlsx`
- Summary:
  `reports/observation_attribution_v2/OBSERVATION_ATTRIBUTION_V2_REPORT.md`

Included additions over V1:

- `legacy_submission_inventory.csv`
  - legacy `line2` submission directories, routes, parents, MD5s, and known
    online A2 results.
- `legacy_a2_cross_anchor_attribution.csv`
  - legacy A2 packages compared against both old `submission_tf_sequence` and
    current v20/v21 anchor.
- `legacy_registry_parsed.csv`
  - parsed `SUBMISSION_REGISTRY.md`.
- `asset_inventory.csv`
  - indexed scripts/reports/logs from both projects with route-family tags and
    extracted JSON metrics where possible.

Cross-project lesson:

- The old project already built an A2 anchor-delta gate around
  `submission_tf_sequence` and found that broad empty/profile/bucket rewrites
  failed online.
- The old best A2 online movement was only `0.4943 -> 0.4944` via
  short-history XGB.
- The current V2 project moved A2 to `0.5003` via v20/v21 fusion, but later
  co-vis/tail rewrites only tied or dropped.
- Future experiments must first check whether the same route family already
  exists in legacy assets and explain how the new changed-bucket shape differs
  from the failed online anchors.

## 2026-07-02 Server Anchor Replay Gate

Artifacts:

- A1 script:
  `/home/huangyk/AFAC2026/scripts/a1_anchor_bucket_replay.py`
- A1 result:
  `/home/huangyk/AFAC2026/logs/a1_parallel/a1_anchor_bucket_replay_20260702.json`
- A2 script:
  `/home/huangyk/AFAC2026/scripts/a2_strict_delta_replay.py`
- A2 result:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_strict_delta_replay_20260702.json`

Key A1 replay findings:

- `submit03_reweighted`: changed `154` rows vs submit01; `85.7%` of changed
  rows are low-support (`degree_zero` / `train_edge_zero` /
  `component_train_zero`); `81.8%` match submit05 failed labels.
- `submit04_gat_cv180`: changed `171` rows; `86.5%` low-support; `64.9%`
  match submit05 failed labels.
- `submit05_lp_heavy`: changed `271` rows; `92.6%` low-support; online A1
  collapsed to `0.7430`.
- A1 rule: submit01 remains hard anchor. Do not run/promote routes that mainly
  move low-support graph buckets or reproduce submit05 labels. `in_degree_high`
  is a required audit slice, not a standalone optimization route.

Key A2 replay findings:

- `submit06_lowchurn`: top3 changed `350` rows, top10 changed `3067`, online
  A2 dropped to `0.5002`.
- `submit07_high`: top3 changed `2686`, top10 changed `5218`, online A2
  dropped to `0.4994`.
- `submit09_conservative`: top3 unchanged, top10 changed `300`, online A2
  tied `0.5003`.
- `submit10_aggressive`: top3 unchanged, top10 changed `1121`, online A2
  tied `0.5003`.
- A2 rule: v20/v21 remains hard anchor. Tail-only top10 changes are neutral;
  broad top3 movement is risky. Next A2 experiment must either make a very
  small, evidence-backed top3 change or add a genuinely new candidate source
  rather than another co-vis tail rewrite.

## 2026-07-02 Gated Parallel Candidate Run

Status:

- Baselines are unchanged:
  - A1: submit01 `0.7612`
  - A2: v20/v21 `0.5003`
- This run generated gated candidates only; none is promoted before online
  testing.

A1 artifact:

- `/home/huangyk/AFAC2026/logs/a1_parallel/gated_micro_20260702/summary.json`
- Only pass candidate:
  `a1_s3_failed_disagree_graph_supported_top30`
  - changed rows: `7`
  - low-support changed rows: `0`
  - submit05 overlap: `0.0`
  - `in_degree_high` changed rows: `2`

A2 artifact:

- `/home/huangyk/AFAC2026/logs/a2_parallel/gated_ranker_20260702/summary.json`
- Pass candidates:
  - `a2_r1_embedding_len1_top3cap50`: top3 changed `50`, top1 changed `0`
  - `a2_r2_transition_len23_top3cap80`: top3 changed `80`, top1 changed `0`
  - `a2_r3_empty_popular_tail_only`: top3 changed `0`, top10 changed `180`
  - `a2_r4_hybrid_len1_len23_tiny_top3`: top3 changed `60`, top1 changed `0`

Next packaging discipline:

- If testing A1, use the 7-row A1 candidate with A2 fixed to v20/v21.
- If testing A2, use one A2 candidate at a time with A1 fixed to submit01.
- Do not combine A1 and A2 new candidates in the first online check, otherwise
  attribution becomes ambiguous.

## 2026-07-02 Pending Tianchi Packages

Generated packages:

- `submit_11_a1_s3_7row_a2_v20_anchor`
  - Purpose: test A1 only.
  - A1: `a1_s3_failed_disagree_graph_supported_top30`, 7-row safe correction.
  - A2: v20/v21 anchor.
  - Local zip:
    `online_submissions/2026-07-02/submit_11_a1_s3_7row_a2_v20_anchor/prediction.zip`
  - MD5: `07f051d21e3b8db654b188bba0d3ca50`
- `submit_12_a1_submit01_a2_r1_embedding_len1`
  - Purpose: test A2 embedding len1 candidate only.
  - A1: submit01 anchor.
  - A2: `a2_r1_embedding_len1_top3cap50`.
  - Local zip:
    `online_submissions/2026-07-02/submit_12_a1_submit01_a2_r1_embedding_len1/prediction.zip`
  - MD5: `d6a5be884b09db47140d90c4da374c10`
- `submit_13_a1_submit01_a2_r4_hybrid_tiny`
  - Purpose: test A2 hybrid tiny top3 candidate only.
  - A1: submit01 anchor.
  - A2: `a2_r4_hybrid_len1_len23_tiny_top3`.
  - Local zip:
    `online_submissions/2026-07-02/submit_13_a1_submit01_a2_r4_hybrid_tiny/prediction.zip`
  - MD5: `4e03782f52da30a8b0116928b7af7fc4`

Validation:

- Each zip contains exactly `A1.csv` and `A2.csv`.
- `A1.csv` shape: `2751 x 2`.
- `A2.csv` shape: `10000 x 2`.
- Online status: pending.

## 2026-07-02 Online Results for submit11/submit12

Reported Tianchi results:

- `submit_11_a1_s3_7row_a2_v20_anchor`
  - A1: `0.7605`
  - A2: `0.5003`
  - Interpretation:
    - A2 stayed at anchor as expected.
    - A1 7-row safe correction hurt submit01 by `-0.0007`; reject this
      micro-correction.
- `submit_12_a1_submit01_a2_r1_embedding_len1`
  - A1: `0.7630`
  - A2: `0.5002`
  - Interpretation:
    - The package did not use original submit01 A1. It used server
      `submission/A1.csv`, which is identical to `submission/A1_gat.csv`
      (`c247d7225ee0069d5eb418f84d70e6a0`).
    - This A1 file differs from submit01 by `21` rows and is now the strongest
      online-confirmed A1 candidate.
    - A2 r1 embedding-len1 dropped by `-0.0001`; reject it as an A2
      improvement.

New A1 anchor candidate:

- File on server:
  `/home/huangyk/AFAC2026/submission/A1_gat.csv`
- Also present in:
  `/home/huangyk/AFAC2026/online_submissions/2026-07-02/submit_12_a1_submit01_a2_r1_embedding_len1/A1.csv`
- MD5:
  `c247d7225ee0069d5eb418f84d70e6a0`
- Online A1:
  `0.7630`
- Route label:
  early `A1_gat.csv`; exact generation script should be traced before naming
  it as a final method.

Updated status:

- A1 best online-confirmed file is now `A1_gat.csv`, score `0.7630`.
- A2 best remains v20/v21, score `0.5003`.

## 2026-07-02 Follow-Up Server Explorations After submit11/submit12

No new Tianchi package was submitted. These are server-side candidate files for
future single-variable tests.

A1 follow-up around `A1_gat.csv`:

- Summary:
  `/home/huangyk/AFAC2026/logs/a1_parallel/gat_followup_20260702/summary.json`
- Candidates:
  - `a1_gat_low_support_only_11rows`: changed `11`, low-support `11`,
    submit05 overlap rate `0.273`.
  - `a1_gat_high_support_only_10rows`: changed `10`, low-support `0`,
    submit05 overlap rate `0.900`.
  - `a1_gat_no_submit05_overlap`: changed `9`, low-support `8`,
    submit05 overlap rate `0.000`.
  - `a1_gat_plus_sub04_micro`: changed `31`, low-support `11`,
    submit05 overlap rate `0.387`.

A2 popguard follow-up:

- Summary:
  `/home/huangyk/AFAC2026/logs/a2_parallel/popguard_followup_20260702/summary.json`
- Candidates:
  - `a2_pg1_len1_embedding_agree_popguard`: top1 `0`, top3 `40`,
    top10 `40`.
  - `a2_pg2_len23_transition_popguard`: top1 `0`, top3 `60`,
    top10 `60`.
  - `a2_pg3_len1_len23_hybrid_popguard`: top1 `0`, top3 `60`,
    top10 `60`.
  - `a2_pg4_len23_tail_popguard`: top1 `0`, top3 `0`, top10 `180`.

Suggested next online order when submissions are available:

1. Confirm clean best package: `A1_gat.csv + A2_v20_fusion.csv`.
2. A1 attribution test: `a1_gat_no_submit05_overlap + A2_v20_fusion`.
3. A2 guarded test: `A1_gat.csv + a2_pg1_len1_embedding_agree_popguard` or
   `A1_gat.csv + a2_pg2_len23_transition_popguard`.

## 2026-07-03 Pending Tianchi Packages

Generated packages:

- `submit_14_a1_gat_a2_v20_clean`
  - Purpose: confirm the clean current-best combination.
  - A1: server `submission/A1_gat.csv`, online A1 candidate `0.7630`.
  - A2: server `submission/A2_v20_fusion.csv`, online A2 anchor `0.5003`.
  - Local zip:
    `online_submissions/2026-07-03/submit_14_a1_gat_a2_v20_clean/prediction.zip`
  - MD5: `fded12173ab56fefdc0f3a4dad1dfbe5`
- `submit_15_a1_gat_low_support_only_a2_v20`
  - Purpose: A1 attribution, testing whether the low-support subset carries
    the `A1_gat` gain.
  - A1:
    `logs/a1_parallel/gat_followup_20260702/a1_gat_low_support_only_11rows.csv`
  - A2: server `submission/A2_v20_fusion.csv`.
  - Local zip:
    `online_submissions/2026-07-03/submit_15_a1_gat_low_support_only_a2_v20/prediction.zip`
  - MD5: `5d8f7ece83fcd976bf7bd86e8685f00f`
- `submit_16_a1_gat_a2_pg2_len23_popguard`
  - Purpose: A2 popguard test on `len2_3` transition candidate.
  - A1: server `submission/A1_gat.csv`.
  - A2:
    `logs/a2_parallel/popguard_followup_20260702/a2_pg2_len23_transition_popguard.csv`
  - Local zip:
    `online_submissions/2026-07-03/submit_16_a1_gat_a2_pg2_len23_popguard/prediction.zip`
  - MD5: `682b7840f4dcb2f2cf60007658b13001`

Validation:

- Each zip contains exactly `A1.csv` and `A2.csv`.
- `A1.csv` shape: `2751 x 2`.
- `A2.csv` shape: `10000 x 2`.
- Online status: pending.

Online result update:

- `submit_14_a1_gat_a2_v20_clean`
  - A1: `0.7630`
  - A2: `0.5003`
  - Decision: promote as the current clean A-board baseline.
  - Interpretation:
    - This confirms the previous submit12 A1 `0.7630` was caused by
      `A1_gat.csv`, not by package noise.
    - This also confirms A2 v20/v21 remains the online anchor at `0.5003`.
- `submit_15_a1_gat_low_support_only_a2_v20`
  - Online status: pending.
  - Decision after submit14: diagnostic only, not required for leaderboard
    improvement. Submit only if spending a slot to understand where the
    `A1_gat` gain comes from.
- `submit_16_a1_gat_a2_pg2_len23_popguard`
  - Online status: pending.
  - Decision after submit14: still worth testing if a slot is available,
    because it keeps the now-confirmed A1 baseline and tests a bounded A2
    improvement route.

Online result update:

- `submit_16_a1_gat_a2_pg2_len23_popguard`
  - A1: `0.7630`
  - A2: `0.5003`
  - Decision: A2 route is safe but neutral; do not promote over v20/v21.
  - Interpretation:
    - Keeping A1 as `A1_gat.csv` correctly preserves A1 `0.7630`.
    - The `a2_pg2_len23_transition_popguard` candidate did not move A2 beyond
      the v20/v21 anchor.
    - This weakens the hypothesis that small guarded `len2_3` top3 transition
      rewrites are sufficient to improve A2.

Additional A2 packages generated after submit16:

- `submit_17_a1_gat_a2_pg1_len1_agree_popguard`
  - Purpose: A2 test for `len1` embedding with transition/co-occurrence
    agreement and popularity guard.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/popguard_followup_20260702/a2_pg1_len1_embedding_agree_popguard.csv`
  - Local zip:
    `online_submissions/2026-07-03/submit_17_a1_gat_a2_pg1_len1_agree_popguard/prediction.zip`
  - MD5: `1d0b2159f9cda238cd3fb08f2b469106`
  - Online status: pending.
- `submit_18_a1_gat_a2_pg3_hybrid_popguard`
  - Purpose: A2 test for guarded hybrid `len1 + len2_3`.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/popguard_followup_20260702/a2_pg3_len1_len23_hybrid_popguard.csv`
  - Local zip:
    `online_submissions/2026-07-03/submit_18_a1_gat_a2_pg3_hybrid_popguard/prediction.zip`
  - MD5: `9238857d0d894ff7a97e762cf69fb0ca`
  - Online status: pending.

Higher-upside A2 candidate-pool packages:

- `submit_19_a1_gat_a2_cp1_empty_popcat_ranker`
  - Purpose: larger A2 candidate-pool/ranker test for `empty` users.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/candidate_pool_ranker_20260703/a2_cp1_empty_pop_cat_ranker.csv`
  - Change profile:
    top1 `0`, top3 `1116`, top10 `3503`; empty top3 rate `31.75%`.
  - Local zip:
    `online_submissions/2026-07-03/submit_19_a1_gat_a2_cp1_empty_popcat_ranker/prediction.zip`
  - MD5: `2a02e307756730d1b5ae7ec531d4bd39`
  - Online status: pending.
- `submit_20_a1_gat_a2_cp2_len1_ranker`
  - Purpose: larger A2 candidate-pool/ranker test for `len1` users.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/candidate_pool_ranker_20260703/a2_cp2_len1_transition_embedding_ranker.csv`
  - Change profile:
    top1 `0`, top3 `628`, top10 `1181`; len1 top3 rate `53.09%`.
  - Local zip:
    `online_submissions/2026-07-03/submit_20_a1_gat_a2_cp2_len1_ranker/prediction.zip`
  - MD5: `9151e078347370afbaa65389c88fe2a0`
  - Online status: pending.

Learned A2 ranker packages:

- `submit_21_a1_gat_a2_lgbm_learned_cap300`
  - Purpose: supervised LightGBM candidate-level ranker for `empty` and `len1`
    buckets.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/learned_ranker_20260703/lgbm_cls_empty_len1_lock1_cap300/A2_candidate.csv`
  - Change profile:
    top1 `0`, top3 `600`, top10 `4698`.
  - Local zip:
    `online_submissions/2026-07-03/submit_21_a1_gat_a2_lgbm_learned_cap300/prediction.zip`
  - MD5: `9a75e603736c4d27b2dfc864ed6954f8`
  - Online result:
    - A2: `0.4643`
  - Decision: reject hard. This is a severe degradation, not a neutral learned
    ranker result.
  - Failure signal:
    - top1 unchanged, but top3 changed `600` and top10 changed `4698`.
    - The learned ranker repeatedly promoted a small set of globally learned
      items and overwrote much of the anchor list.
    - Current pointwise learned-ranker implementation is not online-aligned.
- `submit_22_a1_gat_a2_torch_mlp_cap250`
  - Purpose: supervised Torch MLP candidate-level ranker for short-history
    buckets.
  - A1: `A1_gat.csv`.
  - A2:
    `logs/a2_parallel/learned_ranker_20260703/torch_mlp_empty_len1_len2_3_lock1_cap250/A2_candidate.csv`
  - Change profile:
    top1 `0`, top3 `750`, top10 `9183`.
  - Local zip:
    `online_submissions/2026-07-03/submit_22_a1_gat_a2_torch_mlp_cap250/prediction.zip`
  - MD5: `d37f9dfe35b568fc3eb81801178070f5`
  - Online status: pending.

Running:

- XGBoost learned `len2_3` ranker is still running on server at the time of
  this note; package not generated yet.
