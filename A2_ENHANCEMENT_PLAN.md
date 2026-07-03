# A2 Enhancement Plan

## 2026-07-01 Deep Exploration Relaunch

Purpose:

- Continue A2 exploration while keeping v20/v21 fusion as the online anchor
  (`0.5003`).
- v25 is still pending Tianchi validation, so it is used as an offline
  alignment gate rather than a promoted baseline.
- Run EDA, failure diagnosis, external-method mapping, and four bounded
  remote exploration versions.

External evidence used:

- OTTO co-visitation / candidate generation:
  `https://github.com/TheoViel/kaggle_otto_rs`
  - Adaptation: co-vis/session-KNN is allowed only as a low-churn source.
- Candidate generation plus reranking:
  `https://www.leoniemonigatti.com/blog/recommender-system-ml.html`
  - Adaptation: rerankers must preserve top ranks and pass anchor-adjusted
    gates.
- H&M multi-recall ensemble:
  `https://github.com/Wp-Zhang/H-M-Fashion-RecSys`
  - Adaptation: prefer conservative multi-source fusion rather than broad
    single-model rewrites.
- ColdRec:
  `https://github.com/YuanchenBei/ColdRec`
  - Adaptation: empty-history changes need strong segment support and should
    remain conservative.

Failure diagnosis:

- v20/v21 fusion remains the online-confirmed anchor at A2 `0.5003`.
- v22b low-churn had offline wins but online A2 was `0.5002`.
- v22b high had stronger offline wins but online A2 was `0.4994`.
- Therefore old sparse validation is insufficient; all new candidates should
  be filtered by the v25 online-anchor calibration and churn/top-rank gates.

Remote parent process:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a2_deep_explore_20260701.py`
- Parent PID:
  `3913174`
- State JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_deep_explore_20260701.json`
- Parent log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_deep_explore_parent_20260701.log`
- Launch mode:
  CPU low-priority, `CUDA_VISIBLE_DEVICES=`.

Four versions:

1. `v1_online_anchor_v25_broader_seeds`
   - Script: `scripts/a2_online_anchor_v25.py`
   - Seeds: `2026,7,19,42,123,314,2718`
   - Output: `logs/a2_parallel/a2_deep_v1_online_anchor_v25_20260701.json`
2. `v2_covis_low_churn_grid`
   - Script: `scripts/a2_covis_v22b_grid.py`
   - Low-churn weights around v25.
   - Output: `logs/a2_parallel/a2_deep_v2_covis_lowchurn_20260701.json`
3. `v3_empty_segment_conservative`
   - Script: `scripts/a2_empty_segment_conservative_v23b.py`
   - Output: `logs/a2_parallel/a2_deep_v3_empty_conservative_20260701.json`
4. `v4_candidate_pool_reranker_low_churn`
   - Script: `scripts/a2_candidate_reranker_v24.py`
   - Applies only to `len2_3`, keeps top 8, conservative covis weight.
   - Output: `logs/a2_parallel/a2_deep_v4_reranker_lowchurn_20260701.json`

Initial status:

- Parent running.
- Current child:
  `v1_online_anchor_v25_broader_seeds`, PID `3913482`.

Updated: 2026-06-30

Current A2 baseline is documented in `CURRENT_BASELINE.md`.

## Current Online-Effective A2 Route

Promoted after submit04 online feedback on 2026-06-30:

- File: `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- MD5: `f0a02d7fce490679543ee5fe3a18c86f`
- Generator: `/home/huangyk/AFAC2026/scripts/submit_v20_fusion.py`
- Online submit04 A2 score: `0.5003`
- Decision: keep this route as the current best A2 direction for upcoming
  packages.

Technical route:

- Start from v15/current production ranker.
- Fuse v15 with base, cold student, GRU, and two-stage rank lists.
- Focused fusion weights:
  - `v15 = 0.8`
  - `base = 0.2`
  - `student = 8.0`
  - `gru = 0.1`
  - `two_stage = 0.8`

Interpretation:

- Offline validation improved from v15 rerun `0.5030803113387331` to
  `0.5071491391697038`.
- Online A2 improved to `0.5003`, so this route is no longer only an offline
  candidate.
- Future A2 work should optimize around this fusion route, not revert to plain
  v15 unless a later online result contradicts it.

## Previous Baseline

Current best A2:

- File: `submission/A2.csv`
- Same content as: `submission/A2_v15.csv`
- MD5: `beb2b23a389f928bf4412ab4e5ac39ac`
- Remote source script: `/home/huangyk/AFAC2026/scripts/submit_v15.py`

Baseline method:

- Production statistical/rule ranker.
- Cold-start LR and cold-start XGB.
- Sequence XGB with sparse-history augmentation.
- Cold-start distillation student.
- GRU4Rec for users with history.
- Bucket-adaptive rank fusion.

## External Evidence Used

The selected enhancement directions follow common high-performing recommender competition patterns:

- Session-based recommendation with recurrent neural models, including GRU4Rec. Source: https://arxiv.org/abs/1511.06939
- Two-stage recommender architecture: candidate generation followed by learned ranking/reranking. This is common in Kaggle and RecSys solutions, including OTTO/H&M style approaches.
- LambdaRank / LambdaMART ranking objectives for direct NDCG optimization. Source: https://lightgbm.readthedocs.io/en/stable/Parameters.html
- Knowledge distillation for cold-start users is consistent with the current v15 baseline and the previous project discovery log.

## Candidate Routes

### Route A: V19 K-Fold Student Distillation

Goal:

- Improve cold-start behavior by training the student from cleaner out-of-fold teacher logits.

Experiment:

- Use 5-fold GRU teacher logits on inner training users.
- Train one student on clean teacher logits.
- Fuse student for cold users only.
- Sweep student and GRU weights.

Remote script:

- `/home/huangyk/AFAC2026/scripts/eval_v19_calibrate.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a2_parallel/eval_v19_kfold_student_20260629.log`
- CPU-only rerun after GPU OOM:
  - `/home/huangyk/AFAC2026/logs/a2_parallel/eval_v19_kfold_student_cpu_20260629.log`

Expected decision:

- Promote only if the calibrated NDCG beats v15/V7-style baseline and does not degrade non-cold buckets.

### Route B: K-Fold Student Standalone Ablation

Goal:

- Isolate whether k-fold cold student improves cold-start before adding GRU/rule fusion complexity.

Experiment:

- Generate clean 5-fold teacher logits.
- Train student.
- Compare cold-only NDCG and full fused NDCG against rule baseline.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_kfold_student.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a2_parallel/kfold_student_20260629.log`
- CPU-only rerun after GPU OOM:
  - `/home/huangyk/AFAC2026/logs/a2_parallel/kfold_student_cpu_20260629.log`

Expected decision:

- If cold-only lift is strong but full score is weak, use it only for empty-history users and tune fusion weight.

### Route C: LightGBM LambdaRank Reranker

Goal:

- Replace manual rank fusion with a learned ranker that optimizes NDCG directly.

Experiment:

- Generate candidates from rule ranker and GRU.
- Build pairwise user-candidate features.
- Train LightGBM LambdaRank.
- Compare with rule+GRU fusion baseline.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_lgb_ranker.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a2_parallel/lgb_ranker_20260629.log`
- CPU-only rerun after GPU OOM:
  - `/home/huangyk/AFAC2026/logs/a2_parallel/lgb_ranker_cpu_20260629.log`

Expected decision:

- Promote only if reranker beats rule+GRU on the aligned validation split. Prior XGBRanker work reached sparse NDCG `0.5026`, so learned ranking remains a high-priority route.

### Route D: Two-Stage Category -> Item GRU Ensemble

Goal:

- Reduce item prediction difficulty by first predicting item category, then ranking target items inside top categories.

Experiment:

- Train three two-stage GRU models with dropout.
- Average category and item logits.
- Fuse two-stage predictions with rule baseline.

Remote script:

- `/home/huangyk/AFAC2026/scripts/test_ensemble_2stage.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a2_parallel/ensemble_2stage_20260629.log`
- CPU-only rerun after GPU OOM:
  - `/home/huangyk/AFAC2026/logs/a2_parallel/ensemble_2stage_cpu_20260629.log`

Expected decision:

- Use only if the ensemble improves full validation NDCG and especially non-empty history buckets.

## Parallel Run Status

Launched on remote server `/home/huangyk/AFAC2026` with low process priority (`nice -n 15`):

- `eval_v19_calibrate.py`
- `test_kfold_student.py`
- `test_lgb_ranker.py`
- `test_ensemble_2stage.py`

All are validation experiments and should not overwrite current `submission/A2.csv`.

Environment note:

- Initial TensorFlow launches for Routes A-D hit `CUDA_ERROR_OUT_OF_MEMORY`.
- All routes were relaunched with `CUDA_VISIBLE_DEVICES=` to force CPU-only execution.

Monitoring:

- See `EXPERIMENT_MONITORING.md`.
- Remote monitor log: `/home/huangyk/AFAC2026/logs/monitor/monitor_a1_a2_20260629.log`

## Alignment Protocol

Use the same validation design used by v15 calibration scripts:

- Random validation mask from training rows:
  - seed: `2026`
  - size: `max(1200, int(len(train) * 0.04))`
- Convert validation histories to sparse/test-like histories with `_sparsify_validation(valid, test, 2026)`.

Primary metric:

- NDCG@10 on sparse validation.

Baseline to beat:

- Current packaged A2 v15 / V7-style calibrated baseline.
- Known reference from `logs/eval_v15.log`: V7 offline NDCG `0.5053`, known V7 online `0.4947`.

Promotion rule:

- Do not replace `submission/A2.csv` unless the route improves aligned sparse validation and bucket-level behavior.
- Check empty, len1, len2_3, and len4p buckets before packaging.
- Final candidate must be packaged with current best A1 unless A1 is intentionally changed later.

## Fusion Search Results

### 2026-06-30 v21 bucket/global fusion search

Purpose:

- Continue from online-effective `A2_v20_fusion.csv` rather than reverting to
  plain v15.
- Search a tighter neighborhood around v20 weights and add bucket-specific
  fusion for `empty / len1 / len2_3 / len4p`.

Remote script:

- `/home/huangyk/AFAC2026/scripts/a2_fusion_search_v21_bucket.py`

Remote execution:

- PID: `3629559`
- Log: `/home/huangyk/AFAC2026/logs/a2_parallel/fusion_search_v21_bucket_gpu7_20260630.log`
- JSON target:
  `/home/huangyk/AFAC2026/logs/a2_parallel/fusion_search_v21_bucket_20260630.json`
- GPU: `CUDA_VISIBLE_DEVICES=7`

Result:

- Source v15 NDCG on this run: `0.5042230329388289`
- Global best: `0.5078887777905688`
  - weights: `v15=0.9`, `base=0.1`, `student=8.0`, `gru=0.0`,
    `two_stage=0.8`
- Bucket-specific best: `0.5088177135441782`
  - delta vs same-run v15: `+0.004594680605349288`
  - delta vs previous v20 validation `0.5071491391697038`: approximately
    `+0.0016685743744744`
- Bucket weights:
  - `empty`: `v15=0.6`, `base=0.2`, `student=6.0`, `gru=0.0`,
    `two_stage=0.4`
  - `len1`: `v15=0.8`, `base=0.4`, `student=4.0`, `gru=0.0`,
    `two_stage=0.4`
  - `len2_3`: `v15=1.0`, `base=0.3`, `student=4.0`, `gru=0.2`,
    `two_stage=1.2`
  - `len4p`: `v15=0.7`, `base=0.0`, `student=4.0`, `gru=0.0`,
    `two_stage=0.6`

Promotion rule:

- Compare against v20 validation `0.5071491391697038`.
- Generate a full-data A2_v21 only if global or bucket-specific score improves
  by at least `+0.0015`.
- Treat smaller gains as validation noise unless bucket-level behavior gives a
  strong reason to test online.

Decision:

- The bucket-specific v21 result clears the `+0.0015` threshold versus v20.
- Next step: generate full-data `A2_v21_bucket_fusion.csv` from the same
  bucket-specific weights, then package it with current safest A1 after A1
  evaluation alignment finishes.

### 2026-06-30 parallel A2 enhancement pass

Status:

- A dedicated A2 worker agent is running independently from A1.
- Agent id: `019f16c2-533d-7f80-9acb-506f4ed5b27e`
- Scope:
  - analyze v20/v21 fusion weaknesses,
  - search Kaggle/GitHub/blog/paper evidence for sequence recommendation and
    rank-list fusion methods,
  - propose or start A2-only validation experiments,
  - do not modify A1 files or interrupt current A1 GPU7 jobs.

Current anchor:

- v15/current online A2: `0.4947`
- v20 fusion online A2: `0.5003`
- v21 bucket/global validation best: `0.5088177135441782`
- v21 same-run v15 validation: `0.5042230329388289`
- v21 validation delta vs v15: `+0.004594680605349288`

Expected decision:

- If no stronger low-risk direction is found, generate full-data
  `A2_v21_bucket_fusion.csv` as the next submission-ready A2 candidate.

Generation status:

- First CPU generation failed because XGBoost still attempted CUDA device
  access in the server environment:
  `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v21_bucket_fusion_cpu2_20260630.log`
- GPU7 rerun started after A1 jobs finished:
  - Python PID: `2813721`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v21_bucket_fusion_gpu7_20260630.log`
  - Output target:
    `/home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv`
- Status: completed.
- Output:
  `/home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv`
- Output size / rows:
  - `889K`
  - `10001` lines including header
- Log ended with:
  `Saved: /home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv`
- Online result:
  - Packaged in submit05 with A1 LP-heavy core-gate candidate.
  - User-reported Tianchi A2 score: `0.5003`
- Decision:
  - v21 bucket fusion is not promoted over v20.
  - It matched the v20 online A2 score `0.5003`, but the offline validation
    lift over v20 did not transfer online.
  - Current online-effective A2 route remains v20/v21 family, with v20 score
    as the confirmed anchor.

### 2026-06-29 focused A2 fusion

Remote validation script:

- `/home/huangyk/AFAC2026/scripts/a2_fusion_search.py`

Remote log:

- `/home/huangyk/AFAC2026/logs/a2_parallel/fusion_search_focused_gpu7_20260629.log`

Remote JSON:

- `/home/huangyk/AFAC2026/logs/a2_parallel/fusion_search_20260629.json`

Validation result:

- Source rank-list NDCG:
  - `base = 0.4856666082038268`
  - `student = 0.4138946628973547`
  - `gru = 0.4803069284909522`
  - `two_stage = 0.4852231551498579`
  - `v15 = 0.5030803113387331`
- Best fusion NDCG: `0.5071491391697038`
- Delta vs v15 on this rerun: `+0.004068827830970734`
- Best weights:
  - `v15 = 0.8`
  - `base = 0.2`
  - `student = 8.0`
  - `gru = 0.1`
  - `two_stage = 0.8`

Interpretation:

- The A2 fusion signal is positive and is the current best A2 enhancement
  candidate.
- Online submit04 confirmed the direction with A2 score `0.5003`.
- The v15 validation baseline varies across runs (`0.5031` here, previous
  logs around `0.5053/0.5061`), so treat the delta as encouraging but not
  guaranteed.

Full-data generation:

- Script: `/home/huangyk/AFAC2026/scripts/submit_v20_fusion.py`
- Local source: `scripts/submit_v20_fusion.py`
- Target output: `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- Run log: `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v20_fusion_gpu7_20260629.log`
- Current run PID when launched: `2694491`

Packaged candidates:

- A1: `/home/huangyk/AFAC2026/submission/A1_reweighted_xgb_lgb_lp_alpha098.csv`
- A2: `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- submit04 used `A2_v20_fusion.csv`; user-reported online A2 score was
  `0.5003`.
- A2 v20 fusion should be paired with the safest available A1 in the next
  submission package.

## 2026-06-30 A2 v21 follow-up

External pattern check:

- H&M and OTTO competition writeups/repos repeatedly use multi-source candidate
  generation, learned ranking/reranking, and final blending/ensembling.
- GRU4Rec evidence supports keeping sequence models as one candidate source for
  short histories, while session-based evaluation studies warn that simple
  nearest-neighbor/co-visitation baselines can remain competitive.

Action taken:

- Added local and remote script:
  `scripts/a2_submit_v21_bucket_fusion.py`
- Purpose: generate full-data `submission/A2_v21_bucket_fusion.csv` using the
  v21 bucket-specific validation weights.
- Remote CPU run launched to avoid GPU7 A1 interference:
  - PID: `2536256`
  - PID file:
    `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v21_bucket_fusion_cpu2_20260630.pid`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v21_bucket_fusion_cpu2_20260630.log`

Next experiment order:

1. Finish `A2_v21_bucket_fusion.csv`, validate format, compare row-change risk
   versus v20/v15 by bucket, then package with known-safe A1 if output is sane.
2. Run a multi-seed v21 bucket search using the same rank-list recipe to check
   whether `len1` and `len4p` bucket weights are stable or overfit.
3. Revisit LambdaRank/XGBRanker only as a reranker on v20/v21 candidate pools,
   grouped by user and evaluated by NDCG@10, not as a broad replacement of the
   current fusion route.
4. Add a lightweight co-visitation / item-kNN candidate source for non-empty
   histories and test it as another v21 fusion input before heavier neural
   sequence variants.

## 2026-06-30 Agent 2 external research follow-up

New note:

- `research/a2_external_research_2026-06-30.md`

Main conclusion:

- Do not continue single-split bucket weight tuning immediately after v21,
  because v21 moved non-empty rankings substantially but matched v20 online
  at A2 `0.5003`.
- Next low-risk step should be a multi-seed stability audit of v20/v21-style
  fusion before any new full-data A2 generation.
- After stability audit, the best external-evidence-backed new source is a
  lightweight co-visitation / session-kNN rank list for len1 and len2_3 users,
  fused conservatively into the current v20 family.

## 2026-06-30 A2 co-vis/session-kNN validation

Reason:

- submit05 showed that v21 bucket tuning did not improve online over v20:
  both scored A2 `0.5003`.
- The likely failure mode is single-split / bucket-weight overfit: v21 moved
  non-empty users much more aggressively than v20, but the extra offline gain
  did not transfer online.
- External high-scoring recommender solutions from OTTO/H&M emphasize
  co-visitation / item-item recall plus conservative blending or reranking, so
  the next A2 experiment should test a new source rather than only retuning
  v20/v21 weights.

New validation-only script:

- Local:
  `scripts/a2_covis_multiseed_stability.py`
- Remote:
  `/home/huangyk/AFAC2026/scripts/a2_covis_multiseed_stability.py`

Experiment:

- Build item-to-target co-visitation/session-kNN recall from train histories.
- Fuse it into the production base proxy only for non-empty histories.
- Evaluate sparse validation over seeds `2026, 7, 19, 42, 123`.
- Search conservative co-vis weights:
  `0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8`.
- This run is CPU-only / low priority and does not touch A1 GPU7 work.

Remote execution:

- PID file:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_multiseed_stability_20260630.pid`
- Log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_multiseed_stability_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_multiseed_stability_20260630.json`

Early signal:

- First three completed seeds showed positive overall deltas against the base
  proxy:
  - seed `2026`: `+0.001787827086711602`
  - seed `7`: `+0.002652013027029554`
  - seed `19`: `+0.004420915803089953`
- The lift is mainly from short-history buckets such as `len2_3`.
- Risk: `len4p` can be negative on some seeds, so promotion should be limited
  to short-history buckets unless the full five-seed result is clean.

Short-history-only rerun:

- Motivation:
  protect `len4p`, because all-bucket co-vis produced a negative mean delta
  for that bucket.
- Apply buckets:
  `len1`, `len2_3`
- Remote Python PID:
  `2931370`
- Log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_short_multiseed_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_short_multiseed_20260630.json`
- Early signal:
  - seed `2026`: `+0.0023663540942557293`
  - seed `7`: `+0.0023889868702013373`
  - seed `19`: `+0.005436564509730457`
  - `len4p` is unchanged by construction.

Final short-history validation result:

- mean base proxy: `0.4637476307328183`
- mean best: `0.4670716980236211`
- mean delta: `+0.0033240672908027903`
- delta std: `0.001131586152788762`
- wins: `5/5`
- best weights by seed: `0.5, 0.5, 0.8, 0.8, 0.5`
- bucket mean delta:
  - `empty`: `0.0`
  - `len1`: `+0.0032932993388712474`
  - `len2_3`: `+0.006795778787596407`
  - `len4p`: `0.0`

Full-data conservative candidate:

- Script:
  `scripts/a2_submit_v22_covis_short.py`
- Remote output:
  `/home/huangyk/AFAC2026/submission/A2_v22_covis_short_w010_top3.csv`
- Local copy:
  `submission/A2_v22_covis_short_w010_top3.csv`
- Base:
  `/home/huangyk/AFAC2026/submission/A2_v20_fusion.csv`
- Config:
  - co-vis weight: `0.1`
  - protect v20 top `3`
  - apply only to `len1` and `len2_3`
- Row-change risk:
  - `empty`: `0.0`
  - `len4p`: `0.0`
  - `len1`: `0.15154536390827517`
  - `len2_3`: `0.21859633437639697`
- MD5:
  `9b41862a10bdab0815f25e6c681a9881`
- Format validation:
  passed.

## 2026-06-30 Parallel v23/v24 Work

Two independent A2 agents were launched after confirming v22:

- A2 v23 empty-history segmented calibration
  - Agent: `019f1795-b2da-7852-ba83-8bd67ce0373c`
  - Scope: empty-history users only; non-empty should remain v20/v22.
  - Direction: high-support user-profile segments, top10 reorder or cold
    source fusion among rule/student/XGB/pop/group priors.
  - Required validation: multi-seed sparse validation, empty bucket lift, no
    non-empty changes.

- A2 v24 candidate-pool reranker
  - Agent: `019f1796-8ec9-74a1-a420-5bddc4afabbe`
  - Scope: candidate union and learned reranking, primarily `len1/len2_3`.
  - Direction: v20/base/student/GRU/two-stage/co-vis/popularity/user group
    candidates with source-rank, reciprocal-rank, bucket, popularity,
    user-profile and co-vis features.
  - Required validation: multi-seed NDCG, bucket deltas, win count, and
    controlled churn; do not overwrite submission files.

Completed results:

- A2 v23 empty-history segmented calibration did run in parallel on the
  server. The earlier agent handle became unavailable, but the remote log and
  JSON were written:
  - Script:
    `/home/huangyk/AFAC2026/scripts/a2_empty_segment_calibration.py`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_calibration_gpu3_20260630.log`
  - JSON:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_calibration_gpu3_20260630.json`
  - Runtime: `1655.964` seconds.
  - Empty-history base eval mean: `0.3751614251233296`
  - Empty-history policy eval mean: `0.380468764062363`
  - Mean empty delta: `+0.005307338939033323`
  - Delta std: `0.021386587452883844`
  - Wins: `2/5`
  - Mean changed rate: `0.9944944231546758`
  - Decision: not promotable as-is. The mean is positive, but the signal is
    unstable and changes almost all empty-history rows. Continue only as a
    conservative v23b: lower churn, segment-specific policies, and require
    wins across seeds before full-data packaging.

- A2 v24 candidate-pool reranker also completed:
  - Script:
    `/home/huangyk/AFAC2026/scripts/a2_candidate_reranker_v24.py`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_candidate_reranker_v24_20260630.log`
  - JSON:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_candidate_reranker_v24_20260630.json`
  - Available model used:
    `sklearn_hgb_classifier` because LightGBM/XGBoost were unavailable in that
    run environment.
  - Mean base: `0.4635760716012231`
  - Mean co-vis source: `0.46450497368485266`
  - Mean reranker: `0.45346858502671045`
  - Mean delta vs base: `-0.010107486574512691`
  - Wins vs base: `0/5`
  - Bucket deltas:
    - `empty`: `0.0`
    - `len1`: `-0.016512106167733444`
    - `len2_3`: `-0.019374768711365765`
    - `len4p`: `0.0`
  - Decision: reject current v24. The co-vis source inside v24 was still
    positive (`+0.0009289020836295459`, wins `5/5`), but the learned reranker
    harmed ranking badly. A future v24b must first fix the model environment
    and validate a conservative rerank on held-out seeds before any submit.

## 2026-06-30 A2 v23b conservative empty-history pass

Reason:

- v23 empty-history calibration had positive mean delta but only `2/5` wins and
  `99.45%` mean changed rate, so it is not submission-safe.
- The follow-up should test whether empty-history lift survives a much lower
  churn policy before any full-data candidate is generated.

External evidence names and links recorded in the experiment JSON:

- GRU4Rec session-based recommendation paper:
  https://arxiv.org/abs/1511.06939
- Session-kNN vs GRU4Rec RecSys 2017:
  https://web-ainf.aau.at/pub/jannach/files/Conference_RecSys_2017.pdf
- OTTO Kaggle recommender system:
  https://www.kaggle.com/competitions/otto-recommender-system
- H&M silver medal solution repo:
  https://github.com/Wp-Zhang/H-M-Fashion-RecSys

New validation-only script:

- Local:
  `scripts/a2_empty_conservative_v23b.py`
- Remote:
  `/home/huangyk/AFAC2026/scripts/a2_empty_conservative_v23b.py`

Experiment:

- Scope: empty-history validation rows only; non-empty histories remain out of
  scope.
- Reuse v23 cold sources (`group`, `xgb`, `lr`, `pop`) but apply conservative
  gates:
  - high support: `min_support=120`
  - top-k lock: `lock_tops=7,8,9`
  - low source weights: `0.02,0.05,0.1,0.2`
  - segment must beat base on tune by at least `+0.002`
  - segment tune changed rate must be `<=0.35`
  - segment tune top1 changed rate must be `0.0`
- Full-data generation is intentionally not included in this run.

Remote execution:

- First CPU-only attempt failed before seed 2026 completed because the remote
  XGBoost build still attempted CUDA access with no visible GPU:
  - PID:
    `3245102`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_cpu_20260630.log`
  - JSON placeholder:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_cpu_20260630.json`
- GPU7 was checked before relaunch and was lightly used (`1183 MiB / 81559 MiB`,
  `6%` utilization). No process was killed.
- Relaunched on GPU7 with low priority `nice -n 15`:
  - Python PID:
    `3251680`
  - PID file:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_gpu7_20260630.pid`
  - Log:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_gpu7_20260630.log`
  - JSON:
    `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_gpu7_20260630.json`

Promotion rule:

- Consider full-data empty-history generation only if v23b reaches at least
  `4/5` wins with controlled eval changed rate.
- If the conservative gates collapse to near-zero changes, treat v23b as
  evidence that empty-history uplift is too unstable and prioritize v22b
  short-history co-vis reinforcement instead.

Final result:

- Status: complete.
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_conservative_v23b_gpu7_20260630.json`
- mean empty base eval: `0.3751614251233296`
- mean empty policy eval: `0.37575643852620055`
- mean empty delta: `+0.0005950134028709142`
- std empty delta: `0.0008129950566432642`
- wins: `2/5`
- mean changed rate: `0.05261707055301361`
- mean top1 changed rate: `0.0`
- Per-seed deltas:
  - `2026`: `+0.0009176661152948684`
  - `7`: `0.0`
  - `19`: `0.0`
  - `42`: `+0.0020574008990597026`
  - `123`: `0.0`
- Decision:
  reject for submission. v23b fixed the churn problem but the lift collapsed
  and did not meet the `4/5` win rule. Empty-history calibration should not be
  the next submit path; prioritize v22b short-history co-vis/session-kNN
  reinforcement.

## 2026-06-30 v23b Conservative Empty-History Follow-Up

External support:

- OTTO 3rd-place solution uses candidate extraction plus reranking and item-item
  scores including co-visitation coefficients:
  https://github.com/TheoViel/kaggle_otto_rs
- H&M silver medal solution combines multiple recall strategies and rankers for
  robustness:
  https://github.com/Wp-Zhang/H-M-Fashion-RecSys
- Session-kNN literature supports simple nearest-neighbor/session co-occurrence
  as a strong baseline versus GRU4Rec-style models:
  https://web-ainf.aau.at/pub/jannach/files/Conference_RecSys_2017.pdf

Running experiment:

- Name:
  `A2 v23b conservative empty-history calibration`
- Local script:
  `scripts/a2_empty_segment_conservative_v23b.py`
- Remote script:
  `/home/huangyk/AFAC2026/scripts/a2_empty_segment_conservative_v23b.py`
- Remote PID:
  initial run `3239743` failed on XGBoost CUDA initialization; retry PID
  `3247941`
- Remote log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_conservative_v23b_retry_20260630.log`
- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_conservative_v23b_retry_20260630.json`
- Config:
  - seeds: `2026,7,19,42,123`
  - min support: `80`
  - min tune/eval segment size: `35/35`
  - min tune delta: `0.035`
  - low source weights only: `0.05,0.1,0.2,0.35,0.5`
  - base top ranks locked: `3,5,7`

Promotion rule:

- Require wins at least `4/5`.
- Require mean changed rate much lower than v23, target below `0.35`.
- Require positive mean empty delta and no large negative seed.
- If this fails, do not package; continue with v22 short-history as the best
  offline-positive candidate.

Final result for this alternate retry:

- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_conservative_v23b_retry_20260630.json`
- mean empty delta: `0.0`
- wins: `0/5`
- changed rate: `0.0`
- Decision:
  reject. Conservative gates promoted no useful segments.

## 2026-06-30 A2 v22b Short-History Co-Vis Grid

Reason:

- v23b showed empty-history calibration can control churn but loses almost all
  lift (`wins=2/5`, mean delta `+0.000595`), so empty-history is not the next
  submit path.
- v22 short-history co-vis remained the strongest recent A2 offline signal:
  `5/5` wins, mean delta `+0.0033240672908027903`, with `empty` and `len4p`
  unchanged.
- External support remains OTTO/H&M/session-kNN: short-session co-visitation
  and candidate blending are common high-performing recommender patterns.

New validation-only script:

- Local:
  `scripts/a2_covis_v22b_grid.py`
- Remote:
  `/home/huangyk/AFAC2026/scripts/a2_covis_v22b_grid.py`

Experiment:

- Search separate weights for `len1` and `len2_3`.
- Search base top-k locks `0,1,2,3,4,5`.
- Keep `empty` and `len4p` unchanged by construction.
- Candidate count per seed: `379`.

Remote execution:

- Python PID:
  `3327843`
- PID file:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_grid_20260630.pid`
- Log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_grid_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_grid_20260630.json`
- GPU:
  not used; launched with `CUDA_VISIBLE_DEVICES=`.

Initial signal:

- seed `2026` best:
  - config: `keep_top_n=1`, `len1_weight=0.35`, `len23_weight=0.8`
  - delta vs base: `+0.0028626937727215807`
  - top1 changed rate: `0.0`
  - changed rate: `0.46125`
  - `len1` changed rate: `0.5224719101123596`
  - `len2_3` changed rate: `0.9713855421686747`

Promotion rule:

- Need 5-seed result at least as strong as v22:
  wins `5/5`, positive `len1` and `len2_3`, and no changes to `empty/len4p`.
- If the best config is too high-churn, run a follow-up constrained grid with
  stricter locks or changed-rate caps before full-data packaging.

Completed first grid result:

- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_grid_20260630.json`
- mean base: `0.4637476307328183`
- mean best: `0.46748212206736117`
- mean delta: `+0.003734491334542789`
- std delta: `0.0009321267342164263`
- wins: `5/5`
- bucket mean delta:
  - `empty`: `0.0`
  - `len1`: `+0.0051149727992584`
  - `len2_3`: `+0.007326189572481967`
  - `len4p`: `0.0`
- mean changed rate: `0.484125`
- mean top1 changed rate: `0.00975`
- Decision:
  positive but not yet submit-ready. This first grid selected the best config
  independently per seed, and the best configs are high-churn. A fixed-config
  aggregation rerun is required before packaging.

Fixed-config aggregation rerun:

- Purpose:
  keep all candidates in JSON and rank the same config across all five seeds.
- Python PID:
  `3334424`
- PID file:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_fixed_grid_20260630.pid`
- Log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_fixed_grid_20260630.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_fixed_grid_20260630.json`

Fixed-config result:

- Best fixed config:
  - `keep_top_n=1`
  - `len1_weight=1.0`
  - `len23_weight=1.0`
  - mean delta: `+0.0030748764084249647`
  - std delta: `0.0005621179684855188`
  - wins: `5/5`
  - mean changed rate: `0.5130000000000001`
  - mean top1 changed rate: `0.0`
  - bucket deltas:
    - `empty`: `0.0`
    - `len1`: `+0.003635661665769341`
    - `len2_3`: `+0.006177842887640628`
    - `len4p`: `0.0`
- Best low-churn fixed config:
  - `keep_top_n=2`
  - `len1_weight=0.35`
  - `len23_weight=0.2`
  - mean delta: `+0.0014391182111923805`
  - std delta: `0.00024143413481483324`
  - wins: `5/5`
  - mean changed rate: `0.295625`
  - mean top1 changed rate: `0.0`
  - bucket deltas:
    - `empty`: `0.0`
    - `len1`: `+0.001780942473928171`
    - `len2_3`: `+0.0028833622406573057`
    - `len4p`: `0.0`

Generated full-data A2 candidates:

- High-lift:
  - Remote/local CSV:
    `submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv`
  - Remote/local log:
    `logs/a2_parallel/submit_v22b_fixed_high_20260630.json`
  - MD5:
    `43be573c1f5eb0de6b30fe7867b2a749`
  - Format check:
    passed (`10000` rows, 10 items per row, no duplicate-row recommendations).
  - Full-data row changes vs v20:
    `empty=0`, `len4p=0`, `len1=91.82%`, `len2_3=96.04%`, top1 unchanged.
- Low-churn:
  - Remote/local CSV:
    `submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv`
  - Remote/local log:
    `logs/a2_parallel/submit_v22b_fixed_lowchurn_20260630.json`
  - MD5:
    `71352ec849993790167a8b47c775be10`
  - Format check:
    passed (`10000` rows, 10 items per row, no duplicate-row recommendations).
  - Full-data row changes vs v20:
    `empty=0`, `len4p=0`, `len1=70.19%`, `len2_3=52.82%`, top1 unchanged.

Decision:

- A2 v22b is the current strongest offline A2 enhancement direction.
- For a conservative online check, prefer the low-churn candidate first.
- For an aggressive A2-only check, the high-lift candidate has the stronger
  five-seed mean but substantially higher row churn.

Online result:

- submit06 low-churn:
  - A1 fixed to submit01.
  - A2 online score: `0.5002`.
  - Decision: reject; below v20/v21 online anchor `0.5003`.
- submit07 high-lift:
  - A1 fixed to submit01.
  - A2 online score: `0.4994`.
  - Decision: reject; high-churn short-history reranking degraded online.

Postmortem:

- v22b repeated the same failure pattern as earlier v21/v23 variants: offline
  sparse validation rewarded reranking, but Tianchi online did not.
- The fact that the high-churn config is worse than low-churn strongly suggests
  that row churn in short-history users is a real online risk even when top1 is
  unchanged.
- Future A2 experiments should be anchored to the online-confirmed v20/v21
  surface and must use much stricter churn caps, or a validation family that
  ranks known online submissions correctly.

Next A2 direction:

- Do not package v22b again.
- Search only extremely low-churn perturbations of v20/v21, with explicit
  constraints:
  - keep top `3-5`,
  - total changed rows preferably below `10-15%`,
  - no changes to empty or len4p unless separately validated,
  - evaluate against known online anchors v15/v20/v21/v22b low/high.

## 2026-07-01 A2 v25 Online-Anchor Evaluator

Reason:

- submit06 A2 v22b low-churn scored `0.5002`, and submit07 A2 v22b high scored
  `0.4994`, both below the v20/v21 family anchor `0.5003`.
- v22b sparse validation selected high-churn short-history reranking as
  positive, so the old proxy is misaligned with the known online ordering.
- The next validation must directly encode the online-anchor ordering and must
  not rank v22b high above v20/v21.

External evidence used:

- OTTO 3rd-place solution:
  `https://github.com/TheoViel/kaggle_otto_rs`
  - supports candidate extraction plus reranking and item-item/co-visitation
    coefficients.
- H&M silver medal solution:
  `https://github.com/Wp-Zhang/H-M-Fashion-RecSys`
  - supports multiple recall strategies, rankers, and ensembling for
    robustness.
- GRU4Rec:
  `https://arxiv.org/abs/1511.06939`
  - supports keeping sequence rank lists as candidate sources.
- Session-kNN/co-occurrence evidence:
  `https://arxiv.org/abs/1807.05739`
  - supports simple item/session KNN as a robust source, but only under
    conservative blending after the v22b online failure.

New validation-only script:

- Local:
  `scripts/a2_online_anchor_v25.py`
- Remote:
  `/home/huangyk/AFAC2026/scripts/a2_online_anchor_v25.py`

Evaluator:

- Reads known A2 online anchors:
  - `v15/current = 0.4947`
  - `v20_fusion = 0.5003`
  - `v21_bucket = 0.5003`
  - `v22b_low = 0.5002`
  - `v22b_high = 0.4994`
- Computes row churn and top3 churn versus v20.
- Fits an anchor churn penalty from v22b low/high so calibrated ordering passes:
  `v20_fusion > v22b_low > v22b_high`.
- Searches v25 ultra-low-churn perturbations:
  - base: v20/proxy ranker surface,
  - source: short-history co-vis/session-kNN,
  - keep top: `5, 7, 8`,
  - weights: `0.005, 0.01, 0.02, 0.035, 0.05, 0.08`,
  - total changed caps: `3%, 5%, 8%, 10%, 15%`,
  - top1/top3 must remain unchanged for promotion.

Remote execution:

- Python PID:
  `1719667`
- PID file:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_online_anchor_v25_20260701.pid`
- Log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_online_anchor_v25_20260701.log`
- JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_online_anchor_v25_20260701.json`
- Launch mode:
  `CUDA_VISIBLE_DEVICES=` and `nice -n 15`, validation-only, no submission
  generation.

Initial anchor check from log:

- `anchor_order_pass = true`
- calibrated order begins:
  `v20_fusion`, `v22b_low`, `v22b_high`
- calibrated deltas:
  - `v20_fusion`: `0.0`
  - `v22b_low`: `-0.0009044317888076197`
  - `v22b_high`: `-0.003002823591575036`

Promotion rule:

- Do not package from this run automatically.
- A v25 config can advance to a full-data generation script only if:
  - online-anchor evaluator keeps `v22b_high` below `v22b_low` and below v20;
  - fixed config has at least `4/5` seed wins;
  - mean sparse-validation delta is positive after anchor adjustment;
  - mean total changed rate is `<= 0.15`;
  - mean top1 and top3 changed rates are both `0.0`;
  - `empty` and `len4p` remain unchanged.

Completion update on 2026-07-01:

- Remote v25 validation finished successfully.
- Result JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_online_anchor_v25_20260701.json`
- Runtime: `208.75` seconds.
- Seeds completed: `[2026, 7, 19, 42, 123]`.
- Configs searched: `481`.
- Anchor order check: passed.
- Anchor churn penalty: `0.006500000000000001`.
- Best anchor-adjusted / best positive low-churn config:
  - `name = len2_3_k8_tail3_w0.08_cap0.05`
  - `buckets = len2_3`
  - `weight = 0.08`
  - `keep_top_n = 8`
  - `tail_lock_n = 3`
  - `max_changed_rate = 0.05`
- Multi-seed validation:
  - mean delta: `+0.00048618245061745615`
  - std delta: `0.000339490312661385`
  - wins: `5/5`
  - mean changed rate: `0.04225`
  - top1 changed rate: `0.0`
  - top3 changed rate: `0.0`
  - mean anchor-adjusted delta: `+0.00021155745061745608`
- Bucket deltas:
  - `empty = 0.0`
  - `len1 = 0.0`
  - `len2_3 = +0.001095690945661154`
  - `len4p = 0.0`
- Decision:
  - Use this v25 evaluator as the current A2 offline-alignment gate.
  - Do not trust older sparse validation alone.
  - The only current A2 positive direction is ultra-low-churn `len2_3`
    tail reranking around the v20/v21 online anchor.
  - Next step is a separate full-data candidate generation script for this
    fixed config, then online check with A1 fixed to submit01.

Full-data candidate generated on 2026-07-01:

- Script:
  `scripts/a2_submit_v25_lowchurn_len23.py`
- Remote output:
  `/home/huangyk/AFAC2026/submission/A2_v25_lowchurn_len23_k8_tail3_w008_cap005.csv`
- Remote log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/submit_v25_lowchurn_len23_20260701.json`
- Config:
  - base: `submission/A2_v20_fusion.csv`
  - buckets: `len2_3`
  - weight: `0.08`
  - keep top n: `8`
  - tail lock n: `3`
  - max changed rate: `0.05`
- Full-data change profile:
  - proposals: `206`
  - applied changes: `206`
  - total changed rate: `0.0206`
  - `empty`: unchanged
  - `len1`: unchanged
  - `len2_3`: `206 / 4474` changed, changed rate `0.04604380867232901`
  - `len4p`: unchanged
  - top1 changed rate: `0.0`
  - top3 changed rate: `0.0`
- Submit08 candidate package:
  `online_submissions/2026-07-01/submit_08_a1_submit01_a2_v25_lowchurn/prediction.zip`
- Contents:
  - A1: submit01 anchor, MD5 `21205bc10ba890e6d225283ffad73d2d`
  - A2: v25 low-churn len2_3 candidate, MD5 `7a71aa111883b6c452fe489246ffcbea`
  - zip MD5: `0f5ed4d6ad78a4117d09b3fd1fdd1209`
- Local and remote format validation: passed.
- Status:
  - Pending Tianchi online validation.
  - Treat as an A2 route test, not a promoted baseline until online score
    beats `0.5003`.

## 2026-07-01 Submit09 / Submit10 A2 Route Tests

Generated after the A2 deep exploration completed.

Submit09 conservative package:

- Directory:
  `online_submissions/2026-07-01/submit_09_a1_submit01_a2_v26_conservative`
- Zip:
  `online_submissions/2026-07-01/submit_09_a1_submit01_a2_v26_conservative/prediction.zip`
- A1:
  submit01 anchor, MD5 `21205bc10ba890e6d225283ffad73d2d`.
- A2:
  `submission/A2_v26_v1_conservative_len1_len23_k7_tail3_w008_cap003.csv`
- A2 MD5:
  `d9526c5c673939dd5ec7382ee73101bf`
- Zip MD5:
  `337a1458a1364f810637d5a67d78dc08`
- Full-data change profile:
  - changed rows: `300 / 10000`
  - changed rate: `0.03`
  - top1 changed: `0`
  - top3 changed: `0`
  - empty unchanged
  - len1 changed: `38 / 1003`
  - len2_3 changed: `262 / 4474`
  - len4p unchanged
- Validation basis:
  v25 broader-seed anchor gate best:
  `len1+len2_3_k7_tail3_w0.08_cap0.03`,
  mean delta `+0.000292670013932255`,
  anchor-adjusted delta `+0.00009767001393225501`.
- Status:
  online checked; not promoted.
- Tianchi online result reported by user:
  - A2 score: `0.5003`
  - This ties the v20/v21 anchor but does not improve it.
- Decision:
  - Submit09 is stable but not useful as a promoted baseline.
  - The v25 broader-seed conservative gate is safe, but too conservative to
    produce measurable online uplift.
  - Keep current A2 baseline as v20/v21 `0.5003` unless submit10 or a later
    package exceeds it.

Submit10 aggressive package:

- Directory:
  `online_submissions/2026-07-01/submit_10_a1_submit01_a2_v27_covis_aggressive`
- Zip:
  `online_submissions/2026-07-01/submit_10_a1_submit01_a2_v27_covis_aggressive/prediction.zip`
- A1:
  submit01 anchor, MD5 `21205bc10ba890e6d225283ffad73d2d`.
- A2:
  `submission/A2_v27_v2_covis_k5_l1_005_l23_012.csv`
- A2 MD5:
  `81168b36aa19a3d280fe3dcc5a096e75`
- Zip MD5:
  `5502ed9635b6003f82ac05de8aef440b`
- Full-data change profile:
  - changed rows: `1121 / 10000`
  - changed rate: `0.1121`
  - top1 changed: `0`
  - top3 changed: `0`
  - empty unchanged
  - len1 changed: `22 / 1003`
  - len2_3 changed: `1099 / 4474`
  - len4p unchanged
- Validation basis:
  A2 deep V2 best fixed config:
  `keep_top_n=5, len1_weight=0.05, len23_weight=0.12`,
  mean delta `+0.0006976275592436076`,
  wins `5/5`.
- Status:
  online checked; not promoted.
- Tianchi online result reported by user on 2026-07-02:
  - A2 score: `0.5003`
  - This ties the v20/v21 anchor and submit09, but does not improve it.
- Decision:
  - Reject as an A2 improvement.
  - The aggressive co-vis route changes `1121 / 10000` rows but still produces
    no measurable online gain.
  - Current A2 anchor remains v20/v21 `0.5003`.
- Diagnosis:
  - The short-history co-vis family can create offline-positive changes, but
    those changes are not aligned with the hidden online reward.
  - Changing tail positions while keeping top1/top3 fixed appears insufficient
    for online movement.
  - Further A2 work should stop launching weight/churn variants until we have
    a better bucket-level feedback decomposition.

## 2026-07-01 A2 Candidate-Pool Ranker Parallel Search

Purpose:

- Start a real A2 ranker line rather than only tail-fusing existing v20 lists.
- Explore:
  - empty / len1 / len2_3 bucket-specific application,
  - multi-recall candidate pools,
  - candidate-level features,
  - LGBM/XGB/sklearn rankers,
  - top-rank lock and v20/v22b/v25 anchor/churn gate before packaging.

Remote launcher:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a2_ranker_parallel_20260701.py`
- Parent PID:
  `497329`
- State JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_ranker_parallel_20260701.json`
- Launch mode:
  parallel CPU ranker experiments, no direct submission generation.

Parallel jobs:

1. `len23_lgbm_k8`
   - PID: `497332`
   - Output: `logs/a2_parallel/a2_ranker_len23_lgbm_k8_20260701.json`
2. `len23_xgb_k8`
   - PID: `497334`
   - Output: `logs/a2_parallel/a2_ranker_len23_xgb_k8_20260701.json`
3. `len1_len23_lgbm_k5`
   - PID: `497336`
   - Output: `logs/a2_parallel/a2_ranker_len1_len23_lgbm_k5_20260701.json`
4. `empty_len1_len23_sklearn_k5`
   - PID: `497338`
   - Output:
     `logs/a2_parallel/a2_ranker_empty_len1_len23_sklearn_k5_20260701.json`
5. `len23_sklearn_k7`
   - PID: `497339`
   - Output: `logs/a2_parallel/a2_ranker_len23_sklearn_k7_20260701.json`

Initial status:

- All five jobs running.
- Current baseline remains v20/v21 A2 `0.5003`.
- No candidate should be packaged unless it beats base offline and passes
  anchor/churn checks.

## 2026-07-02 A2 Strict Delta Replay Gate

Purpose:

- Treat v20/v21 online `0.5003` as hard anchor.
- Explain why v22b/v26/v27 did not improve online.
- Prevent further co-vis tail-churn variants unless they change a new bucket or
  top-rank mechanism.

Server artifact:

- Script:
  `/home/huangyk/AFAC2026/scripts/a2_strict_delta_replay.py`
- Result:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_strict_delta_replay_20260702.json`

Replay against v20/v21 anchor:

- `submit06_lowchurn`:
  - online A2: `0.5002`
  - top1 changed: `0`
  - top3 changed: `350`
  - top10 changed: `3067`
  - len1 top3 rate: `9.13%`
  - len2_3 top3 rate: `5.40%`
- `submit07_high`:
  - online A2: `0.4994`
  - top1 changed: `0`
  - top3 changed: `2686`
  - top10 changed: `5218`
  - len1 top3 rate: `33.98%`
  - len2_3 top3 rate: `50.93%`
- `submit09_conservative`:
  - online A2: `0.5003`
  - top3 changed: `0`
  - top10 changed: `300`
  - len2_3 top10 rate: `5.84%`
- `submit10_aggressive`:
  - online A2: `0.5003`
  - top3 changed: `0`
  - top10 changed: `1121`
  - len2_3 top10 rate: `24.44%`

Decision:

- Tail-only top10 movement is neutral, not an improvement signal.
- Broad top3 movement in len1/len2_3 is risky and has online negative evidence.
- Further A2 work should stop making co-vis tail variants.
- A promotable A2 route must either:
  - make a very small top3 change backed by stronger candidate-level evidence,
    or
  - introduce a genuinely new recall/candidate source that is not equivalent to
    the current co-vis tail rewrite family.

## 2026-07-02 A2 Gated Low-Churn Ranker/Recall Run

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a2_gated_ranker_20260702.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a2_parallel/gated_ranker_20260702`
- Anchor row matrix:
  `/home/huangyk/AFAC2026/logs/a2_parallel/gated_ranker_20260702/a2_anchor_row_matrix_20260702.csv`
- Summary:
  `/home/huangyk/AFAC2026/logs/a2_parallel/gated_ranker_20260702/summary.json`

Candidates:

- `a2_r1_embedding_len1_top3cap50`
  - new source: item-embedding similarity
  - target bucket: `len1`
  - top1 changed: `0`
  - top3 changed: `50`
  - top10 changed: `50`
  - top3 rate: `0.005`
  - gate: `pass`
- `a2_r2_transition_len23_top3cap80`
  - new source: sequence transition
  - target bucket: `len2_3`
  - top1 changed: `0`
  - top3 changed: `80`
  - top10 changed: `80`
  - top3 rate: `0.008`
  - gate: `pass`
- `a2_r3_empty_popular_tail_only`
  - source: popularity prior
  - target bucket: `empty`
  - top1 changed: `0`
  - top3 changed: `0`
  - top10 changed: `180`
  - gate: `pass`, but diagnostic only because tail-only changes have tied
    online before.
- `a2_r4_hybrid_len1_len23_tiny_top3`
  - new source: hybrid transition / embedding / co-vis
  - target buckets: `len1`, `len2_3`
  - top1 changed: `0`
  - top3 changed: `60`
  - top10 changed: `60`
  - top3 rate: `0.006`
  - gate: `pass`

Decision:

- These candidates satisfy the current strict top-rank safety gate:
  top1 unchanged and top3 changed below `1%`.
- `a2_r3_empty_popular_tail_only` should not be promoted alone because it is
  tail-only.
- The strongest online-test candidates are:
  - `a2_r1_embedding_len1_top3cap50`, because it introduces a non-co-vis source
    on `len1`;
  - `a2_r2_transition_len23_top3cap80`, because it introduces transition
    evidence on `len2_3`;
  - `a2_r4_hybrid_len1_len23_tiny_top3`, because it combines both with lower
    total top3 churn than failed submit06/07.

Online result for r1:

- `submit_12_a1_submit01_a2_r1_embedding_len1`
  - A2: `0.5002`
  - A2 delta vs v20/v21: `-0.0001`
  - Decision: reject `a2_r1_embedding_len1_top3cap50`.

Attribution:

- Changed rows: `50`
- All changed rows are `len1`.
- top1 changed: `0`
- top3 changed: `50`
- top10 changed: `50`
- Added items:
  - count: `50`
  - unique: `32`
  - train-frequency mean: `3367.9`
  - train-frequency median: `1704.5`
- Removed anchor items:
  - count: `50`
  - train-frequency mean: `39434.3`
  - train-frequency median: `26785.0`

Revised A2 lesson:

- Even very small top3 changes can hurt when they replace strong anchor/popular
  items with lower-frequency embedding-neighbor items.
- For `len1`, item embedding similarity alone is not enough evidence for top3
  insertion.
- Future A2 top3 changes must require:
  - candidate is not much colder than the removed anchor item;
  - transition/co-occurrence support agrees with embedding support;
  - per-row replacement score beats a popularity/anchor-retention threshold.
- Keep v20/v21 as A2 anchor at `0.5003`.

## 2026-07-02 A2 PopGuard Follow-Up Parallel Exploration

Purpose:

- Continue from the rejected r1 embedding-len1 result.
- Add popularity and anchor-retention guards so new candidates do not replace
  hot anchor items with much colder embedding neighbors.
- Generate four low-churn candidates for future single-variable online tests.

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a2_popguard_followup_20260702.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a2_parallel/popguard_followup_20260702`
- Summary:
  `/home/huangyk/AFAC2026/logs/a2_parallel/popguard_followup_20260702/summary.json`

Candidates:

- `a2_pg1_len1_embedding_agree_popguard`
  - source: embedding plus transition/co-occurrence agreement
  - target bucket: `len1`
  - top1 changed: `0`
  - top3 changed: `40`
  - top10 changed: `40`
  - top3 rate: `0.004`
  - gate: `pass`
- `a2_pg2_len23_transition_popguard`
  - source: transition
  - target bucket: `len2_3`
  - top1 changed: `0`
  - top3 changed: `60`
  - top10 changed: `60`
  - top3 rate: `0.006`
  - gate: `pass`
- `a2_pg3_len1_len23_hybrid_popguard`
  - source: hybrid embedding / transition / co-vis with popularity guard
  - target buckets: `len1`, `len2_3`
  - top1 changed: `0`
  - top3 changed: `60`
  - top10 changed: `60`
  - top3 rate: `0.006`
  - gate: `pass`
- `a2_pg4_len23_tail_popguard`
  - source: transition with tail-only insertion
  - target bucket: `len2_3`
  - top1 changed: `0`
  - top3 changed: `0`
  - top10 changed: `180`
  - top3 rate: `0.000`
  - gate: `pass`, but diagnostic only because tail-only variants have tied
    online before.

Current preference before online testing:

- Most meaningful A2 candidates:
  - `a2_pg1_len1_embedding_agree_popguard`, because it directly fixes r1 by
    requiring agreement and popularity guard.
  - `a2_pg2_len23_transition_popguard`, because it avoids the failed len1
    embedding replacement pattern and targets `len2_3`.
- Diagnostic only:
  - `a2_pg4_len23_tail_popguard`.

Online result for pg2:

- `submit_16_a1_gat_a2_pg2_len23_popguard`
  - A1: `0.7630`
  - A2: `0.5003`
  - Decision: reject as an A2 improvement; safe but neutral.
- Interpretation:
  - The confirmed A1_gat anchor is stable in this package.
  - `len2_3` transition popguard with top3 changed `60` rows did not improve
    over v20/v21.
  - A2 needs either a stronger new recall source or a different scoring target;
    small guarded top3 movement alone is not enough.

## 2026-07-03 Candidate-Pool Bucket Ranker Route

Purpose:

- Move beyond v20 top10 micro-edits.
- Build multi-recall candidate pools and bucket-specific rankers for A2.
- Keep A1 fixed to confirmed `A1_gat.csv` for package attribution.

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/launch_a2_candidate_pool_ranker_20260703.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a2_parallel/candidate_pool_ranker_20260703`
- Summary:
  `/home/huangyk/AFAC2026/logs/a2_parallel/candidate_pool_ranker_20260703/summary.json`

Candidates:

- `a2_cp1_empty_pop_cat_ranker`
  - target bucket: `empty`
  - top1 changed: `0`
  - top3 changed: `1116`
  - top10 changed: `3503`
  - empty top3 rate: `31.75%`
  - gate: `pass`
- `a2_cp2_len1_transition_embedding_ranker`
  - target bucket: `len1`
  - top1 changed: `0`
  - top3 changed: `628`
  - top10 changed: `1181`
  - len1 top3 rate: `53.09%`
  - gate: `pass`
- `a2_cp3_len23_multirecall_ranker`
  - target bucket: `len2_3`
  - top1 changed: `0`
  - top3 changed: `3266`
  - top10 changed: `4484`
  - gate: `hold` because churn is too high for first online test.
- `a2_cp4_all_bucket_hybrid_ranker`
  - target buckets: `empty`, `len1`, `len2_3`
  - top1 changed: `0`
  - top3 changed: `5007`
  - top10 changed: `9168`
  - gate: `hold` because churn is too high.

Generated packages:

- `submit_19_a1_gat_a2_cp1_empty_popcat_ranker`
  - A1: `A1_gat.csv`
  - A2: `a2_cp1_empty_pop_cat_ranker.csv`
  - Local zip:
    `online_submissions/2026-07-03/submit_19_a1_gat_a2_cp1_empty_popcat_ranker/prediction.zip`
- `submit_20_a1_gat_a2_cp2_len1_ranker`
  - A1: `A1_gat.csv`
  - A2: `a2_cp2_len1_transition_embedding_ranker.csv`
  - Local zip:
    `online_submissions/2026-07-03/submit_20_a1_gat_a2_cp2_len1_ranker/prediction.zip`

Decision:

- These are higher-churn, higher-upside A2 tests than the previous pg-series.
- Submit `submit19` first if testing empty/cold-start potential.
- Submit `submit20` first if testing short-history `len1` ranker potential.
- Do not submit cp3/cp4 before cp1/cp2 results because their churn is much
  higher.

## 2026-07-03 Learned Candidate Ranker Route

Purpose:

- Replace heuristic scoring with supervised candidate-level learning.
- Train multiple ranker/classifier variants on train positives plus sampled
  candidate negatives.
- Keep A1 fixed to confirmed `A1_gat.csv` in generated packages.

Server execution:

- Script:
  `/home/huangyk/AFAC2026/scripts/train_a2_learned_ranker_20260703.py`
- Output directory:
  `/home/huangyk/AFAC2026/logs/a2_parallel/learned_ranker_20260703`

Completed candidates:

- `lgbm_cls_empty_len1_lock1_cap300`
  - model: LightGBM binary classifier
  - buckets: `empty`, `len1`
  - train samples: `183750`
  - top1 changed: `0`
  - top3 changed: `600`
  - top10 changed: `4698`
  - generated package:
    `online_submissions/2026-07-03/submit_21_a1_gat_a2_lgbm_learned_cap300/prediction.zip`
  - online A2: `0.4643`
  - decision: hard reject.
- `torch_mlp_empty_len1_len2_3_lock1_cap250`
  - model: Torch MLP on GPU-visible device
  - buckets: `empty`, `len1`, `len2_3`
  - train samples: `174258`
  - top1 changed: `0`
  - top3 changed: `750`
  - top10 changed: `9183`
  - generated package:
    `online_submissions/2026-07-03/submit_22_a1_gat_a2_torch_mlp_cap250/prediction.zip`

High-churn completed diagnostics:

- Uncapped LightGBM and CatBoost versions were too aggressive:
  top3 changed `4695+` / `8040+`.
- They should not be submitted before capped candidates.

Running / pending:

- XGBoost `len2_3` ranker is still running as of the last check.

Decision:

- Do not submit `submit_22` after the `submit_21` result unless explicitly
  using a slot for a high-risk negative control.
- The pointwise learned-ranker route is currently not online-aligned:
  top1 remained locked, but top10 changed thousands of rows and online A2
  collapsed.
- Next learned-ranker iteration must be anchor-constrained:
  - keep top3 or top5 fixed by default;
  - only promote candidates with a large learned margin over the specific
    anchor item being replaced;
  - cap top10 churn per bucket;
  - train/evaluate with a groupwise/listwise validation that directly compares
    against v20/v21, v22b negative anchors, r1 negative anchor, and submit21
    hard-negative shape.
