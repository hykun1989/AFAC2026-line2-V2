# A2 External Research And Next Experiments

Updated: 2026-06-30

Scope: Agent 2 A2 / cross-task enhancement research. This note does not replace
`CURRENT_BASELINE.md`; it records evidence and low-risk next experiments after
submit04/submit05 online feedback.

## Current Online Facts

- submit05: A1 `0.7430`, A2 `0.5003`.
- A1 online anchor remains submit01 A1 `0.7612`.
- A2 online-effective anchor remains v20 fusion, submit04 A2 `0.5003`.
- v21 bucket fusion matched v20 online A2 `0.5003`; do not promote v21 over v20.
- Do not spend Agent 2 effort on Agent 1's A1 evaluation alignment work.

## Evidence Links

External sources checked:

- OTTO 3rd place repo: classical candidate extraction plus reranker; about 80
  candidates per session; features include item-item scores from word2vec,
  matrix-factorization similarity, and co-visitation coefficients.
  https://github.com/TheoViel/kaggle_otto_rs
- OTTO solution repo: pipeline uses covisitation matrices, train/val split,
  co-occurrence matrices, candidate generation, feature extraction, training,
  and inference; generated top-100 candidates.
  https://github.com/nlztrk/OTTO-Multi-Objective-Recommender-System
- H&M silver medal repo: two recall strategies plus LGB ranker, LGB classifier,
  and DNN; ensembling different recall/ranking outputs improved robustness.
  https://github.com/Wp-Zhang/H-M-Fashion-RecSys
- GRU4Rec paper: RNN session models are designed for short-session next-item
  recommendation.
  https://arxiv.org/abs/1511.06939
- EASE paper: closed-form linear model for sparse implicit-feedback
  recommendation; useful as a simple item-item candidate source.
  https://arxiv.org/abs/1905.03375
- Session-kNN vs GRU4Rec paper: strong nearest-neighbor baselines can beat
  GRU4Rec in many session settings, and weighted hybrids often work best.
  https://web-ainf.aau.at/pub/jannach/files/Conference_RecSys_2017.pdf
- 2026-06-30 live recheck: OTTO official dataset repository describes a
  large-scale real-world e-commerce session dataset used for Kaggle-style
  session recommendation research.
  https://github.com/otto-de/recsys-dataset
- 2026-06-30 live recheck: OTTO 3rd-place solution repository uses a
  candidate-extraction plus reranker pipeline, with item-item scores including
  word2vec similarity, matrix-factorization similarity and co-visitation
  coefficients.
  https://github.com/TheoViel/kaggle_otto_rs
- 2026-06-30 live recheck: H&M silver medal solution repository combines two
  recall strategies with LGB ranker, LGB classifier and DNN rankers, and reports
  that ensembling improves robustness.
  https://github.com/Wp-Zhang/H-M-Fashion-RecSys
- LightGBM docs: `lambdarank` and `rank_xendcg` support ranking/NDCG-oriented
  training; `LGBMRanker` requires per-query group sizes.
  https://lightgbm.readthedocs.io/en/latest/Parameters.html
  https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRanker.html

Search protocol:

- Queries included "Kaggle H&M Personalized Fashion Recommendations winning
  solution candidate generation ranking blending GitHub", "Kaggle OTTO
  Recommender System solution co-visitation reranker GitHub", "GRU4Rec
  session-based recommendations paper", "EASE recommender sparse implicit data",
  and "LightGBM lambdarank objective official documentation".

## Local Data / Algorithm Diagnosis

Local EDA on the A2 recommendation data folder under `data/`:

- Train rows: `40000`; test rows: `10000`; users: `50000`; items: `2156`;
  target items: `235`.
- Train history lengths are long: empty `0`, len1 `391`, len2_3 `622`,
  len4p `38987`, mean length `103.65`.
- Test history lengths are sparse: empty `3515` (`35.15%`), len1 `1003`,
  len2_3 `4474`, len4p `1008`, mean length `12.27`, median `3`.
- Target labels are very long-tailed: min/median/mean/max count
  `1 / 12 / 170.21 / 5212`; `110 / 235` targets have fewer than 10 training
  rows; top10 targets explain `56.2%` of train rows; top30 explain `81.69%`.
- All 235 target items appear somewhere in train histories, so item-item
  transition/covisitation/EASE-style sources are feasible.

Prediction-diff diagnosis:

- v20 vs v15:
  - Empty users: `68.11%` rows changed but top10 set overlap is `1.0000` and
    top1 changed `0.0`; v20 mostly reorders cold recommendations.
  - Non-empty users: `94-95%` rows changed, but top10 overlap remains about
    `0.971-0.975`; v20 is a conservative reranking/blend over the same pool.
- v21 vs v20:
  - Empty users: only `23.95%` rows changed, top1 unchanged, overlap `0.9766`.
  - Non-empty users: about `98.8%` rows changed, top1 changed `11.7-17.6%`,
    overlap `0.840-0.869`.
  - Since v21 did not improve online, the extra bucket-specific movement is
    likely validation overfit, especially in len1/len2_3/len4p.

Existing experiment signal:

- v20 focused fusion transferred online: validation delta about `+0.00407`
  versus same-run v15, online A2 improved from known v15/V7 `0.4947` to
  `0.5003`.
- v21 bucket search added validation lift to `0.5088177` but did not transfer
  online; small single-split bucket gains should be treated as noise unless
  multi-seed stable.
- K-fold student: cold-only improved `0.3543 -> 0.3928`, but one standalone
  blend log selected `sw=0.0` for overall score. Use student as cold candidate
  source only; do not increase cold student weight blindly.
- Two-stage neural source alone is weaker than v20 family (`ensemble_2stage`
  CPU best around `0.4914` in old log), but it remains useful as a blended
  rank list.
- Local EASE/graph validation run on 2026-06-30 did not beat the current
  family as a standalone blend. Best observed total was about `0.47118` in the
  old rule/EASE script; however non-empty-only scores reached about `0.5452`,
  so the source may still be useful as a candidate feature/list in a v20-style
  fusion, not as a replacement.

## Ranked Experiment List

### Running: v23b conservative empty-history calibration

Why:

- v23 empty-history calibration had positive mean delta
  `+0.005307338939033323`, but only `2/5` wins and changed almost all empty
  rows (`0.9944944231546758` changed rate).
- The correct follow-up is a conservative policy layer, not a full-data submit.

Implementation:

- Local script:
  `scripts/a2_empty_segment_conservative_v23b.py`
- Remote script:
  `/home/huangyk/AFAC2026/scripts/a2_empty_segment_conservative_v23b.py`
- Remote PID:
  initial run `3239743` failed on XGBoost CUDA initialization; retry PID
  `3247941`
- Remote log:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_conservative_v23b_retry_20260630.log`
- Remote JSON target:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_empty_segment_conservative_v23b_retry_20260630.json`
- Config:
  - seeds: `2026,7,19,42,123`
  - min support: `80`
  - min tune/eval segment size: `35/35`
  - min tune delta for segment promotion: `0.035`
  - low source weights only: `0.05, 0.1, 0.2, 0.35, 0.5`
  - base top ranks locked: `3, 5, 7`

Promotion rule:

- Require wins at least `4/5`.
- Require mean changed rate materially below v23, target below `0.35`.
- Require positive mean empty delta and no single seed with a large negative
  regression. If these fail, do not package v23b.

### P0: Multi-seed stability audit for v20/v21-style fusion

Why:

- v21 changed many non-empty rankings but did not improve online.
- Before any more bucket tuning, measure whether v20 weights are more stable
  than v21 across seeds `[2026, 7, 19, 42, 123]`.

Validation:

- Rebuild the same rank-list sources on each sparse validation split.
- Score v15, v20 global weights, v21 global weights, and v21 bucket weights.
- Report mean, std, win count, and bucket deltas.

Promotion rule:

- Only consider a new weight set if it beats v20 mean by at least `+0.0015`,
  wins at least `4/5` seeds, and has no bucket with mean negative delta worse
  than `-0.001`.

### P1: Add a conservative item-item / session-kNN rank-list source

Why:

- OTTO/H&M solutions and the session-kNN paper support co-visitation/item-item
  candidates as strong short-history sources.
- This project already has strong history rules, but v20/v21 top10 overlap
  suggests candidate pool diversity is limited.

Low-risk implementation:

- Build item-to-target maps from train using last item, last 2-3 items,
  dedup-history co-occurrence, and count-weighted co-visitation.
- For len1/len2_3 users, generate a top100 `covis` rank list.
- Fuse with v20 rank lists using small weights `[0.05, 0.1, 0.2, 0.3]`.
- Do not apply to empty users.

Promotion rule:

- Needs multi-seed mean lift and stable len1/len2_3 improvement. If only
  non-empty improves but full score does not, keep as reranker feature only.

### P2: Candidate-pool reranker on v20 sources, not broad replacement

Why:

- High-scoring Kaggle recommender solutions use candidate generation followed
  by ranking, but the old local LGB/XGB ranker attempts had weak features or
  training failures.
- LightGBM ranking objectives are appropriate only if grouped by user/query.

Low-risk implementation:

- Candidate pool: union of v15, base, student, GRU, two-stage, and P1 covis
  top100.
- Features: per-source reciprocal rank, source membership flags, history
  length bucket, last/seq/signature counts, item popularity rank, target
  frequency, item metadata, user group frequency, EASE/covis score aggregates.
- Train `LGBMRanker(objective='lambdarank' or 'rank_xendcg')` with group sizes
  per user.
- First validate only on non-empty users; keep v20 cold output fixed.

Promotion rule:

- Must beat v20 on multi-seed NDCG and keep top1 churn below a controlled
  threshold unless the bucket-level lift is large.

### P3: Cold-start calibration rather than stronger cold model

Why:

- Cold users are 35.15% of test, but v20's cold improvement mostly reorders the
  same top10 set; increasing student weight did not clearly help overall.

Low-risk implementation:

- Segment empty users by high-support user profile signatures.
- For each segment, test only top10 reorder changes using rule, student, XGB,
  and popularity priors.
- Avoid introducing new cold items unless segment support is high.

Promotion rule:

- Cold bucket mean lift across multi-seed without changing global non-empty
  outputs.

### P4: Cross-task A1 -> A2 prior only as a diagnostic

Why:

- A1 product classification may encode item category/type signal relevant to
  recommendation, but A1 online alignment is currently unstable.

Low-risk implementation:

- Use current safe A1 anchor predictions only to derive item/category priors,
  not to change A1.
- Validate whether predicted product category or graph-neighbor category
  distribution helps two-stage/covis ranking for non-empty users.

Promotion rule:

- Only continue if A2 validation lift is independent of any rejected A1
  candidate and reproducible across seeds.

## Previous Validation / Runtime Notes

- Ran local command only:
  `python scripts/experiment_a2_ease_graph.py`
- Result: EASE/graph source is not a standalone replacement. Best total printed
  score was about `0.47118`; best non-empty bucket reached about `0.54522` in
  the old rule/EASE setting.
- This section is superseded by the later v22/v23/v24/v23b runs above.
- At the earlier time of writing, no remote experiment had been launched in
  that turn.
- Remote process check showed existing long-running `scripts/test_xgb_params.py`
  with PID `2803239`; it was not touched.
- Recent remote A2 generation log confirms
  `/home/huangyk/AFAC2026/submission/A2_v21_bucket_fusion.csv` was saved.

## Recommended Next Action

Create a new validation-only script named
`scripts/a2_multiseed_fusion_stability.py` that reuses the v20/v21 rank-list
builders and writes:

- `logs/a2_parallel/a2_multiseed_fusion_stability_YYYYMMDD.log`
- `logs/a2_parallel/a2_multiseed_fusion_stability_YYYYMMDD.json`

Do this before launching any new full-data A2 submission generation. The main
objective is to avoid another v21-style single-split gain that does not transfer
online.

## 2026-06-30 v22b Short-History Co-Vis Result

The next closed-loop step after v23b was to return to the only recent stable
A2 signal: short-history co-visitation/session-kNN.

Validation script:

- `scripts/a2_covis_v22b_grid.py`
- Remote JSON:
  `/home/huangyk/AFAC2026/logs/a2_parallel/a2_covis_v22b_fixed_grid_20260630.json`

Main result:

- best per-seed grid: mean delta `+0.003734491334542789`, wins `5/5`
- best fixed config:
  - `keep_top_n=1`
  - `len1_weight=1.0`
  - `len23_weight=1.0`
  - mean delta `+0.0030748764084249647`
  - wins `5/5`
  - top1 changed rate `0.0`
- best low-churn fixed config:
  - `keep_top_n=2`
  - `len1_weight=0.35`
  - `len23_weight=0.2`
  - mean delta `+0.0014391182111923805`
  - wins `5/5`
  - top1 changed rate `0.0`

Full-data candidates:

- High-lift:
  `submission/A2_v22b_fixed_high_k1_l1_1_l23_1.csv`
- Low-churn:
  `submission/A2_v22b_fixed_lowchurn_k2_l1_035_l23_02.csv`

Both keep `empty` and `len4p` unchanged and passed local format checks. This is
now the strongest A2 offline candidate family to validate online.

Online validation:

- submit06 low-churn A2: `0.5002`
- submit07 high-lift A2: `0.4994`
- confirmed A2 anchor v20/v21: `0.5003`

Conclusion:

- v22b is rejected online despite `5/5` offline wins.
- The high-churn candidate performed worse, so short-history row churn is now
  treated as an online risk.
- Next A2 work must rebuild validation around online anchors and restrict
  perturbations of v20/v21 rather than continuing co-vis reranking.
