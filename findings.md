# Research Findings

## Research Question

On half-hourly smart-meter data of London households (Low Carbon London, 2013; 28 of 112 raw
blocks = 1,346 households after cleaning), does describing each day as a sparse non-negative
combination of learned "activity atoms" (feature extraction) give better household segmentation (main
problem: GMM vs k-means vs hierarchical clustering), segments that association rules can describe and
that are distinct from the ACORN socio-economic group, and a better forecast of which days a household
will use a lot (secondary problem)?

## Current Understanding

1. **A day of electricity use is a few timed events, and a sparse non-negative dictionary finds them.**
   With 24 atoms and ~6 active per day, the codes explain 59.6% of the variance of single-day shapes
   on unseen households, vs 40.2% for PCA with the same number of coefficients and 32.9% for
   one-centroid vector quantisation (H1a). 22 of the 24 atoms are one sharp event at a given
   half-hour; one is a daytime plateau, one a night block. Their use follows daylight and work
   schedules exactly as physics predicts (16:00-19:00 events 1.2-1.4x more frequent in winter,
   0.7-0.8x in summer; 10:00-16:00 events 1.25x on non-working days), and these context->atom rules
   replicate on held-out households (98.8%). Atoms are more time-local than PCA components but missed
   the pre-registered margin by 1e-4 (0.1999 vs 0.20; H1b not met).
2. **Sparsity is what makes association rules on load curves possible and readable.** Thresholding
   atom energy shares turns a continuous curve into ~8.7 items per day. Rules such as
   "mid-afternoon event & winter -> high-use day" (lift 2.44 train / 2.40 test, confidence 0.55) and
   "night block & winter -> high-use day" (2.17 / 2.06) replicate 100% on test households (H4b, H4c).
   Apriori and FP-Growth give identical itemsets, but FP-Growth is slower here (5.1 s vs 1.7 s;
   41 items, max length 3): the textbook speed advantage needs many items or long patterns.
3. **For segmentation, the GMM covariance matters more than the representation.** The pre-registered
   H2 (full-covariance GMM on sparse fingerprints more reliable than k-means) was refuted: odd-vs-even-
   week retest ARI 0.61 vs 0.83 at k* = 2. Exploration (E3b) traced it to the free covariance: with no
   well-separated groups (silhouette 0.01-0.30), full-covariance components specialise in spread
   (core/halo; spread ratio up to 31) so boundaries cut through dense regions and the posterior is
   over-confident (11-13% of >= 0.9-confident assignments flip). The 2012 replication on households-
   year data never used (H5) confirmed it: full GMM -0.317 ARI vs k-means [-0.371, -0.262]. A tied
   covariance (shared Mahalanobis metric) is at least as reliable as k-means (+0.023 [-0.042, 0.077]
   in 2012; positive in 4/4 year x representation checks, not significant) and adds calibrated
   confidence: assignments with max posterior >= 0.9 (91% of them) flip in 1.8% of cases, the rest in
   ~55%.
   **Compute (H6, E3e) does not change this at the study's scale**: every household-level fit takes
   < 1 s and the whole E3+E3b grid 67 s, less than the shared dictionary fit (103 s). At day scale
   (336k days, k = 10, one thread) GMM-full costs 52x (d = 24) / 72x (d = 48) k-means per iteration
   and GMM-tied 33x / 44x (O(nkd^2) vs O(nkd)), with 1.7-1.9x the peak memory; k-means also uses the
   cores (3-4x faster with 16 threads) while GMM gains 1.1-1.5x. Everything is linear in n.
   **A third algorithm (E3f, H7) confirms the picture**: Ward hierarchical clustering (same objective as
   k-means, greedy merges, test households assigned to the nearest centroid) is as stable as k-means
   (sparse, mean over k: 2013 -0.019 [-0.059, +0.024], 2012 +0.025 [-0.023, +0.070]; non-inferior at
   0.05 only in 2012). Single and average linkage chain (one cluster holds 94-100% of households at
   every k), which retest ARI and silhouette both reward. On raw curves Ward's first split isolates the
   night-block households. Ward needs n^2 memory: 429 MiB at 10,000 days, ~452 GB for all 336k days.
   **Cross-validated tuning (E3g, H9) fixes the in-sample choice**: GridSearchCV over k = 2..10 and four
   covariance types, scored by the BIC of held-out train households (5-fold, shuffled), selects tied
   with k = 3 (k = 2 equivalent), not full (H9a). The held-out log-likelihood alone still prefers full at
   k = 2-3 (-22.8 vs -25.5 per household); the parameter penalty rejects it, and full over-fits from
   k = 4. Retest ARI at k = 3: 0.871 vs 0.745 for k-means in 2013 (+0.126 [0.030, 0.210], H9b), 2012
   inconclusive (+0.005 [-0.119, 0.111], H9c). But the selected model puts 94% of households in one group
   (k-means at k = 3: 39%); its two small groups are the night block (all 22 S7 households) and a
   late-morning/midday group (29 households, 12 of S9's 14).
4. **Segments are habits, not classes.** GMM-tied segmentation (k = 10 by in-sample BIC) reads as one
   mainstream group (73%) plus small signature-habit groups named by one or two atoms (early risers 06:30,
   home all day, commuter double peak, lunchtime, 17:30 peak, late evening, night block). Cross-validation
   supports only the mainstream group and two small groups as separate components, so the ten segments
   describe a continuum. The night-block group uses 20.9 kWh/day and none of its 22 households is on the
   dynamic tariff ([INFERENCE] night-rate storage heating). ACORN mixes barely differ between segments.
   Re-counted per segment (E5b), the strongest mined "behaviour -> high-use day" rules give a target to
   the night block (winter days with the night atom: 87% high-use, 57% of its high-use days, test
   households) and a precise but narrow one to the main and afternoon segments (cold days with a
   15:00-16:30 event: confidence 0.48-0.63, ~5% of days, 11-15% of high-use days); no rule covers home
   all day, late evening or 17:30 peak, because rules mined over all households follow the main group.
5. **Socio-economic group is only weakly identifiable from electricity use.** Best test balanced
   accuracy 0.487 (chance 0.333; test AUC 0.632, chance 0.5); consumption level alone gives 0.442; timing adds
   at most a few points and 404 test households cannot resolve that (all H3 sub-hypotheses inconclusive). The
   tariff group is not identifiable at all (balanced accuracy 0.45-0.53, AUC 0.46-0.54). Linear models beat
   trees on ~900 training households. E4b (exploratory) rules out the representation as the cause: ten
   standard hand-crafted load-profiling features score 0.450-0.479 (best AUC 0.644), every one of 8 feature
   sets x 3 models lies in 0.38-0.49; in the best model, shuffling the evening atoms costs as much (0.075) as
   shuffling the level (~0.07). The area-level label (postcode classification) is the limit.
6. **High-use days are forecastable a year ahead, and household habits, not atoms, make it work.**
   Predicting whether a 2013 day exceeds 1.25 x the household's 2012 median day (293 test households,
   104,907 days, base rate 0.24): weather + calendar alone AUC 0.70; adding the 2012 consumption level 0.75-0.76;
   adding 10 hand-crafted habit features 0.76-0.79 (H8a: +0.066 to +0.092, all CIs > 0). Atoms (H8b: -0.002 to
   -0.007) and GMM segments (+-0.006) add nothing to the level, and nothing once habits are known (H8c, within
   +-0.01). Targeting 25% of household-days, the best model's requests hit a high-use day 53% of the time vs
   42% for the best weather-and-calendar model and 40% for "every winter day" (H8d: +0.118 [+0.097, +0.139]).
   Importance: daylight 0.063, past share of high-use days 0.058, temperature 0.036, winter-summer gap 0.020.
   Limit: the label is relative to each household, so the share of 17-20 h energy on targeted days barely
   moves (0.34 vs 0.32; random 0.25).

## Key Results

| Hypothesis | Result | Verdict |
|---|---|---|
| H1a sparse vs PCA-6 / VQ-24 (test R^2) | 0.596 vs 0.402 / 0.329 | supported |
| H1b locality gap >= 0.20 | 0.1999 | not met |
| H2a GMM-full-sparse vs k-means-sparse retest ARI (k*=2) | -0.215 [-0.337, -0.098] | refuted |
| H2b GMM-full-sparse vs GMM-full-raw | -0.174 [-0.280, -0.063] | refuted |
| H3a LEVEL+SPARSE vs LEVEL (balanced acc.) | logreg +0.045 [-0.010, 0.102]; RF, HGB ~0 | inconclusive |
| H3b non-inferiority vs LEVEL+RAW (0.02) | met for 1 of 3 models | inconclusive |
| H3c GMM posteriors vs k-means one-hot | +0.011 / +0.013 / +0.055* | inconclusive |
| H4a Apriori == FP-Growth itemsets; FP faster | identical; 5.1 s vs 1.7 s | half refuted |
| H4b context->atom rules replicate | 98.8% (atom->high use: 100%) | supported |
| H4c daytime atoms on non-workdays; 16-19h atoms in winter | mean lift 1.25 / 1.26 | supported |
| H5a 2012: GMM-tied vs k-means | +0.023 [-0.042, 0.077] | inconclusive |
| H5b 2012: GMM-full vs k-means | -0.317 [-0.371, -0.262] | supported |
| H5c 2012: tied flips at posterior >= 0.9 | 1.80% (< 2%) | supported |
| H6a household-level fits < 1 s; grid < dictionary fit | max 0.81 s; 67 s vs 103 s | supported |
| H6b day level, per iteration vs k-means: full, tied >= 5x | full 52x / 72x, tied 33x / 44x | supported |
| H6c full / k-means ratio larger at d = 48 than d = 24 | 72x vs 52x | supported |
| H6d day level peak memory GMM-full > k-means | 1.9x / 1.7x | supported |
| H7a 2013: Ward vs k-means (sparse), non-inferiority 0.05 | -0.019 [-0.059, +0.024] | inconclusive |
| H7b 2012: Ward vs k-means (sparse), non-inferiority 0.05 | +0.025 [-0.023, +0.070] | supported |
| H8a 2013 high-use forecast: habits vs context only (AUC) | +0.066 / +0.092 / +0.087, all CIs > 0 | supported |
| H8b atoms vs consumption level (AUC) | -0.004 / -0.007* / -0.002 | inconclusive (prediction failed) |
| H8c atoms once habits are known, within +-0.01 | -0.003 / -0.012 / +0.002 (2 of 3 inside) | supported |
| H8d precision at 25% budget, best vs best context-only | 0.533 vs 0.415, +0.118 [+0.097, +0.139] | supported |
| H9a GridSearchCV (held-out BIC, 5-fold) does not pick full covariance | tied, k = 3 | supported |
| H9b 2013: selected GMM vs k-means at k = 3, non-inferiority 0.05 | +0.126 [0.030, 0.210]; 94% in one group | supported |
| H9c 2012: same, frozen models | +0.005 [-0.119, 0.111] | inconclusive |

## Patterns and Insights

- Every positive result is about *interpretation and stability* (atoms that mean something, rules that
  replicate, posteriors that predict which labels flip) or about a *target with real signal* (high-use days,
  driven by weather and household sensitivity); the negative/inconclusive ones are about *beating a strong
  simple baseline on a weak target* (segment reliability vs k-means, ACORN accuracy) and about atoms as
  predictive features (they describe when a household uses electricity, not how much more than usual).
- Model flexibility hurts when structure is weak: full covariances (vs tied), trees (vs logistic
  regression), many segments (BIC keeps decreasing slowly) — all symptoms of a continuum of household
  behaviour rather than discrete types.
- Lift comparisons across encodings are confounded by item base rates (atoms 11% vs blocks 33%).

## Lessons and Constraints

- Raw LCL stamps are GMT at the end of each half-hour; re-index by local time (Europe/London) or
  summer behaviour shifts by an hour. Clock-change days must be dropped or handled (23 h / 25 h).
- Each household has exactly one "Null" reading on an off-grid timestamp (mostly 18 Dec 2012): a
  back-end event, not consumption.
- Blocks are sorted by ACORN letter: subsets must stride across blocks; the `file` column leaks labels.
- Lasso scale on relative shapes: alpha ~1 gives ~6 non-zeros with 24 atoms; alpha 0.05-0.2 gives 10+.
- sklearn `sparse_encode(lasso_cd)` needs float64 for both X and dictionary; per-batch lasso warnings
  during `MiniBatchDictionaryLearning` are immaterial (gaps ~1e-5).
- GMM full covariance on household fingerprints: unreliable, over-confident. Use tied (or spherical).
- Stability and internal indices reward degenerate partitions: single/average linkage put 94-100% of
  households in one cluster and still score high retest ARI and silhouette. Always report cluster sizes.
- In-sample BIC picks the full covariance; the BIC of held-out households (GridSearchCV with a BIC scorer,
  shuffled KFold because households are stored in ACORN order) picks tied. Single-k comparisons give
  ~+-0.11 retest-ARI CIs on ~300 households; average over k for tighter ones.
- Rules mined over all households follow the main segment (73% of days): small segments need rules mined
  inside the segment.
- Hierarchical clustering has no predict step: assign new households to the nearest cluster centroid.
- Threads: with 16 threads, fits on ~1k rows (942 households, 1k days) are slower than with one
  thread (0.5-0.9x speed); from 10k rows k-means gains 1.8-4.6x, GMM 0.9-1.6x.
- scikit-learn's tied GMM evaluates the shared covariance once per component in the E-step
  (O(nkd^2)), so it costs ~60% of full per iteration; whitening X once would make it O(nd^2 + nkd).
- 404 test households give ~+-0.05 CIs on balanced accuracy: effects of a few points are unresolvable.
- Day-level targets give tight CIs even with ~300 households (AUC CIs ~+-0.02 with a cluster bootstrap over
  households); weighted-count AUC makes 1,000 cluster resamples x 18 models take ~1 min.
- A target relative to each household's own median picks unusual days, not big absolute peak load: report
  both, and use a kWh target if peak reduction is the goal.
- Report window: no Docker; user asked for a data subset (28 blocks) — do not download the rest.

## Open Questions

- Does timing add to ACORN prediction once the full 5,500 households are used (needs the data the user
  asked not to download)?
- Do dynamic-tariff households shift atoms on High/Low price days? (needs the 2013 price schedule,
  Tariffs.xlsx on the London Datastore, not in the Kaggle mirror).
- Is a hierarchical model (day-level mixture over atoms -> household mixture) more reliable still?
- Do rules mined inside each small segment describe the segments that the global rules miss (home all day,
  late evening, 17:30 peak)?
- How much of the forecast's AUC survives with real day-ahead temperature forecasts, and with a kWh peak target?

## Optimization Trajectory

Not an optimisation study: each experiment tests one locked hypothesis (see table above).
