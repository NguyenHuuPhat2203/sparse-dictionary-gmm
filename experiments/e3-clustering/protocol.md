# E3 — Household segmentation: GMM vs k-means, sparse fingerprints vs raw shapes (H2)

Status: CONFIRMATORY. Locked before running.

## Design (2 x 2)

- Representations per household (all clean 2013 days):
  - SPARSE: sqrt of the mean energy share of each atom (K features; sqrt stabilises proportions).
  - RAW: mean relative shape (48 features), the usual input of load profiling.
  Both standardised with train-household statistics.
- Algorithms: k-means (`n_init=10`) and GMM (`n_init=3`, covariance diag or full chosen by BIC on
  train households at each k with seed 0; sklearn default `reg_covar`).
- k = 2..10, 5 seeds each; fitted on full-year fingerprints of train households only.
- Selected k*: argmin over k of the mean ICL (BIC + 2 x classification entropy, Biernacki et al.
  2000) of GMM-SPARSE on train households.

## Metrics (test households)

- Test-retest reliability (primary): the fitted model assigns each test household from its
  odd-ISO-week days and from its even-ISO-week days; ARI between the two assignments, mean over seeds.
  A segment used for targeting should not flip between halves of the same year.
- Seed stability: mean pairwise ARI between seeds (full-year assignments).
- Silhouette in each model's own standardised space (comparable only within a representation).
- External relevance (descriptive): NMI(segment, ACORN group), NMI(segment, tariff).

## Hypothesis H2

Mechanism: household fingerprints form unequal, elongated groups; a GMM with per-component
covariance places boundaries along low-density valleys, while k-means' equal-variance Voronoi cells
cut through dense regions where week-to-week noise moves households across the boundary. Sparse
fingerprints summarise timing jitter of the same activity into one atom, so they should be less
noisy than slot-by-slot raw shapes.

- H2a (primary): at k*, retest ARI(GMM-SPARSE) > retest ARI(k-means-SPARSE).
- H2b: at k*, retest ARI(GMM-SPARSE) > retest ARI(GMM-RAW).

Decision per sub-hypothesis: paired bootstrap over test households (1000 resamples) of the
difference of seed-averaged retest ARI. 95% CI above 0: supported; containing 0: inconclusive;
below 0: refuted. The mean retest ARI over k = 2..10 is reported as a robustness check.

Outputs: `results/e3_runs.csv`, `e3_summary.csv`, `e3_result.json`, `selection_and_retest.png`,
`segments_gmm_sparse.png`; GMM-SPARSE posteriors at k* (seed 0) cached for E4.
