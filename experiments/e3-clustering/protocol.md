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
# E3 - Clustering households: k-means, GMM and agglomerative clustering (H2-H4, CONFIRMATORY)

## Metrics (test households)
Data: atom fingerprints (primary) and curve fingerprints (secondary) of 2024, standardised with
train-household statistics.

- Test-retest reliability (primary): the fitted model assigns each test household from its
  odd-ISO-week days and from its even-ISO-week days; ARI between the two assignments, mean over seeds.
  A segment used for targeting should not flip between halves of the same year.
- Seed stability: mean pairwise ARI between seeds (full-year assignments).
- Silhouette in each model's own standardised space (comparable only within a representation).
- External relevance (descriptive): NMI(segment, ACORN group), NMI(segment, tariff).
Models, k = 2..10, fitted on the train households:
- k-means (`n_init=10`, seeds 0-4);
- GMM with spherical, diag, tied and full covariance (`n_init=3`, seeds 0-4);
- agglomerative hierarchical clustering with Ward, complete, average and single linkage
  (deterministic); test households are assigned to the nearest cluster centroid.

## Hypothesis H2
Metrics on the test households: retest ARI (odd vs even ISO weeks), share of the largest cluster
(full-year fingerprints), silhouette, NMI with the eight equipment samples. On the train households:
BIC and ICL of each GMM. Descriptive: for GMM tied, how often households with maximum posterior >= 0.9
and < 0.9 change cluster between odd and even weeks.

Mechanism: household fingerprints form unequal, elongated groups; a GMM with per-component
covariance places boundaries along low-density valleys, while k-means' equal-variance Voronoi cells
cut through dense regions where week-to-week noise moves households across the boundary. Sparse
fingerprints summarise timing jitter of the same activity into one atom, so they should be less
noisy than slot-by-slot raw shapes.
Statistic for every hypothesis: retest ARI averaged over k = 2..10 (and seeds) of model A minus that
of k-means; paired bootstrap over test households (1000 resamples, seed 0), 95% interval.

- H2a (primary): at k*, retest ARI(GMM-SPARSE) > retest ARI(k-means-SPARSE).
- H2b: at k*, retest ARI(GMM-SPARSE) > retest ARI(GMM-RAW).
## Hypotheses (replications of the London results, atom fingerprints)

Decision per sub-hypothesis: paired bootstrap over test households (1000 resamples) of the
difference of seed-averaged retest ARI. 95% CI above 0: supported; containing 0: inconclusive;
below 0: refuted. The mean retest ARI over k = 2..10 is reported as a robustness check.
- H2: GMM full is less stable than k-means. Supported if the interval lies below 0, refuted if
  above 0, inconclusive otherwise. Mechanism: a full covariance per cluster has d(d+1)/2 parameters
  estimated from tens to hundreds of households; components fit core and halo rather than
  behaviour, so assignments flip with the week sample.
- H3: GMM tied is not worse than k-means by more than 0.05. Supported if the interval lies above
  -0.05, refuted if below -0.05. Mechanism: one shared covariance keeps the correlation between
  atoms with few parameters.
- H4: Ward is not worse than k-means by more than 0.05 (same rule). Mechanism: Ward merges
  clusters by the k-means objective.

Outputs: `results/e3_runs.csv`, `e3_summary.csv`, `e3_result.json`, `selection_and_retest.png`,
`segments_gmm_sparse.png`; GMM-SPARSE posteriors at k* (seed 0) cached for E4.
The curve fingerprints are reported with the same statistics, without hypotheses. Single and
average linkage are expected to chain; stability is always read together with the largest cluster.
