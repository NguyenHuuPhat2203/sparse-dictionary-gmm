# E3 - Clustering households: k-means, GMM and agglomerative clustering (H2-H4, CONFIRMATORY)

Data: atom fingerprints (primary) and curve fingerprints (secondary) of 2024, standardised with
train-household statistics.

Models, k = 2..10, fitted on the train households:
- k-means (`n_init=10`, seeds 0-4);
- GMM with spherical, diag, tied and full covariance (`n_init=3`, seeds 0-4);
- agglomerative hierarchical clustering with Ward, complete, average and single linkage
  (deterministic); test households are assigned to the nearest cluster centroid.

Metrics on the test households: retest ARI (odd vs even ISO weeks), share of the largest cluster
(full-year fingerprints), silhouette, NMI with the eight equipment samples. On the train households:
BIC and ICL of each GMM. Descriptive: for GMM tied, how often households with maximum posterior >= 0.9
and < 0.9 change cluster between odd and even weeks.

Statistic for every hypothesis: retest ARI averaged over k = 2..10 (and seeds) of model A minus that
of k-means; paired bootstrap over test households (1000 resamples, seed 0), 95% interval.

## Hypotheses (replications of the London results, atom fingerprints)

- H2: GMM full is less stable than k-means. Supported if the interval lies below 0, refuted if
  above 0, inconclusive otherwise. Mechanism: a full covariance per cluster has d(d+1)/2 parameters
  estimated from tens to hundreds of households; components fit core and halo rather than
  behaviour, so assignments flip with the week sample.
- H3: GMM tied is not worse than k-means by more than 0.05. Supported if the interval lies above
  -0.05, refuted if below -0.05. Mechanism: one shared covariance keeps the correlation between
  atoms with few parameters.
- H4: Ward is not worse than k-means by more than 0.05 (same rule). Mechanism: Ward merges
  clusters by the k-means objective.

The curve fingerprints are reported with the same statistics, without hypotheses. Single and
average linkage are expected to chain; stability is always read together with the largest cluster.
