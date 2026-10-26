# E3b — Why are GMM segments less reliable than k-means? (EXPLORATORY follow-up to H2)

Status: EXPLORATORY (written after H2 was refuted, before running anything below).

## Mechanism under test

Household fingerprints show no well-separated groups (silhouette 0.01-0.30, BIC smallest at the
smallest k). A full-covariance GMM can then fit components that differ mainly in *spread* (a tight
core and a broad halo) instead of *location*. Its decision boundary is then a curved shell through
the dense core, where week-to-week noise moves households across it. k-means (equal spherical
cells) cuts along the direction of largest spread, where noise is small relative to the separation.

## Design

Same fingerprints, standardisation, split and k = 2..10 x 5 seeds as E3. Models: k-means
(`n_init=10`) and GMM with covariance spherical, diag, tied, full (`n_init=3`, default `reg_covar`).

## Predictions

- P1 (core/halo): spread ratio = geometric-mean standard deviation of the broadest component /
  of the tightest one. For GMM-full it exceeds 1.5 at k = 2 and exceeds the same ratio computed from
  the k-means clusters' empirical covariances.
- P2 (shape constraint fixes it): averaged over k, retest ARI of GMM-tied and GMM-spherical is
  within 0.03 of k-means; GMM-diag and GMM-full are lower by more than 0.05. Checked on train
  households (in-sample, odd vs even weeks) and on test households.
- P3 (posterior flags unreliable households): on test households the flip rate (odd-week segment !=
  even-week segment) falls as the full-year maximum posterior rises (bins 0.5-0.6, 0.6-0.8, 0.8-0.9,
  0.9-1.0); households with max posterior >= 0.9 flip in < 5% of cases.
- P4 (selective use): keeping the 80% most confident test households (GMM: max posterior;
  k-means: relative margin between the two nearest centroids), GMM-tied's retest ARI is at least
  that of k-means.

Each prediction is checked against its stated threshold and reported as holds / fails.
