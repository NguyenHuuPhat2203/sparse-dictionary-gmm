# E3b — Analysis (EXPLORATORY)

Same data as E3 (2013; 942 train / 404 test households), k = 2..10 x 5 seeds, five models.
Files: `results/e3b_summary.csv`, `e3b_runs.csv`, `e3b_flip_by_posterior.csv`,
`retest_by_covariance.png`, `flip_by_posterior.png`.

## Retest ARI (odd vs even weeks), mean over k = 2..10 and seeds

| model | sparse: train (in-sample) | sparse: test | raw: train | raw: test |
|---|---|---|---|---|
| k-means | 0.795 | 0.743 | 0.832 | 0.800 |
| GMM spherical | 0.758 | 0.743 | 0.805 | 0.781 |
| GMM diag | 0.775 | 0.709 | 0.851 | 0.768 |
| **GMM tied** | **0.872** | **0.796** | **0.934** | **0.822** |
| GMM full | 0.688 | 0.527 | 0.798 | 0.663 |

## Predictions

- P1 core/halo — holds. Spread ratio (geometric-mean std of broadest / tightest component) at k = 2:
  GMM-full 1.82 (sparse), 1.67 (raw) vs 1.15 / 1.10 for the k-means clusters; averaged over k it
  reaches 5.2 (sparse) and 31.5 (raw): full-covariance components differ mostly in spread.
- P2 shape constraint — mostly holds, and stronger than predicted for tied: full is far below
  k-means (-0.216 sparse, -0.137 raw) and spherical is level with it (0.000, -0.019); tied is *above*
  k-means (+0.054 sparse, +0.022 raw), outside the predicted +-0.03 band on the favourable side; diag is
  only -0.034 / -0.032 below, short of the predicted > 0.05 gap.
- P3 posterior flags unreliable households — holds for spherical, diag and tied, fails for full.
  Flip rate falls monotonically with the full-year max posterior (sparse tied: 81% in 0.5-0.6, 44% in
  0.6-0.8, 22% in 0.8-0.9, 0.9% at >= 0.9). Households with max posterior >= 0.9 flip in 0.9-2.5% of
  cases for tied/spherical/diag, but in 11-13% for full: the full GMM is over-confident.
- P4 selective use — holds. Keeping the 80% most confident test households, GMM-tied reaches retest
  ARI 0.986 (sparse) / 0.991 (raw) vs 0.940 / 0.962 for k-means kept by centroid margin.

## Reading

The mixture model is not the problem; the free covariance is. With no well-separated groups, full
covariances let components specialise in spread (a tight core and broad halo), so boundaries are
curved shells through dense regions and the posterior is over-confident. A shared (tied) covariance
keeps linear boundaries like k-means but measures distance with the data's correlation structure
(Mahalanobis), which suits strongly correlated fingerprints (adjacent half-hours; compositional atom
shares). It is then more reliable than k-means, and its posterior tells which segment labels to trust.

These are exploratory (the covariance type was compared on test data after H2 failed), so H5
re-tests the tied-vs-k-means and full-vs-k-means claims on 2012 data never used before.
