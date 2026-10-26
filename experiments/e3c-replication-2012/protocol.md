# E3c — Temporal replication of the E3b finding on 2012 data (H5)

Status: CONFIRMATORY. Written after the exploratory E3b and before any 2012 data was prepared or
looked at. No new download: the 28 raw blocks already on disk contain 2011-2014.

## Why

E3b (exploratory, 2013 test households) found that GMM segments are unreliable only with full
covariances: GMM with a tied covariance had the highest odd-vs-even-week reliability of all models
(sparse fingerprints: 0.796 vs k-means 0.743, mean over k), and its posterior flagged the households
whose segment flips. E3b chose among several covariance types after seeing test data, so it needs
fresh data.

## Data

Same 28 blocks and cleaning rules as E1, local-time window 2012-01-01 .. 2012-12-31 (the 2012
clock-change days dropped). Households: those of the 2013 sample with >= 180 clean days in 2012;
each keeps its 2013 train/test split. 2012 days are encoded with the E2 dictionary (no refit).

## Models (frozen, no 2012 data used for fitting)

Fitted exactly as in E3/E3b on 2013 full-year fingerprints of train households (2013 train
standardisation): k-means (`n_init=10`), GMM tied, GMM full (`n_init=3`), k = 2..10, 5 seeds.
They assign each 2012 test household twice: from its odd-ISO-week and its even-ISO-week 2012 days.

## Hypothesis H5 (sparse fingerprints, 2012 test households)

- H5a: retest ARI of GMM-tied > k-means.
- H5b: retest ARI of GMM-full < k-means.
- H5c: test households whose 2012 full-year max posterior under GMM-tied is >= 0.9 flip segment
  between odd and even weeks in < 2% of (household, k, seed) cases.

Decision for H5a/H5b: statistic = difference of retest ARI averaged over k = 2..10 and 5 seeds;
paired bootstrap over test households (1000 resamples). 95% CI on the predicted side of 0:
supported; containing 0: inconclusive; on the other side: refuted. H5c by its threshold.
Raw-shape fingerprints are reported as a secondary, non-confirmatory replication.
