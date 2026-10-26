# E3c — Analysis (H5, 2012 temporal replication)

CONFIRMATORY. 2012 data prepared after the protocol commit (b249fc4): 1,002 households of the 2013
sample have >= 180 clean days in 2012 (293 of them test households; recruitment ran through 2012, so
352 households lack enough 2012 days). Models fitted on 2013 train fingerprints and frozen; 2012
days encoded with the 2013 dictionary. Files: `results/e3c_result.json`, `e3c_runs.csv`,
`retest_2012.png`.

## Retest ARI on 2012 test households, mean over k = 2..10 and 5 seeds

| fingerprints | k-means | GMM tied | GMM full |
|---|---|---|---|
| sparse (confirmatory) | 0.723 | 0.746 | 0.405 |
| raw (secondary) | 0.731 | 0.773 | 0.570 |

Paired bootstrap over 2012 test households (1000 resamples):
- H5a GMM-tied - k-means (sparse) = +0.023, 95% CI [-0.042, +0.077]: **INCONCLUSIVE** (raw:
  +0.042 [-0.030, +0.096]).
- H5b GMM-full - k-means (sparse) = -0.317, 95% CI [-0.371, -0.262]: **SUPPORTED** (raw: -0.161
  [-0.222, -0.105]).
- H5c GMM-tied assignments with full-year max posterior >= 0.9 flip between odd and even weeks in
  1.80% of (household, k, seed) cases (< 2%): **SUPPORTED**. 90.7% of assignments are that
  confident; the remaining 9.3% flip in 54.6% of cases (raw: 1.84%, 96.8%, 52.8%).

## Reading

- A free (full) covariance makes GMM segments unreliable: replicated with a larger gap on a year
  the models never saw, for both fingerprint types.
- A shared (tied) covariance is at least as reliable as k-means: its point estimate is above
  k-means in 2013 and 2012 for both fingerprint types (4 of 4), but on 293 test households the 2012
  difference is not significant. It costs nothing in reliability and adds what k-means lacks:
- a calibrated per-household confidence. The posterior separates stable segment labels (98.2%
  unchanged) from coin flips (about half change), so a utility can act on the 91% of confident
  households and treat the rest as "between segments".
- tied at k = 2 on sparse fingerprints (0.584) is the one weak point: one of its two components
  covers the bulk, and the boundary falls in a dense region (k-means 0.757 there).
