# E3g - Analysis (H9)

CONFIRMATORY for H9 (protocol commit b528691). Run time 1.8 min; each search took 6-8 s with 8 jobs.
Files: `results/e3g_cv.csv` (36 candidates x 2 fingerprints), `e3g_runs.csv`, `e3g_result.json`,
`cv_bic.png`, `e3g_vs_e3d_segments.csv`.

Sanity checks: k-means at k* reproduces E3's retest ARI exactly (sparse k = 3: 0.745; raw k = 8:
0.756). No fit failed (0 of 360 fold fits).

## Selection (held-out BIC, mean of 5 folds of the 942 train households)

| Fingerprint | Selected | Best k and held-out BIC of each covariance type |
|---|---|---|
| sparse (d = 24) | tied, k = 3 | tied k=3 11,573; full k=2 11,991; spherical k=5 12,015; diag k=3 12,408 |
| raw (d = 48) | spherical, k = 8 | spherical k=8 21,289; diag k=4 22,203; tied k=2 25,121; full k=2 25,244 |

- Tied k = 2 (11,583) is within 10 of k = 3 while the fold-to-fold standard deviation is about 630:
  k = 2 and k = 3 are equivalent, and the held-out BIC of the tied model rises steadily after k = 3
  (12,279 at k = 10).
- The full covariance climbs from 11,991 (k = 2) to 27,758 (k = 10) on sparse and above 100,000 on
  raw: covariances estimated from a few hundred households per component do not carry over.
- The held-out log-likelihood alone (no penalty) picks full on both fingerprints (sparse k = 3, raw
  k = 2). On sparse, full has the highest held-out log-likelihood at k = 2-3 (-22.8 per household vs
  -25.5 for tied) and loses it as k grows (-28.5 at k = 10: over-fitting), while tied improves slowly
  (-24.95 at k = 10). The prediction held for the selection but only partly for the stated reason: at
  small k the gain of the full covariance does carry over to held-out households, and it is the
  parameter penalty of the BIC that rejects it. In-sample (E3), the BIC picked full at every k and
  the ICL picked k = 2.

## Hypotheses (sparse fingerprints)

- H9a SUPPORTED: GridSearchCV selects the tied covariance, as predicted.
- H9b SUPPORTED: retest ARI on 2013 test households, tied k = 3 0.871 vs k-means k = 3 0.745,
  difference +0.126, 95% CI [+0.030, +0.210] (above the -0.05 margin, and above 0).
- H9c INCONCLUSIVE: 2012 test households, 0.783 vs 0.778, +0.005 [-0.119, +0.111]. At a single k the
  interval is about +-0.11 wide (+-0.06 for the mean over k in E3c), too wide to decide.
- Secondary, raw: spherical k = 8 vs k-means, -0.019 [-0.072, +0.042] (2013) and -0.017 [-0.079,
  +0.044] (2012), both inconclusive.

## Cluster sizes (descriptive, added after the first run)

The selected tied k = 3 model puts 94% of the test households in one group (2013: 93.7%, 2012: 93.4%,
mean over seeds); k-means at k = 3 keeps its largest group at 39%. Against E3d's ten segments (seed 0,
all 1,346 households): group 0 holds 1,290 households (S0-S6 and S8 almost entirely); group 1 holds
29 (12 of the 14 late-morning S9 households plus a few late-afternoon S4 and midday S5); group 2 holds
27, including all 22 night-block households (S7).

## Reading

- Cross-validated tuning corrects the in-sample choice: the held-out BIC charges the full covariance
  for parameters the folds cannot estimate and selects the tied covariance that E3b and E3c found most
  stable.
- As in E3f, stability must be read with cluster sizes. Part of the high retest ARI of the selected
  model comes from its mainstream group of 94%. What the cross-validated likelihood supports is one
  mainstream group plus two small distinct groups: the night block and late-morning/midday use. The
  ten segments of E3d (in-sample BIC) split the mainstream group into habit variants that the
  held-out likelihood does not support as separate components; they are useful as a description of
  a continuum, not as separated clusters.
