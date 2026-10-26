# E3 — Analysis (H2)

CONFIRMATORY. 942 train / 404 test households; 2 representations x 2 algorithms x k = 2..10 x 5 seeds.
Files: `results/e3_summary.csv`, `e3_runs.csv`, `e3_result.json`, `selection_and_retest.png`,
`segments_gmm_sparse.png`.

## Model selection

- BIC chose full covariance for every (representation, k).
- ICL (and BIC) of GMM-SPARSE is smallest at k = 2 and grows with k, so k* = 2 sits on the lower
  edge of the grid: with full covariances (324 parameters per component on 24 features) the data
  do not pay for more components. For RAW, BIC/ICL are smallest at k = 3.
- Silhouettes are low everywhere (0.01-0.30): household behaviour is a continuum, not well-separated
  groups. NMI with ACORN group and with tariff is below 0.016 for every model: the segments are
  almost independent of both labels.

## Test-retest reliability (odd vs even ISO weeks, test households)

| | k = 2 (k*) | mean over k = 2..10 |
|---|---|---|
| k-means, raw | 0.858 | 0.800 |
| k-means, sparse | 0.829 | 0.743 |
| GMM, raw | 0.789 | 0.663 |
| GMM, sparse | 0.614 | 0.527 |

Paired bootstrap at k* (1000 resamples of test households):
- H2a GMM-sparse - k-means-sparse = -0.215, 95% CI [-0.337, -0.098]: **REFUTED**.
- H2b GMM-sparse - GMM-raw = -0.174, 95% CI [-0.280, -0.063]: **REFUTED**.
- Not part of H2: k-means-sparse - k-means-raw = -0.029 [-0.125, 0.069] (no difference);
  GMM-raw - k-means-raw = -0.070 [-0.164, 0.021].

The robustness check agrees: averaged over k, both k-means models are more reliable than both GMMs.
GMMs also have lower seed stability (sparse GMM 0.35-0.64 pairwise ARI for k >= 3 vs k-means
0.55-0.99) and leave components empty on test households (minimum cluster share 0 for raw GMM at
k >= 4, sparse GMM at k >= 9): tiny full-covariance components fitted to a few train households.

## Segments at k* (GMM-sparse, seed 0)

S0 (30% of households): a sharp morning peak (atoms A02-A04, 07:00-08:00 events), low night, strong
evening peak: "early-start commuter" households. S1 (70%): flat morning, higher night load (A00),
daytime plateau (A05) and late evening (A23): "home-based / late" households.

## What it rules out / suggests

- Rules out: "a full-covariance GMM gives more reliable household segments than k-means" on these
  fingerprints, and "sparse fingerprints are more reliable than raw shapes" (no difference for
  k-means, worse for GMM).
- Suggests (to test in E3b, exploratory): without separated clusters a full-covariance GMM splits
  households by spread (tight core vs broad halo) rather than by location, so its boundary runs
  through the dense core and households near it flip between halves of the year. Constraining the
  covariance (tied / spherical) should recover k-means-like reliability, and the GMM posterior
  should flag the households whose segment is unreliable.
