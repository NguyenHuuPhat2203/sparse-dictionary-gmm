# E4b - Analysis (EXPLORATORY)

Same split, models, grids and CV as E4 (942 train / 404 test households). Run time 7.8 min. Files:
`results/e4b_results.csv`, `e4b_result.json`, `e4b_importance.csv` (both models), `e4b_importance.png` (E4's best
model, LEVEL+SPARSE logistic regression, as shown in the report).

Sanity check: LEVEL+SPARSE, re-run with E4's code, reproduces E4's test scores exactly.

## Test balanced accuracy / AUC (one-vs-rest)

| Features (n) | logistic regression | random forest | gradient boosting |
|---|---|---|---|
| LEVEL+SPARSE (27), E4's best set | **0.487** / 0.632 | 0.432 / 0.615 | 0.378 / 0.566 |
| LEVEL+HAND (13) | 0.450 / 0.644 | 0.457 / 0.627 | 0.440 / 0.615 |
| LEVEL+SPARSE+HAND (37) | 0.479 / 0.644 | 0.443 / 0.640 | 0.424 / 0.613 |
| most frequent class | 0.333 / 0.500 | | |
| stratified random guess | 0.320 / 0.490 | | |

Paired bootstrap against LEVEL+SPARSE with the same model (2,000 resamples of test households):

| | logistic regression | random forest | gradient boosting |
|---|---|---|---|
| LEVEL+HAND | -0.037 [-0.092, +0.016] | +0.025 [-0.022, +0.074] | +0.062 [+0.002, +0.121] |
| LEVEL+SPARSE+HAND | -0.008 [-0.043, +0.027] | +0.011 [-0.024, +0.052] | +0.046 [+0.004, +0.087] |

## Permutation importance (drop in test balanced accuracy, 30 shuffles)

- LEVEL+SPARSE, logistic regression (E4's best model): atoms peaking 18-24 h 0.075, std of log daily kWh
  0.072, mean log daily kWh 0.071, atoms 12-18 h 0.065, atoms 06-12 h 0.062, atoms 00-06 h 0.025, log
  daily peak 0.012 (shuffle SD 0.01-0.02).
- LEVEL+SPARSE+HAND, logistic regression: atoms 18-24 h 0.048, atoms 06-12 h 0.037, atoms 12-18 h 0.035,
  share of high-use days 0.033, mean log kWh 0.032, winter minus summer 0.026, non-workday minus workday
  0.025; the other hand-crafted features 0.003-0.018.

## Reading

- The expectation holds: no feature set improves on E4's best model. Ten standard load-profiling features
  carry about as much ACORN information as the 24 atoms (logistic regression 0.450 vs 0.487, random forest
  0.457 vs 0.432); together they do not add up (0.479). Across 8 feature sets and 3 model families every test
  score lies between 0.38 and 0.49 and every AUC between 0.57 and 0.64, so the weak result is a property of
  the label (an area-level classification of the postcode), not of the atom representation.
- The hand-crafted features help the tree models, which were weak with the atoms (gradient boosting +0.06,
  CI just above 0): 13 dense, informative features suit trees on 942 households better than 24 sparse
  shares. Logistic regression stays the best family.
- In the best model the timing of use matters as much as the level: shuffling the evening, afternoon or
  morning atoms costs as much balanced accuracy (0.06-0.075) as shuffling the mean or the spread of daily
  kWh. Night atoms matter less (0.025).
- The trivial baselines confirm the chance level used in the report: 0.333 balanced accuracy for the most
  frequent class (Comfortable, 39% of test households, hence plain accuracy 0.391), 0.320 for a stratified
  random guess.
