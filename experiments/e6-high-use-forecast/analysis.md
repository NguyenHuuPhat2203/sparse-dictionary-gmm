# E6 - Analysis (H8)

CONFIRMATORY. Locked protocol: commit d57f919. Run time 9.0 min. Files: `results/e6_runs.csv`,
`e6_result.json`, `e6_importance.csv`, `e6_test_predictions.npz` (best and best context-only model),
`e6_auc.png`, `e6_targeting.png`.

Data: 1,002 households (709 train / 293 test), 357,967 household-days of 2013 (253,060 train / 104,907
test). A day is high-use when it exceeds 1.25 x the household's 2012 median day: 25.7% of train and 24.0%
of test household-days.

## Test AUC (95% cluster-bootstrap interval over test households)

| Features (n) | logistic regression | random forest | gradient boosting |
|---|---|---|---|
| CONTEXT (4) | 0.696 | 0.701 | 0.701 [0.683, 0.719] |
| +LEVEL (7) | 0.749 | 0.761 | 0.758 |
| +LEVEL+ATOMS (31) | 0.746 | 0.754 | 0.756 |
| +LEVEL+SEGMENT (17) | 0.752 | 0.762 | 0.752 |
| +LEVEL+HAND (17) | 0.761 | **0.793** | 0.788 |
| +LEVEL+HAND+ATOMS (41) | 0.758 | 0.781 | 0.790 [0.769, 0.810] |

Best model by cross-validated AUC on train households: CONTEXT+LEVEL+HAND+ATOMS, gradient boosting
(max_leaf_nodes 63), test AUC 0.790. Best context-only model: gradient boosting, 0.701.

## Hypothesis H8

- H8a, habits add to the context, AUC(CONTEXT+LEVEL+HAND) - AUC(CONTEXT): logistic regression +0.066
  [+0.050, +0.082], random forest +0.092 [+0.075, +0.109], gradient boosting +0.087 [+0.071, +0.105].
  **SUPPORTED** (3 of 3), larger than the predicted +0.05.
- H8b, atoms add to the level, AUC(CONTEXT+LEVEL+ATOMS) - AUC(CONTEXT+LEVEL): -0.004 [-0.009, +0.002],
  -0.007 [-0.013, -0.001], -0.002 [-0.012, +0.008]. **INCONCLUSIVE** by the decision rule (below 0 in one
  family only); the prediction failed: every point estimate is negative, so the atoms carry no forecasting
  information beyond the consumption level. The within-year probe's +0.03 did not carry over to a profile
  from the previous year.
- H8c, atoms add nothing once habits are known, within +-0.01: -0.003 [-0.007, +0.001] (inside),
  -0.012 [-0.020, -0.006] (overlaps the band), +0.002 [-0.005, +0.008] (inside). **SUPPORTED** (2 of 3).
- H8d, precision at a 25% targeting budget, best model minus best context-only model: 0.533 - 0.415 =
  +0.118 [+0.097, +0.139]. **SUPPORTED**.
- Exploratory: the GMM segment posteriors add nothing to the level (+0.002, +0.001, -0.006, every CI
  contains 0).

## Targeting the 25% most likely household-days (test households)

| | precision | high-use days caught | share of 17:00-20:00 energy |
|---|---|---|---|
| best model | 0.533 | 0.555 | 0.338 |
| best context-only model | 0.415 | 0.432 | 0.323 |
| all winter days (24.7% of days) | 0.399 | 0.411 | 0.319 |
| random | 0.240 | 0.250 | 0.250 |

## Permutation importance of the best model (drop in test AUC, 5 shuffles)

Daylight hours 0.063, share of high-use days in 2012 0.058, temperature 0.036, winter minus summer 0.020,
workday 0.018, temperature slope 0.011, month 0.010, non-workday minus workday 0.010, regularity 0.005,
atom fingerprint (24 columns together) 0.005; level features and the other hand-crafted ones <= 0.002.

## Reading

- High-use days are forecastable, and the household's habits are what makes it work. The weather and the
  calendar say when demand is high (season, cold, days off); the 2012 profile says which households react:
  how often they had high-use days and how strongly their use follows winter and temperature. Together
  they reach AUC 0.79 one year ahead (the within-year probe gave 0.82, as expected a year-old profile helps
  a little less).
- For a demand-response programme with a fixed budget of requests (25% of household-days), the model makes
  53% of the requests land on high-use days, against 42% for the best context-only model and 40% for "every
  winter day", and catches 55% of all high-use days instead of 41-43%.
- Atoms and GMM segments do not help this task (H8b, H8c, segment check). They describe when in the day a
  household uses electricity, while a high-use day is about how much more than usual; that is captured by
  the household's seasonal and temperature sensitivity and its past frequency of high-use days. This is a
  clear negative result for the atom representation, next to its positive results for reconstruction (E2)
  and rules (E5).
- Limit: the label is relative to each household, so the share of the 17:00-20:00 energy on the targeted days
  barely changes (0.34 vs 0.32, random 0.25): large households dominate absolute peak energy. A programme
  that wants to cut absolute peak load needs a target in kWh (or weighting by the household's level).
- The observed daily temperature stands in for a day-ahead forecast, so the real-time AUC would be slightly
  lower; daylight and month are known exactly.
