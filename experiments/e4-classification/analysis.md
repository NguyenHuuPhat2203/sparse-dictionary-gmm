# E4 — Analysis (H3)

CONFIRMATORY. 942 train / 404 test households, 3-class ACORN group (chance balanced accuracy
0.333). Files: `results/e4_results.csv`, `e4_result.json`, `e4_logreg_coefficients.csv`,
`acorn_balanced_accuracy.png`, `confusion_level_sparse.png`.

## Test balanced accuracy

| features | logistic regression | random forest | gradient boosting |
|---|---|---|---|
| LEVEL (3) | 0.442 | 0.431 | 0.395 |
| LEVEL+RAW (51) | 0.457 | 0.431 | 0.401 |
| LEVEL+SPARSE (27) | **0.487** | 0.432 | 0.378 |
| LEVEL+SEG_GMM (5) | 0.444 | 0.429 | 0.435 |
| LEVEL+SEG_KM (5) | 0.433 | 0.417 | 0.381 |
| LEVEL+RAW+SPARSE (75) | 0.467 | 0.433 | 0.392 |

## Hypotheses (paired bootstrap over test households, 2000 resamples; >= 2 of 3 model families)

- H3a LEVEL+SPARSE - LEVEL: logreg +0.045 [-0.010, +0.102], RF +0.001 [-0.054, +0.051],
  HGB -0.017 [-0.079, +0.042] -> **INCONCLUSIVE**.
- H3b LEVEL+SPARSE - LEVEL+RAW > -0.02: lower bounds -0.012 (logreg, met), -0.042, -0.074 ->
  **INCONCLUSIVE** (met for one family only; never refuted).
- H3c LEVEL+SEG_GMM - LEVEL+SEG_KM: logreg +0.011 [-0.027, +0.049], RF +0.013 [-0.029, +0.054],
  HGB +0.055 [+0.012, +0.097] -> **INCONCLUSIVE** (positive in 3 of 3, significant in 1).

## Reading

- The ACORN group is only weakly identifiable from a year of electricity use: the best test
  balanced accuracy is 0.487 (chance 0.333). Consumption level carries most of it (0.442 alone);
  timing information adds a few points at most, and 404 test households cannot resolve a few points
  (95% intervals are about +-0.05). This is the cost of the household subset anticipated in the
  protocol amendment.
- The linear model is the best family everywhere; trees fall to 0.38-0.43 when timing features
  are added (942 training households, CV balanced accuracy 0.39-0.46): too few households for
  flexible models on a weak signal.
- The confusion matrix of the best model is ordinal: Affluent and Adversity are confused with
  each other in 21-22% of cases, the middle group is the hardest (recall 0.41), as expected for an
  area-level label of a continuous socio-economic scale.
- Logistic-regression weights (standardised; Affluent minus Adversity): higher and more variable
  daily kWh -> Affluent (+0.58, +0.54); late-evening events A22 (21:00), A19 (19:00), the late
  morning A09 (11:30) and the daytime plateau A05 -> Affluent; midday A10 (12:00), early morning A01
  (06:30), early evening A18 (18:00) and A15 (16:30) -> Adversity. A consistent but weak picture:
  earlier days and midday presence for Adversity, later evenings for Affluent.
- Exploratory, tariff (Std vs ToU) from the same features: test balanced accuracy 0.45-0.53, i.e.
  chance. A year of fingerprints does not reveal who was on the dynamic tariff; the price response,
  if any, is small next to the differences between households (the trial's price schedule is not in
  the Kaggle data, so price days could not be examined).
