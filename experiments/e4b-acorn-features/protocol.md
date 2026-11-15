# E4b - ACORN group: hand-crafted features, trivial baselines, feature importance

Status: EXPLORATORY. Written after a cross-validation probe on train households and before any test
household was scored with the new feature sets.

## Why

E4 left open whether the weak ACORN result (best test balanced accuracy 0.487, chance 0.333) comes
from the features or from the label. Hand-crafted load-profiling features are the usual alternative
to learned atoms, and the course rubric asks for a baseline model and feature importance.

## Probe already seen (train households only, cross-validated balanced accuracy)

| Features | logistic regression (4 x 5-fold) | random forest (5-fold) |
|---|---|---|
| LEVEL | 0.426 | 0.435 |
| LEVEL+SPARSE | 0.454 | 0.453 |
| LEVEL+HAND | 0.440 | 0.466 |
| LEVEL+SPARSE+HAND | 0.466 | 0.465 |

Fold standard deviation about 0.03.

## Design

- Same split, models, grids and inner 5-fold CV as E4.
- New feature sets: LEVEL+HAND (13) and LEVEL+SPARSE+HAND (37); HAND = the 10 features of
  `features.habit_features` (see E6 protocol).
- Trivial baselines: DummyClassifier, most frequent class and stratified random guess.
- Test households: balanced accuracy, macro-F1, AUC (one-vs-rest); paired bootstrap over households
  (2,000 resamples) of each new set against LEVEL+SPARSE with the same model.
- Permutation importance (drop in test balanced accuracy, 30 repeats) for E4's best model
  (LEVEL+SPARSE, logistic regression) and the best LEVEL+SPARSE+HAND model by CV; atoms are permuted
  in groups by the time of their peak (00-06, 06-12, 12-18, 18-24).

Expectation from the probe: no set beats LEVEL+SPARSE by a resolvable margin (differences inside
+-0.05).

## Outputs

`results/e4b_results.csv`, `e4b_result.json`, `e4b_importance.csv`, `e4b_importance.png`.
