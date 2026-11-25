# E6 - Forecasting high-use days from weather, calendar and household habits (H8)

Status: CONFIRMATORY. Written before any model was fitted on 2012 profiles or scored on 2013 days in
this design.

## Why

A demand-response programme has to choose in advance which household-days to target. E5 found that
same-day activity atoms identify high-use days (lift up to 2.4), but a day's atoms are only known after
the day. E4 found that the socio-economic group is barely predictable from electricity use, so the
project still lacks a prediction that is both useful and reliable.

## Disclosure: probes run before this protocol (2026-11-15)

- Within 2013: household profile from odd ISO weeks, target days in even weeks, histogram gradient
  boosting fitted on train households and scored on the 404 test households (72,627 household-days,
  P(high) = 0.22). AUC: CONTEXT 0.725, CONTEXT+LEVEL 0.718, CONTEXT+HABIT 0.818,
  CONTEXT+LEVEL+ATOMS 0.747, CONTEXT+HABIT+ATOMS 0.816 (HABIT there = log level, winter minus summer,
  temperature slope, non-workday minus workday, share of high-use days). Precision when targeting
  the top 25% of household-days: 0.414 (CONTEXT) vs 0.524 (CONTEXT+HABIT).
- These numbers suggested the predictions below. The test households of this protocol (the 293 with
  2012 data) are among the probed households, so the test is a replication on a harder design
  (profile from the previous year, nothing from 2013 in the features or the label threshold), not
  fully independent evidence.

## Data

- Households: the 1,002 households of the 2013 sample with at least 180 clean days in 2012 (as in
  E3c); the 2013 split is kept (709 train / 293 test).
- Profile: their 2012 days (local calendar year), encoded with the E2 dictionary.
- Target days: all their clean 2013 days.
- High-use day: day kWh > 1.25 x the household's median daily kWh in 2012 (E5's threshold; the median
  comes from the profile year).

## Features (all known before the target day)

- CONTEXT (target day): daily mean London temperature (observed; a stand-in for a day-ahead forecast),
  daylight hours, workday flag, month.
- LEVEL (2012): E4's level features (mean and std of log daily kWh, log mean daily peak).
- HAND (2012): 10 hand-crafted load-profiling features (`features.habit_features`): winter minus
  summer log kWh, slope of log kWh on temperature, non-workday minus workday log kWh, share of energy
  10:00-16:00 on workdays, share 00:00-06:00, always-on share, regularity (mean correlation of a day's
  shape with the household's mean shape), spread of the peak time, share of high-use days, share of
  away days (below 0.5 x median).
- ATOMS (2012): the household atom fingerprint (sqrt of mean energy shares, 24 values).
- SEGMENT (2012): posterior of the E3d tied GMM (k = 10) on the standardised 2012 fingerprint (frozen
  2013 model and scaler, as in E3c).

Feature sets: CONTEXT; CONTEXT+LEVEL; CONTEXT+LEVEL+ATOMS; CONTEXT+LEVEL+SEGMENT; CONTEXT+LEVEL+HAND;
CONTEXT+LEVEL+HAND+ATOMS.

## Models

Logistic regression (standardised features, C in {0.01, 0.1, 1}), random forest (200 trees, each on
a 20% bootstrap sample, min_samples_leaf in {20, 100}), histogram gradient boosting (learning rate
0.05, 300 iterations, max_leaf_nodes in {15, 31, 63}). Hyperparameters by 3-fold GroupKFold over
train households (AUC); refit on all train household-days; scored once on test household-days.

## Metrics (test households, 2013 days)

- AUC (primary).
- Targeting: the 25% of test household-days with the highest predicted probability: precision,
  recall (share of high-use days caught), share of the 17:00-20:00 energy that falls on them.
- Reference rule without a model: all winter days (December, January, February).

## Hypothesis H8

- H8a, habits add to weather and calendar: AUC(CONTEXT+LEVEL+HAND) - AUC(CONTEXT) > 0.
- H8b, atoms add to the consumption level: AUC(CONTEXT+LEVEL+ATOMS) - AUC(CONTEXT+LEVEL) > 0.
- H8c, atoms add nothing once habits are known: AUC(CONTEXT+LEVEL+HAND+ATOMS) -
  AUC(CONTEXT+LEVEL+HAND) lies within +-0.01.
- H8d, practical: at the 25% budget, the precision of the best model overall exceeds that of the best
  CONTEXT model (both chosen by cross-validated AUC on train households, never by test scores).

Predictions: all four hold; H8a about +0.05 (the within-year probe gave +0.09, a year-ahead profile
should help less), H8b about +0.03, H8c about 0.

Decision: paired cluster bootstrap over test households (1,000 resamples), 95% CI of the stated
difference. H8a and H8b: supported if the CI is above 0 in at least 2 of the 3 model families, refuted
if it is below 0 in at least 2, otherwise inconclusive. H8c: supported if the CI lies inside
[-0.01, +0.01] in at least 2 families, refuted if it lies entirely outside in at least 2, otherwise
inconclusive. H8d: supported if the CI is above 0, refuted if below 0, otherwise inconclusive.

Exploratory (no hypothesis): CONTEXT+LEVEL+SEGMENT vs CONTEXT+LEVEL; grouped permutation importance of
the best model (drop in test AUC).

## Outputs

`results/e6_runs.csv`, `e6_result.json`, `e6_importance.csv`, `e6_test_predictions.npz`,
`e6_auc.png`, `e6_targeting.png`.

Amendment (2026-11-25): the segments are now the tied GMM with k = 3 selected by GridSearchCV in E3g
(see E3d); the k = 10 run is in git history.
