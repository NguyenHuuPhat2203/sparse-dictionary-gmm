# E3g - Tuning the GMM with GridSearchCV and 5-fold cross-validation (H9)

Status: CONFIRMATORY for H9. Written before any cross-validated model selection was run.

## Why

Household segmentation is now the main problem of the report. Its GMM was selected in-sample: in E3
the BIC on the train households chose the full covariance at every k and the ICL chose k = 2, and
that model turned out to be the least stable one (E3b, E3c). The course rubric asks for
hyperparameter tuning with GridSearchCV and K-fold cross-validation; scikit-learn's model-selection
example for `GaussianMixture` runs GridSearchCV with a BIC scorer. Scored on held-out households,
the BIC charges each covariance structure for parameters the training folds cannot estimate, which
the in-sample BIC does not.

## Design

- Data as E3: 2013 fingerprints (sparse: sqrt of the mean atom energy shares, d = 24, primary; raw:
  mean relative shape, d = 48, secondary), standardised with train-household statistics. The search
  uses only the 942 train households.
- Search: `GridSearchCV(GaussianMixture(n_init=3, random_state=0))` over k = 2..10 and covariance
  type spherical, diag, tied, full (36 candidates), `cv = KFold(5, shuffle=True, random_state=0)`
  (households are stored in block order, which follows the ACORN letter, so unshuffled folds would
  not be exchangeable). Scores on the held-out fold: negative BIC (primary, used to refit) and mean
  log-likelihood (secondary). A failed fit scores NaN and is counted.
- Evaluation of the selected (k*, covariance*): the GMM refitted on all train households with seeds
  0-4 (`n_init=3`) and k-means at the same k* fitted exactly as in E3 (`n_init=10`, seeds 0-4) assign
  each test household twice, from its odd-ISO-week and its even-ISO-week fingerprint. 2013: the 404
  test households. 2012: the 293 test households with >= 180 clean days in 2012, models frozen from
  2013, 2012 days encoded with the E2 dictionary (as E3c). The k-means retest ARI at k* must
  reproduce E3's value, otherwise the comparison is void.

## Hypothesis H9 (sparse fingerprints)

Mechanism: the in-sample BIC rewards the full covariance (300 parameters per component on 24
features) because each component fits its training households closely; E3b found that the full
components differ mostly in spread (core and halo), a sign of over-fitting. In a fold these
covariances are estimated from at most ~380 households per component (k = 2) and ~75 (k = 10), so
the likelihood gain does not carry over to held-out households, and the BIC of 188 held-out
households charges every parameter ln(188) = 5.2 against a log-likelihood summed over only those
households. A shared (tied) covariance keeps the correlation between atoms with one matrix; diag and
spherical drop it. Prediction: a constrained covariance wins, most likely tied, and because E3b found
tied and spherical at least as stable as k-means, the selected model is no less stable than k-means.

- H9a: the covariance selected by GridSearchCV is not full.
- H9b (2013 test households): retest ARI of the selected GMM is not worse than k-means at k* by more
  than 0.05.
- H9c (2012 test households, models frozen from 2013): same.

Decision: H9a by the selected value. H9b and H9c: statistic = retest ARI(selected GMM) - retest
ARI(k-means), each averaged over the 5 seeds; paired bootstrap over test households (1000 resamples,
as E3c). 95% CI entirely above -0.05: supported; entirely below -0.05: refuted; otherwise
inconclusive. Raw fingerprints are reported as secondary.

Descriptive: held-out BIC and log-likelihood of every candidate, whether the log-likelihood selects
the same candidate, and the run time of the search.

Outputs: `results/e3g_cv.csv`, `e3g_runs.csv`, `e3g_result.json`, `cv_bic.png`.
