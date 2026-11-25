# E4 - Tuning the GMM with GridSearchCV, and the segments of the system (H5, CONFIRMATORY)

Search: `GridSearchCV(GaussianMixture(n_init=3, random_state=0))` over k = 2..10 and the four
covariance types, `KFold(5, shuffle=True, random_state=0)` on the train households, scored by the
negative BIC of the held-out fold (refit criterion) and its mean log-likelihood (secondary). Atom
fingerprints primary, curve fingerprints secondary.

Evaluation of the selected (k*, covariance*): refitted on all train households with seeds 0-4; retest
ARI on the test households against k-means at k* (`n_init=10`, seeds 0-4), paired bootstrap as E3.

## H5

Mechanism: the held-out BIC charges every covariance parameter that the training folds cannot
estimate, so the full covariance loses to a constrained one.

- H5a: the selected covariance is not full.
- H5b: the retest ARI of the selected GMM is not worse than k-means at k* by more than 0.05
  (interval above -0.05: supported; below: refuted; otherwise inconclusive).

## Segments of the system (descriptive)

The system uses the selected model: GMM with k* and covariance*, fitted on the train households with
seeds 0-4, keeping the seed with the lowest BIC; components ordered by size (S0 = largest). Each
segment is described by size, mean daily kWh, mean relative shape, atoms used most above the
population average, share of households assigned with posterior >= 0.9, and the shares of heat
pumps, EVs and PV. The k chosen by the in-sample BIC of the same covariance is reported for
comparison.
