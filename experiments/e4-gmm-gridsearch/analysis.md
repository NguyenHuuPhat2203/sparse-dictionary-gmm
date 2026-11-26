# E4 - Analysis

GridSearchCV (5 folds of the 1,673 train households, held-out BIC) selects GMM tied with k = 2 on the atom
fingerprints (held-out BIC 39,795). The tied covariance wins at every k; k is barely determined: k = 3 scores
39,894 and k = 4 40,074, against a standard deviation of about 700 between folds. GMM full is best at k = 2
(43,274) and grows quickly with k (103,854 at k = 10). The mean held-out log-likelihood alone would pick GMM full
with k = 3: the full covariance fits held-out households better but pays 1,176 parameters per component in the
BIC. On the curve fingerprints GridSearchCV selects GMM full with k = 2. The search took 57 s (atoms) and 49 s
(curves).

- H5a supported: the selected covariance (atoms) is tied, not full.
- H5b refuted: retest ARI of the selected GMM 0.665 against 0.870 for k-means at k = 2; difference -0.205
  [-0.283, -0.124]. On curves the selected GMM full is also less stable than k-means (-0.094 [-0.157, -0.024]).

So the held-out BIC picks the right covariance family but not a stable k: with two components the tied GMM
splits a continuum, and many households sit near the boundary.

Segments of the system (GMM tied, k = 2, best of 5 seeds by BIC; all 2,390 households):

| Segment | Households | kWh/day | Shape | Heat pump | EV | PV | Posterior >= 0.9 |
|---|---|---|---|---|---|---|---|
| S0 morning and evening peaks | 1,357 (57%) | 11.8 | peak at 07:00 and 18:00-21:00, low night | 44% | 46% | 68% | 60% |
| S1 late-night load | 1,033 (43%) | 19.4 | rises from 21:00 to a maximum at midnight, flat morning | 58% | 56% | 26% | 53% |

Atoms used most above average: S0 the morning atoms A13, A15, A17 (08:00-09:00, about 1.5 times); S1 the night
atoms A03, A47, A01 (23:30-00:30, about 1.6 times). The split follows equipment in part: 264 of the 295 PV-only
households are in S0, 217 of the 299 heat-pump + EV households without PV in S1. Only 57% of all households
are assigned with posterior >= 0.9. The in-sample BIC of the tied GMM keeps falling to k = 10, as in E3.
