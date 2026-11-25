# E3 - Analysis

Retest ARI on the 717 test households, averaged over k = 2..10 (and 5 seeds), with the share of the largest
cluster (full-year fingerprints):

| Model | Atom fingerprint | Largest cluster (atom) | Curve fingerprint |
|---|---|---|---|
| k-means | 0.763 | 16% to 52% | 0.786 |
| GMM spherical | 0.751 | 13% to 54% | 0.781 |
| GMM diag | 0.748 | 13% to 61% | 0.782 |
| GMM tied | 0.778 | 29% to 80% | 0.778 |
| GMM full | 0.587 | 21% to 77% | 0.648 |
| Ward | 0.743 | 19% to 64% | 0.786 |
| complete linkage | 0.791 | 31% to 56% | 0.823 |
| average linkage | 0.774 | 93% to 100% | 0.880 |
| single linkage | 0.469 | 98% to 100% | 1.000 |

Hypotheses (atom fingerprints, difference to k-means with 95% bootstrap interval):

- H2 supported: GMM full - k-means = -0.176 [-0.212, -0.139]. On the curve fingerprints -0.138 [-0.177, -0.103].
- H3 supported: GMM tied - k-means = +0.015 [-0.017, +0.043], above -0.05.
- H4 inconclusive: Ward - k-means = -0.020 [-0.0501, +0.012]; the lower bound misses -0.05 by 0.0001. Ward and
  k-means are as stable as each other on the curve fingerprints (-0.000 [-0.023, +0.021]).

The London results replicate: the full covariance is the least stable model on both fingerprints, the tied
covariance matches k-means, Ward follows k-means. Average and single linkage look stable only because
nearly every household sits in one cluster (chaining); complete linkage keeps 31% to 56% in its largest
cluster on atoms and is as stable as k-means (+0.028, interval contains 0).

The in-sample BIC and ICL of the train households choose GMM full with k = 3 (atoms) and k = 4 (curve), the
least stable configurations; for spherical, diag and tied they keep falling up to k = 10, the edge of the grid.
Posteriors of GMM tied: 77% of the test households have a maximum posterior >= 0.9, and these change cluster
Fit times on the 1,673 train households, one thread: 0.09 s (k-means) to 0.78 s (GMM full) per fit on
average. NMI between the clusters and the eight equipment samples is 0.07 to 0.24 for k-means, the GMMs and
Ward (highest: GMM tied on atoms, 0.24): the clusters carry some of the equipment but do not reproduce it.
average. The import curve alone (NMI with the eight equipment samples 0.16 to 0.24 for k-means and GMM) carries
some of the equipment, but no clustering reproduces the samples.
