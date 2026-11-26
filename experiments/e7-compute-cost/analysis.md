# E7 - Analysis

One thread, Intel i7-11800H, under a 30% CPU / 2 GB RAM cap.

Household level (1,673 train households, k = 10, seed 0, from E3): every fit takes 0.10 to 1.42 s; GMM full is the
slowest (1.42 s on atoms, 0.88 s on curves), the agglomerative linkages about 0.1 s.

Day level (household-days of train households, k = 10, one initialisation):

| Model | 100,000 days, atoms: fit (s) / s per iteration | x k-means per iteration | 100,000 days, curves: fit (s) | peak memory (MiB) |
|---|---|---|---|---|
| k-means | 1.5 / 0.025 | 1 | 1.2 | 73 |
| GMM spherical | 8.8 / 0.200 | 8 | 9.0 | 81 |
| GMM diag | 17.8 / 0.244 | 10 | 18.8 | 81 |
| GMM tied | 27.7 / 0.922 | 37 | 34.5 | 125 |
| GMM full | 64.9 / 1.546 | 62 | 130.1 | 126 |

Ward needs memory that grows as n^2: 1,000 days in 0.5 s, 10,000 days in 6.4 s and 429 MiB; a distance matrix for
all 599,598 train days would need about 1,339 GiB. At household level every method is cheap; on household-days
k-means is one to two orders of magnitude cheaper than a GMM with a shared or full covariance, and agglomerative
clustering does not run at all.
