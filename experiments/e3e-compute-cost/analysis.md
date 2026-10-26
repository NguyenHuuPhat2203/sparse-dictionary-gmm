# E3e — Analysis (H6)

CONFIRMATORY. Locked protocol: commit e43cb83; run time 36 min. Intel i7-11800H (16 logical CPUs),
OpenBLAS + OpenMP, scikit-learn 1.9.1, numpy 2.5.4. Files: `results/e3e_household.csv`,
`e3e_day.csv`, `e3e_result.json`, `compute_household.png`, `compute_scaling.png`.
No fit failed; one k-means fit hit `max_iter=300` (raw, n = 100,000, seed 0); no GMM fit hit
`max_iter=100`.

## Household level (the study's settings; 942 train households, k = 2..10 x 5 seeds, one thread)

| model | median fit, sparse | median fit, raw | slowest fit | E3+E3b grid | peak memory, sparse / raw |
|---|---|---|---|---|---|
| k-means (10 inits) | 40 ms | 52 ms | 0.12 s | 4.1 s | 0.41 / 0.76 MiB |
| GMM spherical (3 inits) | 76 ms | 88 ms | 0.16 s | 7.2 s | 0.51 / 0.86 MiB |
| GMM diag | 67 ms | 98 ms | 0.18 s | 7.5 s | 0.51 / 0.86 MiB |
| GMM tied | 170 ms | 388 ms | 0.57 s | 23.7 s | 0.70 / 1.27 MiB |
| GMM full | 195 ms | 313 ms | 0.81 s | 24.4 s | 0.79 / 1.62 MiB |

- **H6a supported.** Slowest fit 0.81 s (GMM-full, raw, k = 10); the whole E3 + E3b grid (450 fits)
  takes 67 s, less than learning the dictionary (103 s) that both methods share. GMM-tied and
  GMM-full cost 4-8x k-means per fit, but nothing takes a second.
- All 16 threads make these fits 1.4-1.9x *slower* than one thread (same seed) while burning 4-7
  cores of CPU time: thread start-up and synchronisation dominate on 942 rows.

## Day level (train-household days, k = 10, one initialisation, n = 336,182, seed 0)

| model | fit, 1 thread | iterations | per iteration | x k-means / iteration | fit, 16 threads (cores used) | assign all days | peak memory |
|---|---|---|---|---|---|---|---|
| k-means | 2.4 / 6.3 s | 51 / 97 | 47 / 65 ms | 1 / 1 | 0.8 / 1.5 s (4.9 / 6.3) | 0.04 / 0.07 s | 123 / 246 MiB |
| GMM spherical | 16 / 24 s | 31 / 35 | 0.48 / 0.53 s | 10 / 8 | 15 / 19 s (1.4 / 1.8) | 0.17 / 0.20 s | 165 / 272 MiB |
| GMM diag | 16 / 31 s | 26 / 45 | 0.56 / 0.55 s | 12 / 8 | 14 / 23 s (1.7 / 2.2) | 0.18 / 0.26 s | 165 / 272 MiB |
| GMM tied | 24 / 90 s | 14 / 31 | 1.5 / 2.8 s | 33 / 44 | 19 / 61 s (2.3 / 3.0) | 1.1 / 2.4 s | 236 / 421 MiB |
| GMM full | 56 / 180 s | 22 / 38 | 2.5 / 4.7 s | 52 / 72 | 48 / 129 s (1.8 / 2.4) | 1.2 / 2.4 s | 236 / 421 MiB |

(sparse d = 24 / raw d = 48)

- **H6b supported.** Per iteration GMM-full costs 52x (sparse) / 72x (raw) k-means and GMM-tied
  33x / 44x; diag and spherical 8-12x, below full.
- **H6c supported.** The full / k-means ratio grows from 52x (d = 24) to 72x (d = 48), and tied
  from 33x to 44x (O(nkd^2) vs O(nkd)); the diag and spherical ratios do not grow (O(nkd)). A
  GMM-full iteration costs 1.9x more on raw than on sparse, not 4x: the per-component element-wise
  passes over the n x d data (O(nkd)) are a large share at these d.
- **H6d supported.** Peak memory GMM-full / k-means = 1.9x (sparse) / 1.7x (raw). k-means needs
  about 2x the data (its centred copy of X is 62 / 123 MiB, plus k-means++ distances and labels);
  GMM-tied and GMM-full 3.4-3.8x (n x k responsibilities and n x d temporaries per component).
  Tied = full: the memory sits in per-sample temporaries, not in the k d^2 parameters.

Descriptive:

- Growth with n: log-log slopes (n = 10k .. 336k) are 0.99-1.09 for time per iteration and
  0.99-1.00 for memory in every model: all are linear in n; the methods differ by constant factors
  set by d and the covariance type. Total fit times (slopes 0.89-1.21) also depend on how many
  iterations an initialisation needs.
- Threads: k-means' OpenMP loop uses 5-6 cores and runs 3-4x faster with 16 threads; GMM uses
  1.4-3.0 cores and gains 1.1-1.5x (scikit-learn loops over components in Python, and the
  element-wise numpy passes are single-threaded). With all threads GMM-full is 61x (sparse) / 85x
  (raw) slower than k-means.
- The study's settings (10 k-means vs 3 GMM initialisations) would give one day-level fit of about
  24 / 63 s for k-means vs 167 / 540 s for GMM-full on one thread (7-9x; estimate by multiplying).
- Assigning days costs ~30x more with GMM-full/tied than k-means (the E-step is O(nkd^2) too), but
  stays at 1-2 s for 336k days.
- Parameters at k = 10: k-means 240 / 480, spherical 259 / 499, diag 489 / 969, tied 549 / 1,665,
  full 3,249 / 12,249. At the household level a GMM-full on raw shapes with k = 10 estimates 1,224
  parameters per component from about 94 train households per component: the resource-side view
  of why its segments were the least reliable (E3/E3b).

## Reading

- At the study's scale (one fingerprint per household) compute does not decide between k-means and
  GMM: reliability and the per-household posterior do. The expensive step is the shared sparse
  coding, not the clustering.
- At day scale, or for a utility with millions of meters, k-means is one to two orders of magnitude
  cheaper per iteration and uses the cores; GMM-full/tied cost O(nkd^2) per iteration, so a short
  fingerprint matters: on the 24-atom codes a GMM-full iteration costs half of the 48-point raw
  shape and the fit 3.2x less.
- GMM-tied, the model recommended for reliability, needs the memory of GMM-full and about 60% of
  its time per iteration, because scikit-learn evaluates the shared covariance once per component
  in the E-step. Whitening X once (O(nd^2 + nkd)) would bring it close to diag; not tested here.
