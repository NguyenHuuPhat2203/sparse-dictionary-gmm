# E3e — Compute cost of k-means vs GMM (H6)

Status: CONFIRMATORY. Written before any time or memory of the clustering models was measured
(E3-E3c recorded quality and reliability only).

## Why

A segmentation method is chosen not only by quality but also by what it costs to fit and apply.
Expected cost per iteration (n samples, k clusters, d features):

- k-means (Lloyd): O(nkd) time; extra memory O(nd) for the centred copy of X, plus O(n).
- GMM spherical / diag: O(nkd) per EM iteration.
- GMM tied / full: O(nkd^2) per EM iteration (scikit-learn multiplies X by a precision Cholesky
  factor once per component), plus O(d^3) (tied) or O(kd^3) (full) Cholesky; memory O(nk)
  responsibilities and O(nd) temporaries.
- scikit-learn starts every GMM run with one k-means run (`init_params="kmeans"`), so one GMM run
  costs at least one k-means run.
- Parameters: k-means kd; spherical kd + k; diag 2kd; tied kd + d(d+1)/2; full kd + kd(d+1)/2
  (GMMs add k - 1 weights).

## Design

Machine: Intel i7-11800H (8 cores / 16 threads), 15.7 GB RAM, Windows, CPU only; scikit-learn
1.9.1, numpy 2.5.4, OpenBLAS + OpenMP (16 threads by default). Recorded again in the result.

- Part A, household level, exactly the E3/E3b settings: standardised full-year fingerprints of
  the 942 train households (sparse d = 24, raw d = 48), k = 2..10, seeds 0-4; k-means `n_init=10`,
  GMM spherical / diag / tied / full `n_init=3`, scikit-learn defaults otherwise.
- Part B, day level (the scale at which a utility would cluster days): standardised features of
  train-household days (sparse: sqrt of atom energy shares, d = 24; raw: relative shape, d = 48),
  nested random subsets n = 1,000 / 10,000 / 100,000 (seeds 0-2) and all train-household days
  (seed 0 only, to bound run time), k = 10, one initialisation per model (`n_init=1`). The study's
  settings multiply the cost of a fit by `n_init` (x10 k-means, x3 GMM).

Measured for each fit:

- wall time with one thread (threadpoolctl limits BLAS and OpenMP): the primary measure;
- wall and CPU time with all threads (seed 0): CPU / wall = cores effectively used;
- iterations (`n_iter_`) and, in Part B, time per iteration: k-means = fit time / `n_iter_`
  (k-means++ start amortised); GMM = time of 10 warm-started EM iterations / 10 (no
  initialisation);
- peak memory traced during the fit (tracemalloc, separate one-thread pass, seed 0): numpy
  allocations; OpenMP scratch buffers (KB) are not traced. In Part B the GMM pass stops after 2 EM
  iterations: every iteration allocates the same temporaries, so the peak is reached by then;
- Part B: time to assign the n days (`predict`).

## Hypothesis H6

- H6a (Part A): every fit takes < 1 s with one thread, and the whole E3 + E3b grid
  (2 representations x 9 k x 5 seeds x 5 models) takes less than the dictionary fit of E2
  (103 s): at the household level compute cost cannot decide between the methods.
- H6b (Part B, all train-household days, one thread): time per iteration of GMM-full and GMM-tied
  is >= 5 x that of k-means on both representations; GMM-diag and GMM-spherical per iteration
  cost less than GMM-full.
- H6c (Part B, all days): the per-iteration ratio GMM-full / k-means is larger on raw (d = 48)
  than on sparse (d = 24) (d^2 vs d).
- H6d (Part B, all days): peak memory of GMM-full > k-means on both representations.

Decision: by the stated thresholds and directions on the all-days fits (seed 0; time per
iteration and memory barely depend on the seed). Total fit times depend on how many iterations an
initialisation needs; they are reported, not tested. Multi-thread times, predict times and the
growth with n are descriptive.

Smoke test of the timing code before locking (random 5,000 x 48 data, not study data; one thread,
k = 10): k-means 1.6 ms per iteration, GMM-full 80 ms (E-step 35 ms, M-step 29 ms). The thresholds
above were set before it and are left unchanged.

Outputs: `results/e3e_household.csv`, `e3e_day.csv`, `e3e_result.json`,
`compute_household.png`, `compute_scaling.png`.
