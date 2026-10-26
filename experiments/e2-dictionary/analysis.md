# E2 — Analysis (H1)

CONFIRMATORY. Choice from the pilot by the locked rule: K = 24 atoms, alpha = 1.0
(`results/pilot_grid.csv`, `pilot_choice.json`). Fit on 200k days of train households (103 s),
codes for all 481,087 days in 17 s; 6.24 non-zero atoms per day on average; the atoms explain
89.6% of a day's energy on average (the rest is lasso shrinkage + residual).

## Test households (100k days)

| method | test R^2 | non-zeros / day | median locality (3 h) |
|---|---|---|---|
| sparse dictionary, K=24, alpha=1 | **0.596** | 6.3 | 0.412 |
| PCA-6 (same mean nnz) | 0.402 | 6 | 0.271 |
| VQ k-means, K=24 | 0.329 | 1 | 0.300 |
| NMF, K=24 | 0.786 | 23.3 | 0.953 |
| PCA-24 (dense reference) | 0.809 | 24 | 0.212 |

## Verdict

- H1a SUPPORTED: with the same budget of ~6 coefficients per day, sparse atoms explain 0.596 of
  the variance of single-day shapes vs 0.402 for PCA and 0.329 for one-centroid VQ.
- H1b NOT MET by its margin: locality 0.412 vs 0.212 for PCA-24, a difference of 0.1999 against
  the pre-registered >= 0.20. Direction as predicted, margin missed by 1e-4; reported as not met.
- H1 overall: partially supported.

## What the atoms are

`results/atoms.png`, `e2_atoms.csv`. Twenty-two atoms are one sharp peak at a given half-hour on
a low background ("an event at 07:00", "an event at 19:00"), one is a broad daytime plateau
(A05, active on 50% of days, 23% of energy on average) and one is a night block decaying from
midnight to 06:30 (A00, night storage heating / overnight loads). Single days are dominated by
short appliance events, so the dictionary learned *when the main events happen*. This also explains
the moderate R^2 even with 48 atoms: the exact half-hour of a kettle or shower is close to noise.

Usage moves with context exactly where physics says it should (ratios of active-day shares):
- winter / summer: atoms peaking 15:00-19:00 (A14-A20) are 1.3-1.9x more frequent in winter (earlier
  dusk, lighting and cooking earlier); late-evening atoms A22-A23 are more frequent in summer (0.8-0.9x).
- workday / non-workday: early-morning atoms A01-A03 (06:30-07:30) 1.5-1.9x more on workdays;
  daytime atoms A07-A14 (10:00-15:00) 0.69-0.79x, i.e. more on weekends and holidays.

## Notes

- NMF with K = 24 on 48 slots learns near-indicator "time bins" (locality 0.95, 23 of 24 parts
  active per day): parts-based but not sparse and not activity-like, so it is a compression
  baseline rather than an interpretable vocabulary.
- Locality favours sharp atoms; the broad A05 (0.14) pulls the median down. Our metric counts the
  low background of each atom, which caps locality well below 1 even for one-peak atoms.
