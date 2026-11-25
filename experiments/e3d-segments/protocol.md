# E3d — Household segments from GMM with a tied covariance (DESCRIPTIVE)

Status: descriptive, run after E3b/E3c showed GMM-tied is the reliable mixture model.

GMM with tied covariance on standardised sparse fingerprints (sqrt atom energy shares), fitted on
2013 train households, k = 2..10 x 5 seeds (`n_init=3`); k by the mean BIC over seeds, the
best-BIC seed at that k. Every household is assigned by maximum posterior; segments are described
by size, mean daily kWh, top-3 atoms by lift over the population mean share, ACORN mix, ToU share
and the share of households with max posterior >= 0.9. Labels are only described, never used.

Amendment (2026-11-25, after E3g): the system's segments use the model GridSearchCV selected in E3g,
tied covariance with k = 3 fixed (5 seeds, best-BIC seed), instead of k by in-sample BIC (which gave
k = 10 at the edge of the grid). The k = 10 run is in git history.
