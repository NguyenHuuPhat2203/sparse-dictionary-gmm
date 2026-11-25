# E2 — Sparse activity atoms vs PCA / VQ / NMF (H1)

Status: CONFIRMATORY. Locked before the pilot and before any confirmatory run.

## Representation

Relative daily shape r = 48 x / sum(x). Non-negative dictionary learning (online, Mairal et al. 2010;
`MiniBatchDictionaryLearning`, positive atoms and codes, unit-L2 atoms):
min_{D>=0, C>=0} 0.5 ||R - C D||_F^2 + alpha ||C||_1. Codes for fixed D by non-negative lasso.

## Choosing (K, alpha) — rule fixed now, applied to the pilot

Pilot (`code/pilot.py`, EXPLORATORY): train households only, split again 80/20 into fit /
validation households (seed 0); 100k fit days, 30k validation days; grid K in {8, 16, 24, 32, 48} x
alpha in {0.25, 0.5, 1, 2, 4}.
# E2 - Sparse activity atoms vs PCA / VQ / NMF (H1, CONFIRMATORY)

Amendment 2026-10-26, before the pilot ran: the first grid (alpha 0.05-0.8) was set without
knowing the scale of the lasso on relative shapes; a single timing check (K=16, alpha=0.2) gave
10.2 non-zeros per day, outside the target band, so the alpha grid moved up to 0.25-4 (log2
steps). The selection rule below is unchanged.
Representation: relative daily shape r = 48 x / sum(x). Non-negative online dictionary learning
(Mairal et al. 2010), positive atoms and codes: min 0.5 ||R - C D||^2 + alpha ||C||_1; codes for a
fixed D by non-negative lasso.

Rule: keep configurations whose mean number of non-zero coefficients per validation day is in
[3, 6] (a day = a handful of activities). Among them take the best validation R^2 per K; choose
the smallest K whose R^2 is within 0.01 of the best kept configuration, with its best alpha.
If no configuration falls in [3, 6], take the one whose mean nnz is closest to 4.5.
## Choosing (K, alpha)

## Confirmatory evaluation (`code/run.py`)
Pilot on train households only, split again 80/20 into fit / validation households (seed 0); 100k fit
days, 30k validation days; grid K in {8, 16, 24, 32, 48} x alpha in {0.25, 0.5, 1, 2, 4}.
Rule: keep configurations with 3 to 6 non-zero coefficients per validation day on average; take the
best validation R^2 per K; choose the smallest K within 0.01 of the best kept R^2, with its alpha.
If none is kept, the configuration whose mean non-zero count is closest to 4.5.

Fit on 200k random days of train households (seed 42); evaluate on 100k random days of test
households. Baselines fitted on the same days: PCA with s = round(mean nnz of the sparse codes on
the fit days) components; k-means vector quantisation with K centroids (one atom per day);
NMF with K components; PCA with K components (dense reference, no hypothesis).
## Evaluation

- Fit metric: R^2 = 1 - SSE / SST of test-day shapes.
- Interpretability metric: locality = largest share of a component's |mass| inside one circular
  3-hour window (uniform = 0.125); median over components.
Fit on 200k random days of train households (seed 42), evaluate on 100k random days of test
households. Baselines on the same days: PCA with s = round(mean non-zeros of the sparse codes)
components; k-means vector quantisation (VQ) with K centroids; NMF with K components; PCA with K
components (dense reference). Metrics: R^2 = 1 - SSE/SST of the test shapes; locality = largest
share of a component's |mass| inside one circular 3-hour window, median over components.

## Hypothesis H1
## H1 (replication of the London result)

Mechanism: a household's day is the sum of a few time-localised activities (waking, cooking,
lighting, heating); a non-negative sparse model can pick a few of many localised atoms per day,
while PCA must use the same global, signed components for every day and VQ can use only one.
A day is a sum of a few time-localised activities; a non-negative sparse model picks a few of many
localised atoms, PCA must use the same signed global components every day, VQ only one template.

- H1a: R^2(sparse) > R^2(PCA-s) and R^2(sparse) > R^2(VQ-K) on test days.
- H1b: median locality(sparse atoms) - median locality(PCA-K components) >= 0.20.
- H1a: R^2(sparse) > R^2(PCA-s) and R^2(sparse) > R^2(VQ-K).
- H1b: median locality(atoms) - median locality(PCA-K components) >= 0.20.

Supported if H1a and H1b hold; refuted if either inequality is reversed. NMF is reported without a
directional prediction.
Supported if both hold, refuted if either inequality is reversed. NMF: no directional prediction.
