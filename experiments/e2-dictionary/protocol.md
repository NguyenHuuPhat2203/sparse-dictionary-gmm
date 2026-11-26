# E2 - Sparse activity atoms vs PCA / VQ / NMF (H1, CONFIRMATORY)

Representation: relative daily shape r = 48 x / sum(x). Non-negative online dictionary learning
(Mairal et al. 2010), positive atoms and codes: min 0.5 ||R - C D||^2 + alpha ||C||_1; codes for a
fixed D by non-negative lasso.

## Choosing (K, alpha)

Pilot on train households only, split again 80/20 into fit / validation households (seed 0); 100k fit
days, 30k validation days; grid K in {8, 16, 24, 32, 48} x alpha in {0.25, 0.5, 1, 2, 4}.
Rule: keep configurations with 3 to 6 non-zero coefficients per validation day on average; take the
best validation R^2 per K; choose the smallest K within 0.01 of the best kept R^2, with its alpha.
If none is kept, the configuration whose mean non-zero count is closest to 4.5.

## Evaluation

Fit on 200k random days of train households (seed 42), evaluate on 100k random days of test
households. Baselines on the same days: PCA with s = round(mean non-zeros of the sparse codes)
components; k-means vector quantisation (VQ) with K centroids; NMF with K components; PCA with K
components (dense reference). Metrics: R^2 = 1 - SSE/SST of the test shapes; locality = largest
share of a component's |mass| inside one circular 3-hour window, median over components.

## H1 (replication of the London result)

A day is a sum of a few time-localised activities; a non-negative sparse model picks a few of many
localised atoms, PCA must use the same signed global components every day, VQ only one template.

- H1a: R^2(sparse) > R^2(PCA-s) and R^2(sparse) > R^2(VQ-K).
- H1b: median locality(atoms) - median locality(PCA-K components) >= 0.20.

Supported if both hold, refuted if either inequality is reversed. NMF: no directional prediction.
