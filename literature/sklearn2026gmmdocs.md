# scikit-learn documentation: sklearn.mixture.GaussianMixture (v1.9.1)
- **Key:** sklearn2026gmmdocs
- **Authors:** scikit-learn developers
- **Year:** 2026 (documentation version 1.9.1, accessed 2026-10-26)
- **Venue:** Software documentation (no DOI)
- **DOI/URL (verified):** https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html (opened; page title "GaussianMixture - scikit-learn 1.9.1 documentation"); user guide https://scikit-learn.org/stable/modules/mixture.html (fetched with curl).
## Key findings
- Signature: `GaussianMixture(n_components=1, *, covariance_type='full', tol=0.001, reg_covar=1e-06, max_iter=100, n_init=1, init_params='kmeans', ...)`.
- **reg_covar, exact wording:** "float, default=1e-6. Non-negative regularization added to the diagonal of covariance. Allows to assure that the covariance matrices are all positive." -> an *absolute* constant added to the diagonal, not scaled to feature variance.
- Other defaults: covariance_type='full', tol=1e-3, max_iter=100, n_init=1, init_params='kmeans'. Class "Added in version 0.18".
- `lower_bound_`, `score_samples` (per-sample log-likelihood) are what we use for the NLL score (score_samples not shown in the part of the page we read).
- User guide, GMM "Cons -> Singularities": "When one has insufficiently many points per mixture, estimating the covariance matrices becomes difficult, and the algorithm is known to diverge and find solutions with infinite likelihood unless one regularizes the covariances artificially."
## Relevance to our question
Authoritative statement of the default we found to collapse on exact-zero coordinates of sparse codes: with a constant 1e-6 floor, a coordinate that is exactly zero in a component gets variance ~1e-6, so any nonzero activation in test data scores astronomically low log-density (precision ~1e6). The docs themselves acknowledge singularities need artificial regularisation.
## How we use it
- method / motivation: cite the default (reg_covar=1e-6, absolute) and the user-guide singularity warning to justify our data-scaled variance floor; cite the version number for reproducibility.
## Verification notes
Read lines 1-300 of the API page (parameters, attributes, aic/bic) and the user-guide "Singularities" paragraph. Did not read the remaining methods (fit, score_samples...). The claim about 1e6 precision and about the collapse mechanism is our [INFERENCE] from the repo's prior finding, not from the docs.
