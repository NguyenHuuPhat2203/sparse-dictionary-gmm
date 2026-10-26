# Maximum Likelihood from Incomplete Data via the EM Algorithm
- **Key:** dempster1977em
- **Authors:** A. P. Dempster, N. M. Laird, D. B. Rubin
- **Year:** 1977
- **Venue:** Journal of the Royal Statistical Society, Series B (Methodological), vol. 39, no. 1, pp. 1-22 (with discussion)
- **DOI/URL (verified):** https://doi.org/10.1111/j.2517-6161.1977.tb01600.x (Crossref metadata + Crossref abstract).
## Key findings (abstract only)
- "A broadly applicable algorithm for computing maximum likelihood estimates from incomplete data is presented at various levels of generality."
- "Theory showing the monotone behaviour of the likelihood and convergence of the algorithm is derived." Examples include "finite mixture models".
## Relevance to our question
The EM algorithm that fits our GMM on sparse codes (sklearn GaussianMixture is EM). Monotone likelihood increase does not prevent convergence to a degenerate (singular) maximum, which is why regularisation is needed (see hathaway1985constrained, ormoneit1998penalized).
## How we use it
- method: citation for EM.
## Verification notes
Abstract only; the convergence theory was not read (the known later correction on convergence conditions is not verified here).
