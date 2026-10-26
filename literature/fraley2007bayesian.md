# Bayesian Regularization for Normal Mixture Estimation and Model-Based Clustering
- **Key:** fraley2007bayesian
- **Title:** Bayesian Regularization for Normal Mixture Estimation and Model-Based Clustering
- **Authors:** Chris Fraley, Adrian E. Raftery
- **Year:** 2007
- **Venue:** Journal of Classification, 24(2), 155-181
- **DOI / URL (verified):** https://doi.org/10.1007/s00357-007-0004-5

## Key findings
- EM maximum-likelihood estimation of normal mixtures can fail due to singularities/degeneracies.
- Proposes MAP estimation (still via EM) with a highly dispersed proper conjugate prior, and a modified BIC evaluated at the MAP.
- Avoids degeneracies; matches standard MLE/EM/BIC results when none occur; smooths noisy BIC behaviour.

## Relevance to this project
- Justifies covariance regularisation (reg_covar) for GMMs on sparse, near-zero-variance codes.

## How we use it
Cite for covariance degeneracy and regularisation.

## Verification notes
Abstract and introduction read from author PDF (sites.stat.washington.edu/raftery/Research/PDF/Fraley2007JClass.pdf).
