# A Constrained Formulation of Maximum-Likelihood Estimation for Normal Mixture Distributions
- **Key:** hathaway1985constrained
- **Authors:** Richard J. Hathaway
- **Year:** 1985
- **Venue:** The Annals of Statistics, vol. 13, no. 2, pp. 795-800
- **DOI/URL (verified):** https://doi.org/10.1214/aos/1176349557 (Crossref metadata + Crossref abstract). Full text not opened.
## Key findings (abstract only)
- "The method of maximum likelihood leads to an ill-posed optimization problem in the case of a mixture of normal distributions."
- "Estimation in the univariate case is reformulated using simple constraints into an optimization problem having a strongly consistent, global solution."
- Specific form of the constraints (not stated in the abstract; commonly described as a bound on the ratio of component variances) NOT verified here.
## Relevance to our question
Classical statement that unconstrained normal-mixture ML is ill-posed (degenerate/unbounded likelihood when a component variance -> 0), the failure mode we saw with sklearn's absolute reg_covar=1e-6 on exact-zero coordinates of sparse codes. Constraint formulation is a theoretical justification for a *scale-aware* variance floor.
## How we use it
- motivation / method justification: cite when arguing a data-scaled variance floor (rather than absolute 1e-6) is a principled fix; note Hathaway's result is for the univariate case.
## Verification notes
Abstract only; the exact constraint (and multivariate extension) must be checked in the full text before we claim a specific form.
