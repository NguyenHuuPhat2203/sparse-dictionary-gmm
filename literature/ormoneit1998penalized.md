# Averaging, maximum penalized likelihood and Bayesian estimation for improving Gaussian mixture probability density estimates
- **Key:** ormoneit1998penalized
- **Authors:** Dirk Ormoneit, Volker Tresp
- **Year:** 1998
- **Venue:** IEEE Transactions on Neural Networks, vol. 9, no. 4, pp. 639-650
- **DOI/URL (verified):** https://doi.org/10.1109/72.701177 (Crossref metadata + BibTeX); abstract read at PubMed https://pubmed.ncbi.nlm.nih.gov/18252487. NOTE: the DOI given in the assignment (10.1109/72.661130) does NOT resolve ("DOI Not Found"); the correct DOI is 10.1109/72.701177.
## Key findings (abstract only)
- Applies ensemble averaging to Gaussian-mixture density estimation; compares with two regularisers: maximum penalized likelihood (penalties derived from conjugate Bayesian priors so EM still applies) and a Bayesian approach; three data sets.
- "In all experiments, the maximum penalized likelihood approach and averaging improved performance considerably if compared to a maximum likelihood approach"; MPL won in two experiments, averaging in one; "The Bayesian approach worked very well on a low-dimensional toy problem but failed to give good performance in higher dimensional problems."
- Conclusion: MPL works if the penalty suits the problem; otherwise averaging is more robust.
- Abstract does not mention singular covariances explicitly. (An R package manual snippet, CRAN gmgm, attributes "Bayesian regularization ... to prevent that a mixture component comes down to a single point and leads to a zero covariance matrix" to Ormoneit & Tresp 1996 (NIPS 1995 version, https://proceedings.neurips.cc/paper_files/paper/1995/hash/83fa5a432ae55c253d0e60dbfa716723-Abstract.html) -- seen in search results only, not read.)
## Relevance to our question
Penalised-likelihood EM for GMMs with conjugate priors is the standard regularised-EM remedy to degenerate covariances; our data-scaled variance floor is a simple instance of such a prior on the diagonal. Also shows ML GMM is clearly worse than regularised GMM for density estimates.
## How we use it
- method justification / related work: cite for "regularised GMM (MAP) > plain ML"; compare our floor to a conjugate (inverse-Wishart-like) prior [INFERENCE: equivalence not verified in full text].
## Verification notes
Abstract only (PubMed). Wrong DOI in assignment corrected. IEEE page not opened.
