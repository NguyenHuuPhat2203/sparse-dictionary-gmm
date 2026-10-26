# Scikit-learn: Machine Learning in Python
- **Key:** pedregosa2011sklearn
- **Authors:** Fabian Pedregosa, Gael Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, Edouard Duchesnay
- **Year:** 2011
- **Venue:** Journal of Machine Learning Research 12 (2011), 2825-2830 (submitted 3/11, revised 8/11, published 10/11). No DOI.
- **DOI/URL (verified):** https://jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf (opened and read in full; header "Journal of Machine Learning Research 12 (2011) 2825-2830").
## Key findings
- Software paper: scikit-learn integrates "a wide range of state-of-the-art machine learning algorithms for medium-scale supervised and unsupervised problems"; BSD licence, minimal dependencies (numpy, scipy).
- Table 1 (time in s on Madelon, 4400 x 500): scikit-learn SVC 5.2, Lasso (LARS) 1.17, Elastic Net 0.52, kNN 0.57, PCA (9 components) 0.18, k-Means (9 clusters) 1.34.
- Sec. 5: LARS "2-10 times" faster than the R reference implementation. The paper does not describe GaussianMixture, IsolationForest, Lasso-based sparse coding or reg_covar (these appear in later releases).
## Relevance to our question
Citation for the software stack (PCA, KMeans, GMM, Lasso/OMP, IsolationForest) used in baselines and in our pipeline; not a source for algorithmic claims.
## How we use it
- method/baseline implementation: cite as the sklearn reference together with sklearn2026gmmdocs for version-specific defaults.
## Verification notes
Full text read. Does not cover GMM defaults; use sklearn2026gmmdocs for reg_covar.
