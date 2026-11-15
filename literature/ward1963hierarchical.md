# Hierarchical Grouping to Optimize an Objective Function

- **Key:** ward1963hierarchical
- **Authors:** Joe H. Ward, Jr.
- **Year:** 1963
- **Venue:** Journal of the American Statistical Association 58(301), 236-244
- **DOI / URL (verified):** https://doi.org/10.1080/01621459.1963.10500845 (CrossRef metadata and
  doi.org BibTeX)

## Relevance to this project

Origin of Ward's method: agglomerative clustering that merges, at each step, the two groups whose
union least increases the within-group sum of squares. E3f uses it (scikit-learn
`AgglomerativeClustering`, `linkage="ward"`) as the third clustering algorithm next to k-means and GMM.

## Verification notes

Title, author, volume, issue and pages checked on CrossRef; CrossRef has no abstract and the paper
was not read here. The method is cited for its definition only, which is also textbook material
(han2022datamining).
