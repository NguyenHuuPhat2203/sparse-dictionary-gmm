# E3f — Agglomerative hierarchical clustering as the third clustering algorithm (H7)

Status: CONFIRMATORY for H7; the linkage comparison and the compute cost are descriptive. Written
before any hierarchical model was fitted on study data.

## Why

The course rubric asks for at least three related algorithms; household clustering had two
(k-means and GMM). Agglomerative hierarchical clustering (Ward 1963; Han et al. 2022) is the
standard third family: deterministic, no initialisation, and its dendrogram shows how households
merge into groups.

## Design

- Data as E3/E3b: 2013 fingerprints (sparse: sqrt of the mean atom energy shares, d = 24; raw: mean
  relative shape, d = 48), standardised with train-household statistics; 942 train / 404 test
  households.
- Algorithm: scikit-learn `AgglomerativeClustering` (Euclidean) on the full-year fingerprints of
  train households, k = 2..10. Linkages: Ward (primary), complete, average, single. No seeds: the
  algorithm is deterministic.
- Hierarchical clustering has no predict step: a new household (test household, odd- or even-week
  fingerprint, 2012 data) is assigned to the nearest cluster centroid (mean of the train households
  of that cluster, in the standardised space).
- Reference: k-means fitted exactly as in E3 (`n_init=10`, seeds 0-4); its mean retest ARI must
  reproduce E3 (sparse 0.743, raw 0.800), otherwise the comparison is void.
- 2012 replication as E3c: models frozen from 2013, the 293 test households with >= 180 clean days
  in 2012, 2012 days encoded with the E2 dictionary.

## Metrics

- Primary: retest ARI between the odd-ISO-week and the even-ISO-week assignment of each test
  household, averaged over k = 2..10 (and over the 5 seeds for k-means).
- Descriptive: largest and smallest cluster share and silhouette of the full-year test assignment;
  NMI with ACORN group and tariff; the k at the largest gap between successive Ward merge heights on
  train households (the dendrogram cut); fit time with one thread.

## Hypothesis H7 (sparse fingerprints)

Mechanism: at each step Ward merges the two clusters whose union least increases the within-cluster
sum of squares, which is the objective k-means minimises, and nearest-centroid assignment gives the
same linear (Voronoi) boundaries as k-means. Ward is greedy (a merge is never undone), so its
centroids are a cruder solution of the same problem than k-means with 10 restarts: stability close
to k-means, not better.

- H7a (2013 test households): Ward is not worse than k-means by more than 0.05.
- H7b (2012 test households, models frozen from 2013): same.

Decision: statistic = retest ARI(Ward) - retest ARI(k-means), each averaged over k = 2..10 (k-means
also over its 5 seeds); paired bootstrap over test households (1000 resamples), as in E3c. 95% CI
entirely above -0.05: supported; entirely below -0.05: refuted; otherwise inconclusive. Raw
fingerprints are reported as secondary.

Linkage prediction (descriptive): households form no separated groups (silhouette 0.01-0.30 in E3),
so single and average linkage chain: at every k one cluster holds more than 90% of the test
households. Ward keeps its largest cluster below 90% at every k.

## Compute cost (descriptive, as E3e)

Ward fit time with one thread on the 942 train households (each k), and on the first 1,000 and
10,000 train-household days of E3e's random order (k = 10), with peak traced memory. Agglomerative
clustering keeps all pairwise distances (memory grows as n^2), so the 336,182 train-household days
used by E3e are not run; the size of their condensed distance matrix is computed instead.

Outputs: `results/e3f_runs.csv`, `e3f_summary.csv`, `e3f_day.csv`, `e3f_result.json`,
`dendrogram_and_retest.png`.
