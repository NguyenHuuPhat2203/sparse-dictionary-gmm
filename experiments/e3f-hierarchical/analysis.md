# E3f — Analysis (H7)

CONFIRMATORY for H7 (protocol commit d996792); the linkage comparison and the cost are descriptive.
Run time 5.4 min. Files: `results/e3f_runs.csv`, `e3f_summary.csv`, `e3f_day.csv`, `e3f_result.json`,
`dendrogram_and_retest.png`, `ward_tree_sparse.npy`.

Sanity check: the refitted k-means reproduces E3 (mean retest ARI 0.743 sparse, 0.800 raw).

## Retest ARI, mean over k = 2..10 (k-means also over 5 seeds)

| model | sparse 2013 | sparse 2012 | raw 2013 | raw 2012 | largest test cluster, sparse (range over k) |
|---|---|---|---|---|---|
| k-means | 0.743 | 0.723 | 0.800 | 0.731 | 17-54% |
| Ward | 0.724 | 0.748 | 0.781 | 0.731 | 23-65% |
| complete linkage | 0.840 | 0.777 | 0.813 | 0.850 | 41-100% |
| average linkage | 0.788 | 0.842 | 0.983 | 0.589 | 94-100% |
| single linkage | 0.817 | 0.713 | 0.986 | 0.493 | 98-100% |

For reference, GMM tied (E3b, E3c): 0.796 / 0.746 sparse, 0.822 / 0.773 raw.

## H7: Ward - k-means (paired bootstrap over test households, 1000 resamples)

- H7a, sparse 2013: -0.019, 95% CI [-0.059, +0.024]. Inconclusive: the lower bound is below the
  -0.05 margin.
- H7b, sparse 2012: +0.025 [-0.023, +0.070]. Supported.
- Raw (secondary): 2013 -0.019 [-0.056, +0.014]; 2012 -0.000 [-0.057, +0.052]. Inconclusive.

Both confirmatory intervals contain 0: Ward and k-means cannot be told apart. Ward is ahead at small k
(2013 sparse, k = 2: 0.883 vs 0.829) and falls faster as k grows (k = 10: 0.628 vs 0.689).

## Linkage prediction (descriptive)

- Single and average linkage chain, as predicted: at every k one cluster holds 94-100% of the test
  households, for both fingerprints, and some clusters get no test household at all. Their high mean
  ARI is the stability of a near-trivial partition; when a few outlying households move it swings
  between 0 and 1 (raw, 2012: 0.589 and 0.493).
- Ward keeps its largest cluster below 90% at every k for sparse fingerprints (23-65%), but not for raw
  ones at k = 2 (98.8%). Its first split of the raw curves isolates 21 households (16 train, 5 test)
  that use 55% of their daily energy between 00:00 and 07:00 (others: 19%); 20 of them form E3d's
  night-block segment S7. From k = 3 on, the largest raw Ward cluster holds 26-55%.
- Complete linkage sits in between: one cluster holds all test households at k = 2 (sparse) and
  68-82% for k = 3..9. Its higher retest ARI (0.840 sparse 2013) comes with that imbalance.
- Silhouette rewards the same degenerate partitions (single 0.31 / 0.61, average 0.27 / 0.57 vs Ward
  0.11 / 0.15). NMI with ACORN group or tariff is at most 0.036 for every model.
- Dendrogram cut (largest gap between Ward merge heights): k = 2 sparse, k = 3 raw.

## Compute cost (one thread)

Household level: one hierarchical fit plus centroids takes 16-33 ms (all 72 fits: 2.0 s); no
restarts are needed (k-means with 10 restarts: 40 / 52 ms median in E3e).

Day level, k = 10, first n train-household days of E3e's order (k-means and GMM-full from E3e, median
over seeds):

| n | Ward time (s) | Ward peak memory (MiB) | k-means time / memory | GMM full time / memory |
|---|---|---|---|---|
| 1,000 | 0.03 / 0.04 | 4.3 | 0.006 / 0.4-0.8 MiB | 0.12-0.22 / 0.9-1.9 MiB |
| 10,000 | 4.5 / 5.8 | 429 | 0.05-0.11 / 3.7-7.4 MiB | 2.6-8.3 / 7.2-13.1 MiB |

(sparse d = 24 / raw d = 48.) Ten times more days cost about 155 times the time and exactly 100 times the
memory: the algorithm keeps all n(n-1)/2 pairwise distances (381 MiB at 10,000
days). For the 336,182 train-household days of E3e that matrix alone would take 421 GiB, so Ward
cannot run at day level on this machine, while k-means and every GMM did.

## Reading

- The third algorithm confirms the E3 picture: on fingerprints without separated groups, the two
  Euclidean variance-minimising methods (k-means and Ward) are about equally stable, and the tied GMM
  remains the most stable model.
- Ward needs no seeds, and its dendrogram shows the structure directly: on raw curves its first split
  is the night-block group, the most distinct behaviour in the data.
- The linkage matters more than the family: single and average linkage chain, which retest ARI and
  silhouette both reward, so stability indices must be read together with cluster sizes.
- Hierarchical clustering suits the household level (942 rows, tens of milliseconds) but not the day
  level (memory grows as n^2).
