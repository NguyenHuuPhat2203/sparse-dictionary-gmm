# Research Findings

## Research Question

On the Fluvius open data of 2024 (2,400 Flemish households, 15-minute import, eight samples of 300 by heat
pump, home-charged EV and PV; 2,390 households and 857,022 household-days after cleaning), can households be
segmented by how they use electricity, reliably enough for a distribution system operator, when each day is
described as a sparse non-negative combination of learned "activity atoms"? The earlier London study (Low
Carbon London, 2013) is kept in the git history on `main`; its hypotheses were re-tested here.

## Current Understanding

1. **A day is a few timed events, and a sparse non-negative dictionary finds them (H1 supported).** The
   pre-registered pilot rule chose K = 48 atoms, alpha = 2 (about 5 active atoms per day). On unseen households
   the codes explain 70.0% of the shape variance, against 39.3% for PCA with 5 components and 46.0% for
   48-centroid vector quantisation; atoms are more time-local than PCA components (0.528 vs 0.253). Atom use
   follows season, day type and equipment: night atoms are 1.5-2.9 times as frequent in heat-pump homes and
   1.3-2.5 times in EV homes, the broad morning-and-evening atom 7.2 times in PV homes.
2. **The GMM covariance decides stability (H2, H3 supported; H4 inconclusive).** Retest ARI between odd and
   even ISO weeks, averaged over k = 2..10: GMM full is the least stable (-0.176 against k-means on atoms,
   -0.138 on curves), GMM tied matches k-means (+0.015), Ward is within 0.0501 of k-means (lower bound misses
   the -0.05 margin by 0.0001). Single and average linkage chain (93-100% in one cluster). The in-sample BIC
   and ICL choose GMM full, the least stable model. With GMM tied, assignments with posterior >= 0.9 (77%)
   flip in 1.4% of cases, the others in 42%.
3. **GridSearchCV picks the right covariance but not a stable k (H5a supported, H5b refuted).** Held-out BIC
   selects GMM tied with k = 2 (k = 2..4 within one fold standard deviation); its retest ARI is 0.665 against
   0.870 for k-means at k = 2. The two segments, morning-and-evening peaks (57%, PV-heavy) and late-night load
   (43%, more heat pumps and EVs), are the two ends of a continuum: only 57% of households are assigned with
   posterior >= 0.9.
4. **Rules on sparse codes replicate and name target days (H6 supported).** Apriori and FP-Growth give the
   same 2,880 itemsets (Apriori faster here); 98.2% of 508 rules keep lift >= 1.1 on test households. Winter
   days with the night block are high-use days (confidence 0.83, lift 2.39); PV homes that import all afternoon
   are having a dark day (0.81).
5. **The equipment is in the timing, not in the segments (H7 supported).** Atoms add 0.078 AUC to the level
   features for heat pumps and 0.046 for EVs; level + hand-crafted + atoms reaches 0.963 and 0.838. Segment
   posteriors add nothing (+0.004, +0.001).
6. **Cost.** Household-level fits take under 1.5 s; on 100,000 household-days one GMM-full iteration costs 62
   k-means iterations and Ward needs n^2 memory (1,339 GiB for all train days).

## Open questions

- Do the segments hold across years (only 2024 is published)?
- How much of the import shape of PV homes is weather rather than behaviour (export not used)?
