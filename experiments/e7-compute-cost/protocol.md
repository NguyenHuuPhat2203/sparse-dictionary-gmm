# E7 - Computational cost of the clustering methods (DESCRIPTIVE)

Single thread, on one machine. Household level: fit time of every model of E3 on the train
households (atom and curve fingerprints, k = 10, seed 0). Day level, where one row is a household-day
(atom and curve features of train days in a fixed random order): k-means, GMM spherical, diag, tied
and full (k = 10, one initialisation) on 10k and 100k days; Ward on 1k and 10k days. Reported: fit
time, time per EM / Lloyd iteration, peak traced memory, and the memory a full distance matrix would
need for all train days.
