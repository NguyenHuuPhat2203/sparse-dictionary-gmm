# E6 - Segments, atoms and household equipment (H7, CONFIRMATORY)

Labels: heat pump, home-charged EV and PV as recorded by Fluvius (the sample has 300 meters per
combination, so each label is present in half of the households by design).

## Segments and equipment (descriptive)

Share of heat pumps, EVs and PV per segment of E4; NMI between the segments and the eight samples.

## Detecting a heat pump or an EV from the import curve

Targets: heat pump (yes/no), EV (yes/no). Household feature blocks from the full year: LEVEL (mean and
standard deviation of log daily kWh, mean log daily peak half-hour), HAND (ten load-profiling
features: winter minus summer, temperature slope, non-workday minus workday, daytime share on
workdays, night share, base load ratio, regularity, spread of the peak time, share of high-use and of
near-empty days), ATOMS (atom fingerprint), CURVE (mean relative shape), SEGMENT (posteriors of the E4
model). Feature sets: LEVEL, LEVEL+HAND, LEVEL+ATOMS, LEVEL+CURVE, LEVEL+SEGMENT, LEVEL+HAND+ATOMS.
Models: logistic regression (C in {0.01, 0.1, 1, 10}), random forest (min_samples_leaf in {1, 5, 20}),
histogram-based gradient boosting (max_leaf_nodes in {7, 15, 31}), each tuned by GridSearchCV with
5-fold stratified cross-validation (AUC) on train households and scored once on test households.
For each feature set the model with the best CV AUC is the one reported.

## H7

Mechanism: a heat pump adds load that follows the outdoor temperature and runs at night and in the
morning; an EV adds a long block of high load, typically in the evening or at night. Both change the
timing of use, which the atoms capture and the consumption level does not.

- H7a: test AUC(LEVEL+ATOMS) - AUC(LEVEL) > 0 for the heat pump.
- H7b: the same for the EV.

Paired bootstrap over test households (2000 resamples); interval above 0: supported; below 0:
refuted; otherwise inconclusive. Atoms against hand-crafted features (LEVEL+ATOMS vs LEVEL+HAND) are
compared without a directional prediction. Permutation importance of the best model per target.
