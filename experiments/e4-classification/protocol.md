# E4 — Classifying the ACORN group from behaviour (H3)

Status: CONFIRMATORY. Locked before running.

## Task

Household-level 3-class target `acorn_group` (Affluent / Comfortable / Adversity); chance balanced
accuracy 1/3. ACORN is an area-level (postcode) socio-economic label, so it is a noisy target for
one household; the question is whether timing behaviour carries information beyond consumption level.

## Feature sets (household level, 2013)

- LEVEL: mean and std of log daily kWh, mean log daily peak half-hour (no timing information).
- LEVEL+RAW: + mean relative shape (48).
- LEVEL+SPARSE: + sqrt mean energy share per atom (K).
- LEVEL+SEG_GMM: + GMM-SPARSE posterior probabilities at k* (from E3).
- LEVEL+SEG_KM: + one-hot k-means-SPARSE labels at k* (from E3).
- LEVEL+RAW+SPARSE.

## Models and protocol

Multinomial logistic regression (standardised, C in {0.01, 0.1, 1, 10}), random forest (500 trees,
min_samples_leaf in {1, 5, 20}), histogram gradient boosting (learning rate 0.05, max_leaf_nodes in
{7, 15, 31}); all class-balanced. Hyper-parameters by 5-fold stratified CV (balanced accuracy) on
train households; one final score on test households: balanced accuracy (primary), macro-F1, accuracy.

## Hypothesis H3

Mechanism: socio-economic group shapes occupancy and appliance stock (daytime presence, cooking and
heating habits, storage heaters), which show up as which activities a home runs and when, beyond how
much energy it uses.

- H3a: LEVEL+SPARSE > LEVEL.
- H3b (non-inferiority, compression): LEVEL+SPARSE - LEVEL+RAW > -0.02.
- H3c: LEVEL+SEG_GMM > LEVEL+SEG_KM (soft posteriors keep information hard labels lose).

Decision: paired bootstrap over test households (2000 resamples) of the balanced-accuracy
difference, per model family. A sub-hypothesis is supported if its 95% CI lies entirely on the
predicted side (for H3b: lower bound > -0.02) for at least 2 of the 3 model families; refuted if the
CI lies entirely on the other side for at least 2 families; otherwise inconclusive.

Exploratory (no hypothesis): the same pipeline predicting the tariff group (Std vs ToU), and
logistic-regression weights of the atoms per ACORN group.
