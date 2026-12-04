# Experiments on the Fluvius 2024 data

One question: can Flemish households be segmented by how they use electricity, reliably enough for a
distribution system operator to design programmes per segment? Each experiment has a `protocol.md`
written and committed before it was run, a `run.py` that only configures the experiment and calls the
package in `src/`, and `results/` with its tables; its figures go to `latex/figures/`.

| Exp. | Question | Hypotheses |
|---|---|---|
| E1 | What do the cleaned data look like? | descriptive |
| E2 | Do sparse activity atoms describe a day better than PCA / VQ / NMF? | H1 |
| E3 | Which clustering of households is stable between odd and even weeks? | H2, H3, H4 |
| E4 | Which GMM does GridSearchCV select, and what are its segments? | H5 |
| E5 | Which association rules describe the days of each segment? | H6 |
| E6 | Do the segments and the atoms reveal heat pumps and electric vehicles? | H7 |
| E7 | What does each clustering cost in time and memory? | descriptive |

Common setting: 2024, local half-hours (quarters summed), households split 70/30 stratified by the
eight equipment samples (seed 42); every model is fitted on train households only and evaluated on
test households. Atom fingerprint: square root of the mean energy share of each atom over the
household's days (d = number of atoms); curve fingerprint: mean relative daily shape (d = 48); both
standardised with train-household statistics. Retest: the fitted model assigns each test household
twice, from the days of odd and of even ISO weeks; ARI between the two assignments. Experiments run
under a cap of 30% CPU and 2 GB RAM.
