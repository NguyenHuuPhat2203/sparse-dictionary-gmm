# E5 — Analysis (H4)

200k train-household days (mining) and 100k test-household days (replication); 41 items in the atom
encoding (24 atoms + 17 context/level items), 8.7 items per transaction on average.
Files: `results/e5_result.json`, `e5_top_rules.json`.

## H4a — algorithms

Apriori (mlxtend, `low_memory=True`) and FP-Growth return the same 2,627 frequent itemsets
(min support 0.01, max length 3). FP-Growth took 5.1 s, Apriori 1.7 s. Identical output: supported;
"FP-Growth is faster": **refuted**. Mechanism: with 41 items and max length 3 there are at most
10,660 candidate 3-itemsets, and Apriori counts them with vectorised NumPy over a dense boolean
matrix; FP-Growth's cost is building and mining the FP-tree over 200k transactions in Python. The
textbook advantage of FP-Growth needs many items, long patterns or very low support.

## H4b — generalisation

80 of 81 context -> atom rules mined on train households (lift >= 1.2) keep lift >= 1.1 on test
households (98.8%); all 93 (atoms [+ context]) -> high-use rules replicate (top-20 mean lift 2.10 on
train, 2.10 on test). **Supported.**

## H4c — semantic validity of atoms

- Non-working day -> daytime atoms (peak 10:00-16:00, A07-A14): lifts 1.17-1.28, mean 1.25 >= 1.2.
- Winter -> 16:00-19:00 atoms (A15-A18): lifts 1.19-1.37, mean 1.26 >= 1.2; in summer the same
  atoms have lifts 0.71-0.80.
**Supported**: the learned atoms behave like the activities they are named after.

## Rules worth reading

| rule | support | confidence | lift (train / test) |
|---|---|---|---|
| NonWorkday & Winter -> A15 (16:30 event) | 0.017 | 0.22 | 1.51 / 1.52 |
| Winter -> A15 | 0.048 | 0.20 | 1.37 / 1.40 |
| Adversity & NonWorkday -> A14 (15:00 event) | 0.018 | 0.19 | 1.35 / 1.32 |
| A14 & Winter -> use=High | 0.023 | 0.55 | 2.44 / 2.40 |
| A00 (night block) & Winter -> use=High | 0.012 | 0.49 | 2.17 / 2.06 |
| A14 & Cold -> use=High | 0.027 | 0.52 | 2.27 / 2.28 |

Reading: a winter day on which the main event falls mid-afternoon (someone at home) or with a night
block (storage heating) is about 2.2-2.4 times more likely than average to be a high-use day for that
household. These are the days and households a demand-response programme would target.

## Atom vs time-block items (exploratory)

| family | encoding | rules | top-20 mean lift (train / test) | replication |
|---|---|---|---|---|
| context -> behaviour | atoms | 81 | 1.37 / 1.37 | 98.8% |
| context -> behaviour | 3-h blocks | 48 | 1.29 / 1.29 | 100% |
| behaviour -> use=High | atoms | 93 | 2.10 / 2.10 | 100% |
| behaviour -> use=High | 3-h blocks | 43 | 1.73 / 1.72 | 100% |

Atom items give more and stronger rules, but atom items are rarer (base rate 11% vs 33% for top-
tertile blocks) and lift grows as the consequent gets rarer, so this is not a like-for-like test.
Block rules have higher confidence (~0.45 vs ~0.20) for the same reason.
