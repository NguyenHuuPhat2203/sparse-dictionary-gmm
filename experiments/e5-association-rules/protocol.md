# E5 — Association rules over activity atoms and context (H4)

Status: CONFIRMATORY parts H4a-H4c; atom vs time-block comparison is EXPLORATORY. Locked before running.

## Transactions and items

One transaction per household-day: 200k random days of train households (mining), 100k random days
of test households (replication), seed 42.
- Behaviour items (atom encoding): atom k is an item of a day if it explains >= 10% of the day's
  energy (c_k sum(D_k) / 48 >= 0.10).
- Behaviour items (time-block encoding, non-learned comparison): 8 blocks of 3 hours; block b is an
  item if its share of the day's energy is in the top tertile of train days for that block.
- Context items: day type (Workday / NonWorkday = weekend or bank holiday), season, temperature
  tertile of the daily mean (Cold / Mild / Warm), ACORN group, tariff.
- Level item: use = High / Normal / Low when the day's kWh is > 1.25x / within / < 0.8x the
  household's own median day.

## Mining

FP-Growth and Apriori (mlxtend), min support 0.01, max length 3; rules with lift >= 1.2.
Families: context -> one behaviour item; (behaviour [+ context]) -> use=High.
Each rule is re-scored (support, confidence, lift) on the test transactions.

## Hypothesis H4

- H4a (algorithm sanity): Apriori and FP-Growth return identical frequent itemsets; FP-Growth is faster.
- H4b (generalisation): >= 90% of context -> atom rules replicate on test households (test lift >= 1.1).
- H4c (semantic validity of atoms, local clock): atoms peaking 10:00-16:00 are more common on
  non-working days (mean lift NonWorkday -> atom >= 1.2), and atoms peaking 16:00-19:00 are more
  common in winter (mean lift Winter -> atom >= 1.2; earlier dusk moves lighting into that window).

Each of H4a-H4c is supported or refuted by its stated threshold. Exploratory: rule counts, top-20
mean lift and replication rate for atom vs time-block encodings (lift depends on item base rates,
which differ between the encodings, so no directional prediction).
