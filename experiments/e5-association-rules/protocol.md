# E5 — Association rules over activity atoms and context (H4)

Status: CONFIRMATORY parts H4a-H4c; atom vs time-block comparison is EXPLORATORY. Locked before running.

## Transactions and items
# E5 - Association rules on sparse codes, and target days per segment (H6, CONFIRMATORY)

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
Transactions: household-days. Items: atom A_k when it explains >= 10% of the day's energy; day type
(workday / non-workday), season, daily mean temperature tertile (cold / mild / warm); the household's
equipment (heat pump, EV, PV, each yes / no); use level of the day relative to the household's median
day (high > 1.25, low < 0.8, normal otherwise). Comparison encoding without learning: a 3-hour block
is an item when its share of the day's energy is in the top tertile of train days.

## Mining
Mining: 200k days of train households, minimum support 0.01, at most 3 items, lift >= 1.2;
Apriori and FP-Growth on the same transactions (identical itemsets expected; run time reported).
Re-scoring: 100k days of test households.

FP-Growth and Apriori (mlxtend), min support 0.01, max length 3; rules with lift >= 1.2.
Families: context -> one behaviour item; (behaviour [+ context]) -> use=High.
Each rule is re-scored (support, confidence, lift) on the test transactions.
## H6

## Hypothesis H4
- H6a: Apriori and FP-Growth return the same frequent itemsets.
- H6b: at least 95% of the 'behaviour (+ context) -> high-use day' and 'context -> atom' rules
  mined on train days keep lift >= 1.1 on test days.

- H4a (algorithm sanity): Apriori and FP-Growth return identical frequent itemsets; FP-Growth is faster.
- H4b (generalisation): >= 90% of context -> atom rules replicate on test households (test lift >= 1.1).
- H4c (semantic validity of atoms, local clock): atoms peaking 10:00-16:00 are more common on
  non-working days (mean lift NonWorkday -> atom >= 1.2), and atoms peaking 16:00-19:00 are more
  common in winter (mean lift Winter -> atom >= 1.2; earlier dusk moves lighting into that window).
## Per segment (descriptive)

Each of H4a-H4c is supported or refuted by its stated threshold. Exploratory: rule counts, top-20
mean lift and replication rate for atom vs time-block encodings (lift depends on item base rates,
which differ between the encodings, so no directional prediction).
The 15 strongest 'behaviour -> high-use day' rules are counted again inside each segment of E4. A
segment's target rule is the one with the highest confidence on its train-household days among
rules matching at least 5% of those days; it is reported on the segment's test-household days
(base rate, share of days matched, confidence, lift, share of high-use days caught).
