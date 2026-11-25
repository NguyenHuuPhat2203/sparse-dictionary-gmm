# E5 - Analysis

Transactions: 200,000 train-household days (mining) and 100,000 test-household days (re-scoring); 66 items, 9.5
items per day on average. Apriori and FP-Growth return the same 2,880 frequent itemsets (H6a supported); at this
scale Apriori is faster (2.4 s against 3.9 s, mlxtend). H6b supported: 98.2% of the 508 rules of the two families
keep lift >= 1.1 on test days (context -> atom 97.9% of 428, behaviour -> high-use day 100% of 80). With 3-hour
block items every rule replicates as well (114 and 36 rules), but the strongest high-use rules are weaker (mean
lift of the top 20: 1.80 against 2.03 with atoms).

A high-use day (more than 1.25 times the household's median day) is common in this sample: 35% of test days in
S0 and 33% in S1, because heat-pump homes have long winters of high use. The strongest rules:

- night atoms on winter days: A02 (00:30, broad night block) & winter -> high-use, confidence 0.83, lift 2.39
  (test lift 2.37); A03 (00:30) & winter 0.81;
- daytime import on PV homes: A27 (13:00, broad afternoon) & PV -> high-use 0.81, lift 2.34; A14 (08:00,
  daytime plateau) & PV 0.74. A PV home that imports through the day is having a dark day, which is also a cold
  day.
- context -> atom: PV & summer -> A02 (lift 2.9): with the midday import gone, the night block carries a larger
  share of the day; non-workday & no PV -> A27 (lift 2.0); EV & no PV -> A04 (01:00, lift 1.9).

Per segment (target rule chosen on train days, reported on test days):

| Segment | Target rule | Base rate | Days matched | Confidence | Lift | High-use days caught |
|---|---|---|---|---|---|---|
| S0 morning and evening peaks | A14 (08:00 plateau) & PV | 35% | 7.6% | 0.77 | 2.18 | 16% |
| S1 late-night load | A02 (night block) & no PV | 33% | 4.1% | 0.61 | 1.84 | 8% |

Both targets are precise but narrow; the S1 rule weakens from 0.70 on train days to 0.61 on test days.
