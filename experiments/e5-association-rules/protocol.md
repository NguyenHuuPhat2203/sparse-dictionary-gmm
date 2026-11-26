# E5 - Association rules on sparse codes, and target days per segment (H6, CONFIRMATORY)

Transactions: household-days. Items: atom A_k when it explains >= 10% of the day's energy; day type
(workday / non-workday), season, daily mean temperature tertile (cold / mild / warm); the household's
equipment (heat pump, EV, PV, each yes / no); use level of the day relative to the household's median
day (high > 1.25, low < 0.8, normal otherwise). Comparison encoding without learning: a 3-hour block
is an item when its share of the day's energy is in the top tertile of train days.

Mining: 200k days of train households, minimum support 0.01, at most 3 items, lift >= 1.2;
Apriori and FP-Growth on the same transactions (identical itemsets expected; run time reported).
Re-scoring: 100k days of test households.

## H6

- H6a: Apriori and FP-Growth return the same frequent itemsets.
- H6b: at least 95% of the 'behaviour (+ context) -> high-use day' and 'context -> atom' rules
  mined on train days keep lift >= 1.1 on test days.

## Per segment (descriptive)

The 15 strongest 'behaviour -> high-use day' rules are counted again inside each segment of E4. A
segment's target rule is the one with the highest confidence on its train-household days among
rules matching at least 5% of those days; it is reported on the segment's test-household days
(base rate, share of days matched, confidence, lift, share of high-use days caught).
