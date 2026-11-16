# E5b - Analysis (descriptive)

DESCRIPTIVE (protocol commit b528691). Run time 50 s. Files: `results/e5b_segments.csv`,
`e5b_rules_by_segment.csv` (every rule x segment x part), `e5b_result.json`.

Sanity check: the tied GMM reproduces E3d's segments exactly (977, 91, 90, 51, 30, 30, 24, 22, 17, 14
households).

## Target rule per segment (chosen on train-household days, reported on test-household days, 2013)

| Segment | Households (train / test) | High-use base rate | Target rule | Days matched | Confidence | Lift | High-use days caught |
|---|---|---|---|---|---|---|---|
| S0 main | 680 / 297 | 0.226 | A14 (15:00) & cold | 5.5% | 0.516 | 2.28 | 12.6% |
| S1 early risers | 61 / 30 | 0.224 | A15 (16:30) & cold | 5.2% | 0.482 | 2.15 | 11.2% |
| S2 home all day | 59 / 31 | 0.167 | none | | | | |
| S3 two commuting peaks | 40 / 11 | 0.170 | A15 (16:30) & cold | 4.6% | 0.539 | 3.18 | 14.7% |
| S4 late afternoon | 22 / 8 | 0.273 | A14 (15:00) & winter | 6.3% | 0.633 | 2.32 | 14.6% |
| S5 midday | 21 / 9 | 0.199 | A15 (16:30) & cold | 4.8% | 0.237 | 1.19 | 5.7% |
| S6 late evening | 21 / 3 | 0.274 | none | | | | |
| S7 night block | 16 / 6 | 0.365 | A00 (night) & winter | 23.8% | 0.867 | 2.38 | 56.6% |
| S8 17:30 peak | 13 / 4 | 0.176 | none | | | | |
| S9 late morning | 9 / 5 | 0.086 | A07 (10:00) & cold | 1.2% | 0.200 | 2.32 | 2.7% |

"none": no rule of the 15 matches at least 5% of the segment's train days.

## Reading

- The night block (S7) is the clearest target. Its winter days with the night atom are high-use days
  87% of the time (85% on train households) and hold 57% of the segment's high-use days, and the
  segment has the highest base rate (37%). [INFERENCE] These are probably night storage heaters, so the
  households may already use off-peak electricity (see the report's practical constraints).
- In the main group and the afternoon segments (S0, S1, S3, S4), cold or winter days with an afternoon
  event (15:00 to 16:30) are high-use days with confidence 0.48 to 0.63 (lift 2.2 to 3.2). These days
  are only about 5% of days and hold 11% to 15% of the high-use days: a precise but narrow target.
- No mined rule covers S2 (home all day), S6 (late evening) or S8 (17:30 peak). The 15 rules were
  mined over all train households, where S0 holds 73% of the days, so the activities that define the
  small segments do not reach the top rules. The target rules of S5 and S9 weaken sharply on their few
  test households (9 and 5): confidence falls from 0.47 and 0.49 on train days to 0.24 and 0.20, and
  S9's rule matches only 1.2% of test days (5.8% of train days).
- Rules therefore describe the high-use days of the main group and of the night block. Mining inside
  each small segment would be needed for the others; it was not done.
