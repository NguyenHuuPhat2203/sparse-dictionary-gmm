# E5b - Association rules per household segment (descriptive)

Status: DESCRIPTIVE, no hypothesis. Written before any rule was counted per segment.

## Why

With household segmentation as the main problem, the association rules of E5 become a tool on top
of it: for each segment, which mined "behaviour -> high-use day" rule describes its high-use days,
and so which days a demand-response programme could target. The demo does the same for one
household.

## Design

- Segments: the tied GMM of E3d (k chosen by mean BIC over 5 seeds on the 942 train households,
  k = 10), applied to all households; S0..S9 ordered by size, as in the report.
- Rules: the 15 strongest "behaviour -> high-use day" rules of E5 (atom encoding, mined on 200,000
  train-household days, `e5_top_rules.json`), not mined again. Items as in E5: an atom is active
  when it explains >= 10% of the day's energy; day type, season, temperature tercile; use=High when
  the day's kWh exceeds 1.25 x the household's median day of 2013.
- Per segment, the target rule is the rule with the highest confidence on the segment's
  train-household days, among the rules that match at least 5% of those days.
- Reported on the segment's test-household days (not used to fit the segments or to mine the
  rules): base rate of high-use days, share of days the target rule matches, its confidence, its lift
  over the segment's base rate, and the share of the segment's high-use days that fall on matching
  days.

Outputs: `results/e5b_segments.csv`, `e5b_rules_by_segment.csv`, `e5b_result.json`.

Amendment (2026-11-25): the segments are now the tied GMM with k = 3 selected by GridSearchCV in E3g
(see E3d); the k = 10 run is in git history.
