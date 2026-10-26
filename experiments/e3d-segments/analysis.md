# E3d — Analysis (descriptive)

BIC (mean over seeds) keeps falling slowly up to the grid edge: 49,091 (k=2), 47,782 (k=5),
47,417 (k=10); most of the gain is before k = 5. k = 10 was used as the rule says.
88% of households have max posterior >= 0.9. Figure: `results/segments_gmm_tied.png`;
numbers: `results/e3d_result.json`.

| segment | households | kWh/day | signature atoms (lift) | confident | Affl / Comf / Adv | ToU |
|---|---|---|---|---|---|---|
| S0 mainstream | 977 (73%) | 10.4 | A23 23:00 (1.17), A22 21:00 (1.13) | 90% | 41 / 29 / 30% | 22% |
| S1 early risers | 91 (7%) | 8.8 | A01 06:30 (5.7), A02 07:00 (2.1) | 89% | 33 / 25 / 42% | 19% |
| S2 home all day | 90 (7%) | 12.4 | A05 daytime plateau (2.6) | 63% | 30 / 39 / 31% | 14% |
| S3 commuter double peak | 51 (4%) | 8.0 | A03 07:30 (3.5), A19 19:00 (3.2) | 82% | 37 / 27 / 35% | 12% |
| S4 late afternoon | 30 (2%) | 10.3 | A16 17:00 (5.5), A15 16:30 (4.2) | 87% | 23 / 33 / 43% | 23% |
| S5 lunchtime | 30 (2%) | 8.1 | A11-A13 12:30-13:30 (3.8-4.4) | 90% | 30 / 30 / 40% | 20% |
| S6 late evening | 24 (2%) | 7.6 | A21 20:00 (5.1), A22 21:00 (2.6) | 88% | 50 / 29 / 21% | 21% |
| S7 night block | 22 (2%) | 20.9 | A00 00:30 (19.1) | 100% | 41 / 14 / 45% | **0%** |
| S8 17:30 peak | 17 (1%) | 8.5 | A17 17:30 (7.7) | 88% | 35 / 24 / 41% | 12% |
| S9 late morning | 14 (1%) | 9.0 | A09 11:30 (5.3), A10 12:00 (4.5) | 86% | 29 / 14 / 57% | 7% |

## Reading

- A tied-covariance GMM gives "one mainstream + small signature-habit segments": each small segment
  is defined by one or two atoms used several times more often than average, so every segment can
  be named in one phrase from the atom catalogue.
- S7 is the clearest: 20.9 kWh/day, load concentrated after midnight with a switch-on spike at
  23:30-00:30, and none of its 22 households is on the dynamic tariff (population: 20%).
  [INFERENCE] This is the signature of night-rate (Economy 7-type) storage heating, a tariff type
  LCL report A3 treats as non-standard and removes from its trial analysis.
- S2 (home all day, highest kWh after S7) has the lowest confident share (63%): a broad plateau is
  the least distinctive signature, so these households sit between S0 and S2.
- ACORN mixes differ only mildly between segments (Adversity 30-57%), in line with E4: behaviour
  segments are not socio-economic classes.
