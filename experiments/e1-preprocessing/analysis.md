# E1 - Analysis

The Fluvius sample is clean: 84,326,400 quarter-hour rows for 2,400 meters, no missing or off-grid values,
9,600 duplicated rows (the repeated hour of 27 October, a clock-change day that is dropped anyway) and one
implausible quarter (> 7 kWh). After summing quarters into local half-hours: 4,800 clock-change household-days
dropped, one day interpolated, 15,054 days below 0.1 kWh dropped (vacant homes, or PV homes whose import is
near zero), one constant day. Ten meters have fewer than 180 clean days and are dropped: 2,390 households
(1,673 train, 717 test, the eight samples stay balanced), 857,022 household-days, median 364 days per
household.

Mean daily import is 15.1 kWh (median household 12.8). Equipment changes the level strongly: households with
a heat pump import 20.7 kWh/day against 9.5 without, EV 18.2 against 11.9, PV 13.1 against 17.1 (PV covers
part of the daytime use). The heat-pump households' import climbs from about 11 kWh/day above 18 degC to
48 kWh/day near -3 degC; the others go from 7.5 to 13. The shapes differ too: heat pumps add night and early
morning load and flatten the evening peak; EV households have a late-evening and night block; PV households
import almost nothing at midday (41% of their days have a midday half-hour mean below 0.02 kWh, 1.5% for the
others), so their import curve has a deep midday trough. Seasons and day types move the curves as expected
(darker winter evenings, later mornings on non-workdays).

Consequence for the analysis: the import curve mixes behaviour with equipment. A segmentation of import
shapes will partly separate equipment; E6 checks how much.
