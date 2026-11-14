# E1 — Analysis (descriptive)

Tables: `results/e1_tables.md`. Figures: `results/*.png`.

## Data quality

- Subset: 28 of 112 raw blocks, 1,400 households, 42,475,322 half-hour rows (Nov 2011 - Feb 2014).
- `"Null"` readings: 1,400 = exactly one per household, and every one sits on an off-grid timestamp
  (seconds != 0): 1,393 on 18 Dec 2012, 4 on 19 Dec 2012, 3 single ones in 2013. It is a
  metering back-end event, not consumption; both counts describe the same rows, which are dropped.
- No duplicate (household, timestamp) rows and no reading above 10 kWh per half-hour in the subset:
  the physical cap is a guard that never fired.
- Time: raw stamps are GMT at the end of each half-hour. After re-indexing by local time, the
  morning rise sits at 06:30-07:30 in every season (figure `mean_shape_season_daytype.png`); without
  it, summer mornings would appear one hour earlier and fake a seasonal "activity".

## Cleaning funnel (2013)

- 488,432 household-days with at least one reading; 99.4% are complete (missing histogram is
  dominated by 0 missing half-hours).
- 2,584 days with 1-4 missing half-hours were interpolated (3,193 half-hours, 0.014% of all
  half-hours); 481 days with more than 2 h missing were dropped; a peak of 290 days with exactly
  46 missing half-hours shows days where the meter sent only two readings.
- 1,956 near-zero days (< 0.1 kWh, vacant home or meter off) and 1 constant day dropped.
- 2,685 household-days on the two clock-change days dropped.
- 46 households with < 180 clean days and 1 ACORN-U household dropped.
- Final: 1,346 households, 481,087 household-days (357 days per household on average);
  train 942 / test 404 households with the same ACORN x tariff mix.

## Outliers (Tukey fences, 1.5 IQR of log daily kWh; added for the course rubric, descriptive)

- Within each household: 10,426 household-days (2.2%) fall below the household's lower fence and
  4,519 (0.9%) above its upper fence. High outlier days are 2.3x the household's median day and 53%
  of them are in winter (25% of all days are); low outlier days are 0.33x the median and fall slightly
  more often on non-working days (37% against 30%). They are heating days and days away from home,
  i.e. real behaviour: physical errors were already removed (negative, > 10 kWh/hh, constant, near zero).
- Across households: 8 households below 1.49 kWh/day and 6 above 47.3 kWh/day on average.
- Decision: keep them. The relative shape removes the daily level, the association rules use exactly
  these high-use days as an item, and household level features are log-transformed and standardised.

## What the clean data says

- Daily use is skewed: median 7.9 kWh, mean 10.4, 99th percentile 48 kWh, max 278 kWh.
  Household medians: Adversity 7.7 < Comfortable 8.5 < Affluent 9.7 kWh/day, with large overlap,
  so level alone will not separate ACORN groups well.
- Shape: night trough at 03:00-05:00, morning rise 06:30-08:00, evening peak 18:00-19:00 in winter
  and ~21:00 in summer (lighting follows dusk); non-working days have a broad daytime plateau.
- Weather: daily consumption falls with temperature down to ~15 C and flattens above (heating).
  Attribute selection kept apparentTemperatureMax (r = -0.90), dewPoint, daylight hours, humidity,
  cloud cover, visibility; temperatureMax/Min, apparentTemperatureMin (|r| > 0.9 with
  apparentTemperatureMax) and uvIndex (redundant with daylight) are redundant; wind speed and pressure
  are weakly related (|r| < 0.2).
