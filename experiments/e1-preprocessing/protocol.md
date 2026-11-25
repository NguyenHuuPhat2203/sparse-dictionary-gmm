# E1 — Preprocessing and data quality (descriptive)

Amendment 2026-10-26, before any result was computed (user request: the dataset is too large):
only every 4th raw block is used, blocks 0, 4, ..., 108 (28 of 112, ~25% of households, 1.9 GB of
CSV instead of 7.9 GB). Blocks are sorted by ACORN letter, so the stride keeps all groups in
proportion. Everything below applies to this subset.

Type: descriptive (no hypothesis). Code: `sdgmm prepare` (src/sparse_dictionary_gmm/lcl.py) and
`code/run.py`.

## Steps (fixed before running)

1. Raw half-hourly blocks of the subset (all years): parse `energy(kWh/hh)` as text, strip spaces,
   `"Null"` -> missing; count off-grid timestamps (seconds != 0 or minute not 0/30, dropped),
   duplicate (LCLid, tstp) rows (dropped), readings < 0 or > 10 kWh per half-hour (> 20 kW average,
   above a domestic supply; set to missing).
2. Time: raw stamps are GMT at the end of each half-hour (UKDS user guide). Re-index every reading by
   the local Europe/London start of its half-hour; keep local year 2013. Drop the two clock-change
   days (31 Mar: 23 h, 27 Oct: 25 h).
3. Missing values: pivot to household-day x 48. Days with 1-4 missing half-hours (<= 2 h): linear
   interpolation inside the day; days with more: dropped. Whole days without readings are counted.
4. Noise: days with total < 0.1 kWh (vacant / meter off) and constant days (stuck meter) dropped.
5. Households: keep >= 180 clean days and ACORN group in {Affluent, Comfortable, Adversity}
   (ACORN-U and missing dropped). `block` (file id) is dropped as an attribute: blocks are sorted by
   ACORN letter, so it would leak the label.
6. Normalisation: each day -> level (daily kWh) and relative shape r = 48 x / sum(x) (mean 1).
7. Attribute selection (weather, Dark Sky daily): rank candidates by |r| with the mean daily kWh of
   train households; drop |r| < 0.2 (weak) and attributes with |r| > 0.9 to an already kept,
   more relevant one (redundant). Missing weather values: linear interpolation in time.
8. Split: households 70/30 train/test, stratified by ACORN group x tariff, seed 42.
# E1 - Preprocessing and description of the 2024 data (DESCRIPTIVE)

## Outputs
Cleaning (`sparse_dictionary_gmm.fluvius`): import kWh per 15 minutes, local wall-clock starts;
quarters summed into 48 local half-hours (a half-hour with a missing quarter is missing); the two
clock-change days dropped; quarters < 0 or > 7 kWh set missing; a day missing more than 2 h dropped,
shorter gaps linearly interpolated; days below 0.1 kWh and constant days dropped; households need at
least 180 clean days.

`results/e1_tables.md` (raw issues, cleaning funnel, sample composition, daily kWh by ACORN,
weather selection), figures `missing_per_day.png`, `daily_kwh_by_acorn.png`,
`mean_shape_season_daytype.png`, `weather_corr.png`, `kwh_vs_temperature.png`.
Reported: what each step removes; clean days per household; mean daily kWh and mean relative shape by
equipment sample, by season and day type; daily kWh against daily mean temperature for households with
and without a heat pump; share of days with a near-zero midday import for PV households.
No hypotheses.
