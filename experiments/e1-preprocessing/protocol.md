# E1 - Preprocessing and description of the 2024 data (DESCRIPTIVE)

Cleaning (`sparse_dictionary_gmm.fluvius`): import kWh per 15 minutes, local wall-clock starts;
quarters summed into 48 local half-hours (a half-hour with a missing quarter is missing); the two
clock-change days dropped; quarters < 0 or > 7 kWh set missing; a day missing more than 2 h dropped,
shorter gaps linearly interpolated; days below 0.1 kWh and constant days dropped; households need at
least 180 clean days.

Reported: what each step removes; clean days per household; mean daily kWh and mean relative shape by
equipment sample, by season and day type; daily kWh against daily mean temperature for households with
and without a heat pump; share of days with a near-zero midday import for PV households.
No hypotheses.
