### Raw data issues

| raw (2011-2014, 28 of 112 blocks) | count | share of rows |
|---|---|---|
| households | 1,400 | nan |
| half-hour rows | 42,475,322 | 1.000000 |
| 'Null' readings | 1,400 | 0.000033 |
| off-grid timestamps | 1,400 | 0.000033 |
| duplicate (LCLid, tstp) | 0 | 0.000000 |
| readings > 10.0 kWh/hh | 0 | 0.000000 |

### Cleaning funnel (2013)

| 2013 cleaning | count |
|---|---|
| days dropped: clock change (23 h / 25 h local days) | 2,685 |
| household-days with >=1 reading | 488,432 |
| whole days without any reading (inside a household's span) | 355 |
| days with 1-4 missing half-hours (interpolated) | 2,584 |
| half-hours interpolated | 3,193 |
| days dropped: >4 missing half-hours | 481 |
| days dropped: total < 0.1 kWh | 1,956 |
| days dropped: constant (stuck meter) | 1 |
| households with 2013 data | 1,393 |
| households dropped: < 180 clean days | 46 |
| households dropped: ACORN-U / missing | 1 |
| days dropped with those households | 4,907 |
| final households | 1,346 |
| final household-days | 481,087 |

### Households after cleaning (split x tariff)

| ACORN group | test Std | test ToU | train Std | train ToU | All |
|---|---|---|---|---|---|
| Adversity | 110 | 19 | 257 | 46 | 432 |
| Affluent | 122 | 36 | 284 | 83 | 525 |
| Comfortable | 91 | 26 | 212 | 60 | 389 |
| All | 323 | 81 | 753 | 189 | 1,346 |

### Mean daily kWh per household

| ACORN group | households | days_mean | kwh_mean | kwh_median | kwh_p5 | kwh_p95 |
|---|---|---|---|---|---|---|
| Adversity | 432 | 357.49 | 8.68 | 7.72 | 2.83 | 18.37 |
| Affluent | 525 | 356.88 | 11.88 | 9.68 | 2.97 | 28.91 |
| Comfortable | 389 | 358.07 | 10.28 | 8.53 | 3.09 | 22.25 |

### Daily kWh over all clean household-days

|  | daily kWh |
|---|---|
| count | 481087.000 |
| mean | 10.396 |
| std | 9.735 |
| min | 0.100 |
| 1% | 0.909 |
| 5% | 2.088 |
| 50% | 7.909 |
| 95% | 26.849 |
| 99% | 48.387 |
| max | 278.137 |

### Outliers (kept, see analysis.md)

| Tukey fences, 1.5 IQR of log daily kWh | count | share |
|---|---|---|
| household-days below their household's lower fence | 10,426 | 0.0217 |
| household-days above their household's upper fence | 4,519 | 0.0094 |
| households below the lower fence (1.49 kWh/day) | 8 | 0.0059 |
| households above the upper fence (47.3 kWh/day) | 6 | 0.0045 |

### Weather attribute selection (train households, 365 days)

| weather attribute | r with mean daily kWh | decision |
|---|---|---|
| apparentTemperatureMax | -0.903 | kept |
| temperatureMax | -0.896 | dropped: redundant with apparentTemperatureMax (|r| = 0.99) |
| apparentTemperatureMin | -0.877 | dropped: redundant with apparentTemperatureMax (|r| = 0.93) |
| temperatureMin | -0.858 | dropped: redundant with apparentTemperatureMax (|r| = 0.91) |
| dewPoint | -0.801 | kept |
| daylight_h | -0.771 | kept |
| uvIndex | -0.718 | dropped: redundant with daylight_h (|r| = 0.93) |
| humidity | 0.367 | kept |
| cloudCover | 0.351 | kept |
| visibility | -0.348 | kept |
| windSpeed | 0.177 | dropped: weak relevance (|r| < 0.2) |
| pressure | -0.151 | dropped: weak relevance (|r| < 0.2) |
