# E2 - Analysis

Pilot (train households only): the rule kept configurations with 3 to 6 non-zero coefficients per day; the
best kept R^2 was K = 48, alpha = 2 (0.706, 4.98 non-zeros) and no smaller K came within 0.01 (K = 32,
alpha = 2: 0.649), so K = 48, alpha = 2. Larger dictionaries keep gaining because many atoms are single
half-hour spikes: with 15-minute data summed to half-hours, short appliance events land in one slot.

Evaluation on 100,000 test-household days:

| Method | Test R^2 | Non-zeros per day | Median locality |
|---|---|---|---|
| Sparse dictionary (K = 48, alpha = 2) | 0.700 | 4.97 | 0.528 |
| PCA-5 (same number of coefficients) | 0.393 | 5 | 0.232 |
| VQ, k-means with 48 centroids | 0.460 | 1 | 0.391 |
| NMF, 48 components | 0.996 | 43.0 | 0.989 |
| PCA-48 (dense reference) | 1.000 | 48 | 0.253 |

H1a supported (0.700 > 0.393 and > 0.460). H1b supported: locality gap 0.528 - 0.253 = 0.276 >= 0.20.
NMF with 48 components on 48-dimensional shapes reconstructs almost exactly but uses 43 coefficients a day:
it is a change of basis, not a sparse description.

The atoms read as a clock of events (A03-A09 night and early morning, A11-A13 morning, A36-A47 evening) plus a
few broad atoms: A01 (night and evening, flat midday), A10 (morning and evening with an empty midday: the PV
signature, used 7.2 times as often by PV households), A14 (daytime plateau), A27 (afternoon). Night atoms
A03-A07 are used 1.5 to 2.9 times as often by heat-pump households and 1.3 to 2.5 times by EV households;
early-morning atoms A08-A13 are used 2.5 to 3.3 times as often by PV households, whose midday import is gone.
Dictionary learning took 124 s on 200,000 days, coding all 857,022 days 31 s (single-threaded BLAS, 4 jobs).
