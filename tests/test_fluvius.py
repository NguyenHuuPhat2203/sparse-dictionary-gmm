import numpy as np
import pandas as pd

from sparse_dictionary_gmm import fluvius


def _day(local_day: str, values) -> pd.DataFrame:
    """Raw rows of one local day as in the Fluvius files: local quarter starts with a misleading 'Z'."""
    starts = pd.date_range(local_day, pd.Timestamp(local_day) + pd.Timedelta(days=1), freq="15min",
                           tz="Europe/Brussels", inclusive="left").tz_localize(None)
    return pd.DataFrame({"meter": 7, "start": [f"{t:%Y-%m-%dT%H:%M}:00.000Z" for t in starts],
                         "kwh": [str(v) for v in values]})


def test_quarters_sum_to_local_half_hours_and_gaps_are_handled():
    summer = np.repeat(np.arange(1, 49) / 20, 2)  # both quarters of local half-hour s carry (s + 1) / 20
    winter = np.repeat(0.5 + 0.01 * np.arange(48), 2)
    winter_raw = [*winter[:20], "", *winter[21:]]  # one missing quarter: half-hour 10 interpolated
    gappy = _day("2024-02-05", np.ones(96)).iloc[20:]  # 5 hours missing: dropped
    rows = pd.concat([_day("2024-01-02", winter_raw), _day("2024-07-02", summer), gappy,
                      _day("2024-03-31", np.ones(92))])  # clock-change day (23 h): dropped
    counts = fluvius.new_counts()

    _, days, x = fluvius.clean_frame(rows, counts)

    by_day = dict(zip(days.tolist(), x))
    assert sorted(by_day) == [1, 183]  # 2 Jan and 2 Jul 2024 (leap year)
    np.testing.assert_allclose(by_day[183], np.arange(1, 49) / 10, rtol=1e-6)  # summer time lines up locally
    np.testing.assert_allclose(by_day[1], winter.reshape(48, 2).sum(axis=1), rtol=1e-6)
    assert counts["raw_null"] == 1 and counts["days_interpolated"] == 1
    assert counts["days_dropped_missing"] == 1 and counts["days_dropped_clock_change"] == 1
