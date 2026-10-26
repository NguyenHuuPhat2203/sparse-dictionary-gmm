import collections

import numpy as np
import pandas as pd

from sparse_dictionary_gmm import lcl


def _block(tmp_path, readings: dict[pd.Timestamp, str]) -> str:
    path = tmp_path / "block.csv"
    pd.DataFrame({"LCLid": "MAC1", "tstp": [f"{t:%Y-%m-%d %H:%M:%S}.0000000" for t in readings],
                  "energy(kWh/hh)": list(readings.values())}).to_csv(path, index=False)
    return str(path)


def _day(local_day: str, values) -> dict[pd.Timestamp, str]:
    """Readings of one local day (46/48/50 half-hours), stamped like the raw data: GMT, end of each half-hour."""
    starts = pd.date_range(local_day, pd.Timestamp(local_day) + pd.Timedelta(days=1), freq="30min",
                           tz="Europe/London", inclusive="left")
    ends = (starts + pd.Timedelta(minutes=30)).tz_convert("UTC").tz_localize(None)
    return {t: f"{v} " for t, v in zip(ends, values)}


def test_slots_follow_local_clock_and_gaps_are_handled(tmp_path, monkeypatch):
    summer = np.arange(1, 49) / 10  # value encodes the local slot
    winter = 0.5 + 0.01 * np.arange(48)  # linear, so interpolating slot 10 restores it exactly
    winter_raw = [*winter[:10], "Null", *winter[11:]]  # one missing half-hour: interpolated
    gappy = _day("2013-02-05", np.ones(48))
    for t in list(gappy)[:10]:  # 5 hours missing: dropped
        del gappy[t]
    readings = {**_day("2013-01-02", winter_raw), **_day("2013-07-02", summer), **gappy,
                **_day("2013-03-31", np.ones(46))}  # clock-change day (23 h): dropped
    monkeypatch.setattr(lcl, "fetch", lambda path: _block(tmp_path, readings))
    counts = collections.defaultdict(int, missing_hist=[0] * 49)

    _, days, x = lcl._clean_block(0, counts)

    by_day = dict(zip(days.tolist(), x))
    assert sorted(by_day) == [1, 182]  # 2 Jan and 2 Jul 2013
    np.testing.assert_allclose(by_day[182], summer)  # BST day lines up with the local clock
    np.testing.assert_allclose(by_day[1], winter)
    assert counts["raw_null"] == 1 and counts["days_interpolated"] == 1
    assert counts["days_dropped_missing"] == 1 and counts["days_dropped_clock_change"] == 1
