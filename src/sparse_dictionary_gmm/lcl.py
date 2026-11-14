"""Low Carbon London smart-meter data: download, clean and cache the 2013 study window.

Source: UK Power Networks "SmartMeter Energy Consumption Data in London Households",
Kaggle mirror `jeanmidev/smart-meters-in-london` (half-hourly kWh, 5,566 households,
Nov 2011 - Feb 2014, ACORN group and tariff per household, Dark Sky daily weather).
Raw timestamps are GMT at the end of each half-hour (UKDS user guide; clock-change days have 48
readings). Slots are re-indexed by the local (Europe/London) start of each half-hour so behaviour
lines up with the clock people live by; the two clock-change days (23 h / 25 h) are dropped.
"""
from __future__ import annotations

import json
import logging

import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sparse_dictionary_gmm.settings import PROCESSED_DIR

log = logging.getLogger(__name__)

DATASET = "jeanmidev/smart-meters-in-london"
# Subset: every 4th of the 112 raw blocks (~25% of households, ~2 GB of CSV instead of 7.9 GB).
# Blocks are sorted by ACORN letter, so a stride keeps every socio-economic group in proportion.
BLOCKS = range(0, 112, 4)
SLOTS = 48
SPLIT_YEAR = 2013  # main study year; households are split train/test once, on this year
MAX_KWH_HH = 10.0  # 20 kW for a whole half-hour exceeds a domestic supply: meter error
MAX_GAP_SLOTS = 4  # a day missing more than 2 h is dropped; shorter gaps are interpolated
MIN_DAY_KWH = 0.1  # below this the home is vacant or the meter is off; the shape is undefined
MIN_DAYS = 180  # a household needs half of the study year
GROUPS = ("Affluent", "Comfortable", "Adversity")  # ACORN-U / missing ACORN are dropped
WEATHER = ["temperatureMax", "temperatureMin", "apparentTemperatureMax", "apparentTemperatureMin",
           "dewPoint", "humidity", "cloudCover", "windSpeed", "pressure", "visibility", "uvIndex"]
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def window(year: int) -> tuple[pd.Timestamp, pd.Timestamp, tuple[pd.Timestamp, ...]]:
    """Local-time window [start, end) of a calendar year and its clock-change days (23 h / 25 h)."""
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    midnights = pd.date_range(start, end, tz="Europe/London")
    offsets = np.array([m.utcoffset() for m in midnights])
    return start, end, tuple(midnights[:-1][offsets[1:] != offsets[:-1]].tz_localize(None))


def prefix(year: int = SPLIT_YEAR) -> str:
    return f"lcl{year}"


def fetch(path: str) -> str:
    """Download one file of the Kaggle dataset (cached under KAGGLEHUB_CACHE)."""
    return kagglehub.dataset_download(DATASET, path=path)


def new_counts() -> dict:
    """Zeroed counters of what each cleaning step removes (filled by clean_frame)."""
    counts = {k: 0 for k in (
        "raw_rows", "raw_null", "raw_off_grid", "raw_duplicates", "raw_implausible", "raw_households",
        "days_dropped_clock_change", "window_household_days", "days_absent", "days_interpolated",
        "slots_interpolated", "days_dropped_missing", "days_dropped_near_zero", "days_dropped_constant")}
    counts["missing_hist"] = [0] * (SLOTS + 1)  # household-days by number of missing half-hours
    return counts


def clean_frame(df: pd.DataFrame, counts: dict, year: int = SPLIT_YEAR) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Raw rows (columns LCLid, tstp, energy(kWh/hh), read as strings) -> cleaned household-day matrix
    inside the local-time window of `year`: household ids, day-of-year index, kWh (n, 48)."""
    start, end, clock_changes = window(year)
    energy = df["energy(kWh/hh)"].str.strip()
    t = pd.to_datetime(df["tstp"].str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
    kwh = pd.to_numeric(energy, errors="coerce")
    off_grid = (t.dt.second != 0) | (t.dt.minute % 30 != 0)
    dup = df.duplicated(["LCLid", "tstp"])
    implausible = (kwh < 0) | (kwh > MAX_KWH_HH)
    counts["raw_rows"] += len(df)
    counts["raw_null"] += int((energy == "Null").sum())
    counts["raw_off_grid"] += int(off_grid.sum())
    counts["raw_duplicates"] += int(dup.sum())
    counts["raw_implausible"] += int(implausible.sum())
    counts["raw_households"] += df["LCLid"].nunique()

    local = (t - pd.Timedelta(minutes=30)).dt.tz_localize("UTC").dt.tz_convert("Europe/London").dt.tz_localize(None)
    keep = ~off_grid & ~dup & (local >= start) & (local < end)
    clock = keep & local.dt.normalize().isin(clock_changes)
    counts["days_dropped_clock_change"] += pd.MultiIndex.from_arrays([df["LCLid"][clock], local.dt.normalize()[clock]]).nunique()
    keep &= ~clock
    ids, t, kwh = df["LCLid"][keep], local[keep], kwh[keep].mask(implausible[keep])
    day = (t - start).dt.days.to_numpy()
    slot = (t.dt.hour * 2 + t.dt.minute // 30).to_numpy()
    key = pd.MultiIndex.from_arrays([ids.to_numpy(), day])
    rows, uniq = pd.factorize(key)
    x = np.full((len(uniq), SLOTS), np.nan, dtype=np.float32)
    x[rows, slot] = kwh.to_numpy(dtype=np.float32)
    hh = uniq.get_level_values(0).to_numpy()
    days = uniq.get_level_values(1).to_numpy()
    counts["window_household_days"] += len(x)

    missing = np.isnan(x).sum(axis=1)
    counts["missing_hist"] = (np.asarray(counts["missing_hist"]) + np.bincount(missing, minlength=SLOTS + 1)).tolist()
    span = pd.Series(days).groupby(hh).agg(["min", "max", "size"])  # whole days without any reading
    dropped_in_span = sum((span["min"] <= c) & (span["max"] >= c) for c in ((d - start).days for d in clock_changes))
    counts["days_absent"] += int((span["max"] - span["min"] + 1 - span["size"] - dropped_in_span).sum())
    counts["days_interpolated"] += int(((missing > 0) & (missing <= MAX_GAP_SLOTS)).sum())
    counts["slots_interpolated"] += int(missing[missing <= MAX_GAP_SLOTS].sum())
    counts["days_dropped_missing"] += int((missing > MAX_GAP_SLOTS).sum())
    ok = missing <= MAX_GAP_SLOTS
    x, hh, days = x[ok], hh[ok], days[ok]
    x = pd.DataFrame(x).interpolate(axis=1, limit_direction="both").to_numpy(np.float32)

    total = x.sum(axis=1)
    stuck = (x.std(axis=1) == 0) & (total >= MIN_DAY_KWH)
    counts["days_dropped_near_zero"] += int((total < MIN_DAY_KWH).sum())
    counts["days_dropped_constant"] += int(stuck.sum())
    ok = (total >= MIN_DAY_KWH) & ~stuck
    return list(hh[ok]), days[ok].astype(np.int16), x[ok]


def _calendar(year: int = SPLIT_YEAR) -> pd.DataFrame:
    """One row per study day: calendar flags and raw weather candidates (selection happens in E1)."""
    start, end, _ = window(year)
    dates = pd.date_range(start, end, inclusive="left")
    cal = pd.DataFrame({"date": dates, "dow": dates.dayofweek})
    holidays = pd.to_datetime(pd.read_csv(fetch("uk_bank_holidays.csv"))["Bank holidays"])
    cal["holiday"] = cal["date"].isin(holidays)
    cal["workday"] = (cal["dow"] < 5) & ~cal["holiday"]
    cal["season"] = cal["date"].dt.month.map(SEASONS)
    w = pd.read_csv(fetch("weather_daily_darksky.csv"))
    w["date"] = pd.to_datetime(w["time"]).dt.normalize()
    w["daylight_h"] = (pd.to_datetime(w["sunsetTime"]) - pd.to_datetime(w["sunriseTime"])).dt.total_seconds() / 3600
    w = w.drop_duplicates("date")[["date", "daylight_h", *WEATHER]]
    cal = cal.merge(w, on="date", how="left")
    # Missing weather days/values: linear interpolation in time (weather is smooth day to day).
    cal["weather_missing"] = cal[WEATHER].isna().any(axis=1)
    cal[["daylight_h", *WEATHER]] = cal[["daylight_h", *WEATHER]].interpolate(limit_direction="both")
    return cal


def prepare(seed: int = 42, year: int = SPLIT_YEAR) -> dict:
    """Clean every raw block for one local calendar year and write data/processed.

    The main year is split 70/30 by household (stratified by ACORN group x tariff); another year
    keeps the households of the main year's sample with their split (replication data).
    """
    counts = new_counts()
    ids, days, xs = [], [], []
    for b in BLOCKS:
        hh, d, x = clean_frame(pd.read_csv(fetch(f"halfhourly_dataset/halfhourly_dataset/block_{b}.csv"), dtype=str),
                               counts, year)
        ids += hh
        days.append(d)
        xs.append(x)
        log.info("block %d: %d clean days", b, len(x))
    ids = np.asarray(ids)
    days, x = np.concatenate(days), np.concatenate(xs)

    info = pd.read_csv(fetch("informations_households.csv"))
    info = info.rename(columns={"stdorToU": "tariff", "Acorn": "acorn", "Acorn_grouped": "acorn_group", "file": "block"})
    n_days = pd.Series(ids).value_counts()
    info["n_days"] = info["LCLid"].map(n_days).fillna(0).astype(int)
    counts["households_with_window_data"] = int((info["n_days"] > 0).sum())
    counts["households_dropped_few_days"] = int(((info["n_days"] > 0) & (info["n_days"] < MIN_DAYS)).sum())
    keep = (info["n_days"] >= MIN_DAYS) & info["acorn_group"].isin(GROUPS)
    counts["households_dropped_unknown_acorn"] = int(((info["n_days"] >= MIN_DAYS) & ~info["acorn_group"].isin(GROUPS)).sum())
    info = info[keep].reset_index(drop=True)
    if year == SPLIT_YEAR:
        strata = info["acorn_group"] + "_" + info["tariff"]
        train, _ = train_test_split(info.index, test_size=0.3, stratify=strata, random_state=seed)
        info["split"] = np.where(info.index.isin(train), "train", "test")
    else:
        split = pd.read_csv(PROCESSED_DIR / f"{prefix()}_households.csv").set_index("LCLid")["split"]
        info = info[info["LCLid"].isin(split.index)].reset_index(drop=True)
        info["split"] = info["LCLid"].map(split)

    index = pd.Series(info.index, index=info["LCLid"])
    rows = np.isin(ids, info["LCLid"])
    counts["days_dropped_household_filter"] = int((~rows).sum())
    hh_idx = index[ids[rows]].to_numpy(np.int32)
    order = np.lexsort((days[rows], hh_idx))
    counts["final_households"] = len(info)
    counts["final_days"] = int(rows.sum())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / f"{prefix(year)}_days.npz", kwh=x[rows][order], household=hh_idx[order], day=days[rows][order])
    info.to_csv(PROCESSED_DIR / f"{prefix(year)}_households.csv", index=False)
    _calendar(year).to_csv(PROCESSED_DIR / f"{prefix(year)}_calendar.csv", index=False)
    (PROCESSED_DIR / f"{prefix(year)}_quality.json").write_text(json.dumps(counts, indent=2))
    return counts


def load(year: int = SPLIT_YEAR) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """kwh (n_days, 48), household row index, day-of-year index, households table, calendar."""
    z = np.load(PROCESSED_DIR / f"{prefix(year)}_days.npz")
    info = pd.read_csv(PROCESSED_DIR / f"{prefix(year)}_households.csv")
    cal = pd.read_csv(PROCESSED_DIR / f"{prefix(year)}_calendar.csv", parse_dates=["date"])
    return z["kwh"], z["household"], z["day"], info, cal
