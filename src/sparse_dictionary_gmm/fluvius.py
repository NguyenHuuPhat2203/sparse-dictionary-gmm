"""Fluvius smart-meter data (Flanders, Belgium, 2024): download, clean and cache the study year.

Source: Fluvius Open Data, "Verbruiksprofielen digitale elektriciteitsmeters: kwartierwaarden voor een
volledig jaar" (2,400 anonymised residential meters, 15-minute import and export kWh for 2024, eight
samples of 300 meters by heat pump / home-charged EV / PV). Only the import (Volume_Afname_KWh) is used:
it is what the household draws from the grid. Timestamps are local wall-clock starts of each quarter
(the trailing "Z" is not UTC: 31 March has 92 quarters, 27 October 100), so quarters are summed into
local half-hours and the two clock-change days are dropped. Daily weather: Open-Meteo archive (ERA5)
for central Flanders.
"""
from __future__ import annotations

import io
import json
import logging
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from sparse_dictionary_gmm.settings import PROCESSED_DIR, RAW_DIR

log = logging.getLogger(__name__)

YEAR = 2024
SLOTS = 48
RAW = RAW_DIR / "fluvius"
_API = ("https://opendata.fluvius.be/api/explore/v2.1/catalog/datasets/"
        "1_50-verbruiksprofielen-dm-elek-kwartierwaarden-voor-een-volledig-jaar/attachments/")
ZIPS = {"deel_1.zip": _API + "p6269_1_50_dmk_sample_elek_2024_deel_1_zip",
        "deel_2.zip": _API + "p6269_1_50_dmk_sample_elek_2024_deel_2_zip"}
WEATHER_URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=51.05&longitude=4.40"
               "&start_date=2024-01-01&end_date=2024-12-31&daily=temperature_2m_mean,daylight_duration"
               "&timezone=Europe%2FBrussels&format=csv")
# Belgian public holidays of 2024 (Easter Monday, Labour Day, Ascension, Whit Monday, National Day,
# Assumption, All Saints, Armistice, Christmas).
HOLIDAYS = pd.to_datetime(["2024-01-01", "2024-04-01", "2024-05-01", "2024-05-09", "2024-05-20", "2024-07-21",
                           "2024-08-15", "2024-11-01", "2024-11-11", "2024-12-25"])
EQUIPMENT = ("heat_pump", "ev", "pv")
RAW_COLUMNS = {"EAN_ID": "meter", "Datum_Startuur": "start", "Volume_Afname_KWh": "kwh",
               "Warmtepomp_Indicator": "heat_pump", "Elektrisch_Voertuig_Indicator": "ev",
               "PV_Installatie_Indicator": "pv"}
MAX_KWH_QH = 7.0   # 28 kW for a whole quarter exceeds a residential three-phase 40 A supply: meter error
MAX_GAP_SLOTS = 4  # a day missing more than 2 h is dropped; shorter gaps are interpolated
MIN_DAY_KWH = 0.1  # below this the home is vacant or the meter is off; the shape is undefined
MIN_DAYS = 180     # a household needs half of the study year
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def window(year: int = YEAR) -> tuple[pd.Timestamp, pd.Timestamp, tuple[pd.Timestamp, ...]]:
    """Local-time window [start, end) of a calendar year and its clock-change days (23 h / 25 h)."""
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    midnights = pd.date_range(start, end, tz="Europe/Brussels")
    offsets = np.array([m.utcoffset() for m in midnights])
    return start, end, tuple(midnights[:-1][offsets[1:] != offsets[:-1]].tz_localize(None))


def fetch() -> None:
    """Download the two raw archives and the weather (once, into data/raw/fluvius)."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in {**ZIPS, "weather_2024.csv": WEATHER_URL}.items():
        if not (RAW / name).exists():
            log.info("downloading %s", name)
            urllib.request.urlretrieve(url, RAW / name)


def new_counts() -> dict:
    """Zeroed counters of what each cleaning step removes (filled by clean_frame)."""
    counts = {k: 0 for k in (
        "raw_rows", "raw_null", "raw_off_grid", "raw_duplicates", "raw_implausible", "raw_households",
        "days_dropped_clock_change", "window_household_days", "days_interpolated", "slots_interpolated",
        "days_dropped_missing", "days_dropped_near_zero", "days_dropped_constant")}
    counts["missing_hist"] = [0] * (SLOTS + 1)  # household-days by number of missing half-hours
    return counts


def clean_frame(df: pd.DataFrame, counts: dict, year: int = YEAR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw rows (columns meter, start, kwh; complete meters) -> cleaned household-day matrix inside the
    local-time window of `year`: meter ids, day-of-year index, kWh (n, 48) per local half-hour."""
    start, end, clock_changes = window(year)
    kwh = pd.to_numeric(df["kwh"], errors="coerce")
    t = pd.to_datetime(df["start"].astype(str).str.slice(0, 16), format="%Y-%m-%dT%H:%M", errors="coerce")
    off_grid = t.isna() | (t.dt.minute % 15 != 0)
    dup = df.duplicated(["meter", "start"])
    implausible = (kwh < 0) | (kwh > MAX_KWH_QH)
    counts["raw_rows"] += len(df)
    counts["raw_null"] += int(kwh.isna().sum())
    counts["raw_off_grid"] += int(off_grid.sum())
    counts["raw_duplicates"] += int(dup.sum())
    counts["raw_implausible"] += int(implausible.sum())
    counts["raw_households"] += df["meter"].nunique()

    keep = ~off_grid & ~dup & (t >= start) & (t < end)
    day_start = t.dt.normalize()
    clock = keep & day_start.isin(clock_changes)
    counts["days_dropped_clock_change"] += pd.MultiIndex.from_arrays([df["meter"][clock], day_start[clock]]).nunique()
    keep &= ~clock
    ids, t, kwh = df["meter"][keep].to_numpy(), t[keep], kwh[keep].mask(implausible[keep])
    day = (t - start).dt.days.to_numpy()
    quarter = (t.dt.hour * 4 + t.dt.minute // 15).to_numpy()
    rows, uniq = pd.factorize(pd.MultiIndex.from_arrays([ids, day]))
    q = np.full((len(uniq), 2 * SLOTS), np.nan, dtype=np.float32)
    q[rows, quarter] = kwh.to_numpy(dtype=np.float32)
    x = q.reshape(len(uniq), SLOTS, 2).sum(axis=2)  # a half-hour with a missing quarter is missing
    hh = uniq.get_level_values(0).to_numpy()
    days = uniq.get_level_values(1).to_numpy()
    counts["window_household_days"] += len(x)

    missing = np.isnan(x).sum(axis=1)
    counts["missing_hist"] = (np.asarray(counts["missing_hist"]) + np.bincount(missing, minlength=SLOTS + 1)).tolist()
    counts["days_interpolated"] += int(((missing > 0) & (missing <= MAX_GAP_SLOTS)).sum())
    counts["slots_interpolated"] += int(missing[missing <= MAX_GAP_SLOTS].sum())
    counts["days_dropped_missing"] += int((missing > MAX_GAP_SLOTS).sum())
    ok = missing <= MAX_GAP_SLOTS
    x, hh, days, missing = x[ok], hh[ok], days[ok], missing[ok]
    gaps = missing > 0
    x[gaps] = pd.DataFrame(x[gaps]).interpolate(axis=1, limit_direction="both").to_numpy(np.float32)

    total = x.sum(axis=1)
    stuck = (x.std(axis=1) == 0) & (total >= MIN_DAY_KWH)
    counts["days_dropped_near_zero"] += int((total < MIN_DAY_KWH).sum())
    counts["days_dropped_constant"] += int(stuck.sum())
    ok = (total >= MIN_DAY_KWH) & ~stuck
    return hh[ok], days[ok].astype(np.int16), x[ok]


def read_raw(source, compression: str | None = "infer") -> pd.DataFrame:
    """Rows of a CSV in the Fluvius format, renamed to meter / start / kwh (+ the equipment flags if present)."""
    head = pd.read_csv(source, nrows=0, compression=compression).columns
    missing = [c for c in ("EAN_ID", "Datum_Startuur", "Volume_Afname_KWh") if c not in head]
    if missing:
        raise ValueError(f"missing column(s) {', '.join(missing)}; the file needs EAN_ID, Datum_Startuur, "
                         "Volume_Afname_KWh")
    if hasattr(source, "seek"):
        source.seek(0)
    cols = [c for c in RAW_COLUMNS if c in head]
    df = pd.read_csv(source, usecols=cols, dtype={"Datum_Startuur": str}, compression=compression)
    return df.rename(columns=RAW_COLUMNS).dropna(subset=["meter", "start"])


def _stream(member, counts: dict, chunk: int = 1_000_000):
    """Clean one raw file chunk by chunk; a meter is cleaned once all its rows are read (rows are sorted
    by meter). Yields (ids, days, kwh, equipment flags of the meters)."""
    carry = None
    reader = pd.read_csv(member, usecols=list(RAW_COLUMNS), dtype={"Datum_Startuur": str}, chunksize=chunk)
    for part in reader:
        part = part.rename(columns=RAW_COLUMNS)
        if carry is not None:
            part = pd.concat([carry, part], ignore_index=True)
        last = part["meter"].iloc[-1]
        carry, done = part[part["meter"] == last], part[part["meter"] != last]
        if len(done):
            yield (*clean_frame(done, counts), done.groupby("meter")[list(EQUIPMENT)].first())
    if carry is not None and len(carry):
        yield (*clean_frame(carry, counts), carry.groupby("meter")[list(EQUIPMENT)].first())


def _calendar(year: int = YEAR) -> pd.DataFrame:
    """One row per day of the year: calendar flags and the daily weather."""
    start, end, _ = window(year)
    dates = pd.date_range(start, end, inclusive="left")
    cal = pd.DataFrame({"date": dates, "dow": dates.dayofweek})
    cal["holiday"] = cal["date"].isin(HOLIDAYS)
    cal["workday"] = (cal["dow"] < 5) & ~cal["holiday"]
    cal["season"] = cal["date"].dt.month.map(SEASONS)
    w = pd.read_csv(RAW / "weather_2024.csv", skiprows=3)
    w = pd.DataFrame({"date": pd.to_datetime(w["time"]),
                      "temperature": w.filter(like="temperature_2m_mean").iloc[:, 0],
                      "daylight_h": w.filter(like="daylight_duration").iloc[:, 0] / 3600})
    return cal.merge(w, on="date", how="left")


def prepare(seed: int = 42) -> dict:
    """Clean every raw file of the study year and write data/processed. Households are split 70/30,
    stratified by the eight equipment samples."""
    fetch()
    counts = new_counts()
    ids, days, xs, flags = [], [], [], []
    for archive in ZIPS:
        with zipfile.ZipFile(RAW / archive) as z:
            for name in z.namelist():
                with z.open(name) as member:
                    for hh, d, x, f in _stream(io.TextIOWrapper(member, encoding="utf-8"), counts):
                        ids.append(hh)
                        days.append(d)
                        xs.append(x)
                        flags.append(f.assign(sample=name.removeprefix("P6269_Open_Data_").removesuffix(".csv")))
                log.info("%s: %d clean days so far", name, sum(len(v) for v in xs))
    ids, days, x = np.concatenate(ids), np.concatenate(days), np.concatenate(xs)
    info = pd.concat(flags).reset_index().astype({e: int for e in EQUIPMENT})
    info["n_days"] = info["meter"].map(pd.Series(ids).value_counts()).fillna(0).astype(int)
    counts["households_dropped_few_days"] = int((info["n_days"] < MIN_DAYS).sum())
    info = info[info["n_days"] >= MIN_DAYS].reset_index(drop=True)
    train, _ = train_test_split(info.index, test_size=0.3, stratify=info["sample"], random_state=seed)
    info["split"] = np.where(info.index.isin(train), "train", "test")

    index = pd.Series(info.index, index=info["meter"])
    rows = np.isin(ids, info["meter"])
    counts["days_dropped_household_filter"] = int((~rows).sum())
    hh_idx = index[ids[rows]].to_numpy(np.int32)
    order = np.lexsort((days[rows], hh_idx))
    counts["final_households"] = len(info)
    counts["final_days"] = int(rows.sum())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / "fluvius_days.npz", kwh=x[rows][order], household=hh_idx[order],
                        day=days[rows][order])
    info.to_csv(PROCESSED_DIR / "fluvius_households.csv", index=False)
    _calendar().to_csv(PROCESSED_DIR / "fluvius_calendar.csv", index=False)
    (PROCESSED_DIR / "fluvius_quality.json").write_text(json.dumps(counts, indent=2))
    return counts


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """kwh (n_days, 48), household row index, day-of-year index, households table, calendar."""
    z = np.load(PROCESSED_DIR / "fluvius_days.npz")
    info = pd.read_csv(PROCESSED_DIR / "fluvius_households.csv")
    cal = pd.read_csv(PROCESSED_DIR / "fluvius_calendar.csv", parse_dates=["date"])
    return z["kwh"], z["household"], z["day"], info, cal


EQUIPMENT_NAMES = {"heat_pump": "heat pump", "ev": "EV", "pv": "PV"}
MIDDAY = slice(22, 30)  # 11:00-15:00
TEMP_BINS = np.arange(-4, 27, 2)  # degC


def outliers(total: np.ndarray, hh: np.ndarray, season: np.ndarray, workday: np.ndarray, daily: np.ndarray) -> dict:
    """Tukey's fences (1.5 IQR) on log daily kWh, within each household and between households."""
    log = pd.Series(np.log(total))
    q1, q3 = log.groupby(hh).quantile(0.25).to_numpy()[hh], log.groupby(hh).quantile(0.75).to_numpy()[hh]
    low, high = log < q1 - 1.5 * (q3 - q1), log > q3 + 1.5 * (q3 - q1)
    ratio = total / pd.Series(total).groupby(hh).median().to_numpy()[hh]
    lq1, lq3 = np.quantile(np.log(daily), [0.25, 0.75])
    lo_h, hi_h = np.exp(lq1 - 1.5 * (lq3 - lq1)), np.exp(lq3 + 1.5 * (lq3 - lq1))
    return {"within_low_days": int(low.sum()), "within_high_days": int(high.sum()),
            "within_low_share": float(low.mean()), "within_high_share": float(high.mean()),
            "high_median_ratio": float(np.median(ratio[high])), "low_median_ratio": float(np.median(ratio[low])),
            "high_winter_share": float((season[high] == "Winter").mean()), "all_winter_share": float((season == "Winter").mean()),
            "low_nonworkday_share": float((~workday[low]).mean()), "all_nonworkday_share": float((~workday).mean()),
            "between_low_households": int((daily < lo_h).sum()), "between_high_households": int((daily > hi_h).sum()),
            "between_fences_kwh": [float(lo_h), float(hi_h)]}


def temperature_bins(total: np.ndarray, temp: np.ndarray, heat_pump: np.ndarray) -> dict[str, pd.Series]:
    """Mean daily kWh per TEMP_BINS bin of the day's temperature (index: bin centre), for days of households
    with and without a heat pump."""
    out = {}
    for flag, label in ((True, "with heat pump"), (False, "without heat pump")):
        m = heat_pump == flag
        b = pd.Series(total[m]).groupby(np.digitize(temp[m], TEMP_BINS)).mean()
        out[label] = pd.Series(b.to_numpy(), index=TEMP_BINS[b.index.to_numpy() - 1] + 1)
    return out


def describe(kwh: np.ndarray, hh: np.ndarray, day: np.ndarray, info: pd.DataFrame, cal: pd.DataFrame,
             total: np.ndarray) -> dict:
    """What the cleaning removed and what the cleaned data look like (E1): sizes, consumption by sample and
    equipment, outliers, correlation of the daily attributes, skew of daily kWh."""
    quality = json.loads((PROCESSED_DIR / "fluvius_quality.json").read_text())
    quality.pop("missing_hist")
    daily = pd.Series(total).groupby(hh).mean().to_numpy()
    season = cal["season"].to_numpy()[day]
    workday = cal["workday"].to_numpy()[day]
    by_sample = info.assign(daily_kwh=daily).groupby("sample")["daily_kwh"].describe()[["count", "mean", "50%"]]
    near_zero_midday = kwh[:, MIDDAY].mean(axis=1) < 0.02
    pv = info["pv"].to_numpy()[hh] == 1
    result = {
        "quality": quality, "households": len(info), "days": len(kwh),
        "days_per_household": info["n_days"].describe().to_dict(),
        "train_households": int((info.split == "train").sum()), "test_households": int((info.split == "test").sum()),
        "daily_kwh_mean": float(daily.mean()), "daily_kwh_median": float(np.median(daily)),
        "daily_kwh_by_sample": by_sample.round(2).to_dict(orient="index"),
        "daily_kwh_by_equipment": {EQUIPMENT_NAMES[e]: {"with": float(daily[info[e] == 1].mean()),
                                                        "without": float(daily[info[e] == 0].mean())}
                                   for e in EQUIPMENT},
        "share_days_near_zero_midday": {"pv": float(near_zero_midday[pv].mean()),
                                        "no_pv": float(near_zero_midday[~pv].mean())},
        "temperature_range": [float(cal.temperature.min()), float(cal.temperature.max())],
        "outliers": outliers(total, hh, season, workday, daily),
    }
    train_day = (info["split"].to_numpy() == "train")[hh]
    per_date = pd.Series(total[train_day]).groupby(day[train_day]).mean()
    result["attribute_correlation"] = {c: float(np.corrcoef(cal[c].to_numpy()[per_date.index], per_date)[0, 1])
                                       for c in ("temperature", "daylight_h")}
    result["temperature_daylight_correlation"] = float(np.corrcoef(cal["temperature"], cal["daylight_h"])[0, 1])
    result["skew"] = {"daily_kwh_median": float(np.median(total)), "daily_kwh_mean": float(total.mean()),
                      "daily_kwh_p99": float(np.quantile(total, 0.99)), "daily_kwh_max": float(total.max())}
    return result
