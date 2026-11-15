"""Household analysis behind the demo app (app/streamlit_app.py).

Applies what the project learned (activity atoms, tied-GMM segments, ACORN classifier, mined high-use
rules, high-use day forecast; saved by app/export_model.py) to the raw half-hourly readings of one
household, with the same cleaning and features as the experiments.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import (encode, energy_shares, habit_features, household_mean, level_features,
                                            relative_shapes)

COLUMNS = ["LCLid", "tstp", "energy(kWh/hh)"]
CONFIDENT = 0.9  # a segment assignment with this posterior or more rarely flips (report, re-test on 2012)
PROFILE_DAYS = lcl.MIN_DAYS  # the forecast (E6) profiled households with this many clean days in the year before


def load_model(path) -> dict:
    return joblib.load(path)


def read_raw(source, compression: str | None = "infer") -> pd.DataFrame:
    """Rows of a CSV in the LCL half-hourly format (Kaggle blocks), all columns as strings."""
    df = pd.read_csv(source, dtype=str, compression=compression)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) {', '.join(missing)}; the file needs {', '.join(COLUMNS)}")
    return df[COLUMNS].dropna(subset=["LCLid", "tstp"])


def years(raw: pd.DataFrame) -> list[int]:
    """Calendar years with at least a week of readings."""
    n = raw["tstp"].str.slice(0, 4).value_counts()
    return sorted(int(y) for y, c in n.items() if y.isdigit() and c >= 7 * lcl.SLOTS)


def clean_days(raw: pd.DataFrame, year: int, counts: dict | None = None) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Clean days of one local calendar year: their dates and kWh (n, 48)."""
    _, day, kwh = lcl.clean_frame(raw, lcl.new_counts() if counts is None else counts, year)
    return pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(day, unit="D"), kwh


def day_context(dates: pd.DatetimeIndex, model: dict) -> pd.DataFrame:
    """Weather and calendar of each date: E6's CONTEXT features (London daily mean temperature)."""
    workday = (dates.day_of_week < 5) & ~dates.isin(model["holidays"])
    return pd.DataFrame({"temperature": model["temperature"].reindex(dates).to_numpy(),
                         "daylight_h": model["daylight"].reindex(dates).to_numpy(),
                         "workday": workday.astype(float), "month": dates.month.to_numpy()})


def profile(kwh: np.ndarray, dates: pd.DatetimeIndex, model: dict) -> dict:
    """One year of a household's clean days -> per-day codes and the household blocks of the models: level,
    hand-crafted habits, atom fingerprint and tied-GMM segment posterior (as in E3d, E4 and E6)."""
    one = np.zeros(len(kwh), dtype=int)
    shape, total = relative_shapes(kwh)
    codes = encode(shape, model["atoms"], model["alpha"], n_jobs=1)
    shares = energy_shares(codes, model["atoms"])
    fingerprint = np.sqrt(household_mean(shares, one, 1))  # (1, K), the household fingerprint of the report
    ctx = day_context(dates, model)
    return {"shape": shape, "total": total, "codes": codes, "shares": shares,
            "level": level_features(total, kwh, one, 1).to_numpy(), "atoms": fingerprint,
            "hand": habit_features(kwh, one, 1, ctx["temperature"].to_numpy(), dates.month.map(lcl.SEASONS).to_numpy(),
                                   ctx["workday"].to_numpy()).to_numpy(),
            "segment": model["gmm"].predict_proba(model["scaler"].transform(fingerprint))[:, model["order"]]}


def analyse(raw: pd.DataFrame, year: int, model: dict) -> dict:
    """Clean one household's readings for one local calendar year and apply every fitted model."""
    counts = lcl.new_counts()
    dates, kwh = clean_days(raw, year, counts)
    if len(kwh) == 0:
        raise ValueError(f"no clean day in {year}")
    prof = profile(kwh, dates, model)
    clf = model["acorn"]
    x = np.hstack([prof["level"], prof["atoms"]])
    # Logistic regression: each class score (logit) is the intercept plus coefficient x standardised value.
    contributions = clf[-1].coef_ * clf[:-1].transform(x)
    high = prof["total"] / np.median(prof["total"]) > model["high_use"]
    return {
        "counts": counts, "dates": dates, "kwh": kwh, "shape": prof["shape"], "codes": prof["codes"],
        "shares": prof["shares"], "total": prof["total"], "high_use": high,
        "segment_posterior": prof["segment"][0],
        "acorn_proba": pd.Series(clf.predict_proba(x)[0], index=clf.classes_),
        "acorn_contributions": pd.DataFrame(contributions.T, index=model["acorn_features"], columns=clf.classes_),
        "rules": rule_check(dates, prof["shares"], high, model),
    }


def forecast(raw: pd.DataFrame, year: int, model: dict) -> dict:
    """Probability that each day of `year` is a high-use day (E6's best model: weather and calendar of the
    day plus the household's profile from `year` - 1) and, on the clean days of `year`, what happened."""
    dates, kwh = clean_days(raw, year - 1)
    if len(kwh) < PROFILE_DAYS:
        raise ValueError(f"{len(kwh)} clean days in {year - 1}; the profile year needs at least {PROFILE_DAYS}")
    prof = profile(kwh, dates, model)
    target = pd.date_range(f"{year}-01-01", f"{year}-12-31")
    target = target[model["temperature"].reindex(target).notna().to_numpy()]
    if len(target) == 0:
        raise ValueError(f"no London weather for {year} in the dataset")
    x = np.column_stack([day_context(target, model).to_numpy()]
                        + [np.repeat(prof[b], len(target), axis=0) for b in model["forecast_blocks"]]).astype(np.float32)
    threshold = model["high_use"] * float(np.median(prof["total"]))
    actual_dates, actual_kwh = clean_days(raw, year)
    return {"profile_days": len(kwh), "threshold_kwh": threshold, "dates": target,
            "p": model["forecast"].predict_proba(x)[:, 1],
            "actual": pd.Series(actual_kwh.sum(axis=1) > threshold, index=actual_dates)}


def rule_check(dates: pd.DatetimeIndex, shares: np.ndarray, high: np.ndarray, model: dict) -> pd.DataFrame:
    """Mined 'behaviour -> high-use day' rules re-counted on this household's days. Items follow the
    mining: an atom is active above `tau` of the day's energy; season, day type and temperature level
    come from the date (temperature only where London weather is known)."""
    temp = model["temperature"].reindex(dates).to_numpy()
    level = np.array(["Cold", "Mild", "Warm"])[np.digitize(temp, model["temp_cuts"])]
    context = {
        "season": dates.month.map(lcl.SEASONS).to_numpy(),
        "day": np.where((dates.day_of_week < 5) & ~dates.isin(model["holidays"]), "Workday", "NonWorkday"),
        "temp": np.where(np.isnan(temp), "", level),
    }

    def holds(item: str) -> np.ndarray | None:
        if "=" not in item:
            return shares[:, int(item[1:])] >= model["tau"]
        key, value = item.split("=")
        return context[key] == value if key in context else None  # ACORN / tariff: not in the readings

    rows = []
    for rule in model["rules"]:
        masks = [holds(i) for i in rule["antecedents"]]
        if any(m is None for m in masks):
            continue
        days = np.logical_and.reduce(masks)
        rows.append({"rule": rule["rule"], "mined_confidence": rule["confidence"], "mined_lift": rule["lift"],
                     "matching_days": int(days.sum()),
                     "household_confidence": float(high[days].mean()) if days.any() else np.nan})
    return pd.DataFrame(rows)
