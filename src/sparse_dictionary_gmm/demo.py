"""Household analysis behind the demo app (app/streamlit_app.py).

Applies what the project learned (activity atoms, tied-GMM segments, ACORN classifier, mined high-use
rules; saved by app/export_model.py) to the raw half-hourly readings of one household, with the same
cleaning and features as the experiments.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import encode, energy_shares, household_mean, level_features, relative_shapes

COLUMNS = ["LCLid", "tstp", "energy(kWh/hh)"]
CONFIDENT = 0.9  # a segment assignment with this posterior or more rarely flips (report, re-test on 2012)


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


def analyse(raw: pd.DataFrame, year: int, model: dict) -> dict:
    """Clean one household's readings for one local calendar year and apply every fitted model."""
    counts = lcl.new_counts()
    _, day, kwh = lcl.clean_frame(raw, counts, year)
    if len(kwh) == 0:
        raise ValueError(f"no clean day in {year}")
    atoms = model["atoms"]
    shape, total = relative_shapes(kwh)
    codes = encode(shape, atoms, model["alpha"], n_jobs=1)
    shares = energy_shares(codes, atoms)
    one = np.zeros(len(kwh), dtype=int)
    fingerprint = np.sqrt(household_mean(shares, one, 1))  # (1, K), the household fingerprint of the report

    posterior = model["gmm"].predict_proba(model["scaler"].transform(fingerprint))[0, model["order"]]

    clf = model["acorn"]
    x = np.hstack([level_features(total, kwh, one, 1).to_numpy(), fingerprint])
    # Logistic regression: each class score (logit) is the intercept plus coefficient x standardised value.
    contributions = clf[-1].coef_ * clf[:-1].transform(x)

    dates = pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(day, unit="D")
    high = total / np.median(total) > model["high_use"]
    return {
        "counts": counts, "dates": dates, "kwh": kwh, "shape": shape, "codes": codes, "shares": shares,
        "total": total, "high_use": high,
        "segment_posterior": posterior,
        "acorn_proba": pd.Series(clf.predict_proba(x)[0], index=clf.classes_),
        "acorn_contributions": pd.DataFrame(contributions.T, index=model["acorn_features"], columns=clf.classes_),
        "rules": rule_check(dates, shares, high, model),
    }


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
