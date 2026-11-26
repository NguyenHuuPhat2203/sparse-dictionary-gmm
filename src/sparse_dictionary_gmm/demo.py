"""Household analysis behind the demo app (app/streamlit_app.py).

Applies the saved models (activity atoms, GMM segments, heat-pump and EV detectors, mined high-use rules;
fitted by train.py) to the raw 15-minute readings of one household in the Fluvius format, with the same
cleaning and features as training.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.features import (encode, energy_shares, habit_features, household_mean, level_features,
                                            relative_shapes)

CONFIDENT = 0.9  # a segment assignment with this posterior or more rarely flips between odd and even weeks (E3)
read_raw = fluvius.read_raw


def load_model(path) -> dict:
    return joblib.load(path)


def years(raw: pd.DataFrame) -> list[int]:
    """Calendar years with at least a week of readings."""
    n = raw["start"].astype(str).str.slice(0, 4).value_counts()
    return sorted(int(y) for y, c in n.items() if y.isdigit() and c >= 7 * 2 * fluvius.SLOTS)


def clean_days(raw: pd.DataFrame, year: int, counts: dict) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Clean days of one local calendar year: their dates and kWh (n, 48)."""
    _, day, kwh = fluvius.clean_frame(raw, counts, year)
    return pd.Timestamp(f"{year}-01-01") + pd.to_timedelta(day, unit="D"), kwh


def profile(kwh: np.ndarray, dates: pd.DatetimeIndex, model: dict) -> dict:
    """A household's clean days -> per-day codes and the household blocks of the models: level, hand-crafted
    habits, atom fingerprint, curve fingerprint and segment posterior (as in E4 and E6)."""
    one = np.zeros(len(kwh), dtype=int)
    shape, total = relative_shapes(kwh)
    codes = encode(shape, model["atoms"], model["alpha"], n_jobs=1)
    shares = energy_shares(codes, model["atoms"])
    fingerprint = np.sqrt(household_mean(shares, one, 1))  # (1, K): the atom fingerprint
    workday = (dates.day_of_week < 5) & ~dates.isin(fluvius.HOLIDAYS)
    blocks = {
        "LEVEL": level_features(total, kwh, one, 1),
        "HAND": habit_features(kwh, one, 1, model["temperature"].reindex(dates).to_numpy(),
                               dates.month.map(fluvius.SEASONS).to_numpy(), workday),
        "ATOMS": pd.DataFrame(fingerprint, columns=[f"A{i:02d}" for i in range(fingerprint.shape[1])]),
        "CURVE": pd.DataFrame(household_mean(shape, one, 1), columns=[f"r{h:02d}" for h in range(fluvius.SLOTS)]),
    }
    post = model["gmm"].predict_proba(model["scaler"].transform(fingerprint))[:, model["order"]]
    blocks["SEGMENT"] = pd.DataFrame(post, columns=[f"S{j}" for j in range(post.shape[1])])
    return {"shape": shape, "total": total, "codes": codes, "shares": shares, "blocks": blocks, "segment": post[0]}


def analyse(raw: pd.DataFrame, year: int, model: dict) -> dict:
    """Clean one household's readings for one local calendar year and apply every fitted model."""
    counts = fluvius.new_counts()
    dates, kwh = clean_days(raw, year, counts)
    if len(kwh) == 0:
        raise ValueError(f"no clean day in {year}")
    prof = profile(kwh, dates, model)
    equipment = {}  # empty when a feature is undefined (no weather outside the study year)
    for target, det in model["equipment"].items():
        x = pd.concat([prof["blocks"][b] for b in det["features"].split("+")], axis=1).to_numpy()
        if not np.isnan(x).any():
            equipment[target] = float(det["model"].predict_proba(x)[0, 1])
    high = prof["total"] / np.median(prof["total"]) > model["high_use"]
    return {
        "counts": counts, "dates": dates, "kwh": kwh, "shape": prof["shape"], "codes": prof["codes"],
        "shares": prof["shares"], "total": prof["total"], "high_use": high, "segment_posterior": prof["segment"],
        "equipment": equipment, "rules": rule_check(dates, prof["shares"], high, raw, model),
    }


def rule_check(dates: pd.DatetimeIndex, shares: np.ndarray, high: np.ndarray, raw: pd.DataFrame,
               model: dict) -> pd.DataFrame:
    """Mined 'behaviour -> high-use day' rules re-counted on this household's days. Items follow the mining:
    an atom is active above `tau` of the day's energy; season, day type and temperature level come from the
    date (temperature only where the weather of the study year is known); equipment items only when the file
    carries the Fluvius equipment flags."""
    temp = model["temperature"].reindex(dates).to_numpy()
    level = np.array(["Cold", "Mild", "Warm"])[np.digitize(temp, model["temp_cuts"])]
    context = {
        "season": dates.month.map(fluvius.SEASONS).to_numpy(),
        "day": np.where((dates.day_of_week < 5) & ~dates.isin(fluvius.HOLIDAYS), "Workday", "NonWorkday"),
        "temp": np.where(np.isnan(temp), "", level),
        **{e: np.full(len(dates), "Yes" if int(raw[e].iloc[0]) == 1 else "No") for e in fluvius.EQUIPMENT if e in raw},
    }

    def holds(item: str) -> np.ndarray | None:
        if "=" not in item:
            return shares[:, int(item[1:])] >= model["tau"]
        key, value = item.split("=")
        return context[key] == value if key in context else None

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
