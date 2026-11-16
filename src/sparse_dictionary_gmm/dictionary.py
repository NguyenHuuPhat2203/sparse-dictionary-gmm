"""The sparse dictionary of the system and the household fingerprints built on it.

The dictionary (N_ATOMS atoms, lasso penalty ALPHA) is learned on 200,000 days of train households of the
main year; every clean day of that year is then coded and cached in data/processed/sd_codes.npz. N_ATOMS
and ALPHA were chosen in E2's pilot on train households only (rule in experiments/e2-dictionary/protocol.md).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import encode, energy_shares, fit_dictionary, household_mean, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

N_ATOMS = 24
ALPHA = 1.0
SEED = 42
CODES = PROCESSED_DIR / "sd_codes.npz"


def sample_days(info: pd.DataFrame, hh: np.ndarray, seed: int = SEED
                ) -> tuple[np.random.Generator, np.ndarray, np.ndarray, np.ndarray]:
    """Fit days (200,000 days of train households) and evaluation days (100,000 days of test households).
    The generator is returned so a caller can keep drawing from the same stream."""
    rng = np.random.default_rng(seed)
    is_train = info["split"].to_numpy()[hh] == "train"
    fit_rows = rng.choice(np.flatnonzero(is_train), 200_000, replace=False)
    eval_rows = rng.choice(np.flatnonzero(~is_train), 100_000, replace=False)
    return rng, is_train, fit_rows, eval_rows


def learn(n_atoms: int = N_ATOMS, alpha: float = ALPHA, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, dict]:
    """Learn the dictionary on the fit days, code every day of the main year and cache both.
    Returns atoms (K, 48), codes (n_days, K) and the timings."""
    kwh, hh, _, info, _ = lcl.load()
    r, _ = relative_shapes(kwh)
    _, _, fit_rows, _ = sample_days(info, hh, seed)
    t = time.perf_counter()
    atoms = fit_dictionary(r[fit_rows], n_atoms, alpha, seed=seed, max_iter=30)
    timings = {"dictionary_fit_s": time.perf_counter() - t}
    t = time.perf_counter()
    codes = encode(r, atoms, alpha)
    timings["encode_all_days_s"] = time.perf_counter() - t
    np.savez_compressed(CODES, atoms=atoms, codes=codes, alpha=alpha)
    return atoms, codes, timings


def fingerprints(year: int = lcl.SPLIT_YEAR) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame, np.ndarray]:
    """Household descriptions of one year: {"sparse"|"raw": {"full"|"odd"|"even": household x feature}},
    the households table and the atoms. "sparse" is the square root of the mean energy share of each atom
    (the atom fingerprint), "raw" the mean relative shape; "odd" / "even" use only the days of odd / even
    ISO weeks (for the retest). Days of the main year use the cached codes, other years are coded here."""
    kwh, hh, day, info, cal = lcl.load(year)
    sd = np.load(CODES)
    atoms = sd["atoms"]
    r, _ = relative_shapes(kwh)
    codes = sd["codes"] if year == lcl.SPLIT_YEAR else encode(r, atoms, float(sd["alpha"]))
    shares = energy_shares(codes, atoms)
    odd = (cal["date"].dt.isocalendar().week.to_numpy() % 2 == 1)[day]
    n = len(info)
    reps = {}
    for name, values, transform in (("sparse", shares, np.sqrt), ("raw", r, lambda v: v)):
        reps[name] = {"full": transform(household_mean(values, hh, n)),
                      "odd": transform(household_mean(values[odd], hh[odd], n)),
                      "even": transform(household_mean(values[~odd], hh[~odd], n))}
    return reps, info, atoms


def day_features() -> dict[str, np.ndarray]:
    """Standardised features of train-household days of the main year in a fixed random order (subsets
    are prefixes): "sparse" = square root of the atom energy shares, "raw" = relative shape."""
    kwh, hh, _, info, _ = lcl.load()
    sd = np.load(CODES)
    train_day = (info["split"].to_numpy() == "train")[hh]
    feats = {"sparse": np.sqrt(energy_shares(sd["codes"][train_day], sd["atoms"])),
             "raw": relative_shapes(kwh[train_day])[0]}
    order = np.random.default_rng(0).permutation(int(train_day.sum()))
    return {rep: StandardScaler().fit_transform(v.astype(np.float64))[order] for rep, v in feats.items()}
