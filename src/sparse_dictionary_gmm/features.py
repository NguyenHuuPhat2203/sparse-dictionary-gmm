"""Daily load shapes, non-negative sparse dictionary codes and household fingerprints.

A day x (48 half-hour kWh readings) is split into its level (daily kWh) and its relative shape
r = 48 x / sum(x) (mean 1, so 2.0 means twice the day's average half-hour). Shapes are coded as
r ~ c D with D >= 0 (K atoms, unit L2 norm) and a sparse c >= 0 (lasso), i.e. MAP under Gaussian
noise and an exponential prior on the coefficients. The share of a day's energy explained by atom
k is c_k * sum(D_k) / 48.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import MiniBatchDictionaryLearning, sparse_encode
from sklearn.exceptions import ConvergenceWarning

SLOTS = 48


def relative_shapes(kwh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 48) kWh -> relative shapes (row mean 1) and daily totals."""
    total = kwh.sum(axis=1)
    return (kwh * (SLOTS / total[:, None])).astype(np.float32), total


def fit_dictionary(r: np.ndarray, n_atoms: int, alpha: float, seed: int, max_iter: int = 30) -> np.ndarray:
    """Online non-negative dictionary learning (Mairal et al. 2010); returns atoms (K, 48)."""
    model = MiniBatchDictionaryLearning(
        n_components=n_atoms, alpha=alpha, positive_code=True, positive_dict=True,
        fit_algorithm="cd", batch_size=2048, max_iter=max_iter, random_state=seed,
    )
    # The per-batch lasso stops with duality gaps ~1e-5 on batch objectives ~1e4: immaterial.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        atoms = model.fit(r).components_
    # Atoms ordered by the time of their peak, so atom ids read as a clock.
    return atoms[np.argsort(atoms.argmax(axis=1), kind="stable")].astype(np.float32)


def encode(r: np.ndarray, atoms: np.ndarray, alpha: float, chunk: int = 50_000, n_jobs: int = 8) -> np.ndarray:
    """Non-negative lasso codes (n, K) for fixed atoms, computed in chunks to bound memory."""
    out = np.empty((len(r), len(atoms)), dtype=np.float32)
    atoms = atoms.astype(np.float64)  # the coordinate-descent solver needs one dtype for both
    for i in range(0, len(r), chunk):
        out[i:i + chunk] = sparse_encode(
            r[i:i + chunk].astype(np.float64), atoms, algorithm="lasso_cd", alpha=alpha, positive=True,
            n_jobs=n_jobs, max_iter=2000,
        )
    return out


def energy_shares(codes: np.ndarray, atoms: np.ndarray) -> np.ndarray:
    """Share of each day's energy explained by each atom (rows sum to <= ~1)."""
    return codes * (atoms.sum(axis=1) / SLOTS)


def r2(r: np.ndarray, recon: np.ndarray) -> float:
    """Variance of the shapes explained by a reconstruction (1 - SSE / SST around the mean shape)."""
    return float(1 - ((r - recon) ** 2).sum() / ((r - r.mean(axis=0)) ** 2).sum())


def locality(components: np.ndarray, width: int = 6) -> np.ndarray:
    """Largest share of a component's |mass| inside one circular window of `width` slots (3 h)."""
    a = np.abs(components)
    windows = sum(np.roll(a, -j, axis=1) for j in range(width))
    return windows.max(axis=1) / a.sum(axis=1)


def household_mean(values: np.ndarray, household: np.ndarray, n_households: int) -> np.ndarray:
    """Average rows of `values` per household (rows of the result follow household ids)."""
    sums = np.zeros((n_households, values.shape[1]))
    np.add.at(sums, household, values)
    counts = np.bincount(household, minlength=n_households)
    return sums / counts[:, None]


def level_features(total: np.ndarray, kwh: np.ndarray, household: np.ndarray, n_households: int) -> pd.DataFrame:
    """Consumption level per household: no timing information."""
    log_total = np.log(total)
    per_day = np.column_stack([log_total, log_total**2, np.log(kwh.max(axis=1))])
    m = household_mean(per_day, household, n_households)
    return pd.DataFrame({
        "log_kwh_mean": m[:, 0],
        "log_kwh_std": np.sqrt(np.maximum(m[:, 1] - m[:, 0] ** 2, 0)),
        "log_peak_mean": m[:, 2],
    })
