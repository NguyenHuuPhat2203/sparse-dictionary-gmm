"""The sparse dictionary of the system, the household fingerprints built on it, and its evaluation (E2).

The dictionary (N_ATOMS atoms, lasso penalty ALPHA) is learned on 200,000 days of train households; every
clean day is then coded and cached in data/processed/sd_codes.npz. N_ATOMS and ALPHA were chosen in E2's
pilot on train households only (rule in experiments/e2-dictionary/protocol.md, `pilot_select`).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.features import (encode, energy_shares, fit_dictionary, household_mean, locality,
                                            peak_times, r2, relative_shapes)
from sparse_dictionary_gmm.settings import PROCESSED_DIR

N_ATOMS = 48
ALPHA = 2.0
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
    """Learn the dictionary on the fit days, code every day and cache both.
    Returns atoms (K, 48), codes (n_days, K) and the timings."""
    kwh, hh, _, info, _ = fluvius.load()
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


def fingerprints() -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame, np.ndarray]:
    """Household descriptions: {"sparse"|"raw": {"full"|"odd"|"even": household x feature}}, the households
    table and the atoms. "sparse" is the square root of the mean energy share of each atom (the atom
    fingerprint), "raw" the mean relative shape (the curve fingerprint); "odd" / "even" use only the days
    of odd / even ISO weeks (for the retest)."""
    kwh, hh, day, info, cal = fluvius.load()
    sd = np.load(CODES)
    atoms = sd["atoms"]
    r, _ = relative_shapes(kwh)
    shares = energy_shares(sd["codes"], atoms)
    odd = (cal["date"].dt.isocalendar().week.to_numpy() % 2 == 1)[day]
    n = len(info)
    reps = {}
    for name, values, transform in (("sparse", shares, np.sqrt), ("raw", r, lambda v: v)):
        reps[name] = {"full": transform(household_mean(values, hh, n)),
                      "odd": transform(household_mean(values[odd], hh[odd], n)),
                      "even": transform(household_mean(values[~odd], hh[~odd], n))}
    return reps, info, atoms


def day_features() -> dict[str, np.ndarray]:
    """Standardised features of train-household days in a fixed random order (subsets are prefixes):
    "sparse" = square root of the atom energy shares, "raw" = relative shape."""
    kwh, hh, _, info, _ = fluvius.load()
    sd = np.load(CODES)
    train_day = (info["split"].to_numpy() == "train")[hh]
    feats = {"sparse": np.sqrt(energy_shares(sd["codes"][train_day], sd["atoms"])),
             "raw": relative_shapes(kwh[train_day])[0]}
    order = np.random.default_rng(0).permutation(int(train_day.sum()))
    return {rep: StandardScaler().fit_transform(v.astype(np.float32))[order] for rep, v in feats.items()}


def pilot_days(r: np.ndarray, hh: np.ndarray, info: pd.DataFrame, n_fit: int = 100_000, n_val: int = 30_000
               ) -> tuple[np.ndarray, np.ndarray, int]:
    """Pilot split of train households only: fit days (80% of them) and validation days (the other 20%),
    and the number of validation households. Test households are not touched."""
    rng = np.random.default_rng(0)
    train_ids = np.flatnonzero(info["split"].to_numpy() == "train")
    val_ids = rng.choice(train_ids, size=len(train_ids) // 5, replace=False)
    is_val = np.isin(hh, val_ids)
    is_fit = np.isin(hh, train_ids) & ~is_val
    r_fit = r[rng.choice(np.flatnonzero(is_fit), n_fit, replace=False)]
    r_val = r[rng.choice(np.flatnonzero(is_val), n_val, replace=False)]
    return r_fit, r_val, len(val_ids)


def _pilot_config(r_fit: np.ndarray, r_val: np.ndarray, k: int, alpha: float) -> dict:
    with threadpool_limits(1):
        t = time.perf_counter()
        atoms = fit_dictionary(r_fit, k, alpha, seed=0, max_iter=10)
        fit_s = time.perf_counter() - t
        codes = encode(r_val, atoms, alpha, n_jobs=1)
    return {"K": k, "alpha": alpha, "val_r2": r2(r_val, codes @ atoms),
            "nnz_mean": float((codes > 0).sum(axis=1).mean()), "atoms_used": int((codes > 0).any(axis=0).sum()),
            "locality_median": float(np.median(locality(atoms))), "fit_s": round(fit_s, 1)}


def pilot_grid(r_fit: np.ndarray, r_val: np.ndarray, ks, alphas) -> pd.DataFrame:
    """Validation fit and sparsity of every (K, alpha), with PCA (1..10 components) and VQ (K centroids) rows."""
    rows = Parallel(n_jobs=4, verbose=5)(delayed(_pilot_config)(r_fit, r_val, k, a) for k in ks for a in alphas)
    for s in range(1, 11):
        pca = PCA(n_components=s, random_state=0).fit(r_fit)
        rows.append({"K": f"PCA-{s}", "val_r2": r2(r_val, pca.inverse_transform(pca.transform(r_val))),
                     "nnz_mean": float(s), "locality_median": float(np.median(locality(pca.components_)))})
    for k in ks:
        km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=4096).fit(r_fit)
        rows.append({"K": f"VQ-{k}", "val_r2": r2(r_val, km.cluster_centers_[km.predict(r_val)]),
                     "nnz_mean": 1.0, "locality_median": float(np.median(locality(km.cluster_centers_)))})
    return pd.DataFrame(rows)


def pilot_select(grid: pd.DataFrame) -> dict:
    """Protocol rule: nnz in [3, 6]; smallest K within 0.01 R^2 of the best kept configuration."""
    kept = grid[(grid.nnz_mean >= 3) & (grid.nnz_mean <= 6)]
    if kept.empty:
        row = grid.iloc[(grid.nnz_mean - 4.5).abs().argmin()]
        return {"K": int(row.K), "alpha": float(row.alpha), "rule": "fallback: nnz closest to 4.5"}
    best_per_k = kept.loc[kept.groupby("K").val_r2.idxmax()]
    ok = best_per_k[best_per_k.val_r2 >= kept.val_r2.max() - 0.01]
    row = ok.sort_values("K").iloc[0]
    return {"K": int(row.K), "alpha": float(row.alpha), "val_r2": float(row.val_r2),
            "nnz_mean": float(row.nnz_mean), "rule": "nnz in [3, 6], smallest K within 0.01 of best R^2"}


def baselines(r_fit: np.ndarray, r_eval: np.ndarray, codes_fit: np.ndarray, c_eval: np.ndarray, atoms: np.ndarray,
              alpha: float, seed: int = SEED) -> tuple[list[dict], PCA, PCA]:
    """Reconstruction of evaluation days by the sparse codes and by PCA / VQ / NMF fitted on the fit days:
    one record per method, PCA with the codes' mean number of non-zeros and PCA with K components."""
    k = len(atoms)
    s = max(1, int(round(float((codes_fit > 0).sum(axis=1).mean()))))
    pca_s = PCA(n_components=s, random_state=seed).fit(r_fit)
    pca_k = PCA(n_components=k, random_state=seed).fit(r_fit)
    vq = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(r_fit)
    nmf = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=seed).fit(r_fit)
    w_eval = nmf.transform(r_eval)
    rows = [
        {"method": f"sparse dictionary (K={k}, alpha={alpha})", "test_r2": r2(r_eval, c_eval @ atoms),
         "nnz_mean": float((c_eval > 0).sum(axis=1).mean()), "locality_median": float(np.median(locality(atoms)))},
        {"method": f"PCA-{s} (same mean nnz)", "test_r2": r2(r_eval, pca_s.inverse_transform(pca_s.transform(r_eval))),
         "nnz_mean": float(s), "locality_median": float(np.median(locality(pca_s.components_)))},
        {"method": f"VQ k-means (K={k})", "test_r2": r2(r_eval, vq.cluster_centers_[vq.predict(r_eval)]),
         "nnz_mean": 1.0, "locality_median": float(np.median(locality(vq.cluster_centers_)))},
        {"method": f"NMF (K={k})", "test_r2": r2(r_eval, w_eval @ nmf.components_),
         "nnz_mean": float((w_eval > 1e-6).sum(axis=1).mean()), "locality_median": float(np.median(locality(nmf.components_)))},
        {"method": f"PCA-{k} (dense reference)", "test_r2": r2(r_eval, pca_k.inverse_transform(pca_k.transform(r_eval))),
         "nnz_mean": float(k), "locality_median": float(np.median(locality(pca_k.components_)))},
    ]
    return rows, pca_s, pca_k


def atom_label(atom: np.ndarray) -> str:
    """Clock window holding the atom's mass around its peak, e.g. '17:00-20:30'."""
    peak = int(atom.argmax())
    lo, hi = peak, peak
    mass = atom.sum()
    while atom[lo:hi + 1].sum() < 0.6 * mass and (lo > 0 or hi < 47):
        left = atom[lo - 1] if lo > 0 else -1
        right = atom[hi + 1] if hi < 47 else -1
        lo, hi = (lo - 1, hi) if left >= right else (lo, hi + 1)
    return f"{lo // 2:02d}:{30 * (lo % 2):02d}-{(hi + 1) // 2:02d}:{30 * ((hi + 1) % 2):02d}"


def atom_catalogue(atoms: np.ndarray, shares: np.ndarray, hh: np.ndarray, day: np.ndarray, info: pd.DataFrame,
                   cal: pd.DataFrame, is_train: np.ndarray) -> pd.DataFrame:
    """When, how often and how much each atom is used on train-household days, and how its use (active: at
    least 10% of the day's energy) moves with season, day type and equipment."""
    active = shares >= 0.10
    season = cal["season"].to_numpy()[day]
    workday = cal["workday"].to_numpy()[day]
    with_e = {e: info[e].to_numpy()[hh] == 1 for e in fluvius.EQUIPMENT}
    return pd.DataFrame({
        "atom": [f"A{i:02d}" for i in range(len(atoms))],
        "window": [atom_label(a) for a in atoms],
        "peak_time": peak_times(atoms),
        "locality": locality(atoms),
        "active_days_share": active[is_train].mean(axis=0),
        "mean_energy_share": shares[is_train].mean(axis=0),
        "winter_vs_summer_usage": active[is_train & (season == "Winter")].mean(axis=0)
        / np.maximum(active[is_train & (season == "Summer")].mean(axis=0), 1e-9),
        "workday_vs_nonworkday_usage": active[is_train & workday].mean(axis=0)
        / np.maximum(active[is_train & ~workday].mean(axis=0), 1e-9),
        **{f"{e}_vs_without_usage": active[is_train & with_e[e]].mean(axis=0)
           / np.maximum(active[is_train & ~with_e[e]].mean(axis=0), 1e-9) for e in fluvius.EQUIPMENT},
    })
