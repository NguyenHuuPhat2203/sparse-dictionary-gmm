"""E2 (CONFIRMATORY, see ../protocol.md): sparse activity atoms vs PCA / VQ / NMF on test households.

Fits every representation on days of train households, evaluates reconstruction on days of test
households, and caches atoms + codes of all days for E3-E5 in data/processed/sd_codes.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, PCA

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import encode, energy_shares, fit_dictionary, locality, r2, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
HOURS = np.arange(48) / 2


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


def plot_atoms(atoms: np.ndarray, cat: pd.DataFrame, alpha: float) -> None:
    """Atom catalogue figure: shape, peak time and share of days on which the atom is active."""
    k = len(atoms)
    ncol = 8
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 1.7 * nrow), sharex=True)
    for i, ax in enumerate(axes.flat):
        if i >= k:
            ax.axis("off")
            continue
        ax.fill_between(HOURS, atoms[i], color="tab:blue", alpha=0.7)
        ax.set_title(f"A{i:02d} peak {cat.peak_time[i]}\n{100 * cat.active_days_share[i]:.0f}% of days", fontsize=7)
        ax.set_xticks([0, 6, 12, 18, 24]); ax.tick_params(labelsize=6); ax.set_yticks([])
    fig.suptitle(f"{k} activity atoms (non-negative sparse dictionary, alpha={alpha:g})", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "atoms.png", dpi=150); plt.close(fig)


def plot_reconstruction(r_eval: np.ndarray, c_eval: np.ndarray, atoms: np.ndarray, pca_s: PCA, examples: np.ndarray) -> None:
    """Four test days: actual shape, sparse-code and PCA reconstructions."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.6), sharey=False)
    for ax, i in zip(axes, examples):
        ax.plot(HOURS, r_eval[i], color="k", lw=1.2, label="actual day")
        ax.plot(HOURS, c_eval[i] @ atoms, color="tab:blue", label="sparse code")
        ax.plot(HOURS, pca_s.inverse_transform(pca_s.transform(r_eval[i:i + 1]))[0], color="tab:gray", ls="--",
                label=f"PCA-{pca_s.n_components}")
        top = np.argsort(c_eval[i])[::-1][: int((c_eval[i] > 0).sum())]
        ax.set_title("atoms: " + ", ".join(f"A{j:02d}" for j in top[:5]), fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24])
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "reconstruction_examples.png", dpi=150); plt.close(fig)


def sample_days(info: pd.DataFrame, hh: np.ndarray, seed: int) -> tuple[np.random.Generator, np.ndarray, np.ndarray, np.ndarray]:
    """Fit days (train households) and evaluation days (test households); the generator then draws the
    reconstruction examples."""
    rng = np.random.default_rng(seed)
    is_train = info["split"].to_numpy()[hh] == "train"
    fit_rows = rng.choice(np.flatnonzero(is_train), 200_000, replace=False)
    eval_rows = rng.choice(np.flatnonzero(~is_train), 100_000, replace=False)
    return rng, is_train, fit_rows, eval_rows


def main(k: int, alpha: float, seed: int = 42) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kwh, hh, day, info, cal = lcl.load()
    r, _ = relative_shapes(kwh)
    rng, is_train, fit_rows, eval_rows = sample_days(info, hh, seed)
    r_fit, r_eval = r[fit_rows], r[eval_rows]

    t = time.perf_counter()
    atoms = fit_dictionary(r_fit, k, alpha, seed=seed, max_iter=30)
    timings = {"dictionary_fit_s": time.perf_counter() - t}
    t = time.perf_counter()
    codes = encode(r, atoms, alpha)
    timings["encode_all_days_s"] = time.perf_counter() - t
    np.savez_compressed(PROCESSED_DIR / "sd_codes.npz", atoms=atoms, codes=codes, alpha=alpha)

    c_eval = codes[eval_rows]
    s = max(1, int(round(float((codes[fit_rows] > 0).sum(axis=1).mean()))))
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
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "e2_reconstruction.csv", index=False)

    # Atom catalogue: when, how often, how much, and how usage moves with season / day type.
    shares = energy_shares(codes, atoms)
    active = shares >= 0.10
    season = cal["season"].to_numpy()[day]
    workday = cal["workday"].to_numpy()[day]
    cat = pd.DataFrame({
        "atom": [f"A{i:02d}" for i in range(k)],
        "window": [atom_label(a) for a in atoms],
        "peak_time": [f"{a.argmax() // 2:02d}:{30 * (a.argmax() % 2):02d}" for a in atoms],
        "locality": locality(atoms),
        "active_days_share": active[is_train].mean(axis=0),
        "mean_energy_share": shares[is_train].mean(axis=0),
        "winter_vs_summer_usage": active[is_train & (season == "Winter")].mean(axis=0)
        / np.maximum(active[is_train & (season == "Summer")].mean(axis=0), 1e-9),
        "workday_vs_nonworkday_usage": active[is_train & workday].mean(axis=0)
        / np.maximum(active[is_train & ~workday].mean(axis=0), 1e-9),
    })
    cat.to_csv(OUT / "e2_atoms.csv", index=False)

    plot_atoms(atoms, cat, alpha)

    fig, axes = plt.subplots(1, 6, figsize=(13, 1.9), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(HOURS, pca_k.components_[i], color="tab:gray")
        ax.axhline(0, color="k", lw=0.5); ax.set_title(f"PC{i + 1}", fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24]); ax.tick_params(labelsize=6); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / "pca_components.png", dpi=150); plt.close(fig)

    plot_reconstruction(r_eval, c_eval, atoms, pca_s, rng.choice(len(r_eval), 4, replace=False))

    result = {"K": k, "alpha": alpha, "seed": seed, "fit_days": len(fit_rows), "eval_days": len(eval_rows),
              "pca_s": s, "timings_s": timings, "table": rows,
              "nnz_all_days_mean": float((codes > 0).sum(axis=1).mean()),
              "explained_energy_share_mean": float(shares.sum(axis=1).mean())}
    (OUT / "e2_result.json").write_text(json.dumps(result, indent=2))
    print(table.to_string())
    print(cat.to_string())


def replot(seed: int = 42) -> None:
    """Redraw atoms.png and reconstruction_examples.png from the cached dictionary and codes."""
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    atoms, codes = sd["atoms"], sd["codes"]
    plot_atoms(atoms, pd.read_csv(OUT / "e2_atoms.csv", dtype={"peak_time": str}), float(sd["alpha"]))
    kwh, hh, _, info, _ = lcl.load()
    r, _ = relative_shapes(kwh)
    rng, _, fit_rows, eval_rows = sample_days(info, hh, seed)
    s = json.loads((OUT / "e2_result.json").read_text())["pca_s"]
    pca_s = PCA(n_components=s, random_state=seed).fit(r[fit_rows])
    plot_reconstruction(r[eval_rows], codes[eval_rows], atoms, pca_s, rng.choice(len(eval_rows), 4, replace=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--atoms", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the cached dictionary and codes")
    a = p.parse_args()
    if a.replot:
        replot()
    else:
        main(a.atoms, a.alpha)
