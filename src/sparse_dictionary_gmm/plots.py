"""Figures of the experiments, written straight into the report's figure folder (latex/figures) so that
latex/ compiles on its own (Overleaf). Each function takes what it draws and an optional output folder."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.equipment import SET_NAMES, TARGET_NAMES, TARGETS
from sparse_dictionary_gmm.segments import COVS, LINKS, CLUSTERERS
from sparse_dictionary_gmm.settings import FIGURES_DIR

HOURS = np.arange(48) / 2
REP_NAMES = {"sparse": "atom fingerprint", "raw": "curve fingerprint"}
CLUSTERER_NAMES = {"kmeans": "k-means", **{c: f"GMM {c}" for c in COVS}, "ward": "Ward",
                   **{l: f"{l} linkage" for l in LINKS[1:]}}
COV_COLORS = {"spherical": "tab:green", "diag": "tab:orange", "tied": "tab:blue", "full": "tab:red"}


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def shape_by_equipment(r: np.ndarray, eq: dict[str, np.ndarray], out: Path = FIGURES_DIR) -> None:
    """Mean relative shape of days of households with and without each equipment (E1)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), sharey=True)
    for ax, e in zip(axes, fluvius.EQUIPMENT):
        for flag, color in ((True, "tab:red"), (False, "tab:blue")):
            m = eq[e] == flag
            ax.plot(HOURS, r[m].mean(axis=0), color=color,
                    label=f"{'with' if flag else 'without'} {fluvius.EQUIPMENT_NAMES[e]}")
        ax.set_xticks(range(0, 25, 6)); ax.set_xlabel("local time (h)"); ax.legend(fontsize=8)
    axes[0].set_ylabel("mean relative load")
    _save(fig, out, "shape_by_equipment.png")


def shape_by_season(r: np.ndarray, season: np.ndarray, workday: np.ndarray, out: Path = FIGURES_DIR) -> None:
    """Mean relative shape by season, workdays and non-workdays (E1)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, (flag, title) in zip(axes, ((True, "workdays"), (False, "non-workdays"))):
        for s, color in zip(("Winter", "Spring", "Summer", "Autumn"), ("tab:blue", "tab:green", "tab:red", "tab:orange")):
            m = (season == s) & (workday == flag)
            ax.plot(HOURS, r[m].mean(axis=0), color=color, label=s)
        ax.set_title(title, fontsize=10); ax.set_xticks(range(0, 25, 6)); ax.set_xlabel("local time (h)")
    axes[0].set_ylabel("mean relative load"); axes[1].legend(fontsize=8)
    _save(fig, out, "shape_by_season_daytype.png")


def kwh_vs_temperature(bins: dict[str, pd.Series], out: Path = FIGURES_DIR) -> None:
    """Mean daily import per temperature bin, with and without a heat pump (E1; fluvius.temperature_bins)."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for label, color in (("with heat pump", "tab:red"), ("without heat pump", "tab:blue")):
        ax.plot(bins[label].index, bins[label].to_numpy(), marker="o", color=color, label=label)
    ax.set_xlabel("daily mean temperature (degC)"); ax.set_ylabel("mean daily import (kWh)"); ax.legend(fontsize=8)
    _save(fig, out, "kwh_vs_temperature.png")


def atoms(atoms: np.ndarray, cat: pd.DataFrame, alpha: float, out: Path = FIGURES_DIR) -> None:
    """Atom catalogue: shape, peak time and share of days on which the atom is active (E2)."""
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
    _save(fig, out, "atoms.png")


def reconstruction(r_eval: np.ndarray, c_eval: np.ndarray, atoms: np.ndarray, pca_s, examples: np.ndarray,
                   out: Path = FIGURES_DIR) -> None:
    """Four test days: actual shape, sparse-code and PCA reconstructions (E2)."""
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
    _save(fig, out, "reconstruction_examples.png")


def pca_components(pca, out: Path = FIGURES_DIR) -> None:
    """The first six principal components of the day shapes (E2)."""
    fig, axes = plt.subplots(1, 6, figsize=(13, 1.9), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(HOURS, pca.components_[i], color="tab:gray")
        ax.axhline(0, color="k", lw=0.5); ax.set_title(f"PC{i + 1}", fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24]); ax.tick_params(labelsize=6); ax.set_yticks([])
    _save(fig, out, "pca_components.png")


def retest_and_size(runs: pd.DataFrame, out: Path = FIGURES_DIR) -> None:
    """Retest ARI and share of the largest cluster by k for every clustering method (E3)."""
    summary = runs.groupby(["rep", "model", "k"])[["retest", "largest_share"]].mean().reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, rep in enumerate(("sparse", "raw")):
        for model in CLUSTERERS:
            g = summary[(summary.rep == rep) & (summary.model == model)]
            style = dict(marker="o", ms=3, lw=2 if model in ("kmeans", "tied", "full", "ward") else 1,
                         ls="--" if model in LINKS else "-")
            axes[0, col].plot(g.k, g.retest, label=CLUSTERER_NAMES[model], **style)
            axes[1, col].plot(g.k, g.largest_share, label=CLUSTERER_NAMES[model], **style)
        axes[0, col].set_title(f"{REP_NAMES[rep]}: ARI odd vs even weeks (test households)", fontsize=10)
        axes[1, col].set_title(f"{REP_NAMES[rep]}: share of the largest cluster", fontsize=10)
        axes[1, col].set_xlabel("number of clusters k")
    axes[0, 0].set_ylabel("ARI"); axes[1, 0].set_ylabel("share of test households")
    axes[0, 1].legend(fontsize=7, ncol=2)
    _save(fig, out, "retest_and_size.png")


def cv_bic(cv: pd.DataFrame, selected: dict, out: Path = FIGURES_DIR) -> None:
    """Held-out BIC of the GridSearchCV grid, the selected configuration circled (E4)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, rep in zip(axes, ("sparse", "raw")):
        sub = cv[cv.rep == rep]
        for cov in COVS:
            g = sub[sub["cov"] == cov].sort_values("k")
            ax.plot(g.k, g.heldout_bic, marker="o", ms=3, color=COV_COLORS[cov], label=f"GMM {cov}")
        sel = selected[rep]
        best = sub[(sub.k == sel["k"]) & (sub["cov"] == sel["cov"])].heldout_bic.item()
        ax.scatter([sel["k"]], [best], s=140, facecolors="none", edgecolors="k", zorder=3, label="selected")
        ax.set_title(REP_NAMES[rep], fontsize=10); ax.set_xlabel("number of clusters k")
        ax.set_ylabel("held-out BIC (mean of 5 folds)"); ax.legend(fontsize=7)
    _save(fig, out, "cv_bic.png")


def segments(post: np.ndarray, raw: np.ndarray, rows: list[dict], out: Path = FIGURES_DIR) -> None:
    """Mean relative shape of each segment against all households (E4; rows from describe_segments)."""
    seg, k = post.argmax(axis=1), post.shape[1]
    ncol = min(k, 5)
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.8 * ncol, 2.6 * nrow), sharey=True, sharex=True, squeeze=False)
    for j, ax in enumerate(axes.flat):
        if j >= k:
            ax.axis("off")
            continue
        row = rows[j]
        ax.plot(HOURS, raw[seg == j].mean(axis=0), color="tab:blue")
        ax.plot(HOURS, raw.mean(axis=0), color="gray", ls="--", lw=0.8)
        ax.set_title(f"S{j}: {row['share']:.0%} of households, {row['mean_daily_kwh']:.1f} kWh/day\n"
                     + ", ".join(t.split()[0] for t in row["top_atoms"]), fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24])
    for ax in axes[:, 0]:
        ax.set_ylabel("mean relative load")
    _save(fig, out, "segments.png")


def equipment(best: pd.DataFrame, importance: dict, sets: list[str], out: Path = FIGURES_DIR) -> None:
    """Test AUC of the best model per feature set, and the permutation importance of the best model (E6)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    width = 0.38
    for i, target in enumerate(TARGETS):
        b = best[best.target == target].set_index("features").loc[list(sets)]
        axes[0].barh(np.arange(len(sets)) + (i - 0.5) * width, b.test_auc, height=width, label=TARGET_NAMES[target])
    axes[0].set_yticks(range(len(sets)), [SET_NAMES[s] for s in sets]); axes[0].invert_yaxis()
    axes[0].set_xlim(0.5, 1); axes[0].set_xlabel("test AUC (best model per feature set)"); axes[0].legend(fontsize=8)
    for ax, target in zip(axes[1:], TARGETS):
        imp = pd.Series(importance[target]).sort_values().tail(10)
        ax.barh(imp.index, imp.to_numpy(), color="tab:gray")
        ax.set_title(f"{TARGET_NAMES[target]}: {importance[target + '_model']}", fontsize=9)
        ax.set_xlabel("drop in test AUC when shuffled"); ax.tick_params(axis="y", labelsize=7)
    _save(fig, out, "e6_equipment.png")
