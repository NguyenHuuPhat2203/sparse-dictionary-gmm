"""E3e (CONFIRMATORY, see ../protocol.md): compute cost of k-means vs GMM.

Part A times the exact E3/E3b fits on household fingerprints. Part B fits train-household days
(k = 10, one initialisation, n = 1e3 .. all). One thread unless noted; peak memory comes from a
separate tracemalloc pass."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import time
import tracemalloc
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import energy_shares, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
MODELS = ("kmeans", "spherical", "diag", "tied", "full")
NAMES = {"kmeans": "k-means", "spherical": "GMM spherical", "diag": "GMM diag", "tied": "GMM tied", "full": "GMM full"}
COLORS = {"kmeans": "black", "spherical": "tab:green", "diag": "tab:orange", "tied": "tab:blue", "full": "tab:red"}
KS = range(2, 11)
SEEDS = range(5)
DAY_SIZES = (1_000, 10_000, 100_000, None)  # None = all train-household days (seed 0 only)
DAY_SEEDS = range(3)
DAY_K = 10
EM_ITERS = 10


def make(model: str, k: int, seed: int, n_init: int):
    if model == "kmeans":
        return KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    return GaussianMixture(n_components=k, covariance_type=model, n_init=n_init, random_state=seed)


def n_params(model: str, k: int, d: int) -> int:
    cov = {"kmeans": 0, "spherical": k, "diag": k * d, "tied": d * (d + 1) // 2, "full": k * d * (d + 1) // 2}
    return k * d + cov[model] + (0 if model == "kmeans" else k - 1)


def timed(fn, threads: int | None) -> tuple[float, float]:
    """Wall and CPU seconds of fn() under a thread limit (None = all threads)."""
    with threadpool_limits(limits=threads):
        wall, cpu = time.perf_counter(), time.process_time()
        fn()
        return time.perf_counter() - wall, time.process_time() - cpu


def peak_mb(est, x: np.ndarray) -> float:
    """Peak memory traced while fitting with one thread, MiB."""
    with threadpool_limits(limits=1):
        tracemalloc.start()
        est.fit(x)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return peak / 2**20


def em_iter_s(gmm: GaussianMixture, x: np.ndarray) -> float:
    """Seconds per EM iteration: EM_ITERS more iterations from the fitted parameters (no init)."""
    gmm.set_params(warm_start=True, max_iter=EM_ITERS, tol=0.0)
    return timed(lambda: gmm.fit(x), 1)[0] / EM_ITERS


def household_part() -> pd.DataFrame:
    """The E3/E3b grid: standardised train fingerprints, k-means n_init=10, GMM n_init=3."""
    spec = importlib.util.spec_from_file_location("e3run", ROOT / "experiments" / "e3-clustering" / "code" / "run.py")
    e3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e3)
    reps, info, _ = e3.representations()
    train = info["split"].to_numpy() == "train"
    rows = []
    for rep, views in reps.items():
        x = StandardScaler().fit_transform(views["full"][train])
        for model in MODELS:  # warm-up: the first fit pays one-off thread-pool start-up
            make(model, 2, 0, 1).fit(x)
        for k in KS:
            for model in MODELS:
                n_init = 10 if model == "kmeans" else 3
                for seed in SEEDS:
                    est = make(model, k, seed, n_init)
                    row = {"rep": rep, "model": model, "k": k, "seed": seed, "n": len(x), "d": x.shape[1],
                           "fit_s_1t": timed(lambda: est.fit(x), 1)[0], "n_iter": int(est.n_iter_)}
                    if seed == 0:
                        row["fit_s_all"], row["cpu_s_all"] = timed(lambda: make(model, k, 0, n_init).fit(x), None)
                        row["peak_mb"] = peak_mb(make(model, k, 0, n_init), x)
                    rows.append(row)
        print(rep, "households done", flush=True)
    return pd.DataFrame(rows)


def day_features() -> dict[str, np.ndarray]:
    """Standardised features of train-household days in a fixed random order (subsets are prefixes)."""
    kwh, hh, _, info, _ = lcl.load()
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    train_day = (info["split"].to_numpy() == "train")[hh]
    feats = {"sparse": np.sqrt(energy_shares(sd["codes"][train_day], sd["atoms"])),
             "raw": relative_shapes(kwh[train_day])[0]}
    order = np.random.default_rng(0).permutation(int(train_day.sum()))
    return {rep: StandardScaler().fit_transform(v.astype(np.float64))[order] for rep, v in feats.items()}


def day_part() -> pd.DataFrame:
    """Train-household days, k = DAY_K, one initialisation per fit."""
    rows = []
    for rep, x_all in day_features().items():
        for size in DAY_SIZES:
            x = x_all[:size]
            for model in MODELS:
                for seed in DAY_SEEDS if size else (0,):
                    est = make(model, DAY_K, seed, 1)
                    row = {"rep": rep, "model": model, "n": len(x), "d": x.shape[1], "k": DAY_K, "seed": seed}
                    try:
                        row["fit_s_1t"] = timed(lambda: est.fit(x), 1)[0]
                    except ValueError as e:  # ill-defined covariance: a result, so it is recorded
                        rows.append({**row, "error": str(e)[:150]})
                        continue
                    row["n_iter"] = int(est.n_iter_)
                    row["max_iter_hit"] = bool(est.n_iter_ >= est.max_iter)
                    row["predict_s_1t"] = timed(lambda: est.predict(x), 1)[0]
                    row["iter_s_1t"] = row["fit_s_1t"] / est.n_iter_ if model == "kmeans" else em_iter_s(est, x)
                    if seed == 0:
                        row["fit_s_all"], row["cpu_s_all"] = timed(lambda: make(model, DAY_K, 0, 1).fit(x), None)
                        mem = make(model, DAY_K, 0, 1)
                        row["peak_mb"] = peak_mb(mem if model == "kmeans" else mem.set_params(max_iter=2), x)
                    rows.append(row)
                    print(rep, len(x), model, seed, f"{row['fit_s_1t']:.2f}s", row["n_iter"], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "e3e_day.csv", index=False)  # partial results survive a crash
    return pd.DataFrame(rows)


def summarise(hh: pd.DataFrame, day: pd.DataFrame) -> dict:
    e2 = json.loads((ROOT / "experiments" / "e2-dictionary" / "results" / "e2_result.json").read_text())
    household = hh.groupby(["rep", "model"]).agg(
        fit_s_median=("fit_s_1t", "median"), fit_s_max=("fit_s_1t", "max"), fit_s_total=("fit_s_1t", "sum"),
        n_iter_median=("n_iter", "median"), fit_s_all_median=("fit_s_all", "median"),
        cpu_s_all_median=("cpu_s_all", "median"), peak_mb_median=("peak_mb", "median"))
    by_n = day.groupby(["rep", "model", "n"]).agg(
        fit_s=("fit_s_1t", "median"), n_iter=("n_iter", "median"), iter_s=("iter_s_1t", "median"),
        predict_s=("predict_s_1t", "median"), fit_s_all=("fit_s_all", "median"),
        cpu_s_all=("cpu_s_all", "median"), peak_mb=("peak_mb", "median"))
    big = day[day.n == day.n.max()].set_index(["rep", "model"])

    def ratio(rep: str, model: str, col: str) -> float:
        return float(big.loc[(rep, model), col] / big.loc[(rep, "kmeans"), col])

    reps = ("sparse", "raw")
    hyp = {
        "H6a": {"max_fit_s": float(hh.fit_s_1t.max()), "grid_total_s": float(hh.fit_s_1t.sum()),
                "dictionary_fit_s": e2["timings_s"]["dictionary_fit_s"]},
        "H6b": {f"{r}_{m}_iter_ratio": ratio(r, m, "iter_s_1t") for r in reps for m in MODELS[1:]},
        "H6c": {f"{r}_full_iter_ratio": ratio(r, "full", "iter_s_1t") for r in reps},
        "H6d": {f"{r}_full_peak_ratio": ratio(r, "full", "peak_mb") for r in reps},
    }
    hyp["H6a"]["holds"] = hyp["H6a"]["max_fit_s"] < 1 and hyp["H6a"]["grid_total_s"] < hyp["H6a"]["dictionary_fit_s"]
    b = hyp["H6b"]
    b["holds"] = all(b[f"{r}_{m}_iter_ratio"] >= 5 for r in reps for m in ("tied", "full")) and all(
        b[f"{r}_{m}_iter_ratio"] < b[f"{r}_full_iter_ratio"] for r in reps for m in ("spherical", "diag"))
    hyp["H6c"]["holds"] = hyp["H6c"]["raw_full_iter_ratio"] > hyp["H6c"]["sparse_full_iter_ratio"]
    hyp["H6d"]["holds"] = all(v > 1 for v in hyp["H6d"].values())
    return {
        "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
                "thread_pools": [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads")} for p in threadpool_info()]},
        "hypotheses": hyp,
        "household": household.reset_index().to_dict(orient="records"),
        "day": by_n.reset_index().to_dict(orient="records"),
        "n_params_k10": {f"{m}_d{d}": n_params(m, 10, d) for m in MODELS for d in (24, 48)},
    }


def plot(hh: pd.DataFrame, day: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, rep in zip(axes, ("sparse", "raw")):
        sub = hh[hh.rep == rep]
        for m in MODELS:
            t = sub[sub.model == m].groupby("k").fit_s_1t.median() * 1000
            ax.plot(t.index, t.values, marker="o", ms=3, color=COLORS[m], label=NAMES[m])
        ax.set_yscale("log"); ax.set_xlabel("number of clusters k"); ax.set_title(f"{rep} (d = {sub.d.iloc[0]})")
    axes[0].set_ylabel("fit time (ms, 1 thread)"); axes[0].legend(fontsize=7)
    fig.suptitle("Household level: 942 train households; k-means n_init=10, GMM n_init=3 (median of 5 seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "compute_household.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey="row")
    for j, rep in enumerate(("sparse", "raw")):
        sub = day[day.rep == rep]
        for m in MODELS:
            g = sub[sub.model == m].groupby("n")
            t, p = g.fit_s_1t.median(), g.peak_mb.median()
            axes[0, j].plot(t.index, t.values, marker="o", ms=3, color=COLORS[m], label=NAMES[m])
            axes[1, j].plot(p.index, p.values, marker="o", ms=3, color=COLORS[m])
        axes[0, j].set_title(f"{rep} (d = {sub.d.iloc[0]}), k = {DAY_K}, 1 initialisation")
        axes[1, j].set_xlabel("number of days n")
    for ax in axes.flat:
        ax.set_xscale("log"); ax.set_yscale("log")
    axes[0, 0].set_ylabel("fit time (s, 1 thread)"); axes[1, 0].set_ylabel("peak memory (MiB)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "compute_scaling.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", ConvergenceWarning)  # convergence is recorded per fit instead
    hh = household_part()
    hh.to_csv(OUT / "e3e_household.csv", index=False)
    print(hh.groupby(["rep", "model"])[["fit_s_1t", "n_iter", "peak_mb"]].median().to_string(), flush=True)
    day = day_part()
    result = summarise(hh, day)
    plot(hh, day)
    (OUT / "e3e_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result["hypotheses"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved timings (no refit)")
    if p.parse_args().replot:
        plot(pd.read_csv(OUT / "e3e_household.csv"), pd.read_csv(OUT / "e3e_day.csv"))
    else:
        main()
