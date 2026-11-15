"""E3f (see ../protocol.md): agglomerative hierarchical clustering as the third clustering algorithm.

Fitted on the full-year fingerprints of 2013 train households (k = 2..10, four linkages); new
households are assigned to the nearest cluster centroid. Retest ARI (odd vs even ISO weeks) on 2013
and 2012 test households is compared with k-means fitted exactly as in E3. Ward is also timed on days.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
KS = range(2, 11)
SEEDS = range(5)
LINKAGES = ("ward", "complete", "average", "single")
MODELS = ("kmeans", *LINKAGES)
NAMES = {"kmeans": "k-means", "ward": "Ward", "complete": "complete linkage", "average": "average linkage",
         "single": "single linkage"}
COLORS = {"kmeans": "black", "ward": "tab:blue", "complete": "tab:green", "average": "tab:orange", "single": "tab:red"}
DAY_SIZES = (1_000, 10_000)
DAY_K = 10
MARGIN = 0.05


def experiment(folder: str):
    """Import another experiment's code/run.py as a module."""
    path = ROOT / "experiments" / folder / "code" / "run.py"
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def centroids(x: np.ndarray, k: int, link: str) -> np.ndarray:
    """Cluster centroids (k, d) of the agglomerative clustering of x."""
    lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(x)
    return np.stack([x[lab == j].mean(axis=0) for j in range(k)])


def nearest(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index of the nearest centroid for each row of x."""
    return ((x[:, None, :] - c[None]) ** 2).sum(axis=2).argmin(axis=1)


def gap_k(z: np.ndarray) -> int:
    """k in KS at the largest gap between successive merge heights (where the dendrogram is cut)."""
    h, n = z[:, 2], len(z) + 1
    return max(KS, key=lambda k: h[n - k] - h[n - k - 1])


def verdict(t: dict) -> str:
    return "supported" if t["ci_lo"] > -MARGIN else "refuted" if t["ci_hi"] < -MARGIN else "inconclusive"


def household_part() -> tuple[pd.DataFrame, dict, dict[str, np.ndarray]]:
    e3, e3c = experiment("e3-clustering"), experiment("e3c-replication-2012")
    reps13, info, _ = e3.representations()
    train = info["split"].to_numpy() == "train"
    acorn, tariff = info["acorn_group"].to_numpy()[~train], info["tariff"].to_numpy()[~train]
    reps12, info12 = e3c.fingerprints_2012()
    test12 = info12["split"].to_numpy() == "test"
    rows, tests, trees = [], {}, {}
    for rep in ("sparse", "raw"):
        scaler = StandardScaler().fit(reps13[rep]["full"][train])
        x = scaler.transform(reps13[rep]["full"][train])
        t13 = {v: scaler.transform(reps13[rep][v][~train]) for v in ("full", "odd", "even")}
        t12 = {v: scaler.transform(reps12[rep][v][test12]) for v in ("odd", "even")}
        labels = {(m, y): ([], []) for m in MODELS for y in ("2013", "2012")}
        for model in MODELS:
            for k in KS:
                for seed in SEEDS if model == "kmeans" else (None,):
                    fit_s = np.nan
                    if model == "kmeans":  # exactly as in E3
                        c = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x).cluster_centers_
                    else:
                        with threadpool_limits(limits=1):
                            t0 = time.perf_counter()
                            c = centroids(x, k, model)
                            fit_s = time.perf_counter() - t0
                    full = nearest(c, t13["full"])
                    l13 = nearest(c, t13["odd"]), nearest(c, t13["even"])
                    l12 = nearest(c, t12["odd"]), nearest(c, t12["even"])
                    for year, lab in (("2013", l13), ("2012", l12)):
                        labels[(model, year)][0].append(lab[0])
                        labels[(model, year)][1].append(lab[1])
                    share = np.bincount(full, minlength=k) / len(full)
                    rows.append({"rep": rep, "model": model, "k": k, "seed": seed, "fit_s_1t": fit_s,
                                 "retest_2013": adjusted_rand_score(*l13), "retest_2012": adjusted_rand_score(*l12),
                                 "largest_share": share.max(), "smallest_share": share.min(),
                                 "silhouette": silhouette_score(t13["full"], full) if share.max() < 1 else np.nan,
                                 "nmi_acorn": normalized_mutual_info_score(acorn, full),
                                 "nmi_tariff": normalized_mutual_info_score(tariff, full)})
            print(rep, model, flush=True)
        lab = {key: (np.array(o), np.array(e)) for key, (o, e) in labels.items()}
        for year in ("2013", "2012"):
            t = e3c.boot(lab[("ward", year)], lab[("kmeans", year)])
            tests[f"{rep}_{year}"] = {**t, "verdict": verdict(t)}
        trees[rep] = linkage(x, method="ward")
    return pd.DataFrame(rows), tests, trees


def day_part() -> tuple[pd.DataFrame, int]:
    """Ward on the first n train-household days of E3e's random order, one thread."""
    rows, n_all = [], 0
    for rep, x_all in experiment("e3e-compute-cost").day_features().items():
        n_all = len(x_all)
        for size in DAY_SIZES:
            x = x_all[:size]
            with threadpool_limits(limits=1):
                t0 = time.perf_counter()
                AgglomerativeClustering(n_clusters=DAY_K, linkage="ward").fit(x)
                fit_s = time.perf_counter() - t0
                tracemalloc.start()
                AgglomerativeClustering(n_clusters=DAY_K, linkage="ward").fit(x)
                peak_mb = tracemalloc.get_traced_memory()[1] / 2**20
                tracemalloc.stop()
            rows.append({"rep": rep, "model": "ward", "n": size, "d": x.shape[1], "k": DAY_K,
                         "fit_s_1t": fit_s, "peak_mb": peak_mb})
            print(rep, size, f"{fit_s:.2f} s, {peak_mb:.0f} MiB", flush=True)
    return pd.DataFrame(rows), n_all


def summarise(runs: pd.DataFrame, tests: dict, trees: dict[str, np.ndarray], day: pd.DataFrame, n_all: int) -> tuple[pd.DataFrame, dict]:
    summary = runs.groupby(["rep", "model"]).agg(
        retest_2013=("retest_2013", "mean"), retest_2012=("retest_2012", "mean"),
        largest_share_min=("largest_share", "min"), largest_share_max=("largest_share", "max"),
        silhouette=("silhouette", "mean"), nmi_acorn_max=("nmi_acorn", "max"), nmi_tariff_max=("nmi_tariff", "max"),
        fit_s_1t_median=("fit_s_1t", "median"), fit_s_1t_max=("fit_s_1t", "max"))
    chaining = {f"{rep}_{m}": bool((runs[(runs.rep == rep) & (runs.model == m)].largest_share > 0.9).all())
                for rep in ("sparse", "raw") for m in LINKAGES}
    result = {
        "kmeans_retest_2013_reproduces_e3": summary.xs("kmeans", level="model")["retest_2013"].to_dict(),
        "H7a_sparse_2013": tests["sparse_2013"], "H7b_sparse_2012": tests["sparse_2012"],
        "secondary_raw_2013": tests["raw_2013"], "secondary_raw_2012": tests["raw_2012"],
        "gap_k": {rep: gap_k(z) for rep, z in trees.items()},
        "largest_share_above_0.9_at_every_k": chaining,
        "summary": {f"{r}_{m}": row for (r, m), row in summary.to_dict(orient="index").items()},
        "day": day.to_dict(orient="records"),
        "all_train_days": {"n": n_all, "condensed_distance_gib": n_all * (n_all - 1) / 2 * 8 / 2**30},
    }
    return summary.reset_index(), result


def plot(runs: pd.DataFrame, z: np.ndarray, k_cut: int) -> None:
    """Ward dendrogram of the train households (sparse) and retest ARI by k on 2013 test households."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    h, n = z[:, 2], len(z) + 1
    cut = (h[n - k_cut] + h[n - k_cut - 1]) / 2
    dendrogram(z, ax=axes[0], truncate_mode="lastp", p=30, color_threshold=cut, no_labels=True,
               above_threshold_color="gray")
    axes[0].axhline(cut, color="black", ls="--", lw=0.8)
    axes[0].set_title(f"Ward, train households (sparse): last 30 merges, cut at k = {k_cut}", fontsize=9)
    axes[0].set_ylabel("merge height")
    g = runs[runs.rep == "sparse"].groupby(["model", "k"])["retest_2013"].mean().unstack(0)
    for m in MODELS:
        axes[1].plot(g.index, g[m], marker="o", ms=3, color=COLORS[m], label=NAMES[m])
    axes[1].set_title("2013 test households: ARI odd vs even weeks (sparse)", fontsize=9)
    axes[1].set_xlabel("number of clusters k"); axes[1].set_ylabel("ARI"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "dendrogram_and_retest.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs, tests, trees = household_part()
    runs.to_csv(OUT / "e3f_runs.csv", index=False)
    np.save(OUT / "ward_tree_sparse.npy", trees["sparse"])
    day, n_all = day_part()
    day.to_csv(OUT / "e3f_day.csv", index=False)
    summary, result = summarise(runs, tests, trees, day, n_all)
    summary.to_csv(OUT / "e3f_summary.csv", index=False)
    (OUT / "e3f_result.json").write_text(json.dumps(result, indent=2, default=float))
    plot(runs, trees["sparse"], result["gap_k"]["sparse"])
    print(summary.round(3).to_string())
    print(json.dumps({k: v for k, v in result.items() if k not in ("summary", "day")}, indent=2, default=float))


def replot() -> None:
    """Redraw dendrogram_and_retest.png from the saved runs and Ward tree."""
    result = json.loads((OUT / "e3f_result.json").read_text())
    plot(pd.read_csv(OUT / "e3f_runs.csv"), np.load(OUT / "ward_tree_sparse.npy"), result["gap_k"]["sparse"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
