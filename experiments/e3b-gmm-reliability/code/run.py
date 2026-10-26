"""E3b (EXPLORATORY, see ../protocol.md): covariance shape, core/halo spread and posterior confidence
as explanations of why GMM segments flip more than k-means segments between odd and even weeks."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parents[1] / "results"
E3 = Path(__file__).resolve().parents[2] / "e3-clustering" / "code" / "run.py"
KS = range(2, 11)
SEEDS = range(5)
COVS = ("spherical", "diag", "tied", "full")
BINS = [0.5, 0.6, 0.8, 0.9, 1.0001]


def _e3():
    spec = importlib.util.spec_from_file_location("e3run", E3)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spread_ratio(covs: list[np.ndarray]) -> float:
    """Geometric-mean std of the broadest component / of the tightest one."""
    d = covs[0].shape[0]
    logdets = [np.linalg.slogdet(c + 1e-6 * np.eye(d))[1] for c in covs]
    return float(np.exp((max(logdets) - min(logdets)) / (2 * d)))


def full_covs(gmm: GaussianMixture, d: int) -> list[np.ndarray]:
    c = gmm.covariances_
    if gmm.covariance_type == "full":
        return list(c)
    if gmm.covariance_type == "diag":
        return [np.diag(v) for v in c]
    if gmm.covariance_type == "spherical":
        return [v * np.eye(d) for v in c]
    return [c] * gmm.n_components


def kmeans_margin(km: KMeans, x: np.ndarray) -> np.ndarray:
    d = np.sort(km.transform(x), axis=1)
    return (d[:, 1] - d[:, 0]) / (d[:, 1] + d[:, 0])


def plot(df: pd.DataFrame, flip_table: pd.DataFrame) -> None:
    """Retest ARI by covariance type and flip rate by maximum posterior."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, rep in zip(axes, ("sparse", "raw")):
        g = df[df.rep == rep].groupby(["model", "k"])["retest_test"].mean().unstack(0)
        for model in ("kmeans", *COVS):
            ax.plot(g.index, g[model], marker="o", label=model, lw=2 if model in ("kmeans", "tied") else 1)
        ax.set_title(f"ARI odd vs even weeks, test households ({rep})"); ax.set_xlabel("k")
    axes[0].set_ylabel("ARI"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "retest_by_covariance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    for (rep, model), g in flip_table[flip_table.model.isin(["tied", "full"])].groupby(["rep", "model"]):
        ax.plot(g["bin"].astype(str), g["mean"], marker="o", label=f"GMM {model} ({rep})")
    ax.set_xlabel("maximum posterior probability (full year)"); ax.set_ylabel("share switching segment, odd vs even")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "flip_by_posterior.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reps, info, _ = _e3().representations()
    train = info["split"].to_numpy() == "train"
    rows, flips = [], []
    for rep, views in reps.items():
        scaler = StandardScaler().fit(views["full"][train])
        x = {v: scaler.transform(views[v]) for v in views}
        d = x["full"].shape[1]
        for k in KS:
            for seed in SEEDS:
                for model in ("kmeans", *COVS):
                    if model == "kmeans":
                        m = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x["full"][train])
                        conf = kmeans_margin(m, x["full"][~train])
                        lab_tr = m.labels_
                        covs = [np.cov(x["full"][train][lab_tr == j].T) for j in range(k) if (lab_tr == j).sum() > d]
                    else:
                        m = GaussianMixture(n_components=k, covariance_type=model, n_init=3, random_state=seed).fit(x["full"][train])
                        conf = m.predict_proba(x["full"][~train]).max(axis=1)
                        covs = full_covs(m, d)
                    lab = {(s, v): m.predict(x[v][mask]) for s, mask in (("train", train), ("test", ~train))
                           for v in ("odd", "even")}
                    keep = conf >= np.quantile(conf, 0.2)
                    rows.append({
                        "rep": rep, "k": k, "seed": seed, "model": model,
                        "retest_train": adjusted_rand_score(lab[("train", "odd")], lab[("train", "even")]),
                        "retest_test": adjusted_rand_score(lab[("test", "odd")], lab[("test", "even")]),
                        "retest_test_top80": adjusted_rand_score(lab[("test", "odd")][keep], lab[("test", "even")][keep]),
                        "spread_ratio": spread_ratio(covs) if len(covs) > 1 else np.nan,
                    })
                    if model != "kmeans":
                        flips.append(pd.DataFrame({"rep": rep, "k": k, "seed": seed, "model": model, "max_post": conf,
                                                   "flip": lab[("test", "odd")] != lab[("test", "even")]}))
            print(rep, k, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e3b_runs.csv", index=False)
    summary = df.groupby(["rep", "model"])[["retest_train", "retest_test", "retest_test_top80", "spread_ratio"]].mean()
    summary.to_csv(OUT / "e3b_summary.csv")
    at2 = df[df.k == 2].groupby(["rep", "model"])["spread_ratio"].mean()

    fl = pd.concat(flips)
    fl["bin"] = pd.cut(fl["max_post"], BINS, right=False, labels=["0.5-0.6", "0.6-0.8", "0.8-0.9", "0.9-1.0"])
    flip_table = fl.groupby(["rep", "model", "bin"], observed=True)["flip"].agg(["mean", "size"]).reset_index()
    flip_table.to_csv(OUT / "e3b_flip_by_posterior.csv", index=False)

    plot(df, flip_table)

    result = {"mean_over_k": {f"{r}_{m}": v for (r, m), v in summary.to_dict(orient="index").items()},
              "spread_ratio_k2": {f"{r}_{m}": float(v) for (r, m), v in at2.items()},
              "flip_by_posterior": flip_table.to_dict(orient="records")}
    (OUT / "e3b_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(summary.to_string())
    print(at2.to_string())
    print(flip_table.to_string())


def replot() -> None:
    """Redraw the figures from e3b_runs.csv and e3b_flip_by_posterior.csv."""
    plot(pd.read_csv(OUT / "e3b_runs.csv"), pd.read_csv(OUT / "e3b_flip_by_posterior.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
