"""E3c (CONFIRMATORY, see ../protocol.md): do GMM-tied segments stay more reliable than k-means on
2012 data never used before? Models are fitted on 2013 train fingerprints and frozen."""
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

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import encode, energy_shares, household_mean, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
E3 = Path(__file__).resolve().parents[2] / "e3-clustering" / "code" / "run.py"
KS = range(2, 11)
SEEDS = range(5)
MODELS = ("kmeans", "tied", "full")


def fingerprints_2012() -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    kwh, hh, day, info, cal = lcl.load(2012)
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    r, _ = relative_shapes(kwh)
    shares = energy_shares(encode(r, sd["atoms"], float(sd["alpha"])), sd["atoms"])
    odd = (cal["date"].dt.isocalendar().week.to_numpy() % 2 == 1)[day]
    n = len(info)
    reps = {}
    for name, values, transform in (("sparse", shares, np.sqrt), ("raw", r, lambda v: v)):
        reps[name] = {"full": transform(household_mean(values, hh, n)),
                      "odd": transform(household_mean(values[odd], hh[odd], n)),
                      "even": transform(household_mean(values[~odd], hh[~odd], n))}
    return reps, info


def fit(model: str, k: int, seed: int, x: np.ndarray):
    if model == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    return GaussianMixture(n_components=k, covariance_type=model, n_init=3, random_state=seed).fit(x)


def mean_retest(odd: np.ndarray, even: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Retest ARI averaged over all (k, seed) label arrays (rows)."""
    if idx is None:
        return float(np.mean([adjusted_rand_score(o, e) for o, e in zip(odd, even)]))
    return float(np.mean([adjusted_rand_score(o[idx], e[idx]) for o, e in zip(odd, even)]))


def boot(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(0)
    n = a[0].shape[1]
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(mean_retest(*a, i) - mean_retest(*b, i))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": mean_retest(*a) - mean_retest(*b), "ci_lo": float(lo), "ci_hi": float(hi)}


def plot(df: pd.DataFrame) -> None:
    """Retest ARI on 2012 test households by k, one panel per fingerprint."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, rep in zip(axes, ("sparse", "raw")):
        g = df[df.rep == rep].groupby(["model", "k"])["retest_2012"].mean().unstack(0)
        for m, c in zip(MODELS, ("tab:orange", "tab:green", "tab:blue")):
            ax.plot(g.index, g[m], marker="o", color=c, label="k-means" if m == "kmeans" else f"GMM {m}")
        ax.set_title(f"2012, test households: ARI odd vs even weeks ({rep})"); ax.set_xlabel("k")
    axes[0].set_ylabel("ARI"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "retest_2012.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("e3run", E3)
    e3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e3)
    reps13, info13, _ = e3.representations()
    train13 = info13["split"].to_numpy() == "train"
    reps12, info12 = fingerprints_2012()
    test12 = info12["split"].to_numpy() == "test"
    result = {"households_2012": int(len(info12)), "test_households_2012": int(test12.sum())}
    rows = []
    for rep in ("sparse", "raw"):
        scaler = StandardScaler().fit(reps13[rep]["full"][train13])
        x13 = scaler.transform(reps13[rep]["full"][train13])
        x12 = {v: scaler.transform(reps12[rep][v][test12]) for v in ("full", "odd", "even")}
        labels = {m: {"odd": [], "even": []} for m in MODELS}
        confident = []
        for k in KS:
            for seed in SEEDS:
                for m in MODELS:
                    model = fit(m, k, seed, x13)
                    lo, le = model.predict(x12["odd"]), model.predict(x12["even"])
                    labels[m]["odd"].append(lo)
                    labels[m]["even"].append(le)
                    rows.append({"rep": rep, "model": m, "k": k, "seed": seed, "retest_2012": adjusted_rand_score(lo, le)})
                    if m == "tied":
                        post = model.predict_proba(x12["full"]).max(axis=1)
                        confident.append(pd.DataFrame({"max_post": post, "flip": lo != le}))
            print(rep, k, flush=True)
        lab = {m: (np.array(v["odd"]), np.array(v["even"])) for m, v in labels.items()}
        conf = pd.concat(confident)
        result[rep] = {
            "mean_retest": {m: mean_retest(*lab[m]) for m in MODELS},
            "tied_minus_kmeans": boot(lab["tied"], lab["kmeans"]),
            "full_minus_kmeans": boot(lab["full"], lab["kmeans"]),
            "tied_flip_rate_post_ge_0.9": float(conf.loc[conf.max_post >= 0.9, "flip"].mean()),
            "tied_share_post_ge_0.9": float((conf.max_post >= 0.9).mean()),
            "tied_flip_rate_post_lt_0.9": float(conf.loc[conf.max_post < 0.9, "flip"].mean()),
        }
        print(rep, json.dumps(result[rep], indent=1), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e3c_runs.csv", index=False)
    (OUT / "e3c_result.json").write_text(json.dumps(result, indent=2))

    plot(df)


def replot() -> None:
    """Redraw retest_2012.png from e3c_runs.csv."""
    plot(pd.read_csv(OUT / "e3c_runs.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
