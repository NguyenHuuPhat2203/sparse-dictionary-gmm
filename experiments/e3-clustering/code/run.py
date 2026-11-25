"""E3 (CONFIRMATORY, see ../protocol.md): k-means, GMM (four covariance types) and agglomerative clustering
(four linkages) of households, compared by the stability of the assignment between odd and even weeks."""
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
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.segments import retest_boot, verdict

OUT = Path(__file__).resolve().parents[1] / "results"
KS = range(2, 11)
SEEDS = range(5)
COVS = ("spherical", "diag", "tied", "full")
LINKS = ("ward", "complete", "average", "single")
MODELS = ("kmeans", *COVS, *LINKS)
NAMES = {"kmeans": "k-means", **{c: f"GMM {c}" for c in COVS}, "ward": "Ward",
         **{l: f"{l} linkage" for l in LINKS[1:]}}
REP_NAMES = {"sparse": "atom fingerprint", "raw": "curve fingerprint"}
HYPOTHESES = {"H2": ("full", 0.0), "H3": ("tied", 0.05), "H4": ("ward", 0.05)}


def hypotheses(tests: dict) -> dict:
    """H2 predicts a negative difference (interval below 0: supported); H3 and H4 predict a difference not
    below -0.05 (interval above -0.05: supported)."""
    out = {}
    for h, (m, margin) in HYPOTHESES.items():
        t = tests[f"sparse_{m}_minus_kmeans"]
        if h == "H2":
            v = "supported" if t["ci_hi"] < 0 else "refuted" if t["ci_lo"] > 0 else "inconclusive"
        else:
            v = verdict(t, margin)
        out[h] = {**t, "margin": margin, "verdict": v}
    return out


def icl(gmm: GaussianMixture, x: np.ndarray) -> float:
    """Integrated completed likelihood (Biernacki et al. 2000): BIC + 2 * classification entropy."""
    tau = gmm.predict_proba(x)
    return gmm.bic(x) - 2 * float((tau * np.log(np.clip(tau, 1e-300, None))).sum())


def nearest(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    return ((x[:, None, :] - c[None]) ** 2).sum(axis=2).argmin(axis=1)


def fit(model: str, k: int, seed: int | None, x: np.ndarray):
    """Fitted model and a function assigning new rows to its clusters."""
    if model == "kmeans":
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        return km, km.predict
    if model in COVS:
        g = GaussianMixture(n_components=k, covariance_type=model, n_init=3, random_state=seed).fit(x)
        return g, g.predict
    lab = AgglomerativeClustering(n_clusters=k, linkage=model).fit_predict(x)
    c = np.stack([x[lab == j].mean(axis=0) for j in range(k)])
    return c, lambda z: nearest(c, z)


def plot(runs: pd.DataFrame) -> None:
    summary = runs.groupby(["rep", "model", "k"])[["retest", "largest_share"]].mean().reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, rep in enumerate(("sparse", "raw")):
        for model in MODELS:
            g = summary[(summary.rep == rep) & (summary.model == model)]
            style = dict(marker="o", ms=3, lw=2 if model in ("kmeans", "tied", "full", "ward") else 1,
                         ls="--" if model in LINKS else "-")
            axes[0, col].plot(g.k, g.retest, label=NAMES[model], **style)
            axes[1, col].plot(g.k, g.largest_share, label=NAMES[model], **style)
        axes[0, col].set_title(f"{REP_NAMES[rep]}: ARI odd vs even weeks (test households)", fontsize=10)
        axes[1, col].set_title(f"{REP_NAMES[rep]}: share of the largest cluster", fontsize=10)
        axes[1, col].set_xlabel("number of clusters k")
    axes[0, 0].set_ylabel("ARI"); axes[1, 0].set_ylabel("share of test households")
    axes[0, 1].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "retest_and_size.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reps, info, _ = fingerprints()
    train = info["split"].to_numpy() == "train"
    sample = info["sample"].to_numpy()[~train]
    rows, flips, tests = [], [], {}
    for rep in ("sparse", "raw"):
        scaler = StandardScaler().fit(reps[rep]["full"][train])
        x = scaler.transform(reps[rep]["full"][train])
        t = {v: scaler.transform(reps[rep][v][~train]) for v in ("full", "odd", "even")}
        labels = {m: ([], []) for m in MODELS}
        for model in MODELS:
            for k in KS:
                for seed in SEEDS if model in ("kmeans", *COVS) else (None,):
                    with threadpool_limits(1):
                        t0 = time.perf_counter()
                        est, assign = fit(model, k, seed, x)
                        fit_s = time.perf_counter() - t0
                    full, odd, even = assign(t["full"]), assign(t["odd"]), assign(t["even"])
                    labels[model][0].append(odd)
                    labels[model][1].append(even)
                    share = np.bincount(full, minlength=k) / len(full)
                    row = {"rep": rep, "model": model, "k": k, "seed": seed, "fit_s_1thread": fit_s,
                           "retest": adjusted_rand_score(odd, even), "largest_share": share.max(),
                           "silhouette": silhouette_score(t["full"], full) if len(np.unique(full)) > 1 else np.nan,
                           "nmi_sample": normalized_mutual_info_score(sample, full)}
                    if model in COVS:
                        row.update(bic_train=est.bic(x), icl_train=icl(est, x))
                    if model == "tied":
                        conf = est.predict_proba(t["full"]).max(axis=1) >= 0.9
                        flips.append({"rep": rep, "k": k, "seed": seed, "confident_share": conf.mean(),
                                      "flip_confident": (odd != even)[conf].mean(),
                                      "flip_unsure": (odd != even)[~conf].mean() if (~conf).any() else np.nan})
                    rows.append(row)
            print(rep, model, flush=True)
        lab = {m: (np.array(o), np.array(e)) for m, (o, e) in labels.items()}
        for model in MODELS[1:]:
            tests[f"{rep}_{model}_minus_kmeans"] = retest_boot(lab[model], lab["kmeans"])
            print(rep, model, tests[f"{rep}_{model}_minus_kmeans"], flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "e3_runs.csv", index=False)
    flip = pd.DataFrame(flips)
    flip.to_csv(OUT / "e3_flip_tied.csv", index=False)
    summary = runs.groupby(["rep", "model"])[["retest", "largest_share", "silhouette", "nmi_sample", "fit_s_1thread"]].mean()
    summary.to_csv(OUT / "e3_summary.csv")
    result = {
        "tests": tests,
        "hypotheses": hypotheses(tests),
        "summary": {f"{r}_{m}": v for (r, m), v in summary.to_dict(orient="index").items()},
        "largest_share_range": {f"{r}_{m}": [float(g.largest_share.min()), float(g.largest_share.max())]
                                for (r, m), g in runs.groupby(["rep", "model"])},
        "bic_best_k": {f"{r}_{c}": int(g.groupby("k").bic_train.mean().idxmin())
                       for (r, c), g in runs[runs.model.isin(COVS)].groupby(["rep", "model"])},
        "icl_best_k": {f"{r}_{c}": int(g.groupby("k").icl_train.mean().idxmin())
                       for (r, c), g in runs[runs.model.isin(COVS)].groupby(["rep", "model"])},
        "bic_best_cov": {r: g.groupby(["model", "k"]).bic_train.mean().idxmin()
                         for r, g in runs[runs.model.isin(COVS)].groupby("rep")},
        "tied_flip": flip.groupby("rep")[["confident_share", "flip_confident", "flip_unsure"]].mean().to_dict(orient="index"),
    }
    (OUT / "e3_result.json").write_text(json.dumps(result, indent=2, default=float))
    plot(runs)
    print(summary.round(3).to_string())
    print(json.dumps(result["hypotheses"], indent=2, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from e3_runs.csv")
    if p.parse_args().replot:
        plot(pd.read_csv(OUT / "e3_runs.csv"))
    else:
        main()
