"""E4 (CONFIRMATORY, see ../protocol.md): GridSearchCV over k and the covariance type of the GMM, scored by
held-out BIC; the selected model against k-means; the segments of the system."""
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.features import household_mean, peak_times
from sparse_dictionary_gmm.segments import SEEDS, fit_segments, retest_boot, verdict

OUT = Path(__file__).resolve().parents[1] / "results"
KS = range(2, 11)
COVS = ("spherical", "diag", "tied", "full")
COLORS = {"spherical": "tab:green", "diag": "tab:orange", "tied": "tab:blue", "full": "tab:red"}
REP_NAMES = {"sparse": "atom fingerprint", "raw": "curve fingerprint"}
HOURS = np.arange(48) / 2


def neg_bic(estimator: GaussianMixture, x: np.ndarray, y=None) -> float:
    """GridSearchCV maximises its score, so the BIC of the held-out fold enters with a minus sign."""
    return -estimator.bic(x)


def loglik(estimator: GaussianMixture, x: np.ndarray, y=None) -> float:
    """Mean log-likelihood per held-out household."""
    return estimator.score(x)


def search(x: np.ndarray) -> GridSearchCV:
    return GridSearchCV(GaussianMixture(n_init=3, random_state=0),
                        {"n_components": list(KS), "covariance_type": list(COVS)},
                        scoring={"bic": neg_bic, "loglik": loglik}, refit="bic",
                        cv=KFold(5, shuffle=True, random_state=0), n_jobs=1, error_score=np.nan).fit(x)


def cv_table(grid: GridSearchCV, rep: str) -> pd.DataFrame:
    r = grid.cv_results_
    folds = np.stack([r[f"split{i}_test_bic"] for i in range(5)])
    return pd.DataFrame({"rep": rep, "k": r["param_n_components"].astype(int),
                         "cov": r["param_covariance_type"].astype(str),
                         "heldout_bic": -r["mean_test_bic"], "heldout_bic_std": r["std_test_bic"],
                         "heldout_loglik": r["mean_test_loglik"], "rank_bic": r["rank_test_bic"],
                         "failed_folds": np.isnan(folds).sum(axis=0), "fit_s_mean": r["mean_fit_time"]})


def plot_cv(cv: pd.DataFrame, selected: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, rep in zip(axes, ("sparse", "raw")):
        sub = cv[cv.rep == rep]
        for cov in COVS:
            g = sub[sub["cov"] == cov].sort_values("k")
            ax.plot(g.k, g.heldout_bic, marker="o", ms=3, color=COLORS[cov], label=f"GMM {cov}")
        sel = selected[rep]
        best = sub[(sub.k == sel["k"]) & (sub["cov"] == sel["cov"])].heldout_bic.item()
        ax.scatter([sel["k"]], [best], s=140, facecolors="none", edgecolors="k", zorder=3, label="selected")
        ax.set_title(REP_NAMES[rep], fontsize=10); ax.set_xlabel("number of clusters k")
        ax.set_ylabel("held-out BIC (mean of 5 folds)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "cv_bic.png", dpi=150); plt.close(fig)


def segments(reps: dict, info: pd.DataFrame, atoms: np.ndarray, k: int, cov: str) -> dict:
    """The system's segments: the selected GMM on atom fingerprints, best of 5 seeds by BIC."""
    train = info["split"].to_numpy() == "train"
    x = StandardScaler().fit(reps["sparse"]["full"][train]).transform(reps["sparse"]["full"])
    model, order, bic = fit_segments(x, train, k, cov)
    post = model.predict_proba(x)[:, order]
    seg, conf = post.argmax(axis=1), post.max(axis=1)
    kwh, hh, _, _, _ = fluvius.load()
    daily = household_mean(kwh.sum(axis=1, keepdims=True), hh, len(info))[:, 0]
    shares, raw = reps["sparse"]["full"] ** 2, reps["raw"]["full"]
    peaks = peak_times(atoms)
    ncol = min(k, 5)
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.8 * ncol, 2.6 * nrow), sharey=True, sharex=True, squeeze=False)
    rows = []
    for j, ax in enumerate(axes.flat):
        if j >= k:
            ax.axis("off")
            continue
        m = seg == j
        lift = shares[m].mean(axis=0) / shares.mean(axis=0)
        top = np.argsort(lift)[::-1][:3]
        ax.plot(HOURS, raw[m].mean(axis=0), color="tab:blue")
        ax.plot(HOURS, raw.mean(axis=0), color="gray", ls="--", lw=0.8)
        ax.set_title(f"S{j}: {m.mean():.0%} of households, {daily[m].mean():.1f} kWh/day\n"
                     + ", ".join(f"A{t:02d}" for t in top), fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24])
        rows.append({"segment": f"S{j}", "households": int(m.sum()), "share": float(m.mean()),
                     "mean_daily_kwh": float(daily[m].mean()), "confident_share": float((conf[m] >= 0.9).mean()),
                     "top_atoms": [f"A{t:02d} ({peaks[t]}, x{lift[t]:.2f})" for t in top],
                     **{f"{e}_share": float(info[e].to_numpy()[m].mean()) for e in fluvius.EQUIPMENT},
                     "samples": info["sample"][m].value_counts().to_dict()})
    for ax in axes[:, 0]:
        ax.set_ylabel("mean relative load")
    fig.tight_layout(); fig.savefig(OUT / "segments.png", dpi=150); plt.close(fig)
    insample = {kk: float(np.mean([GaussianMixture(kk, covariance_type=cov, n_init=3, random_state=s)
                                   .fit(x[train]).bic(x[train]) for s in SEEDS])) for kk in KS}
    return {"k": k, "cov": cov, "bic_by_seed": bic.to_dict(), "confident_share_all": float((conf >= 0.9).mean()),
            "segments": rows, "insample_bic_by_k": insample, "insample_bic_best_k": int(min(insample, key=insample.get))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reps, info, atoms = fingerprints()
    train = info["split"].to_numpy() == "train"
    tables, runs, result, selected = [], [], {}, {}
    for rep in ("sparse", "raw"):
        scaler = StandardScaler().fit(reps[rep]["full"][train])
        x = scaler.transform(reps[rep]["full"][train])
        t0 = time.perf_counter()
        grid = search(x)
        search_s = time.perf_counter() - t0
        table = cv_table(grid, rep)
        tables.append(table)
        k, cov = int(grid.best_params_["n_components"]), str(grid.best_params_["covariance_type"])
        selected[rep] = {"k": k, "cov": cov}
        by_ll = table.loc[table.heldout_loglik.idxmax()]
        print(rep, f"search {search_s:.0f} s, selected k={k} {cov}", flush=True)

        t = {v: scaler.transform(reps[rep][v][~train]) for v in ("full", "odd", "even")}
        labels = {m: ([], []) for m in ("gmm", "kmeans")}
        for seed in SEEDS:
            for m, est in (("gmm", GaussianMixture(k, covariance_type=cov, n_init=3, random_state=seed)),
                           ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed))):
                est.fit(x)
                o, e = est.predict(t["odd"]), est.predict(t["even"])
                labels[m][0].append(o)
                labels[m][1].append(e)
                full = np.bincount(est.predict(t["full"]), minlength=k) / len(t["full"])
                runs.append({"rep": rep, "model": m, "k": k, "cov": cov if m == "gmm" else "", "seed": seed,
                             "retest": adjusted_rand_score(o, e), "largest_share": full.max()})
        lab = {m: (np.array(o), np.array(e)) for m, (o, e) in labels.items()}
        per = pd.DataFrame([r for r in runs if r["rep"] == rep]).groupby("model")
        test = retest_boot(lab["gmm"], lab["kmeans"])
        result[rep] = {"selected": selected[rep], "selected_by_loglik": {"k": int(by_ll.k), "cov": by_ll["cov"]},
                       "search_s": search_s, "failed_folds": int(table.failed_folds.sum()),
                       "retest": per.retest.mean().to_dict(), "largest_share": per.largest_share.mean().to_dict(),
                       "gmm_minus_kmeans": {**test, "verdict": verdict(test, 0.05)}}
        print(rep, json.dumps(result[rep], indent=1, default=float), flush=True)
    cv = pd.concat(tables, ignore_index=True)
    cv.to_csv(OUT / "e4_cv.csv", index=False)
    pd.DataFrame(runs).to_csv(OUT / "e4_runs.csv", index=False)
    s = result["sparse"]
    result["hypotheses"] = {
        "H5a_cov_not_full": {"selected": s["selected"], "verdict": "refuted" if s["selected"]["cov"] == "full" else "supported"},
        "H5b_retest": s["gmm_minus_kmeans"]}
    result["segments"] = segments(reps, info, atoms, s["selected"]["k"], s["selected"]["cov"])
    (OUT / "e4_result.json").write_text(json.dumps(result, indent=2, default=float))
    plot_cv(cv, selected)
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw cv_bic.png from the saved results")
    if p.parse_args().replot:
        r = json.loads((OUT / "e4_result.json").read_text())
        plot_cv(pd.read_csv(OUT / "e4_cv.csv"), {rep: r[rep]["selected"] for rep in ("sparse", "raw")})
    else:
        main()
