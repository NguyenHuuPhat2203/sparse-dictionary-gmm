"""E3g (see ../protocol.md): GridSearchCV model selection for the GMM (H9).

GridSearchCV over k = 2..10 and four covariance types, scored by the BIC (and the mean log-likelihood)
of the held-out train households in 5-fold cross-validation. The selected GMM and k-means at the same
k are then compared by retest ARI (odd vs even ISO weeks) on 2013 and 2012 test households, as in E3c.
"""
from __future__ import annotations

import argparse
import importlib.util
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

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
KS = range(2, 11)
COVS = ("spherical", "diag", "tied", "full")
COLORS = {"spherical": "tab:green", "diag": "tab:orange", "tied": "tab:blue", "full": "tab:red"}
SEEDS = range(5)
MARGIN = 0.05


def experiment(folder: str):
    """Import another experiment's code/run.py as a module."""
    path = ROOT / "experiments" / folder / "code" / "run.py"
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
                        cv=KFold(5, shuffle=True, random_state=0), n_jobs=8, error_score=np.nan).fit(x)


def cv_table(grid: GridSearchCV, rep: str) -> pd.DataFrame:
    r = grid.cv_results_
    folds = np.stack([r[f"split{i}_test_bic"] for i in range(5)])
    return pd.DataFrame({"rep": rep, "k": r["param_n_components"].astype(int),
                         "cov": r["param_covariance_type"].astype(str),
                         "heldout_bic": -r["mean_test_bic"], "heldout_bic_std": r["std_test_bic"],
                         "heldout_loglik": r["mean_test_loglik"], "rank_bic": r["rank_test_bic"],
                         "failed_folds": np.isnan(folds).sum(axis=0), "fit_s_mean": r["mean_fit_time"]})


def verdict(t: dict) -> str:
    return "supported" if t["ci_lo"] > -MARGIN else "refuted" if t["ci_hi"] < -MARGIN else "inconclusive"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e3, e3c = experiment("e3-clustering"), experiment("e3c-replication-2012")
    reps13, info, _ = e3.representations()
    train = info["split"].to_numpy() == "train"
    reps12, info12 = e3c.fingerprints_2012()
    test12 = info12["split"].to_numpy() == "test"
    e3_summary = pd.read_csv(ROOT / "experiments" / "e3-clustering" / "results" / "e3_summary.csv")
    tables, rows, result = [], [], {}
    for rep in ("sparse", "raw"):
        scaler = StandardScaler().fit(reps13[rep]["full"][train])
        x = scaler.transform(reps13[rep]["full"][train])
        t0 = time.perf_counter()
        grid = search(x)
        search_s = time.perf_counter() - t0
        table = cv_table(grid, rep)
        tables.append(table)
        k, cov = int(grid.best_params_["n_components"]), str(grid.best_params_["covariance_type"])
        by_ll = table.loc[table.heldout_loglik.idxmax()]
        print(rep, f"search {search_s:.0f} s, selected k={k} {cov}", flush=True)

        t13 = {v: scaler.transform(reps13[rep][v][~train]) for v in ("full", "odd", "even")}
        t12 = {v: scaler.transform(reps12[rep][v][test12]) for v in ("full", "odd", "even")}
        labels = {(m, y): ([], []) for m in ("gmm", "kmeans") for y in ("2013", "2012")}
        for seed in SEEDS:
            for m, est in (("gmm", GaussianMixture(k, covariance_type=cov, n_init=3, random_state=seed)),
                           ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed))):
                est.fit(x)
                for year, t in (("2013", t13), ("2012", t12)):
                    o, e = est.predict(t["odd"]), est.predict(t["even"])
                    labels[(m, year)][0].append(o)
                    labels[(m, year)][1].append(e)
                    full = np.bincount(est.predict(t["full"]), minlength=k) / len(t["full"])
                    rows.append({"rep": rep, "model": m, "k": k, "cov": cov if m == "gmm" else "",
                                 "seed": seed, "year": year, "retest": adjusted_rand_score(o, e),
                                 "largest_share": full.max()})
        lab = {key: (np.array(o), np.array(e)) for key, (o, e) in labels.items()}
        per_run = pd.DataFrame([r for r in rows if r["rep"] == rep]).groupby(["model", "year"])
        runs = per_run.retest.mean()
        e3_kmeans = e3_summary[(e3_summary.rep == rep) & (e3_summary.alg == "kmeans") & (e3_summary.k == k)]
        result[rep] = {
            "selected": {"k": k, "cov": cov}, "selected_by_loglik": {"k": int(by_ll.k), "cov": by_ll["cov"]},
            "search_s": search_s, "failed_folds": int(table.failed_folds.sum()),
            "retest": {f"{m}_{y}": float(v) for (m, y), v in runs.items()},
            # descriptive, added after the first run: read stability together with cluster sizes (E3f)
            "largest_share": {f"{m}_{y}": float(v) for (m, y), v in per_run.largest_share.mean().items()},
            "e3_kmeans_retest_2013": float(e3_kmeans.retest_ari.item()),
            "kmeans_reproduces_e3": bool(np.isclose(runs[("kmeans", "2013")], e3_kmeans.retest_ari.item())),
        }
        for year in ("2013", "2012"):
            t = e3c.boot(lab[("gmm", year)], lab[("kmeans", year)])
            result[rep][f"gmm_minus_kmeans_{year}"] = {**t, "verdict": verdict(t)}
        print(rep, json.dumps(result[rep], indent=1, default=float), flush=True)
        if rep == "sparse":  # descriptive, added after the first run: the selected GMM against E3d's 10 segments
            x_all = scaler.transform(reps13[rep]["full"])
            m10, order, _ = experiment("e3d-segments").fit_segments(x_all, train)
            seg10 = m10.predict_proba(x_all)[:, order].argmax(axis=1)
            sel = GaussianMixture(k, covariance_type=cov, n_init=3, random_state=0).fit(x).predict(x_all)
            sel = np.argsort(np.argsort(-np.bincount(sel, minlength=k)))[sel]  # group 0 = largest
            pd.crosstab(pd.Series(sel, name="selected_gmm_group"),
                        pd.Series([f"S{j}" for j in seg10], name="e3d_segment")).to_csv(OUT / "e3g_vs_e3d_segments.csv")

    cv = pd.concat(tables, ignore_index=True)
    cv.to_csv(OUT / "e3g_cv.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "e3g_runs.csv", index=False)
    s = result["sparse"]
    result["hypotheses"] = {
        "H9a_cov_not_full": {"selected": s["selected"], "verdict": "refuted" if s["selected"]["cov"] == "full" else "supported"},
        "H9b_sparse_2013": s["gmm_minus_kmeans_2013"], "H9c_sparse_2012": s["gmm_minus_kmeans_2012"]}
    (OUT / "e3g_result.json").write_text(json.dumps(result, indent=2, default=float))
    plot(cv, result)
    print(json.dumps(result["hypotheses"], indent=2, default=float))


def plot(cv: pd.DataFrame, result: dict) -> None:
    """Held-out BIC (mean of 5 folds) by k and covariance type, selected candidate circled."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, rep in zip(axes, ("sparse", "raw")):
        sub = cv[cv.rep == rep]
        for cov in COVS:
            g = sub[sub["cov"] == cov].sort_values("k")
            ax.plot(g.k, g.heldout_bic, marker="o", ms=3, color=COLORS[cov], label=f"GMM {cov}")
        sel = result[rep]["selected"]
        best = sub[(sub.k == sel["k"]) & (sub["cov"] == sel["cov"])].heldout_bic.item()
        ax.scatter([sel["k"]], [best], s=140, facecolors="none", edgecolors="k", zorder=3, label="selected")
        ax.set_title(f"{rep} fingerprint (d = {24 if rep == 'sparse' else 48})", fontsize=10)
        ax.set_xlabel("number of clusters k")
        ax.set_ylabel("held-out BIC (mean of 5 folds)")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "cv_bic.png", dpi=150); plt.close(fig)


def replot() -> None:
    """Redraw cv_bic.png from the saved search results."""
    plot(pd.read_csv(OUT / "e3g_cv.csv"), json.loads((OUT / "e3g_result.json").read_text()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
