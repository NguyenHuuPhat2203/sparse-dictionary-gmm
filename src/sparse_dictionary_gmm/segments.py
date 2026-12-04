"""Household segmentation of the system, the clustering methods it was compared with, and the retest measure
of segment stability.

The segments are a GMM on standardised atom fingerprints with the number of components and the covariance
type GridSearchCV selected by held-out BIC (E4). Stability is the retest ARI: the same model assigns each
test household twice, from its odd-ISO-week days and from its even-ISO-week days (E3, E4).
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.features import peak_times

K = 2       # E4: GridSearchCV over k = 2..10 and the four covariance types, held-out BIC
COV = "tied"
SEEDS = range(5)
K_RANGE = range(2, 11)
COVS = ("spherical", "diag", "tied", "full")
LINKS = ("ward", "complete", "average", "single")
CLUSTERERS = ("kmeans", *COVS, *LINKS)


def fit_segments(x: np.ndarray, train: np.ndarray, k: int = K, cov: str = COV
                 ) -> tuple[GaussianMixture, np.ndarray, pd.Series]:
    """GMM with k components on standardised fingerprints, the seed with the lowest BIC on train households.
    `order` lists the components by segment size over all households (S0 = largest)."""
    fits = {s: GaussianMixture(k, covariance_type=cov, n_init=3, random_state=s).fit(x[train]) for s in SEEDS}
    bic = pd.Series({s: m.bic(x[train]) for s, m in fits.items()})
    model = fits[bic.idxmin()]
    order = np.argsort(-np.bincount(model.predict(x), minlength=k))
    return model, order, bic


def system_segments(fingerprint: np.ndarray, train: np.ndarray, k: int = K, cov: str = COV
                    ) -> tuple[StandardScaler, np.ndarray, GaussianMixture, np.ndarray, pd.Series]:
    """The system's segments from the atom fingerprints of all households: the scaler fitted on train
    households, the standardised fingerprints and fit_segments' model, order and per-seed BIC."""
    scaler = StandardScaler().fit(fingerprint[train])
    x = scaler.transform(fingerprint)
    return scaler, x, *fit_segments(x, train, k, cov)


def test_views(views: dict[str, np.ndarray], train: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Standardised train-household fingerprints and the test-household views ("full", "odd", "even"), all
    with the statistics of train households."""
    scaler = StandardScaler().fit(views["full"][train])
    return (scaler.transform(views["full"][train]),
            {v: scaler.transform(views[v][~train]) for v in ("full", "odd", "even")})


def mean_retest(odd: np.ndarray, even: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Retest ARI averaged over all label arrays (rows: e.g. k x seed runs)."""
    if idx is None:
        return float(np.mean([adjusted_rand_score(o, e) for o, e in zip(odd, even)]))
    return float(np.mean([adjusted_rand_score(o[idx], e[idx]) for o, e in zip(odd, even)]))


def retest_boot(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], n_boot: int = 1000) -> dict:
    """Paired bootstrap over test households of mean retest ARI(a) - ARI(b), with its 95% interval."""
    rng = np.random.default_rng(0)
    n = a[0].shape[1]
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(mean_retest(*a, i) - mean_retest(*b, i))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": mean_retest(*a) - mean_retest(*b), "ci_lo": float(lo), "ci_hi": float(hi)}


def verdict(t: dict, margin: float = 0.0) -> str:
    """Interval entirely above -margin: supported; entirely below: refuted; otherwise inconclusive."""
    return "supported" if t["ci_lo"] > -margin else "refuted" if t["ci_hi"] < -margin else "inconclusive"


def icl(gmm: GaussianMixture, x: np.ndarray) -> float:
    """Integrated completed likelihood (Biernacki et al. 2000): BIC + 2 * classification entropy."""
    tau = gmm.predict_proba(x)
    return gmm.bic(x) - 2 * float((tau * np.log(np.clip(tau, 1e-300, None))).sum())


def _nearest(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    return ((x[:, None, :] - c[None]) ** 2).sum(axis=2).argmin(axis=1)


def fit_clusterer(model: str, k: int, seed: int | None, x: np.ndarray):
    """One of CLUSTERERS fitted on x, and a function assigning new rows to its clusters (agglomerative
    clustering has none: new rows go to the nearest cluster centroid)."""
    if model == "kmeans":
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        return km, km.predict
    if model in COVS:
        g = GaussianMixture(n_components=k, covariance_type=model, n_init=3, random_state=seed).fit(x)
        return g, g.predict
    lab = AgglomerativeClustering(n_clusters=k, linkage=model).fit_predict(x)
    c = np.stack([x[lab == j].mean(axis=0) for j in range(k)])
    return c, lambda z: _nearest(c, z)


def retest_grid(views: dict[str, np.ndarray], train: np.ndarray, sample: np.ndarray, rep: str,
                models=CLUSTERERS, ks=K_RANGE, seeds=SEEDS) -> tuple[list[dict], list[dict], dict]:
    """Every clustering method x k x seed (one run for the deterministic agglomerative methods) fitted on train
    households, scored on test households: one row per run, the confident-assignment flips of GMM tied, and
    the (odd, even) label arrays per method. `sample` holds the equipment sample of each test household."""
    x, t = test_views(views, train)
    rows, flips = [], []
    labels = {m: ([], []) for m in models}
    for model in models:
        for k in ks:
            for seed in seeds if model in ("kmeans", *COVS) else (None,):
                with threadpool_limits(1):
                    t0 = time.perf_counter()
                    est, assign = fit_clusterer(model, k, seed, x)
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
    return rows, flips, {m: (np.array(o), np.array(e)) for m, (o, e) in labels.items()}


def _neg_bic(estimator: GaussianMixture, x: np.ndarray, y=None) -> float:
    """GridSearchCV maximises its score, so the BIC of the held-out fold enters with a minus sign."""
    return -estimator.bic(x)


def _loglik(estimator: GaussianMixture, x: np.ndarray, y=None) -> float:
    """Mean log-likelihood per held-out household."""
    return estimator.score(x)


def gmm_search(x: np.ndarray, ks=K_RANGE, covs=COVS) -> GridSearchCV:
    """GridSearchCV over the number of components and the covariance type, 5-fold, refit on held-out BIC."""
    return GridSearchCV(GaussianMixture(n_init=3, random_state=0),
                        {"n_components": list(ks), "covariance_type": list(covs)},
                        scoring={"bic": _neg_bic, "loglik": _loglik}, refit="bic",
                        cv=KFold(5, shuffle=True, random_state=0), n_jobs=1, error_score=np.nan).fit(x)


def cv_table(grid: GridSearchCV, rep: str) -> pd.DataFrame:
    """One row per configuration of a gmm_search: held-out BIC and log-likelihood, failed folds, fit time."""
    r = grid.cv_results_
    folds = np.stack([r[f"split{i}_test_bic"] for i in range(5)])
    return pd.DataFrame({"rep": rep, "k": r["param_n_components"].astype(int),
                         "cov": r["param_covariance_type"].astype(str),
                         "heldout_bic": -r["mean_test_bic"], "heldout_bic_std": r["std_test_bic"],
                         "heldout_loglik": r["mean_test_loglik"], "rank_bic": r["rank_test_bic"],
                         "failed_folds": np.isnan(folds).sum(axis=0), "fit_s_mean": r["mean_fit_time"]})


def retest_vs_kmeans(x: np.ndarray, t: dict[str, np.ndarray], k: int, cov: str, rep: str
                     ) -> tuple[list[dict], dict]:
    """The GMM (k, cov) and k-means with the same k, each fitted with every seed on train households x:
    one row per run and the (odd, even) label arrays of each method on test households."""
    runs, labels = [], {m: ([], []) for m in ("gmm", "kmeans")}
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
    return runs, {m: (np.array(o), np.array(e)) for m, (o, e) in labels.items()}


def insample_bic(x: np.ndarray, cov: str, ks=K_RANGE) -> dict[int, float]:
    """BIC on the households the GMM was fitted on, mean over SEEDS, for each k."""
    return {k: float(np.mean([GaussianMixture(k, covariance_type=cov, n_init=3, random_state=s).fit(x).bic(x)
                              for s in SEEDS])) for k in ks}


def describe_segments(post: np.ndarray, info: pd.DataFrame, daily: np.ndarray, shares: np.ndarray,
                      atoms: np.ndarray) -> list[dict]:
    """One record per segment: size, daily kWh, confident share, the three atoms most used above average
    (energy share in the segment / in all households), equipment shares and samples."""
    seg, conf = post.argmax(axis=1), post.max(axis=1)
    peaks = peak_times(atoms)
    rows = []
    for j in range(post.shape[1]):
        m = seg == j
        lift = shares[m].mean(axis=0) / shares.mean(axis=0)
        top = np.argsort(lift)[::-1][:3]
        rows.append({"segment": f"S{j}", "households": int(m.sum()), "share": float(m.mean()),
                     "mean_daily_kwh": float(daily[m].mean()), "confident_share": float((conf[m] >= 0.9).mean()),
                     "top_atoms": [f"A{t:02d} ({peaks[t]}, x{lift[t]:.2f})" for t in top],
                     **{f"{e}_share": float(info[e].to_numpy()[m].mean()) for e in fluvius.EQUIPMENT},
                     "samples": info["sample"][m].value_counts().to_dict()})
    return rows


def measure_fit(est, x: np.ndarray) -> dict:
    """Fit time, iterations and peak Python-traced memory of one fit (E7); a GMM whose component collapses
    onto identical rows records the error instead."""
    tracemalloc.start()
    t = time.perf_counter()
    try:
        est.fit(x)
    except ValueError as e:
        tracemalloc.stop()
        return {"failed": str(e)[:80]}
    fit_s = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    n_iter = getattr(est, "n_iter_", None)
    return {"fit_s": fit_s, "n_iter": n_iter, "s_per_iter": fit_s / n_iter if n_iter else None,
            "peak_mib": peak / 2**20}
