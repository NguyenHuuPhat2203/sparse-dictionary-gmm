"""Household segmentation of the system and the retest measure of segment stability.

The segments are a GMM on standardised atom fingerprints with the number of components and the covariance
type GridSearchCV selected by held-out BIC (E4). Stability is the retest ARI: the same model assigns each
test household twice, from its odd-ISO-week days and from its even-ISO-week days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

K = 2       # E4: GridSearchCV over k = 2..10 and the four covariance types, held-out BIC
COV = "tied"
SEEDS = range(5)


def fit_segments(x: np.ndarray, train: np.ndarray, k: int = K, cov: str = COV
                 ) -> tuple[GaussianMixture, np.ndarray, pd.Series]:
    """GMM with k components on standardised fingerprints, the seed with the lowest BIC on train households.
    `order` lists the components by segment size over all households (S0 = largest)."""
    fits = {s: GaussianMixture(k, covariance_type=cov, n_init=3, random_state=s).fit(x[train]) for s in SEEDS}
    bic = pd.Series({s: m.bic(x[train]) for s, m in fits.items()})
    model = fits[bic.idxmin()]
    order = np.argsort(-np.bincount(model.predict(x), minlength=k))
    return model, order, bic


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
