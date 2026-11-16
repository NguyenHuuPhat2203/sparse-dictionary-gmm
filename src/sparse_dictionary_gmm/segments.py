"""Household segmentation of the system and the retest measure of segment stability.

The segments are a GMM with a tied covariance on standardised atom fingerprints (the model E3b / E3c found
reliable), k chosen by BIC on train households. Stability is the retest ARI: the same model assigns each
test household twice, from its odd-ISO-week days and from its even-ISO-week days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

KS = range(2, 11)
SEEDS = range(5)


def fit_segments(x: np.ndarray, train: np.ndarray) -> tuple[GaussianMixture, np.ndarray, pd.Series]:
    """Tied GMM on standardised fingerprints: k by mean BIC over 5 seeds on train households, then the seed
    with the lowest BIC. `order` lists the components by segment size over all households (S0 = largest)."""
    fits = {(k, s): GaussianMixture(k, covariance_type="tied", n_init=3, random_state=s).fit(x[train])
            for k in KS for s in SEEDS}
    bic = pd.Series({ks: m.bic(x[train]) for ks, m in fits.items()})
    k_best = int(bic.groupby(level=0).mean().idxmin())
    model = fits[min(((k_best, s) for s in SEEDS), key=lambda ks: bic[ks])]
    order = np.argsort(-np.bincount(model.predict(x), minlength=k_best))
    return model, order, bic


def mean_retest(odd: np.ndarray, even: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Retest ARI averaged over all (k, seed) label arrays (rows)."""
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
