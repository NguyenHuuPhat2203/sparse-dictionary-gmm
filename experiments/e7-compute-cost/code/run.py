"""E7 (DESCRIPTIVE, see ../protocol.md): fit time and memory of the clustering methods, one thread, on
households (from E3's runs) and on household-days."""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm.dictionary import day_features

OUT = Path(__file__).resolve().parents[1] / "results"
E3 = Path(__file__).resolve().parents[2] / "e3-clustering" / "results" / "e3_runs.csv"
K = 10
COVS = ("spherical", "diag", "tied", "full")


def measure(est, x) -> dict:
    tracemalloc.start()
    t = time.perf_counter()
    try:
        est.fit(x)
    except ValueError as e:  # a GMM component collapsed onto identical rows
        tracemalloc.stop()
        return {"failed": str(e)[:80]}
    fit_s = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    n_iter = getattr(est, "n_iter_", None)
    return {"fit_s": fit_s, "n_iter": n_iter, "s_per_iter": fit_s / n_iter if n_iter else None,
            "peak_mib": peak / 2**20}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(E3)
    household = runs[(runs.k == K) & (runs.seed.fillna(0) == 0)][["rep", "model", "fit_s_1thread"]]
    household.to_csv(OUT / "e7_household.csv", index=False)

    rows = []
    feats = day_features()
    n_all = len(feats["sparse"])
    with threadpool_limits(1):
        for rep, x_all in feats.items():
            for n in (10_000, 100_000):
                x = x_all[:n].astype(np.float64)
                rows.append({"rep": rep, "days": n, "model": "kmeans",
                             **measure(KMeans(n_clusters=K, n_init=1, random_state=0), x)})
                for cov in COVS:
                    rows.append({"rep": rep, "days": n, "model": cov,
                                 **measure(GaussianMixture(K, covariance_type=cov, n_init=1, random_state=0), x)})
                print(rep, n, flush=True)
            for n in (1_000, 10_000):
                rows.append({"rep": rep, "days": n, "model": "ward",
                             **measure(AgglomerativeClustering(n_clusters=K, linkage="ward"), x_all[:n].astype(np.float64))})
    day = pd.DataFrame(rows)
    day.to_csv(OUT / "e7_day.csv", index=False)
    result = {"train_days": n_all, "distance_matrix_gib_all_train_days": n_all * (n_all - 1) / 2 * 8 / 2**30,
              "household_k10": household.to_dict(orient="records"), "day": rows}
    (OUT / "e7_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(household.to_string())
    print(day.round(3).to_string())


if __name__ == "__main__":
    main()
