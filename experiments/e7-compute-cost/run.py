"""E7 (DESCRIPTIVE, see protocol.md): fit time and memory of the clustering methods, one thread, on households
(from E3's runs) and on household-days."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm.dictionary import day_features
from sparse_dictionary_gmm.segments import COVS, measure_fit
from sparse_dictionary_gmm.settings import EXPERIMENTS_DIR

OUT = Path(__file__).resolve().parent / "results"
E3_RUNS = EXPERIMENTS_DIR / "e3-clustering" / "results" / "e3_runs.csv"
K = 10


def main() -> None:
    OUT.mkdir(exist_ok=True)
    runs = pd.read_csv(E3_RUNS)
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
                             **measure_fit(KMeans(n_clusters=K, n_init=1, random_state=0), x)})
                for cov in COVS:
                    rows.append({"rep": rep, "days": n, "model": cov,
                                 **measure_fit(GaussianMixture(K, covariance_type=cov, n_init=1, random_state=0), x)})
                print(rep, n, flush=True)
            for n in (1_000, 10_000):
                rows.append({"rep": rep, "days": n, "model": "ward",
                             **measure_fit(AgglomerativeClustering(n_clusters=K, linkage="ward"), x_all[:n].astype(np.float64))})
    day = pd.DataFrame(rows)
    day.to_csv(OUT / "e7_day.csv", index=False)
    result = {"train_days": n_all, "distance_matrix_gib_all_train_days": n_all * (n_all - 1) / 2 * 8 / 2**30,
              "household_k10": household.to_dict(orient="records"), "day": rows}
    (OUT / "e7_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(household.to_string())
    print(day.round(3).to_string())


if __name__ == "__main__":
    main()
