"""E2 pilot (train households only, no labels): how K and alpha trade fit for sparsity.

Train households are split again into fit (80%) / validation (20%) households; nothing from the test
households is touched. The (K, alpha) selection rule of ../protocol.md is applied at the end.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.features import encode, fit_dictionary, locality, r2, relative_shapes

OUT = Path(__file__).resolve().parents[1] / "results"
KS = (8, 16, 24, 32, 48)
ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def one(r_fit: np.ndarray, r_val: np.ndarray, k: int, alpha: float) -> dict:
    with threadpool_limits(1):
        t = time.perf_counter()
        atoms = fit_dictionary(r_fit, k, alpha, seed=0, max_iter=10)
        fit_s = time.perf_counter() - t
        codes = encode(r_val, atoms, alpha, n_jobs=1)
    return {"K": k, "alpha": alpha, "val_r2": r2(r_val, codes @ atoms),
            "nnz_mean": float((codes > 0).sum(axis=1).mean()), "atoms_used": int((codes > 0).any(axis=0).sum()),
            "locality_median": float(np.median(locality(atoms))), "fit_s": round(fit_s, 1)}


def select(grid: pd.DataFrame) -> dict:
    """Protocol rule: nnz in [3, 6]; smallest K within 0.01 R^2 of the best kept configuration."""
    kept = grid[(grid.nnz_mean >= 3) & (grid.nnz_mean <= 6)]
    if kept.empty:
        row = grid.iloc[(grid.nnz_mean - 4.5).abs().argmin()]
        return {"K": int(row.K), "alpha": float(row.alpha), "rule": "fallback: nnz closest to 4.5"}
    best_per_k = kept.loc[kept.groupby("K").val_r2.idxmax()]
    ok = best_per_k[best_per_k.val_r2 >= kept.val_r2.max() - 0.01]
    row = ok.sort_values("K").iloc[0]
    return {"K": int(row.K), "alpha": float(row.alpha), "val_r2": float(row.val_r2),
            "nnz_mean": float(row.nnz_mean), "rule": "nnz in [3, 6], smallest K within 0.01 of best R^2"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kwh, hh, _, info, _ = fluvius.load()
    r, _ = relative_shapes(kwh)
    del kwh
    rng = np.random.default_rng(0)
    train_ids = np.flatnonzero(info["split"].to_numpy() == "train")
    val_ids = rng.choice(train_ids, size=len(train_ids) // 5, replace=False)
    is_val = np.isin(hh, val_ids)
    is_fit = np.isin(hh, train_ids) & ~is_val
    r_fit = r[rng.choice(np.flatnonzero(is_fit), 100_000, replace=False)]
    r_val = r[rng.choice(np.flatnonzero(is_val), 30_000, replace=False)]
    del r

    rows = Parallel(n_jobs=4, verbose=5)(delayed(one)(r_fit, r_val, k, a) for k in KS for a in ALPHAS)
    for s in range(1, 11):
        pca = PCA(n_components=s, random_state=0).fit(r_fit)
        rows.append({"K": f"PCA-{s}", "val_r2": r2(r_val, pca.inverse_transform(pca.transform(r_val))),
                     "nnz_mean": float(s), "locality_median": float(np.median(locality(pca.components_)))})
    for k in KS:
        km = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=3, batch_size=4096).fit(r_fit)
        rows.append({"K": f"VQ-{k}", "val_r2": r2(r_val, km.cluster_centers_[km.predict(r_val)]),
                     "nnz_mean": 1.0, "locality_median": float(np.median(locality(km.cluster_centers_)))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pilot_grid.csv", index=False)
    choice = select(df[df.alpha.notna()].astype({"K": int}))
    (OUT / "pilot_choice.json").write_text(json.dumps(
        {**choice, "fit_days": len(r_fit), "val_days": len(r_val), "val_households": len(val_ids)}, indent=2))
    print(df.to_string())
    print(choice)


if __name__ == "__main__":
    main()
