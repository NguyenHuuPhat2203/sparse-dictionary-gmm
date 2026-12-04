"""E2 (CONFIRMATORY, see protocol.md): sparse activity atoms vs PCA / VQ / NMF on test households.

Learns the system's dictionary on days of train households (dictionary.learn, which caches atoms + codes of
all days in data/processed/sd_codes.npz) and compares it with PCA / VQ / NMF fitted on the same days, by
reconstruction of days of test households.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from sparse_dictionary_gmm import fluvius, plots
from sparse_dictionary_gmm.dictionary import CODES, atom_catalogue, baselines, learn, sample_days
from sparse_dictionary_gmm.features import energy_shares, relative_shapes

OUT = Path(__file__).resolve().parent / "results"


def main(k: int, alpha: float, seed: int = 42) -> None:
    OUT.mkdir(exist_ok=True)
    kwh, hh, day, info, cal = fluvius.load()
    r, _ = relative_shapes(kwh)
    del kwh
    rng, is_train, fit_rows, eval_rows = sample_days(info, hh, seed)
    atoms, codes, timings = learn(k, alpha, seed)
    c_eval = codes[eval_rows]
    rows, pca_s, pca_k = baselines(r[fit_rows], r[eval_rows], codes[fit_rows], c_eval, atoms, alpha, seed)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "e2_reconstruction.csv", index=False)

    shares = energy_shares(codes, atoms)
    cat = atom_catalogue(atoms, shares, hh, day, info, cal, is_train)
    cat.to_csv(OUT / "e2_atoms.csv", index=False)
    plots.atoms(atoms, cat, alpha)
    plots.pca_components(pca_k)
    plots.reconstruction(r[eval_rows], c_eval, atoms, pca_s, rng.choice(len(eval_rows), 4, replace=False))

    result = {"K": k, "alpha": alpha, "seed": seed, "fit_days": len(fit_rows), "eval_days": len(eval_rows),
              "pca_s": pca_s.n_components, "timings_s": timings, "table": rows,
              "nnz_all_days_mean": float((codes > 0).sum(axis=1).mean()),
              "explained_energy_share_mean": float(shares.sum(axis=1).mean())}
    (OUT / "e2_result.json").write_text(json.dumps(result, indent=2))
    print(table.to_string())
    print(cat.to_string())


def replot(seed: int = 42) -> None:
    """Redraw the atom and reconstruction figures from the cached dictionary and codes."""
    sd = np.load(CODES)
    atoms, codes = sd["atoms"], sd["codes"]
    plots.atoms(atoms, pd.read_csv(OUT / "e2_atoms.csv", dtype={"peak_time": str}), float(sd["alpha"]))
    kwh, hh, _, info, _ = fluvius.load()
    r, _ = relative_shapes(kwh)
    rng, _, fit_rows, eval_rows = sample_days(info, hh, seed)
    s = json.loads((OUT / "e2_result.json").read_text())["pca_s"]
    pca_s = PCA(n_components=s, random_state=seed).fit(r[fit_rows])
    plots.reconstruction(r[eval_rows], codes[eval_rows], atoms, pca_s, rng.choice(len(eval_rows), 4, replace=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--atoms", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the cached dictionary and codes")
    a = p.parse_args()
    if a.replot:
        replot()
    else:
        main(a.atoms, a.alpha)
