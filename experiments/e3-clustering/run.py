"""E3 (CONFIRMATORY, see protocol.md): k-means, GMM (four covariance types) and agglomerative clustering (four
linkages) of households, compared by the stability of the assignment between odd and even weeks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from sparse_dictionary_gmm import plots
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.segments import CLUSTERERS, COVS, retest_boot, retest_grid, verdict

OUT = Path(__file__).resolve().parent / "results"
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


def main() -> None:
    OUT.mkdir(exist_ok=True)
    reps, info, _ = fingerprints()
    train = info["split"].to_numpy() == "train"
    sample = info["sample"].to_numpy()[~train]
    rows, flips, tests = [], [], {}
    for rep in ("sparse", "raw"):
        r, f, lab = retest_grid(reps[rep], train, sample, rep)
        rows += r
        flips += f
        for model in CLUSTERERS[1:]:
            tests[f"{rep}_{model}_minus_kmeans"] = retest_boot(lab[model], lab["kmeans"])
            print(rep, model, tests[f"{rep}_{model}_minus_kmeans"], flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "e3_runs.csv", index=False)
    flip = pd.DataFrame(flips)
    flip.to_csv(OUT / "e3_flip_tied.csv", index=False)
    summary = runs.groupby(["rep", "model"])[["retest", "largest_share", "silhouette", "nmi_sample", "fit_s_1thread"]].mean()
    summary.to_csv(OUT / "e3_summary.csv")
    gmm = runs[runs.model.isin(COVS)]
    result = {
        "tests": tests,
        "hypotheses": hypotheses(tests),
        "summary": {f"{r}_{m}": v for (r, m), v in summary.to_dict(orient="index").items()},
        "largest_share_range": {f"{r}_{m}": [float(g.largest_share.min()), float(g.largest_share.max())]
                                for (r, m), g in runs.groupby(["rep", "model"])},
        "bic_best_k": {f"{r}_{c}": int(g.groupby("k").bic_train.mean().idxmin()) for (r, c), g in gmm.groupby(["rep", "model"])},
        "icl_best_k": {f"{r}_{c}": int(g.groupby("k").icl_train.mean().idxmin()) for (r, c), g in gmm.groupby(["rep", "model"])},
        "bic_best_cov": {r: g.groupby(["model", "k"]).bic_train.mean().idxmin() for r, g in gmm.groupby("rep")},
        "tied_flip": flip.groupby("rep")[["confident_share", "flip_confident", "flip_unsure"]].mean().to_dict(orient="index"),
    }
    (OUT / "e3_result.json").write_text(json.dumps(result, indent=2, default=float))
    plots.retest_and_size(runs)
    print(summary.round(3).to_string())
    print(json.dumps(result["hypotheses"], indent=2, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from e3_runs.csv")
    if p.parse_args().replot:
        plots.retest_and_size(pd.read_csv(OUT / "e3_runs.csv"))
    else:
        main()
