"""E4 (CONFIRMATORY, see protocol.md): GridSearchCV over k and the covariance type of the GMM, scored by
held-out BIC; the selected model against k-means; the segments of the system."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from sparse_dictionary_gmm import fluvius, plots
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.features import household_mean
from sparse_dictionary_gmm.segments import (cv_table, describe_segments, gmm_search, insample_bic, retest_boot,
                                            retest_vs_kmeans, system_segments, test_views, verdict)

OUT = Path(__file__).resolve().parent / "results"


def segments(reps: dict, info: pd.DataFrame, atoms, k: int, cov: str) -> dict:
    """The system's segments: the selected GMM on atom fingerprints, best of 5 seeds by BIC."""
    train = info["split"].to_numpy() == "train"
    _, x, model, order, bic = system_segments(reps["sparse"]["full"], train, k, cov)
    post = model.predict_proba(x)[:, order]
    kwh, hh, _, _, _ = fluvius.load()
    daily = household_mean(kwh.sum(axis=1, keepdims=True), hh, len(info))[:, 0]
    rows = describe_segments(post, info, daily, reps["sparse"]["full"] ** 2, atoms)
    plots.segments(post, reps["raw"]["full"], rows)
    insample = insample_bic(x[train], cov)
    return {"k": k, "cov": cov, "bic_by_seed": bic.to_dict(), "confident_share_all": float((post.max(axis=1) >= 0.9).mean()),
            "segments": rows, "insample_bic_by_k": insample, "insample_bic_best_k": int(min(insample, key=insample.get))}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    reps, info, atoms = fingerprints()
    train = info["split"].to_numpy() == "train"
    tables, runs, result, selected = [], [], {}, {}
    for rep in ("sparse", "raw"):
        x, t = test_views(reps[rep], train)
        t0 = time.perf_counter()
        grid = gmm_search(x)
        search_s = time.perf_counter() - t0
        table = cv_table(grid, rep)
        tables.append(table)
        k, cov = int(grid.best_params_["n_components"]), str(grid.best_params_["covariance_type"])
        selected[rep] = {"k": k, "cov": cov}
        by_ll = table.loc[table.heldout_loglik.idxmax()]
        print(rep, f"search {search_s:.0f} s, selected k={k} {cov}", flush=True)

        rep_runs, lab = retest_vs_kmeans(x, t, k, cov, rep)
        runs += rep_runs
        per = pd.DataFrame(rep_runs).groupby("model")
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
    plots.cv_bic(cv, selected)
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw cv_bic.png from the saved results")
    if p.parse_args().replot:
        r = json.loads((OUT / "e4_result.json").read_text())
        plots.cv_bic(pd.read_csv(OUT / "e4_cv.csv"), {rep: r[rep]["selected"] for rep in ("sparse", "raw")})
    else:
        main()
