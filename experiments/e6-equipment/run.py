"""E6 (CONFIRMATORY, see protocol.md): segments and equipment; detecting a heat pump or an EV from the import
curve with level, hand-crafted, atom, curve and segment features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sparse_dictionary_gmm import plots
from sparse_dictionary_gmm.dictionary import CODES
from sparse_dictionary_gmm.equipment import (MODEL_NAMES, SET_NAMES, TARGETS, auc_boot, best_per_set, evaluate,
                                             feature_set, fit_best, household_blocks, importance, segment_summary)
from sparse_dictionary_gmm.features import FEATURE_NAMES, peak_times
from sparse_dictionary_gmm.segments import verdict

OUT = Path(__file__).resolve().parent / "results"
SETS = ("LEVEL", "LEVEL+HAND", "LEVEL+ATOMS", "LEVEL+CURVE", "LEVEL+SEGMENT", "LEVEL+HAND+ATOMS")
PAIRS = (("LEVEL+ATOMS", "LEVEL"), ("LEVEL+HAND", "LEVEL"), ("LEVEL+ATOMS", "LEVEL+HAND"),
         ("LEVEL+HAND+ATOMS", "LEVEL+HAND"), ("LEVEL+SEGMENT", "LEVEL"), ("LEVEL+CURVE", "LEVEL+ATOMS"))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    blocks, info = household_blocks()
    train = info["split"].to_numpy() == "train"
    result = {"segments": segment_summary(blocks, info)}

    sets = {s: feature_set(blocks, s) for s in SETS}
    tables, probas = [], {}
    for target in TARGETS:
        table, probas[target] = evaluate(target, sets, info)
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "e6_results.csv", index=False)
    best = best_per_set(table)

    names = {**FEATURE_NAMES, **{f"A{i:02d}": f"A{i:02d} atom {p}" for i, p in enumerate(peak_times(np.load(CODES)["atoms"]))}}
    tests, imp = {}, {}
    for target in TARGETS:
        y = info[target].to_numpy()[~train]
        b = best[best.target == target].set_index("features")
        p = {s: probas[target][(s, b.loc[s, "model"])] for s in SETS}
        tests[target] = {f"{a}_minus_{c}": auc_boot(y, p[a], p[c]) for a, c in PAIRS}
        top = b.test_auc.idxmax()
        model_name, model = fit_best(sets, info, table, target, top)
        imp[target] = importance(model, sets[top][~train], y, names)
        imp[target + "_model"] = f"{SET_NAMES[top]}, {MODEL_NAMES[model_name]}"
    result["best_per_set"] = best[["target", "features", "model", "cv_auc", "test_auc", "test_balanced_acc"]].to_dict(orient="records")
    result["tests"] = tests
    result["hypotheses"] = {f"H7{c}_{target}": {**tests[target]["LEVEL+ATOMS_minus_LEVEL"],
                                                 "verdict": verdict(tests[target]["LEVEL+ATOMS_minus_LEVEL"])}
                            for c, target in zip("ab", TARGETS)}
    result["importance"] = imp
    (OUT / "e6_result.json").write_text(json.dumps(result, indent=2, default=float))
    plots.equipment(best, imp, SETS)
    print(best.round(3).to_string())
    print(json.dumps(result["hypotheses"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        r = json.loads((OUT / "e6_result.json").read_text())
        plots.equipment(best_per_set(pd.read_csv(OUT / "e6_results.csv")), r["importance"], SETS)
    else:
        main()
