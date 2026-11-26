"""E6 (CONFIRMATORY, see ../protocol.md): segments and equipment; detecting a heat pump or an EV from the
import curve with level, hand-crafted, atom, curve and segment features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import normalized_mutual_info_score

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.equipment import TARGETS, auc_boot, evaluate, feature_set, fit_best, household_blocks
from sparse_dictionary_gmm.features import peak_times
from sparse_dictionary_gmm.segments import verdict

OUT = Path(__file__).resolve().parents[1] / "results"
SETS = ("LEVEL", "LEVEL+HAND", "LEVEL+ATOMS", "LEVEL+CURVE", "LEVEL+SEGMENT", "LEVEL+HAND+ATOMS")
SET_NAMES = {"LEVEL": "level", "LEVEL+HAND": "level + hand-crafted", "LEVEL+ATOMS": "level + atoms",
             "LEVEL+CURVE": "level + curve", "LEVEL+SEGMENT": "level + segment",
             "LEVEL+HAND+ATOMS": "level + hand-crafted + atoms"}
TARGET_NAMES = {"heat_pump": "heat pump", "ev": "EV"}
MODEL_NAMES = {"logreg": "logistic regression", "random_forest": "random forest", "hist_gb": "gradient boosting"}
FEATURE_NAMES = {"log_kwh_mean": "mean log daily kWh", "log_kwh_std": "std of log daily kWh",
                 "log_peak_mean": "mean log daily peak", "winter_minus_summer": "winter minus summer",
                 "temp_slope": "temperature slope", "nonwork_minus_work": "non-workday minus workday",
                 "day_share_workdays": "daytime share (workdays)", "night_share": "night share",
                 "base_ratio": "base load ratio", "regularity": "regularity",
                 "peak_time_spread_h": "spread of peak time", "high_day_share": "share of high-use days",
                 "away_day_share": "share of near-empty days"}


def best_per_set(table: pd.DataFrame) -> pd.DataFrame:
    """For each target and feature set, the model with the best CV AUC."""
    return table.loc[table.groupby(["target", "features"]).cv_auc.idxmax()]


def plot(best: pd.DataFrame, importance: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    width = 0.38
    for i, target in enumerate(TARGETS):
        b = best[best.target == target].set_index("features").loc[list(SETS)]
        axes[0].barh(np.arange(len(SETS)) + (i - 0.5) * width, b.test_auc, height=width, label=TARGET_NAMES[target])
    axes[0].set_yticks(range(len(SETS)), [SET_NAMES[s] for s in SETS]); axes[0].invert_yaxis()
    axes[0].set_xlim(0.5, 1); axes[0].set_xlabel("test AUC (best model per feature set)"); axes[0].legend(fontsize=8)
    for ax, target in zip(axes[1:], TARGETS):
        imp = pd.Series(importance[target]).sort_values().tail(10)
        ax.barh(imp.index, imp.to_numpy(), color="tab:gray")
        ax.set_title(f"{TARGET_NAMES[target]}: {importance[target + '_model']}", fontsize=9)
        ax.set_xlabel("drop in test AUC when shuffled"); ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout(); fig.savefig(OUT / "e6_equipment.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    blocks, info = household_blocks()
    train = info["split"].to_numpy() == "train"
    seg = blocks["SEGMENT"].to_numpy().argmax(axis=1)
    result = {"segments": {
        "nmi_sample": float(normalized_mutual_info_score(info["sample"], seg)),
        "equipment_share": {f"S{j}": {e: float(info[e][seg == j].mean()) for e in fluvius.EQUIPMENT}
                            for j in range(blocks["SEGMENT"].shape[1])},
        "sample_by_segment": pd.crosstab(info["sample"], seg).to_dict()}}

    sets = {s: feature_set(blocks, s) for s in SETS}
    tables, probas = [], {}
    for target in TARGETS:
        table, proba = evaluate(target, sets, info)
        tables.append(table)
        probas[target] = proba
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "e6_results.csv", index=False)
    best = best_per_set(table)

    _, _, atoms = fingerprints()
    peaks = peak_times(atoms)
    names = {**FEATURE_NAMES, **{f"A{i:02d}": f"A{i:02d} atom {p}" for i, p in enumerate(peaks)}}
    tests, importance = {}, {}
    for target in TARGETS:
        y = info[target].to_numpy()[~train]
        b = best[best.target == target].set_index("features")
        p = {s: probas[target][(s, b.loc[s, "model"])] for s in SETS}
        tests[target] = {f"{a}_minus_{c}": auc_boot(y, p[a], p[c])
                         for a, c in (("LEVEL+ATOMS", "LEVEL"), ("LEVEL+HAND", "LEVEL"), ("LEVEL+ATOMS", "LEVEL+HAND"),
                                      ("LEVEL+HAND+ATOMS", "LEVEL+HAND"), ("LEVEL+SEGMENT", "LEVEL"),
                                      ("LEVEL+CURVE", "LEVEL+ATOMS"))}
        top = b.test_auc.idxmax()
        model_name, model = fit_best(sets, info, table, target, top)
        x = sets[top]
        pi = permutation_importance(model, x.to_numpy()[~train], y, scoring="roc_auc", n_repeats=20, random_state=0)
        importance[target] = {names.get(c, c): float(v) for c, v in zip(x.columns, pi.importances_mean)}
        importance[target + "_model"] = f"{SET_NAMES[top]}, {MODEL_NAMES[model_name]}"
    result["best_per_set"] = best[["target", "features", "model", "cv_auc", "test_auc", "test_balanced_acc"]].to_dict(orient="records")
    result["tests"] = tests
    result["hypotheses"] = {"H7a_heat_pump": {**tests["heat_pump"]["LEVEL+ATOMS_minus_LEVEL"],
                                              "verdict": verdict(tests["heat_pump"]["LEVEL+ATOMS_minus_LEVEL"])},
                            "H7b_ev": {**tests["ev"]["LEVEL+ATOMS_minus_LEVEL"],
                                       "verdict": verdict(tests["ev"]["LEVEL+ATOMS_minus_LEVEL"])}}
    result["importance"] = importance
    (OUT / "e6_result.json").write_text(json.dumps(result, indent=2, default=float))
    plot(best, importance)
    print(best.round(3).to_string())
    print(json.dumps(result["hypotheses"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        r = json.loads((OUT / "e6_result.json").read_text())
        plot(best_per_set(pd.read_csv(OUT / "e6_results.csv")), r["importance"])
    else:
        main()
