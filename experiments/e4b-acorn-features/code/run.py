"""E4b (EXPLORATORY, see ../protocol.md): the ACORN group with hand-crafted load-profiling features,
trivial baselines and grouped permutation importance. Same split, models, grids and CV as E4."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import habit_features

OUT = Path(__file__).resolve().parents[1] / "results"
EXP = Path(__file__).resolve().parents[2]
SETS = ["LEVEL+SPARSE", "LEVEL+HAND", "LEVEL+SPARSE+HAND"]  # LEVEL+SPARSE: E4's best set, re-run as reference
REPEATS = 30


def e4_module():
    spec = importlib.util.spec_from_file_location("e4run", EXP / "e4-classification" / "code" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def feature_sets(e4) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """E4's feature sets plus the two with the hand-crafted features."""
    sets, info = e4.feature_sets()
    kwh, hh, day, _, cal = lcl.load()
    temp = ((cal["temperatureMax"] + cal["temperatureMin"]) / 2).to_numpy()[day]
    hand = habit_features(kwh, hh, len(info), temp, cal["season"].to_numpy()[day], cal["workday"].to_numpy()[day])
    sets["LEVEL+HAND"] = pd.concat([sets["LEVEL"], hand], axis=1)
    sets["LEVEL+SPARSE+HAND"] = pd.concat([sets["LEVEL+SPARSE"], hand], axis=1)
    return sets, info


def groups(columns: list[str]) -> dict[str, list[int]]:
    """Permutation groups: atoms by the time of their peak (6-hour blocks), every other feature alone."""
    peaks = pd.read_csv(EXP / "e2-dictionary" / "results" / "e2_atoms.csv", dtype={"peak_time": str})["peak_time"]
    out: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        if c[0] == "A" and c[1:].isdigit():
            start = 6 * (int(peaks[int(c[1:])][:2]) // 6)
            c = f"atoms peaking {start:02d}-{start + 6:02d}h"
        out.setdefault(c, []).append(j)
    return out


def importance(model, x: np.ndarray, y: np.ndarray, columns: list[str], seed: int = 0) -> pd.DataFrame:
    """Drop in test balanced accuracy when one group of columns is shuffled across test households."""
    base = balanced_accuracy_score(y, model.predict(x))
    rng = np.random.default_rng(seed)
    rows = []
    for g, cols in groups(columns).items():
        drops = []
        for _ in range(REPEATS):
            xp = x.copy()
            xp[:, cols] = x[np.ix_(rng.permutation(len(x)), cols)]
            drops.append(base - balanced_accuracy_score(y, model.predict(xp)))
        rows.append({"feature": g, "drop_mean": float(np.mean(drops)), "drop_sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("drop_mean", ascending=False)


def plot(imp: pd.DataFrame) -> None:
    """Permutation importance of E4's best model (LEVEL+SPARSE); the other model's is in the CSV."""
    g = imp[imp.features == "LEVEL+SPARSE"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.barh(g.feature, g.drop_mean, xerr=g.drop_sd, color="tab:blue", ecolor="gray", capsize=2)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(f"LEVEL+SPARSE ({g.model.iloc[0]})", fontsize=9); ax.tick_params(labelsize=8)
    ax.set_xlabel("drop in balanced accuracy (test, 30 shuffles)")
    fig.tight_layout(); fig.savefig(OUT / "e4b_importance.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e4 = e4_module()
    sets, info = feature_sets(e4)
    table, out = e4.run("acorn_group", sets, info, SETS)
    y = out["y_test"]
    ref = pd.read_csv(EXP / "e4-classification" / "results" / "e4_results.csv")
    ref = ref[(ref.target == "acorn_group") & (ref.features == "LEVEL+SPARSE")].set_index("model").test_balanced_acc
    rerun = table[table.features == "LEVEL+SPARSE"].set_index("model").test_balanced_acc
    tests = {f"{fs} - LEVEL+SPARSE | {m}": dict(zip(("diff", "ci_lo", "ci_hi"),
                                                    e4.paired_boot(y, out["preds"][(fs, m)], out["preds"][("LEVEL+SPARSE", m)])))
             for fs in SETS[1:] for m in e4.MODELS}

    train = info["split"].to_numpy() == "train"
    y_train, dummy_x = info["acorn_group"].to_numpy()[train], np.zeros((len(y), 1))
    dummies = []
    for strategy in ("most_frequent", "stratified"):
        d = DummyClassifier(strategy=strategy, random_state=0).fit(np.zeros((len(y_train), 1)), y_train)
        p = d.predict(dummy_x)
        dummies.append({"target": "acorn_group", "features": "NONE", "n_features": 0, "model": f"dummy_{strategy}",
                        "test_balanced_acc": balanced_accuracy_score(y, p), "test_macro_f1": f1_score(y, p, average="macro"),
                        "test_auc_ovr": roc_auc_score(y, d.predict_proba(dummy_x), multi_class="ovr", labels=d.classes_),
                        "test_accuracy": float((y == p).mean())})
    table = pd.concat([table, pd.DataFrame(dummies)], ignore_index=True)
    table.to_csv(OUT / "e4b_results.csv", index=False)

    imp, best = [], {}
    for fs in ("LEVEL+SPARSE", "LEVEL+SPARSE+HAND"):
        name, model = e4.fit_best(sets, info, table, fs)
        best[fs] = name
        imp.append(importance(model, sets[fs].to_numpy()[~train], y, list(sets[fs].columns)).assign(features=fs, model=name))
    imp = pd.concat(imp, ignore_index=True)
    imp.to_csv(OUT / "e4b_importance.csv", index=False)
    plot(imp)
    result = {"level_sparse_reproduces_e4": bool(np.allclose(rerun.sort_index(), ref.sort_index())),
              "paired_bootstrap_balanced_acc": tests, "best_by_cv": best, "dummies": dummies}
    (OUT / "e4b_result.json").write_text(json.dumps(result, indent=2))
    print(table.drop(columns="best_params").round(3).to_string())
    print(imp.round(4).to_string())
    print(json.dumps(result, indent=2))


def replot() -> None:
    plot(pd.read_csv(OUT / "e4b_importance.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figure from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
