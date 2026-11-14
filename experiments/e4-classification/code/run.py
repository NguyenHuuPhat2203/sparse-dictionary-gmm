"""E4 (CONFIRMATORY, see ../protocol.md): ACORN group of test households from behaviour features.

Feature sets differ only in what describes the timing of use; every model is tuned by 5-fold
stratified CV (balanced accuracy) on train households and scored once on test households.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import energy_shares, household_mean, level_features, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"


def feature_sets() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    kwh, hh, _, info, _ = lcl.load()
    n = len(info)
    r, total = relative_shapes(kwh)
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    seg = np.load(PROCESSED_DIR / "segments.npz")
    level = level_features(total, kwh, hh, n)
    raw = pd.DataFrame(household_mean(r, hh, n), columns=[f"r{h:02d}" for h in range(48)])
    sparse = pd.DataFrame(np.sqrt(household_mean(energy_shares(sd["codes"], sd["atoms"]), hh, n)),
                          columns=[f"A{i:02d}" for i in range(len(sd["atoms"]))])
    k = int(seg["k"])
    seg_gmm = pd.DataFrame(seg["gmm_posterior"], columns=[f"gmm_S{j}" for j in range(k)])
    seg_km = pd.DataFrame(np.eye(k)[seg["kmeans_label"]], columns=[f"km_S{j}" for j in range(k)])
    sets = {
        "LEVEL": level,
        "LEVEL+RAW": pd.concat([level, raw], axis=1),
        "LEVEL+SPARSE": pd.concat([level, sparse], axis=1),
        "LEVEL+SEG_GMM": pd.concat([level, seg_gmm], axis=1),
        "LEVEL+SEG_KM": pd.concat([level, seg_km], axis=1),
        "LEVEL+RAW+SPARSE": pd.concat([level, raw, sparse], axis=1),
    }
    return sets, info


MODELS = {
    "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
               {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=8, random_state=0),
                      {"min_samples_leaf": [1, 5, 20]}),
    "hist_gb": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0),
                {"max_leaf_nodes": [7, 15, 31]}),
}


def paired_boot(y, pa, pb, n_boot=2000, seed=0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(balanced_accuracy_score(y[i], pa[i]) - balanced_accuracy_score(y[i], pb[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def run(target: str, sets: dict[str, pd.DataFrame], info: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, dict]:
    train = info["split"].to_numpy() == "train"
    y = info[target].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows, preds = [], {}
    for fs in names:
        x = sets[fs].to_numpy()
        for mname, (est, grid) in MODELS.items():
            search = GridSearchCV(est, grid, cv=cv, scoring="balanced_accuracy", n_jobs=1).fit(x[train], y[train])
            p = search.predict(x[~train])
            proba = search.predict_proba(x[~train])  # columns follow search.classes_
            auc = (roc_auc_score(y[~train], proba[:, 1]) if proba.shape[1] == 2
                   else roc_auc_score(y[~train], proba, multi_class="ovr", labels=search.classes_))
            preds[(fs, mname)] = p
            rows.append({"target": target, "features": fs, "n_features": x.shape[1], "model": mname,
                         "best_params": json.dumps(search.best_params_), "cv_balanced_acc": search.best_score_,
                         "test_balanced_acc": balanced_accuracy_score(y[~train], p),
                         "test_macro_f1": f1_score(y[~train], p, average="macro"),
                         "test_auc_ovr": auc,
                         "test_accuracy": float((y[~train] == p).mean())})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows), {"y_test": y[~train], "preds": preds}


def plot(table: pd.DataFrame, y_test: np.ndarray, pred: np.ndarray, best_model: str) -> None:
    """Confusion matrix of the best LEVEL+SPARSE model and test balanced accuracy of every (features, model)."""
    labels = list(lcl.GROUPS)
    cm = confusion_matrix(y_test, pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center")
    ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"LEVEL+SPARSE, {best_model}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "confusion_level_sparse.png", dpi=150); plt.close(fig)

    pivot = table.pivot(index="features", columns="model", values="test_balanced_acc").loc[table.features.unique()]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    pivot.plot.bar(ax=ax, rot=20)
    ax.axhline(1 / 3, color="gray", ls=":", label="chance (1/3)")
    ax.set_ylabel("balanced accuracy (test)"); ax.set_ylim(0.3, None); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "acorn_balanced_accuracy.png", dpi=150); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets, info = feature_sets()
    table, out = run("acorn_group", sets, info, list(sets))
    y = out["y_test"]
    tests = {}
    for a, b in (("LEVEL+SPARSE", "LEVEL"), ("LEVEL+SPARSE", "LEVEL+RAW"), ("LEVEL+RAW", "LEVEL"),
                 ("LEVEL+SEG_GMM", "LEVEL+SEG_KM"), ("LEVEL+SEG_GMM", "LEVEL")):
        for m in MODELS:
            tests[f"{a} - {b} | {m}"] = dict(zip(("diff", "ci_lo", "ci_hi"), paired_boot(y, out["preds"][(a, m)], out["preds"][(b, m)])))

    # Interpretation: standardized multinomial logistic-regression weights of the atoms.
    train = info["split"].to_numpy() == "train"
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=0.1))
    x = sets["LEVEL+SPARSE"]
    lr.fit(x[train], info["acorn_group"][train])
    coef = pd.DataFrame(lr[-1].coef_, index=lr[-1].classes_, columns=x.columns).T
    coef.to_csv(OUT / "e4_logreg_coefficients.csv")

    best = table[table.features == "LEVEL+SPARSE"].sort_values("cv_balanced_acc").iloc[-1]
    plot(table, y, out["preds"][("LEVEL+SPARSE", best.model)], best.model)

    # Exploratory: tariff group (Std vs ToU) from the same behaviour descriptions.
    tariff_table, _ = run("tariff", sets, info, ["LEVEL", "LEVEL+RAW", "LEVEL+SPARSE"])
    pd.concat([table, tariff_table]).to_csv(OUT / "e4_results.csv", index=False)
    (OUT / "e4_result.json").write_text(json.dumps({"paired_bootstrap_balanced_acc": tests,
                                                     "best_level_sparse_model": best.model}, indent=2))
    print(table.to_string())
    print(json.dumps(tests, indent=2))


def fit_best(sets: dict[str, pd.DataFrame], info: pd.DataFrame, table: pd.DataFrame,
             features: str = "LEVEL+SPARSE") -> tuple[str, object]:
    """The model with the best CV score on one feature set, refitted on train households with its saved
    best parameters (the same fit GridSearchCV makes after the search)."""
    best = table[table.features == features].sort_values("cv_balanced_acc").iloc[-1]
    train = info["split"].to_numpy() == "train"
    model = clone(MODELS[best.model][0]).set_params(**json.loads(best.best_params))
    return best.model, model.fit(sets[features].to_numpy()[train], info["acorn_group"].to_numpy()[train])


def replot() -> None:
    """Redraw the figures from e4_results.csv; only the best LEVEL+SPARSE model is refitted to get the test
    predictions of the confusion matrix."""
    sets, info = feature_sets()
    results = pd.read_csv(OUT / "e4_results.csv")
    table = results[results.target == "acorn_group"]
    name, model = fit_best(sets, info, table)
    test = info["split"].to_numpy() == "test"
    plot(table, info["acorn_group"].to_numpy()[test], model.predict(sets["LEVEL+SPARSE"].to_numpy()[test]), name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
