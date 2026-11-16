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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.acorn import MODELS, evaluate, feature_set, fit_best, household_blocks, paired_boot
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
SETS = ["LEVEL", "LEVEL+RAW", "LEVEL+SPARSE", "LEVEL+SEG_GMM", "LEVEL+SEG_KM", "LEVEL+RAW+SPARSE"]


def feature_sets() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The household blocks of the package plus E3's segments at k* (GMM posteriors, one-hot k-means)."""
    blocks, info = household_blocks()
    seg = np.load(PROCESSED_DIR / "segments.npz")
    k = int(seg["k"])
    blocks["SEG_GMM"] = pd.DataFrame(seg["gmm_posterior"], columns=[f"gmm_S{j}" for j in range(k)])
    blocks["SEG_KM"] = pd.DataFrame(np.eye(k)[seg["kmeans_label"]], columns=[f"km_S{j}" for j in range(k)])
    return {name: feature_set(blocks, name) for name in SETS}, info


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
    names = {"logreg": "logistic regression", "random_forest": "random forest", "hist_gb": "gradient boosting"}
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"consumption level + atoms, {names[best_model]}", fontsize=9)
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
    table, out = evaluate("acorn_group", sets, info, list(sets))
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
    tariff_table, _ = evaluate("tariff", sets, info, ["LEVEL", "LEVEL+RAW", "LEVEL+SPARSE"])
    pd.concat([table, tariff_table]).to_csv(OUT / "e4_results.csv", index=False)
    (OUT / "e4_result.json").write_text(json.dumps({"paired_bootstrap_balanced_acc": tests,
                                                     "best_level_sparse_model": best.model}, indent=2))
    print(table.to_string())
    print(json.dumps(tests, indent=2))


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
