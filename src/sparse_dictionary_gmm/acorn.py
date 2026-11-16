"""Classifying the ACORN group of a household (Affluent / Comfortable / Adversity) from its electricity use.

Per-household feature blocks of the main year are combined into feature sets ("LEVEL+SPARSE" = level
block then atom fingerprint). Every model is tuned by GridSearchCV (5-fold stratified CV, balanced
accuracy) on train households and scored once on test households. The system uses FEATURES (E4).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.features import habit_features, level_features, relative_shapes

FEATURES = "LEVEL+SPARSE"
MODELS = {
    "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
               {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=8, random_state=0),
                      {"min_samples_leaf": [1, 5, 20]}),
    "hist_gb": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=0),
                {"max_leaf_nodes": [7, 15, 31]}),
}


def household_blocks() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Feature blocks of the main year (rows follow the households table) and that table. LEVEL:
    consumption level; RAW: mean relative shape; SPARSE: atom fingerprint; HAND: hand-crafted habits."""
    kwh, hh, day, info, cal = lcl.load()
    n = len(info)
    _, total = relative_shapes(kwh)
    reps, _, atoms = fingerprints()
    temp = ((cal["temperatureMax"] + cal["temperatureMin"]) / 2).to_numpy()[day]
    blocks = {
        "LEVEL": level_features(total, kwh, hh, n),
        "RAW": pd.DataFrame(reps["raw"]["full"], columns=[f"r{h:02d}" for h in range(48)]),
        "SPARSE": pd.DataFrame(reps["sparse"]["full"], columns=[f"A{i:02d}" for i in range(len(atoms))]),
        "HAND": habit_features(kwh, hh, n, temp, cal["season"].to_numpy()[day], cal["workday"].to_numpy()[day]),
    }
    return blocks, info


def feature_set(blocks: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    """Blocks named in `name` ("LEVEL+SPARSE"), side by side in that order."""
    return pd.concat([blocks[b] for b in name.split("+")], axis=1)


def evaluate(target: str, sets: dict[str, pd.DataFrame], info: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, dict]:
    """GridSearchCV of every model on every named feature set (train households), scored on test households."""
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


def fit_best(sets: dict[str, pd.DataFrame], info: pd.DataFrame, table: pd.DataFrame,
             features: str = FEATURES) -> tuple[str, object]:
    """The model with the best CV score on one feature set of an `evaluate` table, refitted on train
    households with its best parameters (the same fit GridSearchCV makes after the search)."""
    best = table[table.features == features].sort_values("cv_balanced_acc").iloc[-1]
    train = info["split"].to_numpy() == "train"
    model = clone(MODELS[best.model][0]).set_params(**json.loads(best.best_params))
    return best.model, model.fit(sets[features].to_numpy()[train], info["acorn_group"].to_numpy()[train])


def paired_boot(y, pa, pb, n_boot=2000, seed=0) -> tuple[float, float, float]:
    """Paired bootstrap over test households of balanced accuracy(pa) - balanced accuracy(pb)."""
    rng = np.random.default_rng(seed)
    point = balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(balanced_accuracy_score(y[i], pa[i]) - balanced_accuracy_score(y[i], pb[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)
