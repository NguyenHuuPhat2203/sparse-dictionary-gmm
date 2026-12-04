"""Detecting a heat pump or a home-charged EV from a household's import curve.

Per-household feature blocks of the year are combined into feature sets ("LEVEL+ATOMS" = level block then
atom fingerprint). Every model is tuned by GridSearchCV (5-fold stratified CV, AUC) on train households and
scored once on test households (E6).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.features import habit_features, level_features, relative_shapes
from sparse_dictionary_gmm.segments import system_segments

TARGETS = ("heat_pump", "ev")
FEATURES = "LEVEL+HAND+ATOMS"  # E6: best CV AUC for both targets
MODELS = {
    "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
               {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "random_forest": (RandomForestClassifier(n_estimators=500, n_jobs=4, random_state=0),
                      {"min_samples_leaf": [1, 5, 20]}),
    "hist_gb": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, random_state=0),
                {"max_leaf_nodes": [7, 15, 31]}),
}
SET_NAMES = {"LEVEL": "level", "LEVEL+HAND": "level + hand-crafted", "LEVEL+ATOMS": "level + atoms",
             "LEVEL+CURVE": "level + curve", "LEVEL+SEGMENT": "level + segment",
             "LEVEL+HAND+ATOMS": "level + hand-crafted + atoms"}
TARGET_NAMES = {"heat_pump": "heat pump", "ev": "EV"}
MODEL_NAMES = {"logreg": "logistic regression", "random_forest": "random forest", "hist_gb": "gradient boosting"}


def household_blocks() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Feature blocks (rows follow the households table) and that table. LEVEL: consumption level; HAND:
    hand-crafted load-profiling features; ATOMS: atom fingerprint; CURVE: mean relative shape; SEGMENT:
    posteriors of the system's segments."""
    kwh, hh, day, info, cal = fluvius.load()
    n = len(info)
    _, total = relative_shapes(kwh)
    reps, _, atoms = fingerprints()
    train = info["split"].to_numpy() == "train"
    _, x, gmm, order, _ = system_segments(reps["sparse"]["full"], train)
    blocks = {
        "LEVEL": level_features(total, kwh, hh, n),
        "HAND": habit_features(kwh, hh, n, cal["temperature"].to_numpy()[day], cal["season"].to_numpy()[day],
                               cal["workday"].to_numpy()[day]),
        "ATOMS": pd.DataFrame(reps["sparse"]["full"], columns=[f"A{i:02d}" for i in range(len(atoms))]),
        "CURVE": pd.DataFrame(reps["raw"]["full"], columns=[f"r{h:02d}" for h in range(48)]),
        "SEGMENT": pd.DataFrame(gmm.predict_proba(x)[:, order], columns=[f"S{j}" for j in range(len(order))]),
    }
    return blocks, info


def feature_set(blocks: dict[str, pd.DataFrame], name: str) -> pd.DataFrame:
    """Blocks named in `name` ("LEVEL+ATOMS"), side by side in that order."""
    return pd.concat([blocks[b] for b in name.split("+")], axis=1)


def evaluate(target: str, sets: dict[str, pd.DataFrame], info: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """GridSearchCV of every model on every feature set (train households), scored on test households.
    Returns the table and the test probabilities keyed by (feature set, model)."""
    train = info["split"].to_numpy() == "train"
    y = info[target].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    rows, proba = [], {}
    for fs, df in sets.items():
        x = df.to_numpy()
        for mname, (est, grid) in MODELS.items():
            search = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=1).fit(x[train], y[train])
            p = search.predict_proba(x[~train])[:, 1]
            proba[(fs, mname)] = p
            rows.append({"target": target, "features": fs, "n_features": x.shape[1], "model": mname,
                         "best_params": json.dumps(search.best_params_), "cv_auc": search.best_score_,
                         "test_auc": roc_auc_score(y[~train], p),
                         "test_balanced_acc": balanced_accuracy_score(y[~train], p >= 0.5)})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows), proba


def fit_best(sets: dict[str, pd.DataFrame], info: pd.DataFrame, table: pd.DataFrame, target: str,
             features: str = FEATURES) -> tuple[str, object]:
    """The model with the best CV AUC on one feature set of an `evaluate` table, refitted on train
    households with its best parameters (the same fit GridSearchCV makes after the search)."""
    best = table[(table.features == features) & (table.target == target)].sort_values("cv_auc").iloc[-1]
    train = info["split"].to_numpy() == "train"
    model = clone(MODELS[best.model][0]).set_params(**json.loads(best.best_params))
    return best.model, model.fit(sets[features].to_numpy()[train], info[target].to_numpy()[train])


def auc_boot(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over test households of AUC(pa) - AUC(pb), with its 95% interval."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), "ci_lo": float(lo), "ci_hi": float(hi)}


def best_per_set(table: pd.DataFrame) -> pd.DataFrame:
    """For each target and feature set of an `evaluate` table, the model with the best CV AUC."""
    return table.loc[table.groupby(["target", "features"]).cv_auc.idxmax()]


def segment_summary(blocks: dict[str, pd.DataFrame], info: pd.DataFrame) -> dict:
    """How the system's segments relate to the equipment samples: NMI, equipment shares, sample counts."""
    seg = blocks["SEGMENT"].to_numpy().argmax(axis=1)
    return {"nmi_sample": float(normalized_mutual_info_score(info["sample"], seg)),
            "equipment_share": {f"S{j}": {e: float(info[e][seg == j].mean()) for e in fluvius.EQUIPMENT}
                                for j in range(blocks["SEGMENT"].shape[1])},
            "sample_by_segment": pd.crosstab(info["sample"], seg).to_dict()}


def importance(model, x: pd.DataFrame, y: np.ndarray, names: dict[str, str]) -> dict[str, float]:
    """Permutation importance on test households: mean drop in AUC when a feature is shuffled (20 repeats),
    keyed by the feature's readable name."""
    pi = permutation_importance(model, x.to_numpy(), y, scoring="roc_auc", n_repeats=20, random_state=0)
    return {names.get(c, c): float(v) for c, v in zip(x.columns, pi.importances_mean)}
