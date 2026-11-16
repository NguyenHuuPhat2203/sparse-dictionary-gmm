"""Forecasting the high-use days of a household from the weather, the calendar and its previous-year habits.

Households: the main-year sample with >= 180 clean days in the year before (2012), keeping their train /
test split. Profiles use 2012 only; a 2013 day is high-use when its kWh exceeds HIGH_USE x the household's
2012 median day. Every model is tuned by GroupKFold over train households (AUC), fitted on train
household-days and scored once on test households. The system uses FEATURES (E6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.features import HIGH_USE, habit_features, level_features, relative_shapes
from sparse_dictionary_gmm.segments import fit_segments

PROFILE_YEAR = lcl.SPLIT_YEAR - 1
PEAK = slice(34, 40)  # 17:00-20:00 local
BUDGET = 0.25         # share of household-days a programme targets
FEATURES = "CONTEXT+LEVEL+HAND+ATOMS"  # E6: best CV AUC over the feature sets below
SETS = {  # household blocks added to the day's context
    "CONTEXT": [],
    "CONTEXT+LEVEL": ["level"],
    "CONTEXT+LEVEL+ATOMS": ["level", "atoms"],
    "CONTEXT+LEVEL+SEGMENT": ["level", "segment"],
    "CONTEXT+LEVEL+HAND": ["level", "hand"],
    "CONTEXT+LEVEL+HAND+ATOMS": ["level", "hand", "atoms"],
}
MODELS = {
    "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
               {"logisticregression__C": [0.01, 0.1, 1]}),
    "random_forest": (RandomForestClassifier(n_estimators=200, max_samples=0.2, n_jobs=8, random_state=0),
                      {"min_samples_leaf": [20, 100]}),
    "hist_gb": (HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, early_stopping=False,
                                               random_state=0),
                {"max_leaf_nodes": [15, 31, 63]}),
}


def context(cal: pd.DataFrame, day: np.ndarray) -> pd.DataFrame:
    """Weather and calendar of each day, known in advance (the observed temperature stands in for a
    day-ahead forecast)."""
    c = cal.iloc[day]
    return pd.DataFrame({"temperature": ((c["temperatureMax"] + c["temperatureMin"]) / 2).to_numpy(),
                         "daylight_h": c["daylight_h"].to_numpy(),
                         "workday": c["workday"].to_numpy().astype(float),
                         "month": c["date"].dt.month.to_numpy()})


def profiles() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], np.ndarray]:
    """Profile-year blocks of the households (rows follow the profile-year households table) and each
    household's median daily kWh in that year."""
    kwh, hh, day, info, cal = lcl.load(PROFILE_YEAR)
    n = len(info)
    _, total = relative_shapes(kwh)
    fingerprint = fingerprints(PROFILE_YEAR)[0]["sparse"]["full"]
    # Segments: the tied GMM fitted on main-year train fingerprints, frozen, with its scaler.
    reps, info_main, _ = fingerprints()
    train_main = info_main["split"].to_numpy() == "train"
    scaler = StandardScaler().fit(reps["sparse"]["full"][train_main])
    gmm, order, _ = fit_segments(scaler.transform(reps["sparse"]["full"]), train_main)
    blocks = {
        "level": level_features(total, kwh, hh, n),
        "hand": habit_features(kwh, hh, n, context(cal, day)["temperature"].to_numpy(),
                               cal["season"].to_numpy()[day], cal["workday"].to_numpy()[day]),
        "atoms": pd.DataFrame(fingerprint, columns=[f"A{i:02d}" for i in range(fingerprint.shape[1])]),
        "segment": pd.DataFrame(gmm.predict_proba(scaler.transform(fingerprint))[:, order],
                                columns=[f"S{j}" for j in range(len(order))]),
    }
    median = pd.Series(total).groupby(hh).median().reindex(range(n)).to_numpy()
    return info, blocks, median


def target_days(info_profile: pd.DataFrame, median: np.ndarray) -> dict:
    """Clean main-year days of the profiled households: profile household row, context, high-use label,
    17-20 h kWh, winter flag and train mask (the household's split)."""
    kwh, hh, day, info, cal = lcl.load()
    row = pd.Series(np.arange(len(info_profile)), index=info_profile["LCLid"]).reindex(info["LCLid"]).to_numpy()
    keep = ~np.isnan(row[hh])
    assert (info_profile["split"].to_numpy() == info.set_index("LCLid").loc[info_profile["LCLid"], "split"].to_numpy()).all()
    house, day, kwh = row[hh[keep]].astype(int), day[keep], kwh[keep]
    return {"house": house, "day": day, "context": context(cal, day),
            "y": kwh.sum(axis=1) > HIGH_USE * median[house], "peak": kwh[:, PEAK].sum(axis=1),
            "winter": cal["season"].to_numpy()[day] == "Winter",
            "train": (info_profile["split"].to_numpy() == "train")[house]}


def matrix(name: str, ctx: pd.DataFrame, blocks: dict[str, pd.DataFrame], house: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Day context plus the household blocks of feature set `name` repeated on each of its days."""
    parts = [ctx] + [blocks[b] for b in SETS[name]]
    x = np.column_stack([ctx.to_numpy()] + [blocks[b].to_numpy()[house] for b in SETS[name]]).astype(np.float32)
    return x, [c for p in parts for c in p.columns]


def search(model: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> GridSearchCV:
    """GridSearchCV of one model (3-fold GroupKFold by household, AUC), refitted on all of x."""
    est, grid = MODELS[model]
    return GridSearchCV(est, grid, cv=GroupKFold(3), scoring="roc_auc", n_jobs=1).fit(x, y, groups=groups)


def tune(name: str, blocks: dict[str, pd.DataFrame], t: dict) -> tuple[str, GridSearchCV, np.ndarray]:
    """The best model by CV AUC on feature set `name` (the first one on ties), fitted on train
    household-days, and its predicted probabilities on test household-days."""
    x, _ = matrix(name, t["context"], blocks, t["house"])
    tr = t["train"]
    best = None
    for m in MODELS:
        s = search(m, x[tr], t["y"][tr], t["house"][tr])
        if best is None or s.best_score_ > best[1].best_score_:
            best = (m, s)
    return best[0], best[1], best[1].predict_proba(x[~tr])[:, 1]


def targeting(p: np.ndarray, y: np.ndarray, peak: np.ndarray, budget: float = BUDGET) -> dict:
    """Target the `budget` share of household-days with the highest predicted probability."""
    top = np.argsort(-p, kind="stable")[:int(round(budget * len(p)))]
    return {"precision": float(y[top].mean()), "recall": float(y[top].sum() / y.sum()),
            "peak_share": float(peak[top].sum() / peak.sum())}
