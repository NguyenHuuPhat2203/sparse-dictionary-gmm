"""E6 (CONFIRMATORY, see ../protocol.md): forecasting the high-use days of 2013 from the weather, the
calendar and the household's 2012 habits.

Households: the 2013 sample with >= 180 clean days in 2012 (as in E3c). Profiles use 2012 only; a 2013
day is high-use when its kWh exceeds HIGH_USE x the household's 2012 median day. Every model is tuned by
GroupKFold over train households, fitted on train household-days and scored once on test households.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import (HIGH_USE, encode, energy_shares, habit_features, household_mean,
                                            level_features, relative_shapes)
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
EXP = Path(__file__).resolve().parents[2]
PEAK = slice(34, 40)  # 17:00-20:00 local
BUDGET = 0.25         # share of household-days a programme targets
N_BOOT = 1000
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
COLORS = {"logreg": "tab:blue", "random_forest": "tab:green", "hist_gb": "tab:orange"}


def experiment(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), EXP / name / "code" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(cal: pd.DataFrame, day: np.ndarray) -> pd.DataFrame:
    """Weather and calendar of each day, known in advance (the observed temperature stands in for a
    day-ahead forecast)."""
    c = cal.iloc[day]
    return pd.DataFrame({"temperature": ((c["temperatureMax"] + c["temperatureMin"]) / 2).to_numpy(),
                         "daylight_h": c["daylight_h"].to_numpy(),
                         "workday": c["workday"].to_numpy().astype(float),
                         "month": c["date"].dt.month.to_numpy()})


def profiles() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], np.ndarray]:
    """2012 profile blocks of the replication households (rows follow the 2012 households table) and each
    household's median daily kWh in 2012."""
    kwh, hh, day, info, cal = lcl.load(2012)
    n = len(info)
    r, total = relative_shapes(kwh)
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    fingerprint = np.sqrt(household_mean(energy_shares(encode(r, sd["atoms"], float(sd["alpha"])), sd["atoms"]), hh, n))
    # Segments: the E3d tied GMM fitted on 2013 train fingerprints, frozen, with its scaler (as in E3c).
    e3, e3d = experiment("e3-clustering"), experiment("e3d-segments")
    reps, info13, _ = e3.representations()
    train13 = info13["split"].to_numpy() == "train"
    scaler = StandardScaler().fit(reps["sparse"]["full"][train13])
    gmm, order, _ = e3d.fit_segments(scaler.transform(reps["sparse"]["full"]), train13)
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


def target_days(info12: pd.DataFrame, median12: np.ndarray) -> dict:
    """Clean 2013 days of the replication households: 2012 household row, context, label, 17-20 h kWh."""
    kwh, hh, day, info, cal = lcl.load()
    row12 = pd.Series(np.arange(len(info12)), index=info12["LCLid"]).reindex(info["LCLid"]).to_numpy()
    keep = ~np.isnan(row12[hh])
    assert (info12["split"].to_numpy() == info.set_index("LCLid").loc[info12["LCLid"], "split"].to_numpy()).all()
    house, day, kwh = row12[hh[keep]].astype(int), day[keep], kwh[keep]
    return {"house": house, "day": day, "context": context(cal, day),
            "y": kwh.sum(axis=1) > HIGH_USE * median12[house], "peak": kwh[:, PEAK].sum(axis=1),
            "winter": cal["season"].to_numpy()[day] == "Winter"}


def matrix(name: str, ctx: pd.DataFrame, blocks: dict[str, pd.DataFrame], house: np.ndarray) -> tuple[np.ndarray, list[str]]:
    parts = [ctx] + [blocks[b] for b in SETS[name]]
    x = np.column_stack([ctx.to_numpy()] + [blocks[b].to_numpy()[house] for b in SETS[name]]).astype(np.float32)
    return x, [c for p in parts for c in p.columns]


def targeting(p: np.ndarray, y: np.ndarray, peak: np.ndarray, budget: float = BUDGET) -> dict:
    """Target the `budget` share of household-days with the highest predicted probability."""
    top = np.argsort(-p, kind="stable")[:int(round(budget * len(p)))]
    return {"precision": float(y[top].mean()), "recall": float(y[top].sum() / y.sum()),
            "peak_share": float(peak[top].sum() / peak.sum())}


class ClusterBootstrap:
    """Resamples of the test households with replacement, the same for every model (paired tests)."""

    def __init__(self, house: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
        _, self.house = np.unique(house, return_inverse=True)
        n = int(self.house.max()) + 1
        rng = np.random.default_rng(seed)
        self.weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(float)
        self.y = y

    def auc(self, p: np.ndarray) -> np.ndarray:
        """AUC on each resample: a row counts as often as its household was drawn; ties count half."""
        _, inv = np.unique(p, return_inverse=True)
        k = int(inv.max()) + 1
        out = np.empty(len(self.weights))
        for b, w in enumerate(self.weights):
            wr = w[self.house]
            pos = np.bincount(inv, weights=wr * self.y, minlength=k)
            neg = np.bincount(inv, weights=wr * ~self.y, minlength=k)
            out[b] = (pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum())
        return out

    def precision(self, p: np.ndarray, budget: float = BUDGET) -> np.ndarray:
        """Precision of the top `budget` share of the (weighted) household-days on each resample."""
        order = np.argsort(-p, kind="stable")
        house, y = self.house[order], self.y[order]
        out = np.empty(len(self.weights))
        for b, w in enumerate(self.weights):
            wr = w[house]
            take = np.cumsum(wr) <= budget * wr.sum()
            out[b] = (wr * y)[take].sum() / wr[take].sum()
        return out


def ci(a: np.ndarray, b: np.ndarray, point: float) -> dict:
    lo, hi = np.percentile(a - b, [2.5, 97.5])
    return {"diff": float(point), "ci_lo": float(lo), "ci_hi": float(hi)}


def verdict_sign(tests: list[dict]) -> str:
    above, below = sum(t["ci_lo"] > 0 for t in tests), sum(t["ci_hi"] < 0 for t in tests)
    return "supported" if above >= 2 else "refuted" if below >= 2 else "inconclusive"


def verdict_band(tests: list[dict], band: float = 0.01) -> str:
    inside = sum(-band <= t["ci_lo"] and t["ci_hi"] <= band for t in tests)
    outside = sum(t["ci_lo"] > band or t["ci_hi"] < -band for t in tests)
    return "supported" if inside >= 2 else "refuted" if outside >= 2 else "inconclusive"


def importance(model, x: np.ndarray, columns: list[str], y: np.ndarray, repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """Drop in test AUC when one feature is shuffled across household-days (the atom fingerprint and the
    segment posteriors are shuffled as one block each)."""
    groups: dict[str, list[int]] = {}
    for j, c in enumerate(columns):
        block = "atoms" if c[0] == "A" and c[1:].isdigit() else "segment" if c[0] == "S" and c[1:].isdigit() else c
        groups.setdefault(block, []).append(j)
    base = roc_auc_score(y, model.predict_proba(x)[:, 1])
    rng = np.random.default_rng(seed)
    rows = []
    for g, cols in groups.items():
        drops = []
        for _ in range(repeats):
            xp = x.copy()
            xp[:, cols] = x[np.ix_(rng.permutation(len(x)), cols)]
            drops.append(base - roc_auc_score(y, model.predict_proba(xp)[:, 1]))
        rows.append({"feature": g, "auc_drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False)


def plot(runs: pd.DataFrame, y: np.ndarray, peak: np.ndarray, curves: dict[str, np.ndarray], winter: dict) -> None:
    """Test AUC of every (features, model) and the targeting curves of the best context-only and best model."""
    names = list(SETS)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, m in enumerate(MODELS):
        r = runs[runs.model == m].set_index("features").loc[names]
        xs = np.arange(len(names)) + (i - 1) * 0.27
        ax.bar(xs, r.test_auc, 0.27, color=COLORS[m], label=m)
        ax.errorbar(xs, r.test_auc, yerr=[r.test_auc - r.auc_lo, r.auc_hi - r.test_auc], fmt="none", ecolor="k",
                    lw=0.8, capsize=2)
    ax.set_xticks(range(len(names)), [n if n == "CONTEXT" else n.replace("CONTEXT", "") for n in names], fontsize=8)
    ax.set_ylim(0.5, None); ax.set_ylabel("AUC (test households, 2013)"); ax.legend(fontsize=8, ncol=3)
    ax.set_title("High-use day forecast: context of the day + 2012 household profile", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "e6_auc.png", dpi=150); plt.close(fig)

    share = np.arange(1, len(y) + 1) / len(y)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for (label, p), color in zip(curves.items(), ("tab:gray", "tab:red")):
        order = np.argsort(-p, kind="stable")
        axes[0].plot(share, np.cumsum(y[order]) / y.sum(), color=color, label=label)
        axes[1].plot(share, np.cumsum(peak[order]) / peak.sum(), color=color, label=label)
    for ax, key in zip(axes, ("recall", "peak_share")):
        ax.plot([0, 1], [0, 1], color="gray", ls=":", label="random")
        ax.axvline(BUDGET, color="gray", ls="--", lw=0.8)
        ax.scatter([winter["share_of_days"]], [winter[key]], marker="s", color="k", zorder=3, label="all winter days")
        ax.set_xlabel("share of household-days targeted")
    axes[0].set_ylabel("share of high-use days caught"); axes[1].set_ylabel("share of 17:00-20:00 energy")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "e6_targeting.png", dpi=150); plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    info12, blocks, median12 = profiles()
    t = target_days(info12, median12)
    train = (info12["split"].to_numpy() == "train")[t["house"]]
    y, ytest = t["y"], t["y"][~train]
    print(f"households {len(info12)} (test {(info12.split == 'test').sum()}), days {len(y)}, P(high) train "
          f"{y[train].mean():.3f} test {ytest.mean():.3f}, setup {time.time() - t0:.0f} s", flush=True)
    boot = ClusterBootstrap(t["house"][~train], ytest)
    rows, preds, boots, best = [], {}, {}, {}
    for name in SETS:
        x, columns = matrix(name, t["context"], blocks, t["house"])
        for m, (est, grid) in MODELS.items():
            t1 = time.time()
            search = GridSearchCV(est, grid, cv=GroupKFold(3), scoring="roc_auc", n_jobs=1)
            search.fit(x[train], y[train], groups=t["house"][train])
            p = search.predict_proba(x[~train])[:, 1]
            preds[(name, m)], boots[(name, m)] = p, boot.auc(p)
            lo, hi = np.percentile(boots[(name, m)], [2.5, 97.5])
            rows.append({"features": name, "model": m, "n_features": x.shape[1],
                         "best_params": json.dumps(search.best_params_), "cv_auc": search.best_score_,
                         "test_auc": roc_auc_score(ytest, p), "auc_lo": lo, "auc_hi": hi,
                         **targeting(p, ytest, t["peak"][~train]), "fit_s": time.time() - t1})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "e6_runs.csv", index=False)  # partial results survive a crash
            for key in ("overall", "context") if name == "CONTEXT" else ("overall",):
                if key not in best or search.best_score_ > best[key][0]:
                    best[key] = (search.best_score_, name, m, search.best_estimator_, columns)
    runs = pd.DataFrame(rows)

    auc = {k: roc_auc_score(ytest, p) for k, p in preds.items()}

    def compare(a: str, b: str) -> list[dict]:
        return [{"model": m, **ci(boots[(a, m)], boots[(b, m)], auc[(a, m)] - auc[(b, m)])} for m in MODELS]

    h8a = compare("CONTEXT+LEVEL+HAND", "CONTEXT")
    h8b = compare("CONTEXT+LEVEL+ATOMS", "CONTEXT+LEVEL")
    h8c = compare("CONTEXT+LEVEL+HAND+ATOMS", "CONTEXT+LEVEL+HAND")
    segment = compare("CONTEXT+LEVEL+SEGMENT", "CONTEXT+LEVEL")
    (_, b_name, b_model, b_est, b_cols), (_, c_name, c_model, _, _) = best["overall"], best["context"]
    pa, pc = preds[(b_name, b_model)], preds[(c_name, c_model)]
    peak_test = t["peak"][~train]
    h8d = ci(boot.precision(pa), boot.precision(pc),
             targeting(pa, ytest, peak_test)["precision"] - targeting(pc, ytest, peak_test)["precision"])
    h8d["verdict"] = "supported" if h8d["ci_lo"] > 0 else "refuted" if h8d["ci_hi"] < 0 else "inconclusive"
    w = t["winter"][~train]
    winter = {"share_of_days": float(w.mean()), "precision": float(ytest[w].mean()),
              "recall": float(ytest[w].sum() / ytest.sum()), "peak_share": float(peak_test[w].sum() / peak_test.sum())}

    x_best, _ = matrix(b_name, t["context"], blocks, t["house"])
    imp = importance(b_est, x_best[~train], b_cols, ytest)
    imp.to_csv(OUT / "e6_importance.csv", index=False)
    np.savez_compressed(OUT / "e6_test_predictions.npz", lclid=info12["LCLid"].to_numpy().astype("U16"),
                        house=t["house"][~train], day=t["day"][~train], y=ytest, peak=peak_test, winter=w,
                        p_best=pa.astype(np.float32), p_context=pc.astype(np.float32))
    result = {
        "households": int(len(info12)), "test_households": int((info12.split == "test").sum()),
        "train_days": int(train.sum()), "test_days": int((~train).sum()),
        "p_high_train": float(y[train].mean()), "p_high_test": float(ytest.mean()),
        "best": {"features": b_name, "model": b_model, "params": runs.set_index(["features", "model"]).loc[(b_name, b_model), "best_params"],
                 "test_auc": auc[(b_name, b_model)], **targeting(pa, ytest, peak_test)},
        "best_context": {"features": c_name, "model": c_model, "test_auc": auc[(c_name, c_model)],
                         **targeting(pc, ytest, peak_test)},
        "winter_rule": winter,
        "hypotheses": {"H8a": {"tests": h8a, "verdict": verdict_sign(h8a)},
                       "H8b": {"tests": h8b, "verdict": verdict_sign(h8b)},
                       "H8c": {"tests": h8c, "verdict": verdict_band(h8c)},
                       "H8d": h8d},
        "exploratory_segment_minus_level": segment,
        "run_minutes": (time.time() - t0) / 60,
    }
    (OUT / "e6_result.json").write_text(json.dumps(result, indent=2))
    plot(runs, ytest, peak_test, {f"best context-only ({c_model})": pc, f"best model ({b_name}, {b_model})": pa}, winter)
    print(runs.drop(columns="best_params").round(3).to_string())
    print(imp.round(4).to_string())
    print(json.dumps({k: v for k, v in result.items() if k != "hypotheses"}, indent=2))
    print(json.dumps(result["hypotheses"], indent=2))


def replot() -> None:
    """Redraw both figures from the saved runs, test predictions and result."""
    runs = pd.read_csv(OUT / "e6_runs.csv")
    z = np.load(OUT / "e6_test_predictions.npz")
    result = json.loads((OUT / "e6_result.json").read_text())
    b, c = result["best"], result["best_context"]
    plot(runs, z["y"], z["peak"], {f"best context-only ({c['model']})": z["p_context"],
                                   f"best model ({b['features']}, {b['model']})": z["p_best"]}, result["winter_rule"])


def fit_best() -> tuple[dict, object, list[str]]:
    """E6's best model (features, model and parameters from e6_result.json) refitted on all train
    household-days: the same fit GridSearchCV made after the search."""
    best = json.loads((OUT / "e6_result.json").read_text())["best"]
    info12, blocks, median12 = profiles()
    t = target_days(info12, median12)
    train = (info12["split"].to_numpy() == "train")[t["house"]]
    x, columns = matrix(best["features"], t["context"], blocks, t["house"])
    model = clone(MODELS[best["model"]][0]).set_params(**json.loads(best["params"]))
    return best, model.fit(x[train], t["y"][train]), columns


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
