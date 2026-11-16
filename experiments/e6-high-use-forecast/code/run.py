"""E6 (CONFIRMATORY, see ../protocol.md): forecasting the high-use days of 2013 from the weather, the
calendar and the household's 2012 habits.

Data, feature sets, models and tuning are in sparse_dictionary_gmm.forecast. Here: every (feature set,
model) pair, the cluster bootstrap over test households, the hypothesis tests and the importance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sparse_dictionary_gmm.forecast import BUDGET, MODELS, SETS, matrix, profiles, search, target_days, targeting

OUT = Path(__file__).resolve().parents[1] / "results"
N_BOOT = 1000
COLORS = {"logreg": "tab:blue", "random_forest": "tab:green", "hist_gb": "tab:orange"}
NAMES = {"logreg": "logistic regression", "random_forest": "random forest", "hist_gb": "gradient boosting"}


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
        ax.bar(xs, r.test_auc, 0.27, color=COLORS[m], label=NAMES[m])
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
    train = t["train"]
    y, ytest = t["y"], t["y"][~train]
    print(f"households {len(info12)} (test {(info12.split == 'test').sum()}), days {len(y)}, P(high) train "
          f"{y[train].mean():.3f} test {ytest.mean():.3f}, setup {time.time() - t0:.0f} s", flush=True)
    boot = ClusterBootstrap(t["house"][~train], ytest)
    rows, preds, boots, best = [], {}, {}, {}
    for name in SETS:
        x, columns = matrix(name, t["context"], blocks, t["house"])
        for m in MODELS:
            t1 = time.time()
            search_ = search(m, x[train], y[train], t["house"][train])
            p = search_.predict_proba(x[~train])[:, 1]
            preds[(name, m)], boots[(name, m)] = p, boot.auc(p)
            lo, hi = np.percentile(boots[(name, m)], [2.5, 97.5])
            rows.append({"features": name, "model": m, "n_features": x.shape[1],
                         "best_params": json.dumps(search_.best_params_), "cv_auc": search_.best_score_,
                         "test_auc": roc_auc_score(ytest, p), "auc_lo": lo, "auc_hi": hi,
                         **targeting(p, ytest, t["peak"][~train]), "fit_s": time.time() - t1})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "e6_runs.csv", index=False)  # partial results survive a crash
            for key in ("overall", "context") if name == "CONTEXT" else ("overall",):
                if key not in best or search_.best_score_ > best[key][0]:
                    best[key] = (search_.best_score_, name, m, search_.best_estimator_, columns)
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
    plot(runs, ytest, peak_test, {f"weather and calendar only ({NAMES[c_model]})": pc,
                                  f"with the 2012 household profile ({NAMES[b_model]})": pa}, winter)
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
    plot(runs, z["y"], z["peak"], {f"weather and calendar only ({NAMES[c['model']]})": z["p_context"],
                                   f"with the 2012 household profile ({NAMES[b['model']]})": z["p_best"]},
         result["winter_rule"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
