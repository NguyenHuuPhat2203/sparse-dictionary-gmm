"""E3d (DESCRIPTIVE): household segments from the model E3b/E3c found reliable, GMM with a tied
covariance on sparse fingerprints. k chosen by BIC on 2013 train households; portraits use all
households (labels are only described, never used for fitting)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import household_mean

OUT = Path(__file__).resolve().parents[1] / "results"
E3 = Path(__file__).resolve().parents[2] / "e3-clustering" / "code" / "run.py"
HOURS = np.arange(48) / 2


def fit_segments(x: np.ndarray, train: np.ndarray) -> tuple[GaussianMixture, np.ndarray, pd.Series]:
    """Tied GMM on standardised fingerprints: k by mean BIC over 5 seeds on train households, then the seed
    with the lowest BIC. `order` lists the components by segment size over all households (S0 = largest)."""
    fits = {(k, s): GaussianMixture(k, covariance_type="tied", n_init=3, random_state=s).fit(x[train])
            for k in range(2, 11) for s in range(5)}
    bic = pd.Series({ks: m.bic(x[train]) for ks, m in fits.items()})
    k_best = int(bic.groupby(level=0).mean().idxmin())
    model = fits[min(((k_best, s) for s in range(5)), key=lambda ks: bic[ks])]
    order = np.argsort(-np.bincount(model.predict(x), minlength=k_best))
    return model, order, bic


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("e3run", E3)
    e3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e3)
    reps, info, atoms = e3.representations()
    train = info["split"].to_numpy() == "train"
    scaler = StandardScaler().fit(reps["sparse"]["full"][train])
    x = scaler.transform(reps["sparse"]["full"])

    model, order, bic = fit_segments(x, train)
    k_best = model.n_components
    post = model.predict_proba(x)[:, order]  # column j = segment Sj
    seg = post.argmax(axis=1)
    conf = post.max(axis=1)

    kwh, hh, _, _, _ = lcl.load()
    daily = household_mean(kwh.sum(axis=1, keepdims=True), hh, len(info))[:, 0]
    shares = reps["sparse"]["full"] ** 2
    raw = reps["raw"]["full"]
    rows = []
    ncol = min(k_best, 5)
    nrow = int(np.ceil(k_best / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.6 * nrow), sharey=True, sharex=True)
    for j, ax in enumerate(np.atleast_1d(axes).flat):
        m = seg == j
        lift = shares[m].mean(axis=0) / shares.mean(axis=0)
        top = np.argsort(lift)[::-1][:3]
        peaks = [f"{a.argmax() // 2:02d}:{30 * (a.argmax() % 2):02d}" for a in atoms[top]]
        ax.plot(HOURS, raw[m].mean(axis=0), color="tab:blue")
        ax.plot(HOURS, raw.mean(axis=0), color="gray", ls="--", lw=0.8)
        ax.set_title(f"S{j}: {m.mean():.0%} of households, {daily[m].mean():.1f} kWh/day\n"
                     + ", ".join(f"A{t:02d}" for t in top), fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24])
        rows.append({"segment": f"S{j}", "households": int(m.sum()), "share": float(m.mean()),
                     "mean_daily_kwh": float(daily[m].mean()), "confident_share": float((conf[m] >= 0.9).mean()),
                     "top_atoms": [f"A{t:02d} ({p}, x{lift[t]:.2f})" for t, p in zip(top, peaks)],
                     **{f"acorn_{g}": float((info.acorn_group[m] == g).mean()) for g in lcl.GROUPS},
                     "tou_share": float((info.tariff[m] == "ToU").mean())})
    for ax in np.atleast_1d(axes)[:, 0] if nrow > 1 else np.atleast_1d(axes)[:1]:
        ax.set_ylabel("mean relative load")
    fig.tight_layout(); fig.savefig(OUT / "segments_gmm_tied.png", dpi=150); plt.close(fig)

    result = {"k_bic": k_best, "bic_mean_by_k": bic.groupby(level=0).mean().to_dict(),
              "confident_share_all": float((conf >= 0.9).mean()), "segments": rows}
    (OUT / "e3d_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
