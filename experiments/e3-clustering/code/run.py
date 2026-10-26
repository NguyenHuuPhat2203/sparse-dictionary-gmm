"""E3 (CONFIRMATORY, see ../protocol.md): household segmentation, GMM vs k-means x sparse vs raw.

Models are fitted on full-year fingerprints of train households and applied to test households.
Test-retest reliability: the same model assigns each test household twice, once from its odd-ISO-week
days and once from its even-ISO-week days; ARI between the two assignments.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import energy_shares, household_mean, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
KS = range(2, 11)
SEEDS = range(5)
HOURS = np.arange(48) / 2


def representations() -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame, np.ndarray]:
    """{rep: {"full"|"odd"|"even": household x feature}}, households table, atoms."""
    kwh, hh, day, info, cal = lcl.load()
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    atoms, codes = sd["atoms"], sd["codes"]
    r, _ = relative_shapes(kwh)
    shares = energy_shares(codes, atoms)
    odd = (cal["date"].dt.isocalendar().week.to_numpy() % 2 == 1)[day]
    n = len(info)
    reps = {}
    for name, values, transform in (("sparse", shares, np.sqrt), ("raw", r, lambda v: v)):
        reps[name] = {"full": transform(household_mean(values, hh, n)),
                      "odd": transform(household_mean(values[odd], hh[odd], n)),
                      "even": transform(household_mean(values[~odd], hh[~odd], n))}
    return reps, info, atoms


def model(alg: str, k: int, seed: int, cov: str = "full"):
    if alg == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    return GaussianMixture(n_components=k, covariance_type=cov, n_init=3, random_state=seed)


def icl(gmm: GaussianMixture, x: np.ndarray) -> float:
    """Integrated completed likelihood (Biernacki et al. 2000): BIC + 2 * classification entropy."""
    tau = gmm.predict_proba(x)
    return gmm.bic(x) - 2 * float((tau * np.log(np.clip(tau, 1e-300, None))).sum())


def boot_diff(a_odd, a_even, b_odd, b_even, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap over test households of mean-over-seeds retest ARI(a) - ARI(b)."""
    rng = np.random.default_rng(seed)
    n = a_odd.shape[1]
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        da = np.mean([adjusted_rand_score(o[i], e[i]) for o, e in zip(a_odd, a_even)])
        db = np.mean([adjusted_rand_score(o[i], e[i]) for o, e in zip(b_odd, b_even)])
        diffs.append(da - db)
    point = np.mean([adjusted_rand_score(o, e) for o, e in zip(a_odd, a_even)]) - np.mean(
        [adjusted_rand_score(o, e) for o, e in zip(b_odd, b_even)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def plot_selection(summary: pd.DataFrame, k_star: int) -> None:
    """Model selection (BIC / ICL of the GMM) and the four retest curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for rep, ls in (("sparse", "-"), ("raw", "--")):
        g = summary[(summary.rep == rep) & (summary.alg == "gmm")]
        axes[0].plot(g.k, g.bic_train, ls=ls, marker="o", label=f"BIC ({rep})")
        axes[0].plot(g.k, g.icl_train, ls=ls, marker="s", label=f"ICL ({rep})")
        for alg, c in (("gmm", "tab:blue"), ("kmeans", "tab:orange")):
            g2 = summary[(summary.rep == rep) & (summary.alg == alg)]
            axes[1].plot(g2.k, g2.retest_ari, ls=ls, marker="o", color=c, label=f"{alg} - {rep}")
    axes[0].axvline(k_star, color="gray", ls=":"); axes[0].set_xlabel("k"); axes[0].set_title("GMM: BIC / ICL on train households"); axes[0].legend(fontsize=7)
    axes[1].axvline(k_star, color="gray", ls=":"); axes[1].set_xlabel("k"); axes[1].set_ylabel("ARI, odd vs even weeks")
    axes[1].set_title("retest reliability on test households"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "selection_and_retest.png", dpi=150); plt.close(fig)


def portraits(seg: np.ndarray, k: int, reps: dict[str, dict[str, np.ndarray]], info: pd.DataFrame) -> list[dict]:
    """Segment portraits (mean shape, top atoms by lift) drawn to segments_gmm_sparse.png; one row per segment."""
    shares = reps["sparse"]["full"] ** 2  # back from sqrt
    raw = reps["raw"]["full"]
    kwh, hh, _, _, _ = lcl.load()
    daily = household_mean(kwh.sum(axis=1, keepdims=True), hh, len(info))[:, 0]
    rows = []
    fig, axes = plt.subplots(1, k, figsize=(2.6 * k, 2.8), sharey=True)
    for j, ax in enumerate(np.atleast_1d(axes)):
        m = seg == j
        lift = shares[m].mean(axis=0) / shares.mean(axis=0)
        top = np.argsort(lift)[::-1][:3]
        ax.plot(HOURS, raw[m].mean(axis=0), color="tab:blue")
        ax.plot(HOURS, raw.mean(axis=0), color="gray", ls="--", lw=0.8)
        ax.set_title(f"S{j}: {m.mean():.0%} of households\n" + ", ".join(f"A{t:02d}" for t in top), fontsize=8)
        ax.set_xticks([0, 6, 12, 18, 24])
        rows.append({"segment": f"S{j}", "households": int(m.sum()), "share": float(m.mean()),
                     "mean_daily_kwh": float(daily[m].mean()), "top_atoms_by_lift": [f"A{t:02d}" for t in top],
                     "top_atom_lifts": [float(lift[t]) for t in top],
                     **{f"acorn_{g}": float((info.acorn_group[m] == g).mean()) for g in lcl.GROUPS},
                     "tou_share": float((info.tariff[m] == "ToU").mean())})
    np.atleast_1d(axes)[0].set_ylabel("mean relative load")
    fig.tight_layout(); fig.savefig(OUT / "segments_gmm_sparse.png", dpi=150); plt.close(fig)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reps, info, atoms = representations()
    train = info["split"].to_numpy() == "train"
    acorn, tariff = info["acorn_group"].to_numpy(), info["tariff"].to_numpy()
    rows, labels = [], {}
    cov_choice = {}
    for rep, views in reps.items():
        scaler = StandardScaler().fit(views["full"][train])
        x = {v: scaler.transform(views[v]) for v in views}
        for k in KS:
            # Covariance structure of the GMM chosen by BIC on train households (seed 0).
            bics = {c: model("gmm", k, 0, c).fit(x["full"][train]).bic(x["full"][train]) for c in ("diag", "full")}
            cov_choice[(rep, k)] = min(bics, key=bics.get)
            for alg in ("kmeans", "gmm"):
                for seed in SEEDS:
                    m = model(alg, k, seed, cov_choice[(rep, k)]).fit(x["full"][train])
                    lab = {v: m.predict(x[v][~train]) for v in ("full", "odd", "even")}
                    labels[(rep, alg, k, seed)] = lab
                    row = {"rep": rep, "alg": alg, "k": k, "seed": seed,
                           "cov": cov_choice[(rep, k)] if alg == "gmm" else "-",
                           "retest_ari": adjusted_rand_score(lab["odd"], lab["even"]),
                           "silhouette": silhouette_score(x["full"][~train], lab["full"]) if len(set(lab["full"])) > 1 else np.nan,
                           "nmi_acorn": normalized_mutual_info_score(acorn[~train], lab["full"]),
                           "nmi_tariff": normalized_mutual_info_score(tariff[~train], lab["full"]),
                           "min_cluster_share": np.bincount(lab["full"], minlength=k).min() / (~train).sum()}
                    if alg == "gmm":
                        row["bic_train"] = m.bic(x["full"][train])
                        row["icl_train"] = icl(m, x["full"][train])
                    rows.append(row)
            print(rep, k, cov_choice[(rep, k)], flush=True)
    df = pd.DataFrame(rows)
    for (rep, alg, k), g in df.groupby(["rep", "alg", "k"]):
        seeds_lab = [labels[(rep, alg, k, s)]["full"] for s in SEEDS]
        df.loc[g.index, "seed_ari"] = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(seeds_lab, 2)])
    df.to_csv(OUT / "e3_runs.csv", index=False)
    summary = df.groupby(["rep", "alg", "k"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    summary.to_csv(OUT / "e3_summary.csv", index=False)

    icl_curve = summary[(summary.rep == "sparse") & (summary.alg == "gmm")].set_index("k")["icl_train"]
    k_star = int(icl_curve.idxmin())
    tests = {}
    for name, (a, b) in {"gmm_sparse_vs_kmeans_sparse": (("sparse", "gmm"), ("sparse", "kmeans")),
                         "gmm_sparse_vs_gmm_raw": (("sparse", "gmm"), ("raw", "gmm")),
                         "kmeans_sparse_vs_kmeans_raw": (("sparse", "kmeans"), ("raw", "kmeans")),
                         "gmm_raw_vs_kmeans_raw": (("raw", "gmm"), ("raw", "kmeans"))}.items():
        get = lambda rep_alg, view: np.array([labels[(*rep_alg, k_star, s)][view] for s in SEEDS])
        tests[name] = dict(zip(("diff", "ci_lo", "ci_hi"), boot_diff(get(a, "odd"), get(a, "even"), get(b, "odd"), get(b, "even"))))
    avg_over_k = summary.groupby(["rep", "alg"])["retest_ari"].mean().to_dict()

    plot_selection(summary, k_star)

    # Segments of the GMM on sparse fingerprints at k*, seed 0; posteriors cached for E4.
    rep = reps["sparse"]
    scaler = StandardScaler().fit(rep["full"][train])
    gmm = model("gmm", k_star, 0, cov_choice[("sparse", k_star)]).fit(scaler.transform(rep["full"][train]))
    post = gmm.predict_proba(scaler.transform(rep["full"]))
    seg = post.argmax(axis=1)
    km = model("kmeans", k_star, 0).fit(scaler.transform(rep["full"][train]))
    np.savez_compressed(PROCESSED_DIR / "segments.npz", gmm_posterior=post, gmm_label=seg,
                        kmeans_label=km.predict(scaler.transform(rep["full"])), k=k_star)
    portrait = portraits(seg, k_star, reps, info)

    result = {"k_star": k_star, "cov_choice": {f"{r}_{k}": c for (r, k), c in cov_choice.items()},
              "at_k_star": summary[summary.k == k_star].to_dict(orient="records"),
              "retest_diff_tests_at_k_star": tests, "retest_ari_mean_over_k": {f"{r}_{a}": v for (r, a), v in avg_over_k.items()},
              "segments": portrait}
    (OUT / "e3_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(summary.to_string())
    print(json.dumps({"k_star": k_star, "tests": tests, "avg_over_k": result["retest_ari_mean_over_k"]}, indent=2))


def replot() -> None:
    """Redraw the figures from e3_summary.csv, e3_result.json and the cached segments."""
    plot_selection(pd.read_csv(OUT / "e3_summary.csv"), json.loads((OUT / "e3_result.json").read_text())["k_star"])
    reps, info, _ = representations()
    seg = np.load(PROCESSED_DIR / "segments.npz")
    portraits(seg["gmm_label"], int(seg["k"]), reps, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replot", action="store_true", help="only redraw the figures from the saved results")
    if p.parse_args().replot:
        replot()
    else:
        main()
