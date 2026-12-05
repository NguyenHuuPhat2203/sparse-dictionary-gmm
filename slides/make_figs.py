"""Figures of the presentation (slides/figures/*.pdf), labelled in Vietnamese.

The running example is the demo's sample household meter 2222 (heat pump, EV, no PV), analysed with the saved
models in app/model.joblib exactly as the demo app does; the other figures read the saved experiment results.
Needs data/processed (for the PCA comparison) and app/model.joblib. Run: .venv/Scripts/python slides/make_figs.py
"""
from pathlib import Path
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter, ScalarFormatter
from sklearn.decomposition import PCA

from sparse_dictionary_gmm import demo, fluvius
from sparse_dictionary_gmm.dictionary import sample_days
from sparse_dictionary_gmm.features import relative_shapes
from sparse_dictionary_gmm.settings import APP_DIR, EXPERIMENTS_DIR as EXP, FIGURES_DIR

OUT = Path(__file__).resolve().parent / "figures"
DAY = pd.Timestamp("2024-01-13")  # winter high-use day of the example household with atom A02 active
HOURS = np.arange(48) / 2
W, H = 3.0, 2.35  # inches; the figure column of a slide
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 6.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def finish(fig, ax_list, name: str) -> None:
    """Decimal comma on numeric axes (axes with their own tick labels keep them), tight layout, save."""
    for ax in ax_list:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(COMMA)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / name)
    plt.close(fig)


def clock(ax) -> None:
    ax.set_xticks(range(0, 25, 6))
    ax.set_xlim(0, 24)
    ax.set_xlabel("giờ địa phương (h)")


def draw_gmm_cov_types() -> None:
    """2x2 visual illustration of the four GMM covariance types (spherical, diag, tied, full)."""
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    means = (np.array([-1.35, -0.55]), np.array([1.35, 0.55]))
    colors = ("tab:blue", "tab:orange")
    specs = [
        ("spherical ($\\sigma_j^2 I$)\nhình tròn, không xoay",
         (np.array([[0.32, 0.0], [0.0, 0.32]]), np.array([[0.68, 0.0], [0.0, 0.68]]))),
        ("diag (đường chéo)\nelip song song trục",
         (np.array([[0.85, 0.0], [0.0, 0.22]]), np.array([[0.22, 0.0], [0.0, 0.85]]))),
        ("tied ($\\Sigma$ chung)\nelip xoay, cùng hình dạng",
         (np.array([[0.78, 0.52], [0.52, 0.48]]), np.array([[0.78, 0.52], [0.52, 0.48]]))),
        ("full ($\\Sigma_j$ riêng)\nmỗi cụm một elip tự do",
         (np.array([[0.85, 0.58], [0.58, 0.50]]), np.array([[0.68, -0.45], [-0.45, 0.45]]))),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 2.85), sharex=True, sharey=True)
    for ax, (title, covs) in zip(axes.flat, specs):
        for mu, cov, col in zip(means, covs, colors):
            pts = rng.multivariate_normal(mu, cov, size=65)
            ax.scatter(pts[:, 0], pts[:, 1], s=5, color=col, alpha=0.22, edgecolors="none")
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
            for scale, ls, lw in ((1.0, "-", 1.1), (2.0, "--", 0.85)):
                w, h = 2 * scale * np.sqrt(vals)
                ax.add_patch(Ellipse(mu, w, h, angle=angle, facecolor="none", edgecolor=col, ls=ls, lw=lw))
            ax.plot(mu[0], mu[1], marker="+", ms=4.5, mew=1.1, color=col)
        is_tied = title.startswith("tied")
        ax.set_title(title, fontsize=7.5, fontweight="bold" if is_tied else "normal",
                     color="#1f77b4" if is_tied else "black", pad=3)
        ax.set_xlim(-3.4, 3.4)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#1f77b4" if is_tied else "#cccccc")
            ax.spines[side].set_linewidth(1.1 if is_tied else 0.6)
    fig.tight_layout(pad=0.35, h_pad=0.5, w_pad=0.4)
    fig.savefig(OUT / "gmm_cov_types.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    draw_gmm_cov_types()
    model = demo.load_model(APP_DIR / "model.joblib")
    atoms, peaks = model["atoms"], model["atom_peaks"]
    a = demo.analyse(demo.read_raw(APP_DIR / "samples" / "meter_2222_2024.csv.gz"), 2024, model)
    i = int(np.flatnonzero(a["dates"] == DAY)[0])
    kwh, total, r, c, share = a["kwh"][i], a["total"][i], a["shape"][i], a["codes"][i], a["shares"][i]

    # Slide: one day of the example household, kWh and relative shape on twin axes.
    fig, ax = plt.subplots(figsize=(W, H))
    ax.bar(HOURS + 0.25, kwh, width=0.45, color="tab:blue")
    ax.set_ylabel("điện năng (kWh mỗi nửa giờ)")
    clock(ax)
    right = ax.twinx()
    right.set_ylim(np.array(ax.get_ylim()) * 48 / total)
    right.set_ylabel("hình dạng tương đối r")
    right.spines["right"].set_visible(True)
    ax.set_title(f"Hộ 2222, ngày {DAY:%d/%m/%Y}: T = {total:.1f} kWh".replace(".", ","))
    finish(fig, [ax, right], "day.pdf")

    # Slide: the same day as a sum of a few atoms.
    top = [k for k in np.argsort(share)[::-1] if share[k] >= 0.05]
    fig, ax = plt.subplots(figsize=(W, H * 1.2))
    base = np.zeros(48)
    for k, color in zip(top, ("tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown")):
        part = c[k] * atoms[k]
        ax.fill_between(HOURS, base, base + part, color=color, alpha=0.75,
                        label=f"A{k:02d}, đỉnh {peaks[k]}: {share[k]:.0%}")
        base = base + part
    rest = c @ atoms - base
    ax.fill_between(HOURS, base, base + rest, color="lightgray", label="các atom khác")
    ax.plot(HOURS, r, color="k", lw=1.1, label="ngày thật r")
    ax.set_ylabel("hình dạng tương đối")
    ax.set_title(f"{int((c > 0).sum())} atom khác 0 tái tạo ngày {DAY:%d/%m}")
    clock(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=2, fontsize=6)
    finish(fig, [ax], "day_atoms.pdf")

    # Slide: atoms are local in time, PCA components are signed and spread over the day.
    kwh_all, hh, _, info, _ = fluvius.load()
    shapes, _ = relative_shapes(kwh_all)
    _, _, fit_rows, _ = sample_days(info, hh)
    pca = PCA(n_components=5, random_state=42).fit(shapes[fit_rows])
    del kwh_all, shapes
    fig, axes = plt.subplots(2, 4, figsize=(W, H * 0.95), sharex=True)
    for ax, k in zip(axes[0], top[:4]):
        ax.fill_between(HOURS, atoms[k], color="tab:blue", alpha=0.8)
        ax.set_title(f"A{k:02d}", fontsize=7.5)
    for j, ax in enumerate(axes[1]):
        ax.plot(HOURS, pca.components_[j], color="tab:gray")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_title(f"PC{j + 1}", fontsize=7.5)
    for ax in axes.flat:
        ax.set_yticks([])
        ax.set_xticks([0, 12, 24])
        ax.tick_params(labelsize=6.5)
    axes[0, 0].set_ylabel("atom", fontsize=7.5)
    axes[1, 0].set_ylabel("PCA", fontsize=7.5)
    fig.supxlabel("giờ địa phương (h)", fontsize=7.5)
    finish(fig, axes.flat, "atoms_vs_pca.pdf")

    # Slide: household fingerprint against all households.
    hh_share = np.asarray(a["shares"]).mean(axis=0)
    fig, ax = plt.subplots(figsize=(W, H))
    x = np.arange(len(atoms))
    ax.bar(x, 100 * hh_share, color="tab:blue", width=0.8, label="hộ 2222")
    ax.plot(x, 100 * model["population_shares"], color="k", ls="--", lw=0.9, label="trung bình mọi hộ")
    ticks = [0, 8, 16, 24, 32, 40, 47]
    ax.set_xticks(ticks, [f"A{t:02d}\n{peaks[t]}" for t in ticks], fontsize=6.5)
    ax.set_xlabel("atom (giờ đỉnh)")
    ax.set_ylabel("phần điện năng trung bình (%)")
    ax.set_title("Hộ 2222 dồn điện năng vào atom đêm")
    ax.legend(frameon=False)
    finish(fig, [ax], "fingerprint.pdf")

    # Slide: retest ARI by k (atom fingerprint, mean of 5 seeds).
    runs = pd.read_csv(EXP / "e3-clustering" / "results" / "e3_runs.csv")
    runs = runs[runs.rep == "sparse"].groupby(["model", "k"]).retest.mean()
    fig, ax = plt.subplots(figsize=(W, H))
    for m, label, color in (("kmeans", "k-means", "k"), ("tied", "GMM tied", "tab:blue"),
                            ("full", "GMM full", "tab:red"), ("ward", "Ward", "tab:green")):
        ax.plot(runs[m].index, runs[m].to_numpy(), marker="o", ms=2.5, color=color, label=label)
    ax.set_xlabel("số cluster k")
    ax.set_ylabel("ARI tuần lẻ so với tuần chẵn")
    ax.set_title("Stability trên 717 hộ test")
    ax.set_ylim(0.3, None)
    ax.legend(frameon=False, ncol=2, loc="lower left")
    finish(fig, [ax], "retest.pdf")

    # Slide: held-out BIC of the GridSearchCV grid.
    cv = pd.read_csv(EXP / "e4-gmm-gridsearch" / "results" / "e4_cv.csv")
    cv = cv[cv.rep == "sparse"]
    fig, ax = plt.subplots(figsize=(W, H))
    for cov, color in (("spherical", "tab:green"), ("diag", "tab:orange"), ("tied", "tab:blue"), ("full", "tab:red")):
        g = cv[cv["cov"] == cov].sort_values("k")
        ax.plot(g.k, g.heldout_bic / 1000, marker="o", ms=2.5, color=color, label=f"GMM {cov}")
    best = cv.loc[cv.heldout_bic.idxmin()]
    ax.scatter([best.k], [best.heldout_bic / 1000], s=90, facecolors="none", edgecolors="k", zorder=3,
               label="được chọn")
    ax.set_xlabel("số cluster k")
    ax.set_ylabel("BIC trên held-out fold (nghìn)")
    ax.set_title("GridSearchCV, 5-fold, 1.673 hộ train")
    ax.legend(frameon=False)
    finish(fig, [ax], "bic.pdf")

    # Slide: the two segments and the example household.
    fig, ax = plt.subplots(figsize=(W, H))
    s0, s1 = model["segment_shapes"]
    ax.plot(HOURS, s0, color="tab:orange", label="S0 Morning and evening peaks (57%)")
    ax.plot(HOURS, s1, color="tab:blue", label="S1 Late-night load (43%)")
    ax.plot(HOURS, np.asarray(a["shape"]).mean(axis=0), color="k", lw=0.9, label="hộ 2222 (S1, posterior 1,00)")
    ax.set_ylabel("hình dạng tương đối trung bình")
    ax.set_title("Hai segment của GMM tied, k = 2")
    clock(ax)
    ax.legend(frameon=False, loc="upper right")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    finish(fig, [ax], "segments.pdf")

    # Slide: the rule 'A02 & winter -> high-use day' on the example household's year.
    dates, tot, high = a["dates"], np.asarray(a["total"]), np.asarray(a["high_use"])
    match = (np.asarray(a["shares"])[:, 2] >= model["tau"]) & dates.month.isin([12, 1, 2])
    fig, ax = plt.subplots(figsize=(W, H))
    ax.plot(dates, tot, color="lightgray", lw=0.7, zorder=1)
    ax.axhline(model["high_use"] * np.median(tot), color="tab:red", ls="--", lw=0.8,
               label="ngưỡng ngày dùng nhiều (1,25 × median)")
    ax.scatter(dates[match & high], tot[match & high], s=10, color="tab:red", zorder=2,
               label=f"A02 + mùa đông, dùng nhiều ({int((match & high).sum())})")
    ax.scatter(dates[match & ~high], tot[match & ~high], s=10, facecolors="none", edgecolors="tab:red", zorder=2,
               label=f"A02 + mùa đông, không ({int((match & ~high).sum())})")
    ax.set_ylabel("điện năng mỗi ngày (kWh)")
    ax.set_xticks(pd.to_datetime([f"2024-{m:02d}-01" for m in (1, 4, 7, 10)]), ["1/2024", "4", "7", "10"])
    ax.set_xlabel("tháng")
    ax.set_title("A02 & mùa đông → dùng nhiều (hộ 2222)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.3)
    ax.legend(frameon=False, loc="upper center")
    ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "rule.pdf")
    plt.close(fig)

    # Slide: test AUC of the equipment detectors by feature set.
    best_set = pd.DataFrame(json.loads((EXP / "e6-equipment" / "results" / "e6_result.json").read_text())["best_per_set"])
    sets = {"LEVEL": "mức dùng", "LEVEL+SEGMENT": "+ segment", "LEVEL+CURVE": "+ load curve",
            "LEVEL+ATOMS": "+ atom", "LEVEL+HAND": "+ feature thủ công", "LEVEL+HAND+ATOMS": "+ thủ công + atom"}
    fig, ax = plt.subplots(figsize=(W, H))
    y = np.arange(len(sets))
    for off, (target, label) in zip((-0.2, 0.2), (("heat_pump", "heat pump"), ("ev", "EV"))):
        b = best_set[best_set.target == target].set_index("features").loc[list(sets), "test_auc"]
        ax.barh(y + off, b.to_numpy(), height=0.38, label=label)
    ax.set_yticks(y, list(sets.values()))
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1)
    ax.set_xlabel("AUC trên 717 hộ test")
    ax.set_title("Nhận ra thiết bị từ load curve")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    finish(fig, [ax], "auc.pdf")

    # Slide: data, daily import against temperature.
    bins = json.loads((EXP / "e1-preprocessing" / "results" / "e1_result.json").read_text())["kwh_by_temperature_bin"]
    fig, ax = plt.subplots(figsize=(W, H))
    for key, label, color in (("with heat pump", "có heat pump", "tab:red"), ("without heat pump", "không có", "tab:blue")):
        t = sorted(bins[key].items(), key=lambda kv: float(kv[0]))
        ax.plot([float(k) for k, _ in t], [v for _, v in t], marker="o", ms=2.5, color=color, label=label)
    ax.set_xlabel("nhiệt độ trung bình ngày (°C)")
    ax.set_ylabel("điện năng mỗi ngày (kWh)")
    ax.set_title("Điện lấy từ lưới theo nhiệt độ")
    ax.legend(frameon=False)
    finish(fig, [ax], "temperature.pdf")

    shutil.copy(FIGURES_DIR / "demo_segment.png", OUT / "demo_segment.png")
    shutil.copy(FIGURES_DIR / "shape_by_equipment.png", OUT / "shape_by_equipment.png")


if __name__ == "__main__":
    main()
