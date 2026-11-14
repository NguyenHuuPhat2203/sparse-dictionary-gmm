"""E1: data-quality statistics before/after cleaning, attribute selection, figures (descriptive)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import household_mean, relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
HOURS = np.arange(48) / 2


def md(df: pd.DataFrame, floatfmt: str = "{:,.3f}") -> str:
    """Small markdown table without the tabulate dependency."""
    cells = df.map(lambda v: floatfmt.format(v) if isinstance(v, float) else f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
    head = "| " + " | ".join(map(str, [df.index.name or "", *df.columns])) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i), *r]) + " |" for i, r in zip(df.index, cells.to_numpy())]
    return "\n".join([head, sep, *rows])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = json.loads((PROCESSED_DIR / f"{lcl.prefix()}_quality.json").read_text())
    kwh, hh, day, info, cal = lcl.load()
    r, total = relative_shapes(kwh)
    tables, summary = [], {}

    # 1. Raw data issues (all years, all households).
    raw = pd.DataFrame({"count": [q["raw_households"], q["raw_rows"], q["raw_null"], q["raw_off_grid"],
                                  q["raw_duplicates"], q["raw_implausible"]]},
                       index=pd.Index(["households", "half-hour rows", "'Null' readings", "off-grid timestamps",
                                       "duplicate (LCLid, tstp)", f"readings > {lcl.MAX_KWH_HH} kWh/hh"], name=f"raw (2011-2014, {len(lcl.BLOCKS)} of 112 blocks)"))
    raw["share of rows"] = raw["count"] / q["raw_rows"]
    raw.loc["households", "share of rows"] = np.nan
    tables.append(("Raw data issues", md(raw, "{:.6f}")))

    # 2. Cleaning funnel for 2013.
    funnel = pd.DataFrame({"count": [
        q["days_dropped_clock_change"], q["window_household_days"], q["days_absent"], q["days_interpolated"],
        q["slots_interpolated"], q["days_dropped_missing"], q["days_dropped_near_zero"], q["days_dropped_constant"],
        q["households_with_window_data"], q["households_dropped_few_days"], q["households_dropped_unknown_acorn"],
        q["days_dropped_household_filter"], q["final_households"], q["final_days"]]},
        index=pd.Index(["days dropped: clock change (23 h / 25 h local days)", "household-days with >=1 reading",
                        "whole days without any reading (inside a household's span)",
                        f"days with 1-{lcl.MAX_GAP_SLOTS} missing half-hours (interpolated)", "half-hours interpolated",
                        f"days dropped: >{lcl.MAX_GAP_SLOTS} missing half-hours", f"days dropped: total < {lcl.MIN_DAY_KWH} kWh",
                        "days dropped: constant (stuck meter)", "households with 2013 data",
                        f"households dropped: < {lcl.MIN_DAYS} clean days", "households dropped: ACORN-U / missing",
                        "days dropped with those households", "final households", "final household-days"], name="2013 cleaning"))
    tables.append(("Cleaning funnel (2013)", md(funnel)))

    hist = np.asarray(q["missing_hist"])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(np.arange(len(hist)), hist, color="tab:blue")
    ax.axvline(lcl.MAX_GAP_SLOTS + 0.5, color="tab:red", ls="--", label=f"interpolation limit ({lcl.MAX_GAP_SLOTS} half-hours)")
    ax.set_yscale("log"); ax.set_xlabel("missing half-hours in the day"); ax.set_ylabel("household-days (log)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "missing_per_day.png", dpi=150); plt.close(fig)
    summary["missing_share_of_days_with_any_gap"] = float(hist[1:].sum() / hist.sum())

    # 3. Final sample composition.
    comp = pd.crosstab(info["acorn_group"], [info["split"], info["tariff"]], margins=True)
    comp.index.name = "ACORN group"
    comp.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in comp.columns]
    tables.append(("Households after cleaning (split x tariff)", md(comp)))

    per_hh = pd.DataFrame({"daily_kwh": household_mean(total[:, None], hh, len(info))[:, 0],
                           "days": np.bincount(hh, minlength=len(info))})
    per_hh["acorn_group"] = info["acorn_group"]
    desc = per_hh.groupby("acorn_group").agg(households=("days", "size"), days_mean=("days", "mean"),
                                             kwh_mean=("daily_kwh", "mean"), kwh_median=("daily_kwh", "median"),
                                             kwh_p5=("daily_kwh", lambda s: s.quantile(0.05)),
                                             kwh_p95=("daily_kwh", lambda s: s.quantile(0.95)))
    desc.index.name = "ACORN group"
    tables.append(("Mean daily kWh per household", md(desc, "{:.2f}")))
    day_stats = pd.Series(total).describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])
    tables.append(("Daily kWh over all clean household-days", md(day_stats.to_frame("daily kWh"), "{:.3f}")))

    fig, ax = plt.subplots(figsize=(7, 3.2))
    for g, c in zip(lcl.GROUPS, ["tab:green", "tab:orange", "tab:red"]):
        v = np.sort(per_hh.loc[per_hh["acorn_group"] == g, "daily_kwh"].to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), color=c, label=f"{g} (n={len(v)}, median {np.median(v):.1f})")
    ax.set_xscale("log"); ax.set_xlabel("mean daily kWh of a household (log scale)"); ax.set_ylabel("cumulative share of households"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "daily_kwh_by_acorn.png", dpi=150); plt.close(fig)

    # 3b. Outliers: Tukey fences (1.5 IQR) on log daily kWh, within each household (days) and across households.
    log_total = np.log(total)
    quart = pd.Series(log_total).groupby(hh).quantile([0.25, 0.75]).unstack()
    iqr = (quart[0.75] - quart[0.25]).to_numpy()
    low_day = log_total < (quart[0.25].to_numpy() - 1.5 * iqr)[hh]
    high_day = log_total > (quart[0.75].to_numpy() + 1.5 * iqr)[hh]
    log_hh = np.log(per_hh["daily_kwh"].to_numpy())
    h1, h3 = np.quantile(log_hh, [0.25, 0.75])
    hh_lo, hh_hi = np.exp(h1 - 1.5 * (h3 - h1)), np.exp(h3 + 1.5 * (h3 - h1))
    outl = pd.DataFrame({"count": [int(low_day.sum()), int(high_day.sum()), int((per_hh["daily_kwh"] < hh_lo).sum()),
                                   int((per_hh["daily_kwh"] > hh_hi).sum())],
                         "share": [low_day.mean(), high_day.mean(), (per_hh["daily_kwh"] < hh_lo).mean(),
                                   (per_hh["daily_kwh"] > hh_hi).mean()]},
                        index=pd.Index(["household-days below their household's lower fence",
                                        "household-days above their household's upper fence",
                                        f"households below the lower fence ({hh_lo:.2f} kWh/day)",
                                        f"households above the upper fence ({hh_hi:.1f} kWh/day)"],
                                       name="Tukey fences, 1.5 IQR of log daily kWh"))
    tables.append(("Outliers (kept, see analysis.md)", md(outl, "{:.4f}")))
    median_day = pd.Series(total).groupby(hh).median().to_numpy()[hh]
    season_all, workday_all = cal["season"].to_numpy()[day], cal["workday"].to_numpy()[day]
    summary["outliers"] = {
        "high_days_winter_share": float((season_all[high_day] == "Winter").mean()),
        "all_days_winter_share": float((season_all == "Winter").mean()),
        "low_days_nonworkday_share": float((~workday_all[low_day]).mean()),
        "all_days_nonworkday_share": float((~workday_all).mean()),
        "high_days_median_ratio_to_household_median": float(np.median(total[high_day] / median_day[high_day])),
        "low_days_median_ratio_to_household_median": float(np.median(total[low_day] / median_day[low_day])),
    }

    # 4. Normalisation: mean relative shape by season x day type (train households only).
    train = info["split"].to_numpy()[hh] == "train"
    season = cal["season"].to_numpy()[day]
    workday = cal["workday"].to_numpy()[day]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, wd, title in zip(axes, [True, False], ["workdays", "weekends / holidays"]):
        for s, c in zip(["Winter", "Spring", "Summer", "Autumn"], ["tab:blue", "tab:green", "tab:red", "tab:orange"]):
            m = train & (season == s) & (workday == wd)
            ax.plot(HOURS, r[m].mean(axis=0), color=c, label=s)
        ax.set_title(title); ax.set_xlabel("local time (London), start of half-hour"); ax.set_xticks(range(0, 25, 3))
    axes[0].set_ylabel("relative load (day mean = 1)"); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "mean_shape_season_daytype.png", dpi=150); plt.close(fig)

    # 5. Attribute selection for weather: redundancy (|r| > 0.9) and relevance to daily consumption.
    daily_mean = pd.Series(total[train]).groupby(day[train]).mean()
    candidates = ["daylight_h", *lcl.WEATHER]
    w = cal.loc[daily_mean.index, candidates]
    relevance = w.corrwith(daily_mean).rename("r with mean daily kWh")
    corr = w.corr()
    order = relevance.abs().sort_values(ascending=False).index
    kept: list[str] = []
    reason = {}
    for c in order:
        twin = next((k for k in kept if abs(corr.loc[c, k]) > 0.9), None)
        if abs(relevance[c]) < 0.2:
            reason[c] = "dropped: weak relevance (|r| < 0.2)"
        elif twin:
            reason[c] = f"dropped: redundant with {twin} (|r| = {abs(corr.loc[c, twin]):.2f})"
        else:
            kept.append(c)
            reason[c] = "kept"
    sel = pd.DataFrame({"r with mean daily kWh": relevance[order], "decision": pd.Series(reason)[order]})
    sel.index.name = "weather attribute"
    tables.append(("Weather attribute selection (train households, 365 days)", md(sel, "{:.3f}")))
    summary["weather_kept"] = kept

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.loc[order, order], cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("correlation between weather attributes (2013)")
    fig.tight_layout(); fig.savefig(OUT / "weather_corr.png", dpi=150); plt.close(fig)

    temp = (cal["temperatureMax"] + cal["temperatureMin"]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.4))
    wd = cal.loc[daily_mean.index, "workday"].to_numpy()
    ax.scatter(temp[daily_mean.index][wd], daily_mean[wd], s=8, label="workday")
    ax.scatter(temp[daily_mean.index][~wd], daily_mean[~wd], s=8, label="weekend / holiday")
    ax.set_xlabel("mean daily temperature (°C)"); ax.set_ylabel("mean kWh/day per household"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "kwh_vs_temperature.png", dpi=150); plt.close(fig)

    summary.update({k: q[k] for k in ("final_households", "final_days")})
    (OUT / "e1_tables.md").write_text("\n\n".join(f"### {t}\n\n{body}" for t, body in tables) + "\n", encoding="utf-8")
    (OUT / "e1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
