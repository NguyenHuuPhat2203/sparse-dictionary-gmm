"""E1 (DESCRIPTIVE, see ../protocol.md): what the cleaning removes and what the 2024 data look like."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.features import relative_shapes
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
HOURS = np.arange(48) / 2
NAMES = {"heat_pump": "heat pump", "ev": "EV", "pv": "PV"}
MIDDAY = slice(22, 30)  # 11:00-15:00


def outliers(total: np.ndarray, hh: np.ndarray, season: np.ndarray, workday: np.ndarray, daily: np.ndarray) -> dict:
    """Tukey's fences (1.5 IQR) on log daily kWh, within each household and between households."""
    log = pd.Series(np.log(total))
    q1, q3 = log.groupby(hh).quantile(0.25).to_numpy()[hh], log.groupby(hh).quantile(0.75).to_numpy()[hh]
    low, high = log < q1 - 1.5 * (q3 - q1), log > q3 + 1.5 * (q3 - q1)
    ratio = total / pd.Series(total).groupby(hh).median().to_numpy()[hh]
    lq1, lq3 = np.quantile(np.log(daily), [0.25, 0.75])
    lo_h, hi_h = np.exp(lq1 - 1.5 * (lq3 - lq1)), np.exp(lq3 + 1.5 * (lq3 - lq1))
    return {"within_low_days": int(low.sum()), "within_high_days": int(high.sum()),
            "within_low_share": float(low.mean()), "within_high_share": float(high.mean()),
            "high_median_ratio": float(np.median(ratio[high])), "low_median_ratio": float(np.median(ratio[low])),
            "high_winter_share": float((season[high] == "Winter").mean()), "all_winter_share": float((season == "Winter").mean()),
            "low_nonworkday_share": float((~workday[low]).mean()), "all_nonworkday_share": float((~workday).mean()),
            "between_low_households": int((daily < lo_h).sum()), "between_high_households": int((daily > hi_h).sum()),
            "between_fences_kwh": [float(lo_h), float(hi_h)]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kwh, hh, day, info, cal = fluvius.load()
    quality = json.loads((PROCESSED_DIR / "fluvius_quality.json").read_text())
    quality.pop("missing_hist")
    r, total = relative_shapes(kwh)
    daily = pd.Series(total).groupby(hh).mean().to_numpy()
    season = cal["season"].to_numpy()[day]
    workday = cal["workday"].to_numpy()[day]
    temp = cal["temperature"].to_numpy()[day]
    eq = {e: info[e].to_numpy()[hh] == 1 for e in fluvius.EQUIPMENT}

    by_sample = info.assign(daily_kwh=daily).groupby("sample")["daily_kwh"].describe()[["count", "mean", "50%"]]
    by_equipment = {NAMES[e]: {"with": float(daily[info[e] == 1].mean()), "without": float(daily[info[e] == 0].mean())}
                    for e in fluvius.EQUIPMENT}
    near_zero_midday = kwh[:, MIDDAY].mean(axis=1) < 0.02
    result = {
        "quality": quality, "households": len(info), "days": len(kwh),
        "days_per_household": info["n_days"].describe().to_dict(),
        "train_households": int((info.split == "train").sum()), "test_households": int((info.split == "test").sum()),
        "daily_kwh_mean": float(daily.mean()), "daily_kwh_median": float(np.median(daily)),
        "daily_kwh_by_sample": by_sample.round(2).to_dict(orient="index"),
        "daily_kwh_by_equipment": by_equipment,
        "share_days_near_zero_midday": {"pv": float(near_zero_midday[eq["pv"]].mean()),
                                        "no_pv": float(near_zero_midday[~eq["pv"]].mean())},
        "temperature_range": [float(cal.temperature.min()), float(cal.temperature.max())],
    }
    result["outliers"] = outliers(total, hh, season, workday, daily)
    train_day = (info["split"].to_numpy() == "train")[hh]
    per_date = pd.Series(total[train_day]).groupby(day[train_day]).mean()
    result["attribute_correlation"] = {c: float(np.corrcoef(cal[c].to_numpy()[per_date.index], per_date)[0, 1])
                                       for c in ("temperature", "daylight_h")}
    result["temperature_daylight_correlation"] = float(np.corrcoef(cal["temperature"], cal["daylight_h"])[0, 1])
    result["skew"] = {"daily_kwh_median": float(np.median(total)), "daily_kwh_mean": float(total.mean()),
                      "daily_kwh_p99": float(np.quantile(total, 0.99)), "daily_kwh_max": float(total.max())}

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), sharey=True)
    for ax, e in zip(axes, fluvius.EQUIPMENT):
        for flag, color in ((True, "tab:red"), (False, "tab:blue")):
            m = eq[e] == flag
            ax.plot(HOURS, r[m].mean(axis=0), color=color, label=f"{'with' if flag else 'without'} {NAMES[e]}")
        ax.set_xticks(range(0, 25, 6)); ax.set_xlabel("local time (h)"); ax.legend(fontsize=8)
    axes[0].set_ylabel("mean relative load")
    fig.tight_layout(); fig.savefig(OUT / "shape_by_equipment.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, (flag, title) in zip(axes, ((True, "workdays"), (False, "non-workdays"))):
        for s, color in zip(("Winter", "Spring", "Summer", "Autumn"), ("tab:blue", "tab:green", "tab:red", "tab:orange")):
            m = (season == s) & (workday == flag)
            ax.plot(HOURS, r[m].mean(axis=0), color=color, label=s)
        ax.set_title(title, fontsize=10); ax.set_xticks(range(0, 25, 6)); ax.set_xlabel("local time (h)")
    axes[0].set_ylabel("mean relative load"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "shape_by_season_daytype.png", dpi=150); plt.close(fig)

    bins = np.arange(-4, 27, 2)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    rows = {}
    for flag, color, label in ((True, "tab:red", "with heat pump"), (False, "tab:blue", "without heat pump")):
        m = eq["heat_pump"] == flag
        b = pd.Series(total[m]).groupby(np.digitize(temp[m], bins)).mean()
        centres = bins[b.index.to_numpy() - 1] + 1
        ax.plot(centres, b.to_numpy(), marker="o", color=color, label=label)
        rows[label] = dict(zip(centres.tolist(), b.round(2).tolist()))
    ax.set_xlabel("daily mean temperature (degC)"); ax.set_ylabel("mean daily import (kWh)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "kwh_vs_temperature.png", dpi=150); plt.close(fig)
    result["kwh_by_temperature_bin"] = rows

    (OUT / "e1_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
