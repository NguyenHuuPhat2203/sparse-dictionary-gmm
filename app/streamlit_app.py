"""Demo: analyse the half-hourly electricity readings of one London household with the project's models.

    .venv/Scripts/streamlit run app/streamlit_app.py

Input: a CSV in the Low Carbon London format (columns LCLid, tstp, energy(kWh/hh)), e.g. a half-hourly
block of the Kaggle dataset jeanmidev/smart-meters-in-london or a file in app/samples. The fitted models
come from app/model.joblib (written by `python -m sparse_dictionary_gmm train`).
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sparse_dictionary_gmm import demo, lcl

HERE = Path(__file__).resolve().parent
HOURS = np.arange(48) / 2

st.set_page_config(page_title="SD-GMM household analysis", layout="wide")


@st.cache_resource
def get_model() -> dict:
    return demo.load_model(HERE / "model.joblib")


@st.cache_data
def read_sample(name: str) -> pd.DataFrame:
    return demo.read_raw(HERE / "samples" / name)


@st.cache_data
def read_upload(data: bytes, gzipped: bool) -> pd.DataFrame:
    return demo.read_raw(io.BytesIO(data), compression="gzip" if gzipped else None)


@st.cache_data
def analyse(raw: pd.DataFrame, year: int) -> dict:
    return demo.analyse(raw, year, get_model())


@st.cache_data
def forecast(raw: pd.DataFrame, year: int) -> dict:
    return demo.forecast(raw, year, get_model())


def show(fig) -> None:
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


model = get_model()
atom_label = [f"A{k:02d} {p}" for k, p in enumerate(model["atom_peaks"])]
segment_label = [f"S{j} {name}" for j, name in enumerate(model["segment_names"])]
feature_label = {"log_kwh_mean": "level: mean log kWh/day", "log_kwh_std": "level: spread of log kWh/day",
                 "log_peak_mean": "level: mean log peak half-hour",
                 **{f"A{k:02d}": f"atom {lab}" for k, lab in enumerate(atom_label)}}


def readable(rule: str) -> str:
    return re.sub(r"\bA(\d\d)\b", lambda m: atom_label[int(m[1])], rule)


with st.sidebar:
    st.header("Input")
    source = st.radio("Readings", ["Sample household", "Upload a CSV"])
    meta = None
    try:
        if source == "Sample household":
            name = st.selectbox("Test household (not used for fitting)", list(model["samples"]),
                                format_func=lambda n: model["samples"][n]["LCLid"])
            raw, meta = read_sample(name), model["samples"][name]
        else:
            upload = st.file_uploader("Columns LCLid, tstp, energy(kWh/hh)", type=["csv", "gz"])
            if upload is None:
                st.info("Upload a half-hourly block of the Kaggle dataset jeanmidev/smart-meters-in-london "
                        "or a file from app/samples.")
                st.stop()
            raw = read_upload(upload.getvalue(), upload.name.endswith(".gz"))
    except (ValueError, OSError) as e:  # wrong columns, not a CSV, broken gzip
        st.error(f"Cannot read the file: {e}")
        st.stop()
    household = st.selectbox("Household (LCLid)", sorted(raw["LCLid"].unique()))
    rows = raw[raw["LCLid"] == household]
    years = demo.years(rows)
    if not years:
        st.error("This household has less than a week of readings in every year.")
        st.stop()
    year = st.selectbox("Year (local time)", years, index=years.index(2013) if 2013 in years else len(years) - 1)

st.title("Household electricity behaviour from half-hourly readings")
st.caption("Activity atoms from non-negative sparse dictionary learning, household segments from a Gaussian "
           "mixture model, ACORN group, high-use day rules and a forecast of high-use days. Data Mining course "
           "project (CO3029, HK261), Low Carbon London smart-meter data.")
try:
    res = analyse(rows, year)
except ValueError as e:
    st.error(f"{household}, {year}: {e}")
    st.stop()
n = len(res["total"])

# 1. Cleaning
c = res["counts"]
st.subheader(f"1. Cleaning: {household}, {year}")
cols = st.columns(5)
cols[0].metric("Readings in the file", f"{c['raw_rows']:,}")
cols[1].metric("Clean days", n)
cols[2].metric("Days interpolated", c["days_interpolated"], help="1 to 4 missing half-hours, filled linearly")
cols[3].metric("Days dropped", c["days_dropped_missing"] + c["days_dropped_near_zero"] + c["days_dropped_constant"]
               + c["days_dropped_clock_change"],
               help="more than 2 hours missing, below 0.1 kWh, constant readings, or a clock-change day")
cols[4].metric("Mean kWh per day", f"{res['total'].mean():.1f}")
if n < lcl.MIN_DAYS:
    st.warning(f"Fewer than {lcl.MIN_DAYS} clean days: the models were fitted on households with at least "
               f"{lcl.MIN_DAYS}, so the results below are less reliable.")

# 2. Activity atoms
st.subheader("2. Activity atoms")
st.write(f"Each day's relative shape is coded as a sparse non-negative combination of {len(atom_label)} learned "
         f"atoms; an atom is active on a day when it explains at least {model['tau']:.0%} of the day's energy.")
fig, ax = plt.subplots(figsize=(12, 3))
k = np.arange(len(atom_label))
ax.bar(k - 0.2, res["shares"].mean(axis=0), 0.4, color="tab:blue", label="this household")
ax.bar(k + 0.2, model["population_shares"], 0.4, color="lightgray", label="all households (2013)")
ax.set_xticks(k, atom_label, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("mean share of daily energy")
ax.legend()
show(fig)

day = st.select_slider("Day", options=list(range(n)), value=int(res["total"].argmax()),
                       format_func=lambda i: f"{res['dates'][i]:%a %d %b}")
fig, ax = plt.subplots(figsize=(12, 2.8))
ax.plot(HOURS, res["shape"][day], color="k", lw=1.2, label="actual day")
ax.plot(HOURS, res["codes"][day] @ model["atoms"], color="tab:blue", label="sparse code")
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("local time (h)")
ax.set_ylabel("relative load (day mean = 1)")
ax.legend()
show(fig)
active = np.flatnonzero(res["shares"][day] >= model["tau"])
st.caption(f"{res['dates'][day]:%A %d %B %Y}: {res['total'][day]:.1f} kWh"
           + (" (high-use day)" if res["high_use"][day] else "") + "; active atoms: "
           + (", ".join(atom_label[a] for a in active) or "none"))

# 3. Segment
st.subheader(f"3. Segment: Gaussian mixture with a tied covariance (k = {len(segment_label)})")
post = res["segment_posterior"]
j = int(post.argmax())
left, right = st.columns([2, 3])
with left:
    st.metric("Segment", segment_label[j])
    st.write(f"Posterior probability {post[j]:.2f}: " + (
        "a confident assignment (on 2012 data, such assignments changed segment between odd and even weeks "
        "in under 2% of cases)." if post[j] >= demo.CONFIDENT else
        "between segments (assignments below 0.9 often change from one period to another)."))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.barh(segment_label[::-1], post[::-1], color=["tab:blue" if s == j else "lightgray" for s in range(len(post))][::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("posterior probability")
    show(fig)
with right:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(HOURS, res["shape"].mean(axis=0), color="k", lw=1.5, label="this household")
    ax.plot(HOURS, model["segment_shapes"][j], color="tab:blue", label=f"segment {segment_label[j]}")
    ax.plot(HOURS, model["population_shape"], color="gray", ls="--", label="all households")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("local time (h)")
    ax.set_ylabel("mean relative load")
    ax.legend(fontsize=8)
    show(fig)
    lift = model["segment_shares"][j] / model["population_shares"]
    st.caption("Atoms used most above average in this segment: "
               + ", ".join(f"{atom_label[t]} (x{lift[t]:.1f})" for t in np.argsort(lift)[::-1][:3]))

# 4. ACORN group
st.subheader("4. ACORN group: logistic regression on consumption level and atoms")
proba = res["acorn_proba"].reindex(list(lcl.GROUPS))
pred = proba.idxmax()
left, right = st.columns([2, 3])
with left:
    st.metric("Predicted ACORN group", pred)
    fig, ax = plt.subplots(figsize=(5, 2.4))
    ax.bar(proba.index, proba.to_numpy(), color=["tab:blue" if g == pred else "lightgray" for g in proba.index])
    ax.axhline(1 / 3, color="gray", ls=":", label="chance")
    ax.set_ylim(0, 1)
    ax.set_ylabel("probability")
    ax.legend(fontsize=8)
    show(fig)
    st.caption(f"Balanced accuracy on the test households: {model['acorn_test_balanced_accuracy']:.3f} "
               "(chance 0.333). The group is only weakly identifiable from electricity use; read this as a hint.")
    if meta:
        st.write(f"Known label of this sample household: **{meta['acorn_group']}** (tariff {meta['tariff']}).")
with right:
    contrib = res["acorn_contributions"][pred]
    top = contrib.loc[contrib.abs().sort_values().index[-10:]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([feature_label[f] for f in top.index], top.to_numpy(),
            color=["tab:green" if v > 0 else "tab:red" for v in top.to_numpy()])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel(f"contribution to the score of {pred}")
    show(fig)
    st.caption("Contribution = coefficient x standardised feature value, on the log-odds scale; for a linear "
               "model this is the SHAP value when features are independent. Positive values push towards the "
               "predicted group.")

# 5. Rules
st.subheader("5. High-use days: mined association rules re-counted on this household")
base = res["high_use"].mean()
st.write(f"A high-use day uses more than {model['high_use']:g} times the household's median day; {base:.0%} of "
         f"this household's clean days in {year} are high-use days. The rules were mined on days of training "
         "households (minimum support 0.01, lift at least 1.2); context comes from the date and London weather.")
rules = res["rules"]
table = pd.DataFrame({
    "rule": rules["rule"].map(readable), "confidence (mining)": rules["mined_confidence"].round(2),
    "lift (mining)": rules["mined_lift"].round(2), "matching days": rules["matching_days"],
    "high-use share of matching days": rules["household_confidence"].round(2),
}).sort_values("matching days", ascending=False)
st.dataframe(table, hide_index=True, use_container_width=True)
useful = rules[(rules["matching_days"] >= 5) & (rules["household_confidence"] > base)]
if useful.empty:
    st.info("No mined rule singles out this household's high-use days (under 5 matching days, or no more "
            "high-use days than its average).")
else:
    best = useful.sort_values(["household_confidence", "matching_days"], ascending=False).iloc[0]
    st.success(f"Suggested target for demand-response offers: days matching "
               f"'{readable(best['rule']).split(' -> ')[0]}' ({best['matching_days']} days in {year}); "
               f"{best['household_confidence']:.0%} of them were high-use days, against {base:.0%} on average.")

# 6. Forecast
st.subheader(f"6. Forecast: high-use days of {year} from the {year - 1} profile")
try:
    fc = forecast(rows, year)
except ValueError as e:
    st.info(f"No forecast for this household and year: {e}.")
else:
    test = model["forecast_test"]
    st.write(f"The model ({model['forecast_name']}) gives each day of {year} a probability of being a high-use day "
             f"(more than {fc['threshold_kwh']:.1f} kWh, {model['high_use']:g} times the median day of {year - 1}) "
             f"from the London weather and calendar of that day and this household's {year - 1} profile "
             f"({fc['profile_days']} clean days). On {test['households']} test households it reached AUC "
             f"{test['auc']:.2f}; targeting the top 25% of household-days caught {test['recall']:.0%} of the "
             f"high-use days with precision {test['precision']:.0%}, against {test['context_precision']:.0%} "
             "with the weather and calendar alone.")
    p = pd.Series(fc["p"], index=fc["dates"])
    cut = p.quantile(0.75)
    target = p >= cut
    actual = fc["actual"]
    hit = actual.index[actual.to_numpy()]
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(p.index, p.to_numpy(), color="tab:blue", lw=1, label="predicted probability")
    ax.axhline(cut, color="gray", ls="--", lw=0.8, label="top 25% of days: targeted")
    ax.scatter(hit, p.reindex(hit), s=10, color="tab:red", zorder=3, label="actual high-use day")
    ax.set_ylabel("P(high-use day)")
    ax.legend(fontsize=8, ncol=3)
    show(fig)
    cols = st.columns(3)
    cols[0].metric("Days to target (top 25%)", int(target.sum()))
    if actual.empty:
        st.info(f"The readings have no clean day in {year}, so the forecast cannot be checked here.")
    else:
        targeted = target.reindex(actual.index, fill_value=False).to_numpy()
        cols[1].metric("High-use days caught", f"{int((targeted & actual.to_numpy()).sum())} of {int(actual.sum())}")
        cols[2].metric("Targeted days that were high-use", f"{actual.to_numpy()[targeted].mean():.0%}"
                       if targeted.any() else "-")
