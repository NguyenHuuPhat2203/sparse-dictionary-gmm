"""Demo: analyse the 15-minute electricity readings of one Flemish household with the project's models.

    .venv/Scripts/streamlit run app/streamlit_app.py

Input: a CSV in the Fluvius open-data format (columns EAN_ID, Datum_Startuur, Volume_Afname_KWh), e.g. one
file of the Fluvius 2024 sample or a file in app/samples. The fitted models come from app/model.joblib
(written by `python -m sparse_dictionary_gmm train`).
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

from sparse_dictionary_gmm import demo

HERE = Path(__file__).resolve().parent
HOURS = np.arange(48) / 2
TARGET_NAMES = {"heat_pump": "heat pump", "ev": "home-charged EV"}
MODEL_TEXT = {"logreg": "Logistic regression", "random_forest": "Random forest", "hist_gb": "Gradient boosting"}
FEATURE_TEXT = {"LEVEL": "consumption level", "HAND": "hand-crafted load-profiling features", "ATOMS": "atoms",
                "CURVE": "mean curve", "SEGMENT": "segment posteriors"}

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


def show(fig) -> None:
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


model = get_model()
atom_label = [f"A{k:02d} {p}" for k, p in enumerate(model["atom_peaks"])]
segment_label = [f"S{j} {name}" for j, name in enumerate(model["segment_names"])]


def readable(rule: str) -> str:
    return re.sub(r"\bA(\d\d)\b", lambda m: atom_label[int(m[1])], rule)


with st.sidebar:
    st.header("Input")
    source = st.radio("Readings", ["Sample household", "Upload a CSV"])
    meta = None
    try:
        if source == "Sample household":
            name = st.selectbox("Test household (not used for fitting)", list(model["samples"]),
                                format_func=lambda n: f"meter {model['samples'][n]['meter']}")
            raw, meta = read_sample(name), model["samples"][name]
        else:
            upload = st.file_uploader("Columns EAN_ID, Datum_Startuur, Volume_Afname_KWh", type=["csv", "gz"])
            if upload is None:
                st.info("Upload a file of the Fluvius 2024 sample (15-minute values) or a file from app/samples.")
                st.stop()
            raw = read_upload(upload.getvalue(), upload.name.endswith(".gz"))
    except (ValueError, OSError) as e:  # wrong columns, not a CSV, broken gzip
        st.error(f"Cannot read the file: {e}")
        st.stop()
    household = st.selectbox("Meter (EAN_ID)", sorted(raw["meter"].unique()))
    rows = raw[raw["meter"] == household]
    years = demo.years(rows)
    if not years:
        st.error("This meter has less than a week of readings in every year.")
        st.stop()
    year = st.selectbox("Year (local time)", years, index=years.index(2024) if 2024 in years else len(years) - 1)

st.title("Household electricity behaviour from smart-meter readings")
st.caption("Activity atoms from non-negative sparse dictionary learning, household segments from a Gaussian "
           "mixture model, heat pump and EV detection and high-use day rules. Data Mining course project "
           "(CO3029, HK261), Fluvius 2024 open data (Flanders).")
try:
    res = analyse(rows, year)
except ValueError as e:
    st.error(f"Meter {household}, {year}: {e}")
    st.stop()
n = len(res["total"])

# 1. Cleaning
c = res["counts"]
st.subheader(f"1. Cleaning: meter {household}, {year}")
cols = st.columns(5)
cols[0].metric("Readings in the file", f"{c['raw_rows']:,}")
cols[1].metric("Clean days", n)
cols[2].metric("Days interpolated", c["days_interpolated"], help="1 to 4 missing half-hours, filled linearly")
cols[3].metric("Days dropped", c["days_dropped_missing"] + c["days_dropped_near_zero"] + c["days_dropped_constant"]
               + c["days_dropped_clock_change"],
               help="more than 2 hours missing, below 0.1 kWh, constant readings, or a clock-change day")
cols[4].metric("Mean kWh per day", f"{res['total'].mean():.1f}")
if n < model["min_days"]:
    st.warning(f"Fewer than {model['min_days']} clean days: the models were fitted on households with at least "
               f"{model['min_days']}, so the results below are less reliable.")
if year != 2024:
    st.info("Weather is only stored for 2024: temperature-based features and rules are skipped for other years.")

# 2. Activity atoms
st.subheader("2. Activity atoms")
st.write(f"Each day's relative shape is coded as a sparse non-negative combination of {len(atom_label)} learned "
         f"atoms; an atom is active on a day when it explains at least {model['tau']:.0%} of the day's energy.")
fig, ax = plt.subplots(figsize=(13, 3))
k = np.arange(len(atom_label))
ax.bar(k - 0.2, res["shares"].mean(axis=0), 0.4, color="tab:blue", label="this household")
ax.bar(k + 0.2, model["population_shares"], 0.4, color="lightgray", label="all households (2024)")
ax.set_xticks(k, atom_label, rotation=90, fontsize=7)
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
cov = model["gmm"].covariance_type
st.subheader(f"3. Segment: Gaussian mixture with a {cov} covariance (k = {len(segment_label)})")
post = res["segment_posterior"]
j = int(post.argmax())
left, right = st.columns([2, 3])
with left:
    st.metric("Segment", segment_label[j])
    st.write(f"Posterior probability {post[j]:.2f}: " + (
        "a confident assignment (such assignments rarely change between odd and even weeks)."
        if post[j] >= demo.CONFIDENT else
        "between segments (assignments below 0.9 often change from one period to another)."))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.barh(segment_label[::-1], post[::-1], color=["tab:blue" if s == j else "lightgray" for s in range(len(post))][::-1])
    ax.set_xlim(0, 1)
    ax.set_xlabel("posterior probability")
    show(fig)
    st.caption("Equipment in this segment (2024 sample): " + ", ".join(
        f"{label} {model['segment_equipment'][e][j]:.0%}" for e, label in (("heat_pump", "heat pump"), ("ev", "EV"),
                                                                           ("pv", "PV"))))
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

# 4. Equipment
st.subheader("4. Heat pump and EV: detected from the import curve")
if not res["equipment"]:
    st.info("The detectors need the temperature of every day, which is only stored for 2024.")
for col, (target, p) in zip(st.columns(max(len(res["equipment"]), 1)), res["equipment"].items()):
    det = model["equipment"][target]
    col.metric(f"Probability of a {TARGET_NAMES[target]}", f"{p:.0%}")
    features = ", ".join(FEATURE_TEXT[b] for b in det["features"].split("+"))
    col.caption(f"{MODEL_TEXT[det['model_name']]} on {features}; test AUC {det['test_auc']:.2f}.")
    if meta:
        col.write(f"Recorded by Fluvius for this sample meter: **{'yes' if meta[target] else 'no'}**.")

# 5. Rules
st.subheader("5. High-use days: mined association rules re-counted on this household")
base = res["high_use"].mean()
st.write(f"A high-use day uses more than {model['high_use']:g} times the household's median day; {base:.0%} of "
         f"this household's clean days in {year} are high-use days. The rules were mined on days of training "
         "households (minimum support 0.01, lift at least 1.2); context comes from the date, the 2024 weather "
         "and, when the file has them, the Fluvius equipment flags.")
rules = res["rules"]
if rules.empty:
    st.info("No mined rule can be checked on this file.")
    st.stop()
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
