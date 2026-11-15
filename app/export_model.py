"""Save what the demo app needs: app/model.joblib and three sample households in app/samples/.

Run after the experiments (reads data/processed and the results of E2, E4, E5 and E6):
    .venv/Scripts/python app/export_model.py
Nothing is tuned here: the segment model is refitted exactly as in E3d (tied GMM, k by BIC), the ACORN
classifier is E4's best LEVEL+SPARSE model with its saved parameters, the rules are E5's top
'behaviour -> high-use day' rules and the forecast is E6's best model with its saved parameters.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.settings import PROCESSED_DIR

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
# Names of the E3d segments in the report's segment table (S0 = largest segment).
SEGMENT_NAMES = ["Main segment", "Early risers", "At home all day", "Two commuting peaks", "Late afternoon",
                 "Midday", "Late evening", "Night block", "17:30 peak", "Late morning"]
SAMPLE_SEGMENTS = (0, 1, 7)  # one test household each with 2012 data: the most confidently assigned one


def experiment(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), EXP / name / "code" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    e3, e3d, e4, e5, e6 = (experiment(n) for n in ("e3-clustering", "e3d-segments", "e4-classification",
                                                     "e5-association-rules", "e6-high-use-forecast"))
    reps, info, atoms = e3.representations()
    train = info["split"].to_numpy() == "train"
    scaler = StandardScaler().fit(reps["sparse"]["full"][train])
    x = scaler.transform(reps["sparse"]["full"])
    gmm, order, _ = e3d.fit_segments(x, train)
    assert gmm.n_components == len(SEGMENT_NAMES), "segments changed: update SEGMENT_NAMES from the report"
    post = gmm.predict_proba(x)[:, order]
    seg = post.argmax(axis=1)
    shares, shapes = reps["sparse"]["full"] ** 2, reps["raw"]["full"]

    sets, _ = e4.feature_sets()
    results = pd.read_csv(EXP / "e4-classification" / "results" / "e4_results.csv")
    table = results[results.target == "acorn_group"]
    clf_name, clf = e4.fit_best(sets, info, table)
    acorn_pred = clf.predict(sets["LEVEL+SPARSE"].to_numpy())

    top = json.loads((EXP / "e5-association-rules" / "results" / "e5_top_rules.json").read_text())
    rules = [{**r, "antecedents": r["rule"].split(" -> ")[0].split(" & ")} for r in top["atom_behaviour_to_high_use"]]

    # Mean daily London temperature (interior gaps interpolated as in lcl._calendar) and E5's 2013 tertiles.
    w = pd.read_csv(lcl.fetch("weather_daily_darksky.csv"))
    w["date"] = pd.to_datetime(w["time"]).dt.normalize()
    w = w.drop_duplicates("date").set_index("date").sort_index()
    temperature = ((w["temperatureMax"] + w["temperatureMin"]) / 2).asfreq("D").interpolate()
    daylight = ((pd.to_datetime(w["sunsetTime"]) - pd.to_datetime(w["sunriseTime"])).dt.total_seconds()
                / 3600).asfreq("D").interpolate()
    cal = lcl.load()[4]
    cuts = np.quantile((cal["temperatureMax"] + cal["temperatureMin"]) / 2, [1 / 3, 2 / 3])
    holidays = pd.DatetimeIndex(pd.read_csv(lcl.fetch("uk_bank_holidays.csv"))["Bank holidays"])

    best6, forecaster, _ = e6.fit_best()
    e6_result = json.loads((EXP / "e6-high-use-forecast" / "results" / "e6_result.json").read_text())
    e6_pred = np.load(EXP / "e6-high-use-forecast" / "results" / "e6_test_predictions.npz")
    e6_lclid = e6_pred["lclid"][e6_pred["house"]]
    has_2012 = info["LCLid"].isin(lcl.load(2012)[3]["LCLid"]).to_numpy()

    samples = {}
    (HERE / "samples").mkdir(exist_ok=True)
    for old in (HERE / "samples").glob("*.csv.gz"):
        old.unlink()
    for s in SAMPLE_SEGMENTS:
        candidates = np.flatnonzero(~train & has_2012 & (seg == s))
        i = int(candidates[post[candidates, s].argmax()])
        hh = info.iloc[i]
        raw = pd.read_csv(lcl.fetch(f"halfhourly_dataset/halfhourly_dataset/{hh['block']}.csv"), dtype=str)
        stamp = raw["tstp"].str.slice(0, 19)
        raw = raw[(raw["LCLid"] == hh["LCLid"]) & stamp.between("2012-01-01 00:30:00", "2014-01-01 00:00:00")]
        name = f"{hh['LCLid']}_2012-2013.csv.gz"
        raw.to_csv(HERE / "samples" / name, index=False)
        rows = e6_lclid == hh["LCLid"]
        samples[name] = {"LCLid": hh["LCLid"], "acorn_group": hh["acorn_group"], "tariff": hh["tariff"],
                         "segment": int(seg[i]), "segment_posterior": float(post[i, s]),
                         "acorn_predicted": str(acorn_pred[i]),
                         "forecast_days": e6_pred["day"][rows].tolist(),
                         "forecast_p": e6_pred["p_best"][rows].astype(float).tolist()}

    best = table[(table.features == "LEVEL+SPARSE") & (table.model == clf_name)].iloc[0]
    model = {
        "atoms": atoms, "alpha": float(np.load(PROCESSED_DIR / "sd_codes.npz")["alpha"]),
        "atom_peaks": pd.read_csv(EXP / "e2-dictionary" / "results" / "e2_atoms.csv",
                                  dtype={"peak_time": str})["peak_time"].tolist(),
        "scaler": scaler, "gmm": gmm, "order": order, "segment_names": SEGMENT_NAMES,
        "segment_shapes": np.stack([shapes[seg == j].mean(axis=0) for j in range(len(order))]),
        "segment_shares": np.stack([shares[seg == j].mean(axis=0) for j in range(len(order))]),
        "population_shape": shapes.mean(axis=0), "population_shares": shares.mean(axis=0),
        "acorn": clf, "acorn_model": clf_name, "acorn_features": list(sets["LEVEL+SPARSE"].columns),
        "acorn_test_balanced_accuracy": float(best.test_balanced_acc),
        "rules": rules, "tau": e5.TAU, "high_use": e5.HIGH_USE,
        "temperature": temperature, "daylight": daylight, "temp_cuts": cuts, "holidays": holidays,
        "forecast": forecaster, "forecast_blocks": e6.SETS[best6["features"]],
        "forecast_name": f"{best6['features']}, {best6['model']}",
        "forecast_test": {"households": e6_result["test_households"], "auc": best6["test_auc"],
                          "precision": best6["precision"], "recall": best6["recall"],
                          "context_precision": e6_result["best_context"]["precision"]},
        "samples": samples,
    }
    joblib.dump(model, HERE / "model.joblib", compress=3)
    print(json.dumps(samples, indent=2))
    print(HERE / "model.joblib", round((HERE / "model.joblib").stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()
