"""Fit every model of the system and save what the demo app needs: app/model.joblib and three sample
households in app/samples/.

Needs data/processed from `sdgmm prepare` (2013 and 2012) and `sdgmm dictionary`. The segment model is the
tied GMM with k by BIC, the ACORN classifier the best model by CV on FEATURES, the rules the strongest
'behaviour -> high-use day' rules and the forecast the best model by CV on its FEATURES. The test-household
scores saved with the models are computed here, on the same split as the experiments.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import acorn, forecast, lcl, rules
from sparse_dictionary_gmm.dictionary import CODES, fingerprints
from sparse_dictionary_gmm.features import HIGH_USE, peak_times
from sparse_dictionary_gmm.segments import fit_segments
from sparse_dictionary_gmm.settings import APP_DIR

# Names of the segments in the report's segment table (S0 = largest segment).
SEGMENT_NAMES = ["Main segment", "Early risers", "At home all day", "Two commuting peaks", "Late afternoon",
                 "Midday", "Late evening", "Night block", "17:30 peak", "Late morning"]
SAMPLE_SEGMENTS = (0, 1, 7)  # one test household each with 2012 data: the most confidently assigned one
MODEL_NAMES = {"logreg": "logistic regression", "random_forest": "random forest", "hist_gb": "gradient boosting"}


def weather() -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
    """Mean daily London temperature and daylight hours (interior gaps interpolated as in lcl._calendar)
    for the whole dataset, and the bank holidays."""
    w = pd.read_csv(lcl.fetch("weather_daily_darksky.csv"))
    w["date"] = pd.to_datetime(w["time"]).dt.normalize()
    w = w.drop_duplicates("date").set_index("date").sort_index()
    temperature = ((w["temperatureMax"] + w["temperatureMin"]) / 2).asfreq("D").interpolate()
    daylight = ((pd.to_datetime(w["sunsetTime"]) - pd.to_datetime(w["sunriseTime"])).dt.total_seconds()
                / 3600).asfreq("D").interpolate()
    holidays = pd.DatetimeIndex(pd.read_csv(lcl.fetch("uk_bank_holidays.csv"))["Bank holidays"])
    return temperature, daylight, holidays


def build() -> dict:
    """Fit the models, write app/model.joblib and app/samples/, return the sample expectations."""
    reps, info, atoms = fingerprints()
    train = info["split"].to_numpy() == "train"
    scaler = StandardScaler().fit(reps["sparse"]["full"][train])
    x = scaler.transform(reps["sparse"]["full"])
    gmm, order, _ = fit_segments(x, train)
    assert gmm.n_components == len(SEGMENT_NAMES), "segments changed: update SEGMENT_NAMES from the report"
    post = gmm.predict_proba(x)[:, order]
    seg = post.argmax(axis=1)
    shares, shapes = reps["sparse"]["full"] ** 2, reps["raw"]["full"]

    blocks, _ = acorn.household_blocks()
    sets = {acorn.FEATURES: acorn.feature_set(blocks, acorn.FEATURES)}
    table, _ = acorn.evaluate("acorn_group", sets, info, [acorn.FEATURES])
    clf_name, clf = acorn.fit_best(sets, info, table)
    acorn_pred = clf.predict(sets[acorn.FEATURES].to_numpy())

    top = rules.behaviour_rules()
    mined = [{**r, "antecedents": r["rule"].split(" -> ")[0].split(" & ")} for r in top]

    temperature, daylight, holidays = weather()
    cal = lcl.load()[4]
    cuts = np.quantile((cal["temperatureMax"] + cal["temperatureMin"]) / 2, [1 / 3, 2 / 3])

    info12, fblocks, median12 = forecast.profiles()
    t = forecast.target_days(info12, median12)
    test = ~t["train"]
    f_name, f_search, p_best = forecast.tune(forecast.FEATURES, fblocks, t)
    _, _, p_context = forecast.tune("CONTEXT", fblocks, t)
    y_test, peak_test = t["y"][test], t["peak"][test]
    test_lclid = info12["LCLid"].to_numpy()[t["house"][test]]
    has_profile = info["LCLid"].isin(info12["LCLid"]).to_numpy()

    samples = {}
    (APP_DIR / "samples").mkdir(parents=True, exist_ok=True)
    for old in (APP_DIR / "samples").glob("*.csv.gz"):
        old.unlink()
    for s in SAMPLE_SEGMENTS:
        candidates = np.flatnonzero(~train & has_profile & (seg == s))
        i = int(candidates[post[candidates, s].argmax()])
        hh = info.iloc[i]
        raw = pd.read_csv(lcl.fetch(f"halfhourly_dataset/halfhourly_dataset/{hh['block']}.csv"), dtype=str)
        stamp = raw["tstp"].str.slice(0, 19)
        raw = raw[(raw["LCLid"] == hh["LCLid"]) & stamp.between("2012-01-01 00:30:00", "2014-01-01 00:00:00")]
        name = f"{hh['LCLid']}_2012-2013.csv.gz"
        raw.to_csv(APP_DIR / "samples" / name, index=False)
        rows = test_lclid == hh["LCLid"]
        samples[name] = {"LCLid": hh["LCLid"], "acorn_group": hh["acorn_group"], "tariff": hh["tariff"],
                         "segment": int(seg[i]), "segment_posterior": float(post[i, s]),
                         "acorn_predicted": str(acorn_pred[i]),
                         "forecast_days": t["day"][test][rows].tolist(),
                         "forecast_p": p_best[rows].astype(np.float32).astype(float).tolist()}

    best = table[table.model == clf_name].iloc[0]
    target = forecast.targeting(p_best, y_test, peak_test)
    model = {
        "atoms": atoms, "alpha": float(np.load(CODES)["alpha"]), "atom_peaks": peak_times(atoms),
        "scaler": scaler, "gmm": gmm, "order": order, "segment_names": SEGMENT_NAMES,
        "segment_shapes": np.stack([shapes[seg == j].mean(axis=0) for j in range(len(order))]),
        "segment_shares": np.stack([shares[seg == j].mean(axis=0) for j in range(len(order))]),
        "population_shape": shapes.mean(axis=0), "population_shares": shares.mean(axis=0),
        "acorn": clf, "acorn_model": clf_name, "acorn_features": list(sets[acorn.FEATURES].columns),
        "acorn_test_balanced_accuracy": float(best.test_balanced_acc),
        "rules": mined, "tau": rules.TAU, "high_use": HIGH_USE,
        "temperature": temperature, "daylight": daylight, "temp_cuts": cuts, "holidays": holidays,
        "forecast": f_search.best_estimator_, "forecast_blocks": forecast.SETS[forecast.FEATURES],
        "forecast_name": MODEL_NAMES[f_name],
        "forecast_test": {"households": int((info12["split"] == "test").sum()), "auc": roc_auc_score(y_test, p_best),
                          "precision": target["precision"], "recall": target["recall"],
                          "context_precision": forecast.targeting(p_context, y_test, peak_test)["precision"]},
        "samples": samples,
    }
    joblib.dump(model, APP_DIR / "model.joblib", compress=3)
    return samples
