"""Fit every model of the system and save what the demo app needs: app/model.joblib and one sample household
per segment in app/samples/.

Needs data/processed from `sdgmm prepare` and `sdgmm dictionary`. The segment model is the GMM GridSearchCV
selected (E4), the heat-pump and EV detectors the best model by CV on equipment.FEATURES (E6), the rules the
strongest 'behaviour -> high-use day' rules (E5). The test-household scores saved with the models are
computed here, on the same split as the experiments.
"""
from __future__ import annotations

import io
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import equipment, fluvius, rules
from sparse_dictionary_gmm.dictionary import CODES, fingerprints
from sparse_dictionary_gmm.features import HIGH_USE, peak_times
from sparse_dictionary_gmm.segments import fit_segments
from sparse_dictionary_gmm.settings import APP_DIR

# Names of the segments in the report's segment table (S0 = largest segment).
SEGMENT_NAMES = ["Morning and evening peaks", "Late-night load"]


def raw_rows(meter: int, sample: str) -> pd.DataFrame:
    """All raw rows of one meter, read from the archive that holds its sample."""
    name = f"P6269_Open_Data_{sample}.csv"
    for archive in fluvius.ZIPS:
        with zipfile.ZipFile(fluvius.RAW / archive) as z:
            if name in z.namelist():
                with z.open(name) as member:
                    parts = [c[c["EAN_ID"] == meter] for c in pd.read_csv(io.TextIOWrapper(member, encoding="utf-8"),
                                                                           dtype={"Datum_Startuur": str},
                                                                           chunksize=1_000_000)]
                return pd.concat(parts)
    raise FileNotFoundError(name)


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

    blocks, _ = equipment.household_blocks()
    sets = {equipment.FEATURES: equipment.feature_set(blocks, equipment.FEATURES)}
    detectors, probas = {}, {}
    for target in equipment.TARGETS:
        table, _ = equipment.evaluate(target, sets, info)
        name, model = equipment.fit_best(sets, info, table, target)
        p = model.predict_proba(sets[equipment.FEATURES].to_numpy())[:, 1]
        probas[target] = p
        detectors[target] = {"model": model, "model_name": name, "features": equipment.FEATURES,
                             "test_auc": float(roc_auc_score(info[target].to_numpy()[~train], p[~train]))}

    mined = [{**r, "antecedents": r["rule"].split(" -> ")[0].split(" & ")} for r in rules.behaviour_rules()]
    cal = fluvius.load()[4]
    temperature = cal.set_index("date")["temperature"]

    samples = {}
    (APP_DIR / "samples").mkdir(parents=True, exist_ok=True)
    for old in (APP_DIR / "samples").glob("*.csv.gz"):
        old.unlink()
    for s in range(len(SEGMENT_NAMES)):  # the most confidently assigned test household of each segment
        candidates = np.flatnonzero(~train & (seg == s))
        i = int(candidates[post[candidates, s].argmax()])
        hh = info.iloc[i]
        name = f"meter_{hh['meter']}_2024.csv.gz"
        raw_rows(int(hh["meter"]), hh["sample"]).to_csv(APP_DIR / "samples" / name, index=False)
        samples[name] = {"meter": int(hh["meter"]), "segment": int(seg[i]), "segment_posterior": float(post[i, s]),
                         **{e: int(hh[e]) for e in fluvius.EQUIPMENT},
                         **{f"p_{t}": float(probas[t][i]) for t in equipment.TARGETS}}

    model = {
        "atoms": atoms, "alpha": float(np.load(CODES)["alpha"]), "atom_peaks": peak_times(atoms),
        "scaler": scaler, "gmm": gmm, "order": order, "segment_names": SEGMENT_NAMES,
        "segment_shapes": np.stack([shapes[seg == j].mean(axis=0) for j in range(len(order))]),
        "segment_shares": np.stack([shares[seg == j].mean(axis=0) for j in range(len(order))]),
        "segment_equipment": {e: [float(info[e][seg == j].mean()) for j in range(len(order))] for e in fluvius.EQUIPMENT},
        "population_shape": shapes.mean(axis=0), "population_shares": shares.mean(axis=0),
        "equipment": detectors, "rules": mined, "tau": rules.TAU, "high_use": HIGH_USE,
        "temperature": temperature, "temp_cuts": np.quantile(cal["temperature"], [1 / 3, 2 / 3]),
        "min_days": fluvius.MIN_DAYS, "samples": samples,
    }
    joblib.dump(model, APP_DIR / "model.joblib", compress=3)
    return samples
