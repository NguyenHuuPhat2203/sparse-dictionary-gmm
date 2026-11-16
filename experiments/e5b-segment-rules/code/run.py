"""E5b (see ../protocol.md): E5's 'behaviour -> high-use day' rules counted per household segment.

Segments are E3d's tied GMM (k = 10), the rules are E5's 15 strongest, not mined again. Each segment's
target rule is chosen on its train-household days and reported on its test-household days.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import lcl

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "results"
MIN_MATCH = 0.05  # a target rule must match at least this share of the segment's train days


def experiment(folder: str):
    """Import another experiment's code/run.py as a module."""
    path = ROOT / "experiments" / folder / "code" / "run.py"
    spec = importlib.util.spec_from_file_location(folder.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    e3, e3d, e5 = (experiment(f) for f in ("e3-clustering", "e3d-segments", "e5-association-rules"))
    reps, info, _ = e3.representations()
    train_hh = info["split"].to_numpy() == "train"
    x = StandardScaler().fit(reps["sparse"]["full"][train_hh]).transform(reps["sparse"]["full"])
    model, order, _ = e3d.fit_segments(x, train_hh)
    seg_hh = model.predict_proba(x)[:, order].argmax(axis=1)
    k = model.n_components

    items, _, train_day, _, _ = e5.build_items()
    _, hh, _, _, _ = lcl.load()
    seg = seg_hh[hh]
    high = items["use=High"].to_numpy()
    top = json.loads((ROOT / "experiments" / "e5-association-rules" / "results" / "e5_top_rules.json").read_text())
    rules = [r["rule"].split(" -> ")[0] for r in top["atom_behaviour_to_high_use"]]
    match = {r: items[r.split(" & ")].all(axis=1).to_numpy() for r in rules}

    rows = []
    for j in range(k):
        for part, mask in (("train", (seg == j) & train_day), ("test", (seg == j) & ~train_day)):
            base = high[mask].mean()
            for r in rules:
                m = match[r] & mask
                conf = high[m].mean() if m.any() else np.nan
                rows.append({"segment": f"S{j}", "part": part, "rule": r, "days": int(mask.sum()),
                             "base_rate": base, "match_share": m.sum() / mask.sum(), "confidence": conf,
                             "lift": conf / base, "recall": (high & m).sum() / max((high & mask).sum(), 1)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e5b_rules_by_segment.csv", index=False)

    n_train, n_test = np.bincount(seg_hh[train_hh], minlength=k), np.bincount(seg_hh[~train_hh], minlength=k)
    segs = []
    for j in range(k):
        tr = df[(df.segment == f"S{j}") & (df.part == "train")]
        te = df[(df.segment == f"S{j}") & (df.part == "test")].set_index("rule")
        row = {"segment": f"S{j}", "households_train": int(n_train[j]), "households_test": int(n_test[j]),
               "test_days": int(te.days.iloc[0]), "test_base_rate": float(te.base_rate.iloc[0])}
        eligible = tr[tr.match_share >= MIN_MATCH]
        if not eligible.empty:
            best = eligible.loc[eligible.confidence.idxmax()]
            t = te.loc[best.rule]
            row.update({"target_rule": best.rule, "train_confidence": best.confidence,
                        "train_match_share": best.match_share, "test_match_share": t.match_share,
                        "test_confidence": t.confidence, "test_lift": t.lift, "test_recall": t.recall})
        segs.append(row)
    table = pd.DataFrame(segs)
    table.to_csv(OUT / "e5b_segments.csv", index=False)
    result = {"segments_k": k, "households_per_segment": (n_train + n_test).tolist(), "rules": rules,
              "min_match": MIN_MATCH, "segments": segs}
    (OUT / "e5b_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
