"""E5 (CONFIRMATORY, see ../protocol.md): association rules between activity atoms, consumption level,
context and equipment; Apriori vs FP-Growth; atom items vs 3-hour block items; target days per segment.

Items, mining and re-scoring are in sparse_dictionary_gmm.rules; segments are the system's (E4).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from sklearn.preprocessing import StandardScaler

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import fingerprints
from sparse_dictionary_gmm.rules import (MAX_LEN, MIN_LIFT, MIN_SUPPORT, N_RULES, TAU, build_items, family, fmt,
                                         rescore, sample_transactions)
from sparse_dictionary_gmm.segments import fit_segments

OUT = Path(__file__).resolve().parents[1] / "results"
MIN_MATCH = 0.05  # a target rule must match at least this share of the segment's train days


def per_segment(items: pd.DataFrame, train_day: np.ndarray, rules: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """The top 'behaviour -> high-use day' rules counted inside each segment; target rule per segment."""
    reps, info, _ = fingerprints()
    train_hh = info["split"].to_numpy() == "train"
    x = StandardScaler().fit(reps["sparse"]["full"][train_hh]).transform(reps["sparse"]["full"])
    model, order, _ = fit_segments(x, train_hh)
    seg_hh = model.predict_proba(x)[:, order].argmax(axis=1)
    _, hh, _, _, _ = fluvius.load()
    seg = seg_hh[hh]
    high = items["use=High"].to_numpy()
    match = {r: items[r.split(" & ")].all(axis=1).to_numpy() for r in rules}
    rows = []
    for j in range(model.n_components):
        for part, mask in (("train", (seg == j) & train_day), ("test", (seg == j) & ~train_day)):
            base = high[mask].mean()
            for r in rules:
                m = match[r] & mask
                conf = high[m].mean() if m.any() else np.nan
                rows.append({"segment": f"S{j}", "part": part, "rule": r, "days": int(mask.sum()), "base_rate": base,
                             "match_share": m.sum() / mask.sum(), "confidence": conf, "lift": conf / base,
                             "recall": (high & m).sum() / max((high & mask).sum(), 1)})
    df = pd.DataFrame(rows)
    segs = []
    for j in range(model.n_components):
        tr = df[(df.segment == f"S{j}") & (df.part == "train")]
        te = df[(df.segment == f"S{j}") & (df.part == "test")].set_index("rule")
        row = {"segment": f"S{j}", "households_train": int((seg_hh[train_hh] == j).sum()),
               "households_test": int((seg_hh[~train_hh] == j).sum()), "test_days": int(te.days.iloc[0]),
               "test_base_rate": float(te.base_rate.iloc[0])}
        eligible = tr[tr.match_share >= MIN_MATCH]
        if not eligible.empty:
            best = eligible.loc[eligible.confidence.idxmax()]
            t = te.loc[best.rule]
            row.update({"target_rule": best.rule, "train_confidence": best.confidence,
                        "train_match_share": best.match_share, "test_match_share": t.match_share,
                        "test_confidence": t.confidence, "test_lift": t.lift, "test_recall": t.recall})
        segs.append(row)
    return df, segs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    atom_df, block_df, train, peak_hour, _ = build_items()
    tr, te = sample_transactions(train)
    result: dict = {"tau": TAU, "min_support": MIN_SUPPORT, "max_len": MAX_LEN, "min_lift": MIN_LIFT,
                    "train_transactions": len(tr), "test_transactions": len(te)}

    x = atom_df.iloc[tr].reset_index(drop=True)
    t = time.perf_counter()
    fi_fp = fpgrowth(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    t_fp = time.perf_counter() - t
    t = time.perf_counter()
    fi_ap = apriori(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN, low_memory=True)
    t_ap = time.perf_counter() - t
    result["algorithms"] = {"fpgrowth_s": t_fp, "apriori_s": t_ap, "itemsets_fpgrowth": len(fi_fp),
                            "itemsets_apriori": len(fi_ap),
                            "identical_itemsets": set(fi_fp["itemsets"]) == set(fi_ap["itemsets"]),
                            "items": int(x.shape[1]), "mean_items_per_transaction": float(x.sum(axis=1).mean())}
    print(result["algorithms"], flush=True)

    tables, replication = {}, []
    for name, df in (("atom", atom_df), ("block", block_df)):
        xtr = df.iloc[tr].reset_index(drop=True)
        xte = df.iloc[te].reset_index(drop=True)
        fi = fi_fp if name == "atom" else fpgrowth(xtr, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
        rules = association_rules(fi, num_itemsets=len(xtr), metric="lift", min_threshold=MIN_LIFT)
        behaviour = {c for c in df.columns if "=" not in c}
        fams = {k: rescore(v, xte) for k, v in family(rules, behaviour).items()}
        stats = {}
        for fam, v in fams.items():
            top = v.sort_values("lift", ascending=False).head(20)
            stats[fam] = {"rules": len(v), "replication_rate": float((v["test_lift"] >= 1.1).mean()) if len(v) else None,
                          "top20_mean_lift": float(top["lift"].mean()) if len(v) else None,
                          "top20_mean_test_lift": float(top["test_lift"].mean()) if len(v) else None}
            tables[f"{name}_{fam}"] = fmt(v)
            if name == "atom":
                replication.append(v["test_lift"] >= 1.1)
        result[name] = stats
        if name == "atom":
            def lift(ctx_item: str, atom: str) -> float:
                a, c = xtr[ctx_item].to_numpy(), xtr[atom].to_numpy()
                return float((a & c).mean() / (a.mean() * c.mean()))
            atoms = [c for c in df.columns if "=" not in c]
            result["context_lifts"] = {a: {"peak_hour": float(peak_hour[i]),
                                           **{ctx: lift(ctx, a) for ctx in ("day=NonWorkday", "season=Winter",
                                                                            "season=Summer", "heat_pump=Yes", "ev=Yes",
                                                                            "pv=Yes", "temp=Cold")}}
                                       for i, a in enumerate(atoms)}
        print(name, stats, flush=True)
    rep = pd.concat(replication)
    result["hypotheses"] = {
        "H6a_identical_itemsets": result["algorithms"]["identical_itemsets"],
        "H6b_replication": {"rules": int(len(rep)), "rate": float(rep.mean()),
                            "verdict": "supported" if rep.mean() >= 0.95 else "refuted"}}

    top = [r["rule"].split(" -> ")[0] for r in tables["atom_behaviour_to_high_use"]][:N_RULES]
    by_rule, segs = per_segment(atom_df, train, top)
    by_rule.to_csv(OUT / "e5_rules_by_segment.csv", index=False)
    result["segments"] = segs
    (OUT / "e5_result.json").write_text(json.dumps(result, indent=2, default=float))
    (OUT / "e5_top_rules.json").write_text(json.dumps(tables, indent=2))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
