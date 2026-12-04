"""E5 (CONFIRMATORY, see protocol.md): association rules between activity atoms, consumption level, context
and equipment; Apriori vs FP-Growth; atom items vs 3-hour block items; target days per segment."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sparse_dictionary_gmm.rules import (MAX_LEN, MIN_LIFT, MIN_SUPPORT, N_RULES, REPLICATES, TAU, build_items,
                                         compare_algorithms, context_lifts, family_stats, fmt, per_segment,
                                         rule_families, sample_transactions)

OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    atom_df, block_df, train, peak_hour, _ = build_items()
    tr, te = sample_transactions(train)
    result: dict = {"tau": TAU, "min_support": MIN_SUPPORT, "max_len": MAX_LEN, "min_lift": MIN_LIFT,
                    "train_transactions": len(tr), "test_transactions": len(te)}
    result["algorithms"], fi_atom = compare_algorithms(atom_df.iloc[tr].reset_index(drop=True))
    print(result["algorithms"], flush=True)

    tables, replication = {}, []
    for name, df in (("atom", atom_df), ("block", block_df)):
        xtr, xte = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
        fams = rule_families(xtr, xte, fi_atom if name == "atom" else None)
        result[name] = {fam: family_stats(v) for fam, v in fams.items()}
        tables.update({f"{name}_{fam}": fmt(v) for fam, v in fams.items()})
        if name == "atom":
            replication = [v["test_lift"] >= REPLICATES for v in fams.values()]
            result["context_lifts"] = context_lifts(xtr, peak_hour)
        print(name, result[name], flush=True)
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
