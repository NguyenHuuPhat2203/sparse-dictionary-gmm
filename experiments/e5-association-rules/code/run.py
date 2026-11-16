"""E5 (see ../protocol.md): association rules between activity atoms, consumption level and context.

Items, mining and re-scoring are in sparse_dictionary_gmm.rules. Here: Apriori vs FP-Growth on the same
transactions, the atom encoding vs the time-block encoding, and the semantic checks of the atoms.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from sparse_dictionary_gmm.rules import (MAX_LEN, MIN_LIFT, MIN_SUPPORT, TAU, build_items, family, fmt, rescore,
                                         sample_transactions)

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    atom_df, block_df, train, peak_hour, atom_items = build_items()
    tr, te = sample_transactions(train)
    result: dict = {"tau": TAU, "min_support": MIN_SUPPORT, "max_len": MAX_LEN, "min_lift": MIN_LIFT,
                    "train_transactions": len(tr), "test_transactions": len(te)}

    # Algorithms: Apriori vs FP-Growth on the same transactions.
    x = atom_df.iloc[tr].reset_index(drop=True)
    t = time.perf_counter(); fi_fp = fpgrowth(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    t_fp = time.perf_counter() - t
    t = time.perf_counter(); fi_ap = apriori(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN, low_memory=True)
    t_ap = time.perf_counter() - t
    same = set(fi_fp["itemsets"]) == set(fi_ap["itemsets"])
    result["algorithms"] = {"fpgrowth_s": t_fp, "apriori_s": t_ap, "itemsets_fpgrowth": len(fi_fp),
                            "itemsets_apriori": len(fi_ap), "identical_itemsets": bool(same),
                            "items": int(x.shape[1]), "mean_items_per_transaction": float(x.sum(axis=1).mean())}
    print(result["algorithms"], flush=True)

    tables = {}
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
                          "top20_mean_test_lift": float(top["test_lift"].mean()) if len(v) else None,
                          "item_base_rate_mean": float(xtr[sorted(behaviour)].mean().mean())}
            tables[f"{name}_{fam}"] = fmt(v)
        result[name] = stats
        if name == "atom":
            # Semantic validity (H4c): lift of single context items -> atoms grouped by atom peak time.
            def lift(ctx_item: str, atom: str) -> float:
                a, c = xtr[ctx_item].to_numpy(), xtr[atom].to_numpy()
                return float((a & c).mean() / (a.mean() * c.mean()))
            day_atoms = [f"A{i:02d}" for i, h in enumerate(peak_hour) if 10 <= h < 16]
            eve_atoms = [f"A{i:02d}" for i, h in enumerate(peak_hour) if 16 <= h < 19]
            result["semantic_checks"] = {
                "daytime_atoms": day_atoms,
                "lift_nonworkday_to_daytime_atoms": {a: lift("day=NonWorkday", a) for a in day_atoms},
                "evening_atoms": eve_atoms,
                "lift_winter_to_evening_atoms": {a: lift("season=Winter", a) for a in eve_atoms},
                "lift_summer_to_evening_atoms": {a: lift("season=Summer", a) for a in eve_atoms},
            }
        print(name, stats, flush=True)
    (OUT / "e5_result.json").write_text(json.dumps(result, indent=2))
    (OUT / "e5_top_rules.json").write_text(json.dumps(tables, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
