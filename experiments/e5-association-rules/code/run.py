"""E5 (see ../protocol.md): association rules between activity atoms, consumption level and context.

Transactions are household-days. Items: active atoms (an atom explaining >= TAU of the day's energy),
context (day type, season, temperature tertile, ACORN group, tariff) and the day's use level relative
to the household's own median. Rules are mined on train households and re-scored on test households.
A time-block encoding (top-tertile share of each 3-hour block) is the non-learned comparison.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.features import HIGH_USE, energy_shares
from sparse_dictionary_gmm.settings import PROCESSED_DIR

OUT = Path(__file__).resolve().parents[1] / "results"
TAU = 0.10
MIN_SUPPORT = 0.01
MAX_LEN = 3
MIN_LIFT = 1.2
LOW_USE = 0.8  # day kWh relative to the household's median day (HIGH_USE: see features)
CONTEXT = ("day", "season", "temp", "acorn", "tariff")


def build_items() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Item tables (atom encoding, block encoding) for all days, train mask, atom peak hours, catalogue."""
    kwh, hh, day, info, cal = lcl.load()
    sd = np.load(PROCESSED_DIR / "sd_codes.npz")
    atoms = sd["atoms"]
    shares = energy_shares(sd["codes"], atoms)
    total = kwh.sum(axis=1)
    temp = ((cal["temperatureMax"] + cal["temperatureMin"]) / 2).to_numpy()
    cuts = np.quantile(temp, [1 / 3, 2 / 3])
    temp_lab = np.array(["Cold", "Mild", "Warm"])[np.digitize(temp, cuts)]
    median = pd.Series(total).groupby(hh).median().to_numpy()
    ratio = total / median[hh]
    ctx = {
        "day": np.where(cal["workday"].to_numpy(), "Workday", "NonWorkday")[day],
        "season": cal["season"].to_numpy()[day],
        "temp": temp_lab[day],
        "acorn": info["acorn_group"].to_numpy()[hh],
        "tariff": info["tariff"].to_numpy()[hh],
        "use": np.where(ratio > HIGH_USE, "High", np.where(ratio < LOW_USE, "Low", "Normal")),
    }
    base = pd.DataFrame({f"{k}={v}": lab == v for k, lab in ctx.items() for v in np.unique(lab)})
    atom_items = pd.DataFrame(shares >= TAU, columns=[f"A{i:02d}" for i in range(len(atoms))])
    train = info["split"].to_numpy()[hh] == "train"
    block_share = kwh.reshape(len(kwh), 8, 6).sum(axis=2) / total[:, None]
    thresholds = np.quantile(block_share[train], 2 / 3, axis=0)
    block_items = pd.DataFrame(block_share >= thresholds,
                               columns=[f"B{3 * b:02d}-{3 * b + 3:02d}h" for b in range(8)])
    peak_hour = atoms.argmax(axis=1) / 2
    return pd.concat([base, atom_items], axis=1), pd.concat([base, block_items], axis=1), train, peak_hour, atom_items


def rescore(rules: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Support / confidence / lift of fixed rules on another set of transactions."""
    sup, conf, lift = [], [], []
    for ant, cons in zip(rules["antecedents"], rules["consequents"]):
        a = items[list(ant)].all(axis=1).to_numpy()
        c = items[list(cons)].all(axis=1).to_numpy()
        s = (a & c).mean()
        sup.append(s)
        conf.append(s / max(a.mean(), 1e-12))
        lift.append(conf[-1] / max(c.mean(), 1e-12))
    return rules.assign(test_support=sup, test_confidence=conf, test_lift=lift)


def family(rules: pd.DataFrame, behaviour: set[str]) -> dict[str, pd.DataFrame]:
    ctx = lambda s: all(i.split("=")[0] in CONTEXT for i in s)
    one_behaviour = rules["consequents"].map(lambda s: len(s) == 1 and next(iter(s)) in behaviour)
    to_high = rules["consequents"].map(lambda s: s == frozenset({"use=High"}))
    has_behaviour = rules["antecedents"].map(lambda s: bool(s & behaviour))
    return {"context_to_behaviour": rules[rules["antecedents"].map(ctx) & one_behaviour],
            "behaviour_to_high_use": rules[to_high & has_behaviour]}


def fmt(df: pd.DataFrame, n: int = 15) -> list[dict]:
    keep = df.sort_values("lift", ascending=False).head(n)
    return [{"rule": " & ".join(sorted(a)) + " -> " + " & ".join(sorted(c)), "support": round(s, 4),
             "confidence": round(cf, 3), "lift": round(l, 3), "test_lift": round(tl, 3)}
            for a, c, s, cf, l, tl in zip(keep.antecedents, keep.consequents, keep.support, keep.confidence,
                                          keep.lift, keep.test_lift)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    atom_df, block_df, train, peak_hour, atom_items = build_items()
    rng = np.random.default_rng(42)
    tr = rng.choice(np.flatnonzero(train), 200_000, replace=False)
    te = rng.choice(np.flatnonzero(~train), 100_000, replace=False)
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
