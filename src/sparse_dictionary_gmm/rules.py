"""Association rules between activity atoms, consumption level, context and equipment.

Transactions are household-days. Items: active atoms (an atom explaining >= TAU of the day's energy),
context (day type, season, temperature tertile), the household's equipment (heat pump, EV, PV) and the
day's use level relative to the household's own median. Rules are mined on train-household days and
re-scored on test-household days. A time-block encoding (top-tertile share of each 3-hour block) is the
non-learned comparison of E5. The system keeps the strongest 'behaviour -> high-use day' rules.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import CODES, fingerprints
from sparse_dictionary_gmm.features import HIGH_USE, energy_shares
from sparse_dictionary_gmm.segments import system_segments

TAU = 0.10
MIN_SUPPORT = 0.01
MAX_LEN = 3
MIN_LIFT = 1.2
LOW_USE = 0.8  # day kWh relative to the household's median day (HIGH_USE: see features)
CONTEXT = ("day", "season", "temp", "heat_pump", "ev", "pv")
N_RULES = 15
MIN_MATCH = 0.05  # a segment's target rule must match at least this share of the segment's train days
REPLICATES = 1.1  # a rule replicates when its lift on test-household days is at least this
CONTEXT_ITEMS = ("day=NonWorkday", "season=Winter", "season=Summer", "heat_pump=Yes", "ev=Yes", "pv=Yes", "temp=Cold")


def build_items() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Item tables (atom encoding, block encoding) for all days, train mask, atom peak hours, catalogue."""
    kwh, hh, day, info, cal = fluvius.load()
    sd = np.load(CODES)
    atoms = sd["atoms"]
    shares = energy_shares(sd["codes"], atoms)
    total = kwh.sum(axis=1)
    temp = cal["temperature"].to_numpy()
    cuts = np.quantile(temp, [1 / 3, 2 / 3])
    temp_lab = np.array(["Cold", "Mild", "Warm"])[np.digitize(temp, cuts)]
    median = pd.Series(total).groupby(hh).median().to_numpy()
    ratio = total / median[hh]
    ctx = {
        "day": np.where(cal["workday"].to_numpy(), "Workday", "NonWorkday")[day],
        "season": cal["season"].to_numpy()[day],
        "temp": temp_lab[day],
        **{e: np.where(info[e].to_numpy()[hh] == 1, "Yes", "No") for e in fluvius.EQUIPMENT},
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


def sample_transactions(train: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """200,000 train-household days to mine on and 100,000 test-household days to re-score on."""
    rng = np.random.default_rng(seed)
    tr = rng.choice(np.flatnonzero(train), 200_000, replace=False)
    te = rng.choice(np.flatnonzero(~train), 100_000, replace=False)
    return tr, te


def mine(items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frequent itemsets (FP-Growth) and the rules with lift >= MIN_LIFT."""
    fi = fpgrowth(items, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    return fi, association_rules(fi, num_itemsets=len(items), metric="lift", min_threshold=MIN_LIFT)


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
    """'context -> one behaviour item' rules and 'behaviour (+ context) -> high-use day' rules."""
    ctx = lambda s: all(i.split("=")[0] in CONTEXT for i in s)
    one_behaviour = rules["consequents"].map(lambda s: len(s) == 1 and next(iter(s)) in behaviour)
    to_high = rules["consequents"].map(lambda s: s == frozenset({"use=High"}))
    has_behaviour = rules["antecedents"].map(lambda s: bool(s & behaviour))
    return {"context_to_behaviour": rules[rules["antecedents"].map(ctx) & one_behaviour],
            "behaviour_to_high_use": rules[to_high & has_behaviour]}


def fmt(df: pd.DataFrame, n: int = N_RULES) -> list[dict]:
    """The n rules with the highest lift as readable records."""
    keep = df.sort_values("lift", ascending=False).head(n)
    return [{"rule": " & ".join(sorted(a)) + " -> " + " & ".join(sorted(c)), "support": round(s, 4),
             "confidence": round(cf, 3), "lift": round(l, 3), "test_lift": round(tl, 3)}
            for a, c, s, cf, l, tl in zip(keep.antecedents, keep.consequents, keep.support, keep.confidence,
                                          keep.lift, keep.test_lift)]


def behaviour_rules() -> list[dict]:
    """The N_RULES strongest 'atom behaviour (+ context) -> high-use day' rules, mined on train-household
    days and re-scored on test-household days."""
    items, _, train, _, _ = build_items()
    tr, te = sample_transactions(train)
    _, rules = mine(items.iloc[tr].reset_index(drop=True))
    behaviour = {c for c in items.columns if "=" not in c}
    return fmt(rescore(family(rules, behaviour)["behaviour_to_high_use"], items.iloc[te].reset_index(drop=True)))


def compare_algorithms(x: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """FP-Growth and Apriori on the same transactions: run times, itemset counts, whether the itemsets are
    identical; and FP-Growth's itemsets."""
    t = time.perf_counter()
    fi_fp = fpgrowth(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    t_fp = time.perf_counter() - t
    t = time.perf_counter()
    fi_ap = apriori(x, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN, low_memory=True)
    t_ap = time.perf_counter() - t
    return {"fpgrowth_s": t_fp, "apriori_s": t_ap, "itemsets_fpgrowth": len(fi_fp), "itemsets_apriori": len(fi_ap),
            "identical_itemsets": set(fi_fp["itemsets"]) == set(fi_ap["itemsets"]),
            "items": int(x.shape[1]), "mean_items_per_transaction": float(x.sum(axis=1).mean())}, fi_fp


def rule_families(xtr: pd.DataFrame, xte: pd.DataFrame, fi: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Rules of each family (see `family`) mined on xtr (from the itemsets fi when given) and re-scored on xte."""
    if fi is None:
        fi = fpgrowth(xtr, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
    rules = association_rules(fi, num_itemsets=len(xtr), metric="lift", min_threshold=MIN_LIFT)
    behaviour = {c for c in xtr.columns if "=" not in c}
    return {k: rescore(v, xte) for k, v in family(rules, behaviour).items()}


def family_stats(v: pd.DataFrame) -> dict:
    """Number of rules, share replicating on test days, mean train and test lift of the 20 strongest."""
    top = v.sort_values("lift", ascending=False).head(20)
    return {"rules": len(v), "replication_rate": float((v["test_lift"] >= REPLICATES).mean()) if len(v) else None,
            "top20_mean_lift": float(top["lift"].mean()) if len(v) else None,
            "top20_mean_test_lift": float(top["test_lift"].mean()) if len(v) else None}


def context_lifts(xtr: pd.DataFrame, peak_hour: np.ndarray) -> dict:
    """Lift of each (context item, atom) pair on the transactions, with the atom's peak hour."""
    def lift(ctx_item: str, atom: str) -> float:
        a, c = xtr[ctx_item].to_numpy(), xtr[atom].to_numpy()
        return float((a & c).mean() / (a.mean() * c.mean()))
    atoms = [c for c in xtr.columns if "=" not in c]
    return {a: {"peak_hour": float(peak_hour[i]), **{ctx: lift(ctx, a) for ctx in CONTEXT_ITEMS}}
            for i, a in enumerate(atoms)}


def per_segment(items: pd.DataFrame, train_day: np.ndarray, rules: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """The given 'behaviour -> high-use day' rules (antecedents) counted inside each of the system's segments;
    the target rule of each segment: highest train confidence among rules matching >= MIN_MATCH of its days."""
    reps, info, _ = fingerprints()
    train_hh = info["split"].to_numpy() == "train"
    _, x, model, order, _ = system_segments(reps["sparse"]["full"], train_hh)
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
