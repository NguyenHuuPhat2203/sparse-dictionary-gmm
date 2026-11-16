"""Association rules between activity atoms, consumption level and context.

Transactions are household-days of the main year. Items: active atoms (an atom explaining >= TAU of the
day's energy), context (day type, season, temperature tertile, ACORN group, tariff) and the day's use level
relative to the household's own median. Rules are mined on train-household days and re-scored on
test-household days. A time-block encoding (top-tertile share of each 3-hour block) is the non-learned
comparison of E5. The system keeps the strongest 'behaviour -> high-use day' rules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from sparse_dictionary_gmm import lcl
from sparse_dictionary_gmm.dictionary import CODES
from sparse_dictionary_gmm.features import HIGH_USE, energy_shares

TAU = 0.10
MIN_SUPPORT = 0.01
MAX_LEN = 3
MIN_LIFT = 1.2
LOW_USE = 0.8  # day kWh relative to the household's median day (HIGH_USE: see features)
CONTEXT = ("day", "season", "temp", "acorn", "tariff")
N_RULES = 15


def build_items() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    """Item tables (atom encoding, block encoding) for all days, train mask, atom peak hours, catalogue."""
    kwh, hh, day, info, cal = lcl.load()
    sd = np.load(CODES)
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
