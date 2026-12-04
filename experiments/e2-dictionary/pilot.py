"""E2 pilot (train households only, no labels): how K and alpha trade fit for sparsity.

Train households are split again into fit (80%) / validation (20%) households; nothing from the test
households is touched. The (K, alpha) selection rule of protocol.md is applied at the end.
"""
from __future__ import annotations

import json
from pathlib import Path

from sparse_dictionary_gmm import fluvius
from sparse_dictionary_gmm.dictionary import pilot_days, pilot_grid, pilot_select
from sparse_dictionary_gmm.features import relative_shapes

OUT = Path(__file__).resolve().parent / "results"
KS = (8, 16, 24, 32, 48)
ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    kwh, hh, _, info, _ = fluvius.load()
    r, _ = relative_shapes(kwh)
    del kwh
    r_fit, r_val, val_households = pilot_days(r, hh, info)
    del r
    grid = pilot_grid(r_fit, r_val, KS, ALPHAS)
    grid.to_csv(OUT / "pilot_grid.csv", index=False)
    choice = pilot_select(grid[grid.alpha.notna()].astype({"K": int}))
    (OUT / "pilot_choice.json").write_text(json.dumps(
        {**choice, "fit_days": len(r_fit), "val_days": len(r_val), "val_households": val_households}, indent=2))
    print(grid.to_string())
    print(choice)


if __name__ == "__main__":
    main()
