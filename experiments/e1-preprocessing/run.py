"""E1 (DESCRIPTIVE, see protocol.md): what the cleaning removes and what the 2024 data look like."""
from __future__ import annotations

import json
from pathlib import Path

from sparse_dictionary_gmm import fluvius, plots
from sparse_dictionary_gmm.features import relative_shapes

OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    kwh, hh, day, info, cal = fluvius.load()
    r, total = relative_shapes(kwh)
    result = fluvius.describe(kwh, hh, day, info, cal, total)
    bins = fluvius.temperature_bins(total, cal["temperature"].to_numpy()[day], info["heat_pump"].to_numpy()[hh] == 1)
    result["kwh_by_temperature_bin"] = {k: dict(zip(b.index.tolist(), b.round(2).tolist())) for k, b in bins.items()}

    plots.shape_by_equipment(r, {e: info[e].to_numpy()[hh] == 1 for e in fluvius.EQUIPMENT})
    plots.shape_by_season(r, cal["season"].to_numpy()[day], cal["workday"].to_numpy()[day])
    plots.kwh_vs_temperature(bins)
    (OUT / "e1_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
