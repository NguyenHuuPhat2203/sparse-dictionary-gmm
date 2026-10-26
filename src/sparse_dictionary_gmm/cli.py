"""Command line: `sdgmm prepare` downloads and cleans the LCL data into data/processed."""
from __future__ import annotations

import argparse
import json
import logging

from sparse_dictionary_gmm.resources import apply_ram_limit_from_env


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("sparse_dictionary_gmm").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(prog="sdgmm", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="clean one local calendar year of the raw blocks, split households")
    prep.add_argument("--seed", type=int, default=42, help="seed of the stratified 70/30 household split")
    prep.add_argument("--year", type=int, default=2013, help="2013: main study year (split here); other years reuse its split")
    args = parser.parse_args(argv)
    apply_ram_limit_from_env()
    from sparse_dictionary_gmm.lcl import prepare

    print(json.dumps(prepare(args.seed, args.year), indent=2))


if __name__ == "__main__":
    main()
