"""Command line of the system, run in this order:

  sdgmm prepare               clean 2013, split households (data/processed)
  sdgmm prepare --year 2012   clean 2012 with the 2013 split (profiles of the forecast)
  sdgmm dictionary            learn the sparse dictionary, code every 2013 day (sd_codes.npz)
  sdgmm train                 fit every model, write app/model.joblib and app/samples/
"""
from __future__ import annotations

import argparse
import json
import logging

from sparse_dictionary_gmm.resources import apply_ram_limit_from_env


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("sparse_dictionary_gmm").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(prog="sdgmm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="clean one local calendar year of the raw blocks, split households")
    prep.add_argument("--seed", type=int, default=42, help="seed of the stratified 70/30 household split")
    prep.add_argument("--year", type=int, default=2013, help="2013: main study year (split here); other years reuse its split")
    commands.add_parser("dictionary", help="learn the sparse dictionary and code every day of the main year")
    commands.add_parser("train", help="fit every model and save the demo bundle in app/")
    args = parser.parse_args(argv)
    apply_ram_limit_from_env()
    if args.command == "prepare":
        from sparse_dictionary_gmm.lcl import prepare

        print(json.dumps(prepare(args.seed, args.year), indent=2))
    elif args.command == "dictionary":
        from sparse_dictionary_gmm.dictionary import learn

        print(json.dumps(learn()[2], indent=2))
    else:
        from sparse_dictionary_gmm.train import build

        print(json.dumps(build(), indent=2))


if __name__ == "__main__":
    main()
