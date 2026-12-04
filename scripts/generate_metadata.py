#!/usr/bin/env python
"""Generate a standalone DESEDMix recipe database."""

import argparse
import json
from pathlib import Path

from desed_mix.generation import DESEDMixGenerator


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desed-root", required=True)
    parser.add_argument("--esc50-root", required=True)
    parser.add_argument("--esc50-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--variant",
        choices=("desed", "non_desed", "non_desed2"),
        default="non_desed",
    )
    parser.add_argument("--split", action="append", default=None)
    parser.add_argument("--max-speakers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--multi", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    generator = DESEDMixGenerator(
        args.desed_root,
        args.esc50_root,
        args.esc50_json,
        variant=args.variant,
        max_speakers=args.max_speakers,
        seed=args.seed,
        multi=args.multi,
    )
    database = generator.create_database(args.split or ["eval"])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(database, file, indent=2, sort_keys=True)
    print("Wrote {}".format(output))


if __name__ == "__main__":
    main()
