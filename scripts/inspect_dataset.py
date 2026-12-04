#!/usr/bin/env python
"""Print basic statistics for a DESEDMix recipe database."""

import argparse
from collections import Counter

from desed_mix.loader import DatasetLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--desed-root")
    parser.add_argument("--esc50-root")
    args = parser.parse_args()
    loader = DatasetLoader(
        args.json,
        split=args.split,
        desed_root=args.desed_root,
        esc50_root=args.esc50_root,
    )
    examples = list(loader.iter_examples(load_audio=False))
    labels = Counter(
        label
        for example in examples
        for label in set(example.get("label", []))
    )
    mixed = sum("mixup_example" in example for example in examples)
    print("examples:", len(examples))
    print("with mixup:", mixed)
    print("labels:", dict(sorted(labels.items())))


if __name__ == "__main__":
    main()
