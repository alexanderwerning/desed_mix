#!/usr/bin/env python
"""Reconstruct recipe JSON records and write 16 kHz WAV files."""

import argparse
from pathlib import Path

import soundfile as sf

from desed_mix.loader import DatasetLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--desed-root")
    parser.add_argument("--esc50-root")
    parser.add_argument("--split", default="eval")
    parser.add_argument("--source-id-policy", choices=("class", "event"), default="class")
    args = parser.parse_args()

    loader = DatasetLoader(
        args.json,
        split=args.split,
        desed_root=args.desed_root,
        esc50_root=args.esc50_root,
        source_id_policy=args.source_id_policy,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for example in loader.iter_examples(load_audio=True):
        path = output / "{}.wav".format(example["example_id"])
        sf.write(path, example["audio_data"]["observation"], example["sample_rate"])
        print(path)


if __name__ == "__main__":
    main()
