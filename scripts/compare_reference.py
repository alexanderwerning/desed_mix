#!/usr/bin/env python
"""Compare regenerated DESEDMix WAVs with existing materialized WAVs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from desed_mix.generation import DESEDMixGenerator
from desed_mix.loader import DatasetLoader


def _base_id(filename: str) -> str:
    return filename.split("+", 1)[0]


def _write_reference_compatible(path, waveform, sample_rate):
    """Match paderbox's default normalized PCM-16 materialization."""
    waveform = np.asarray(waveform)
    correction = (2**15 - 1) / (2**15)
    normalized = waveform * (correction / np.amax(np.abs(waveform)))
    sf.write(path, normalized, sample_rate, subtype="PCM_16")


def _compare_arrays(reference, generated, rtol, atol):
    if reference.shape != generated.shape:
        return {
            "shape_equal": False,
            "byte_equal": False,
            "allclose": False,
            "max_abs_error": None,
            "max_relative_error": None,
        }
    difference = np.abs(reference.astype(np.float64) - generated.astype(np.float64))
    denominator = np.maximum(np.abs(reference.astype(np.float64)), atol)
    return {
        "shape_equal": True,
        "byte_equal": reference.tobytes() == generated.tobytes(),
        "allclose": bool(np.allclose(reference, generated, rtol=rtol, atol=atol)),
        "max_abs_error": float(difference.max(initial=0.0)),
        "max_relative_error": float((difference / denominator).max(initial=0.0)),
    }


def compare_variant(args, variant):
    reference_directory = (
        Path(args.reference_root) / "{}_4spk".format(variant) / args.split
    )
    reference_files = sorted(reference_directory.glob("*.wav"))[: args.limit]
    if len(reference_files) < args.limit:
        raise FileNotFoundError(
            "Expected at least {} reference files in {}".format(
                args.limit, reference_directory
            )
        )
    example_ids = [_base_id(path.stem) for path in reference_files]
    generator = DESEDMixGenerator(
        args.desed_root,
        args.esc50_root,
        args.esc50_json,
        variant=variant,
        max_speakers=args.max_speakers,
        seed=args.seed,
    )
    recipes = generator.create_dataset(args.split, example_ids=example_ids)

    with TemporaryDirectory() as temporary_directory:
        recipe_path = Path(temporary_directory) / "recipes.json"
        recipe_path.write_text(
            json.dumps({"datasets": {args.split: recipes}}),
            encoding="utf-8",
        )
        loader = DatasetLoader(
            str(recipe_path),
            desed_root=args.desed_root,
            esc50_root=args.esc50_root,
        )
        generated_by_id = {}
        recipe_key_by_base = {
            key.split("+", 1)[0]: key for key in recipes
        }
        output_directory = (
            Path(args.output_root) / "{}_4spk".format(variant) / args.split
        )
        output_directory.mkdir(parents=True, exist_ok=True)
        for example in loader.iter_examples(load_audio=True):
            recipe_key = recipe_key_by_base[example["example_id"]]
            output_path = output_directory / "{}.wav".format(recipe_key)
            _write_reference_compatible(
                output_path,
                example["audio_data"]["observation"],
                example["sample_rate"],
            )
            generated_by_id[output_path.name] = output_path

    results = []
    for reference_path in reference_files:
        generated_path = generated_by_id.get(reference_path.name)
        if generated_path is None:
            results.append(
                {
                    "file": reference_path.name,
                    "recipe_key_equal": False,
                    "error": "Generated recipe key differs from reference key.",
                }
            )
            continue
        reference_audio, reference_rate = sf.read(reference_path, dtype="float32")
        generated_audio, generated_rate = sf.read(generated_path, dtype="float32")
        comparison = _compare_arrays(
            reference_audio, generated_audio, args.rtol, args.atol
        )
        comparison.update(
            {
                "file": reference_path.name,
                "recipe_key_equal": True,
                "sample_rate_equal": reference_rate == generated_rate,
                "reference_sample_rate": reference_rate,
                "generated_sample_rate": generated_rate,
            }
        )
        results.append(comparison)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desed-root", required=True)
    parser.add_argument("--esc50-root", required=True)
    parser.add_argument("--esc50-json", required=True)
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--split", default="eval")
    parser.add_argument("--variants", nargs="+", default=["desed", "non_desed", "non_desed2"])
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-speakers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=3.2e-5)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive.")

    report = {}
    for variant in args.variants:
        report[variant] = compare_variant(args, variant)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
