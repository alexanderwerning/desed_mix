# DESEDMix
This repository contains the data generation code for the DMix and DMultiMix datasets as used in [1]. These datasets are generated from the [DESED public eval set](https://zenodo.org/records/3588172) and [ESC-50](https://github.com/karolpiczak/esc-50).

D(ESED)Mix consists of the DESED public eval set, where in each example, one example of ESC-50 is mixed in at a random scale and time.
In D(ESED)MultiMix, two examples of the same ESC-50 class are mixed in, one at 0s and one at 5s, so each half of the 10s DESED example is mixed with one 5s ESC-50 example.

Both datasets have two subsets, the known and unknown subset. The known subset contains only classes which are equal or very close to the classes in DESED, namely *dog*, *cat*, *vacuum_cleaner*, *pouring_water*, *brushing_teeth*, *clock_alarm*. The unknown classes are *cow*, *frog*, *hen*, *pig*, *sheep*, *crow*.

Note that internally, there are two class sets, *non_desed* and *non_desed2*, in the paper only *non_desed2* is used, which has the same amount of classes as the *desed* class subset.

There are no strong labels available for the ESC-50 dataset. Assuming the event to be active for the full 5s of each example is very inaccurate, so we applied a relative power-based threshold (-20dB of maximum) over windows of 50ms and applied morphological filters to smoothen the result.

Note: The ESC-50 version as published in the [HEAR benchmark](https://github.com/hearbenchmark) was used, this is the same data as in the original release, only the fold numbering is different (0 vs 1 indexed).

The DMix datasets used in [1] are also published on [Zenodo](https://zenodo.org/records/24831739). The DMultiMix dataset was generated on-the-fly during evaluations from the JSON recipes.

## Repository Overview

- `desed_mix.generation`: deterministic single- and multi-event recipe
  generation from DESED annotations and ESC-50 metadata.
- `desed_mix.loader`: a JSON loader that resolves configurable source roots,
  reconstructs recipe-based mixtures, and exposes explicit source-ID policies.
- `metadata/esc50_vad2.json`: the ESC-50 VAD metadata used for the existing
  DESEDMix experiments.
- `scripts/generate_metadata.py`: write a JSON recipe database.
- `scripts/materialize_audio.py`: optionally reconstruct recipes and write WAVs.
- `scripts/inspect_dataset.py`: inspect counts and event statistics.
- `notebooks/`: data inspection and VAD-threshold
  workflows.

## Installation

```bash
python -m pip install -e .
```

The package targets Python 3.9 or newer. The default resampling backend is
`torchaudio`, matching the original DESEDMix generation pipeline; the audio
helper also exposes a SciPy fallback for environments where exact legacy
compatibility is not required. The test suite uses `pytest`.

## Generating metadata

The source datasets are not bundled. Pass their local roots explicitly:

```bash
python scripts/generate_metadata.py \
  --desed-root /path/to/DESED \
  --esc50-root /path/to/esc50-v2.0.0-full \
  --esc50-json metadata/esc50_vad2.json \
  --variant desed \
  --split eval \
  --output /path/to/desed_mix_desed.json
```

Use `--variant non_desed`, `--variant non_desed2`, or `--multi` as needed.
The output is a recipe database with a top-level `datasets` mapping, matching
the shape of the existing experiment metadata without embedding audio.

The bundled `metadata/esc50_vad2.json` contains 2,000 ESC-50 records across
`fold00` through `fold04`. It stores class names, class indices, active sample
counts, and VAD start/end sample intervals. It is included because it is the
VAD metadata used by the existing DESEDMix experiment generation.

## Loading and materializing

```python
from desed_mix.loader import DatasetLoader

loader = DatasetLoader(
    "/path/to/desed_mix_desed.json",
    desed_root="/path/to/DESED",
    esc50_root="/path/to/esc50-v2.0.0-full",
)

example = next(loader.iter_examples(load_audio=True))
print(example["audio_data"]["observation"].shape)
```

`source_id_policy="class"` (the default) gives one target channel per class,
which matches the existing DESEDMix interpretation. Use
`source_id_policy="event"` when repeated events of the same class must remain
separate target channels.

## Reproducing existing materialized WAVs

The existing single-mix WAV exports can be checked with the comparison script.
It writes a separate set of files and compares recipe keys, sample rates,
shapes, byte equality, and decoded float values:

```bash
python scripts/compare_reference.py \
  --desed-root /path/to/DESED \
  --esc50-root /path/to/esc50-v2.0.0-full \
  --esc50-json /path/to/esc50_vad2.json \
  --reference-root /path/to/desed_mix/audio \
  --output-root /path/to/comparison-output \
  --variants desed non_desed non_desed2 \
  --limit 10
```

## References
[1] Werning, Alexander, and Reinhold Haeb-Umbach. "Audio Diarization: A New Paradigm for Exploring Audio Recordings with Unknown Event Classes." 2026 19th International Workshop on Acoustic Signal Enhancement (IWAENC). IEEE, 2026.
Bibtex:
```
@inproceedings{werning2026audio,
  title={Audio Diarization: A New Paradigm for Exploring Audio Recordings with Unknown Event Classes},
  author={Werning, Alexander and Haeb-Umbach, Reinhold},
  booktitle={2026 19th International Workshop on Acoustic Signal Enhancement (IWAENC)},
  pages={1--5},
  year={2026},
  organization={IEEE}
}
```