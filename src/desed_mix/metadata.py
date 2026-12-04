"""Portable readers for DESED annotations and ESC-50 metadata."""

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .audio import resolve_audio_path


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def read_desed_annotations(
    root: str,
    split: str = "eval",
    *,
    max_speakers: Optional[int] = None,
    audio_sample_rate: int = 44100,
) -> List[dict]:
    """Read and group one DESED strong-label TSV into recording records."""
    if split == "eval":
        relative_tsv = Path("metadata/eval/public.tsv")
        audio_directory = Path("audio/eval/public")
        dataset_name = "eval/public"
    elif split == "validation":
        relative_tsv = Path("metadata/validation/validation.tsv")
        audio_directory = Path("audio/validation/validation")
        dataset_name = "validation/validation"
    elif split.startswith("train_"):
        subset = split[len("train_") :]
        relative_tsv = Path("metadata/train/{}.tsv".format(subset))
        audio_directory = Path("audio/train/{}".format(subset))
        dataset_name = "train/{}".format(subset)
    else:
        raise ValueError("Unsupported DESED split: {!r}".format(split))

    tsv_path = Path(root) / relative_tsv
    if not tsv_path.is_file():
        raise FileNotFoundError("DESED annotation file does not exist: {}".format(tsv_path))

    grouped = {}
    with tsv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            filename = row["filename"]
            example_id = filename.split(".", 1)[0] if "_" in filename else filename
            onset = row.get("onset", "")
            offset = row.get("offset", "")
            label = row.get("event_label", "")
            is_empty = not onset and not offset and not label
            if any(not value for value in (onset, offset, label)) and not is_empty:
                raise ValueError(
                    "Partially missing event annotation for {}".format(filename)
                )
            record = grouped.setdefault(
                example_id,
                {
                    "example_id": example_id,
                    "filename": filename,
                    "start_time_seconds": [],
                    "end_time_seconds": [],
                    "label": [],
                    "audio_path": str(Path(root) / audio_directory / filename),
                    "sample_rate": audio_sample_rate,
                    "dataset_name": dataset_name,
                    "database_name": "DESED",
                },
            )
            if not is_empty:
                record["start_time_seconds"].append(float(onset))
                record["end_time_seconds"].append(float(offset))
                record["label"].append(label)

    records = list(grouped.values())
    if max_speakers is not None:
        records = [
            record
            for record in records
            if len(set(record["label"])) <= max_speakers
        ]
    return records


def esc50_fold_names() -> List[str]:
    """Return the five fold names used by the HEAR ESC-50 layout."""
    return ["fold{:02d}".format(index) for index in range(5)]


def read_esc50_examples(
    root: str,
    metadata_json: Optional[str] = None,
    *,
    sample_rate_dir: str = "16000",
    folds: Optional[Sequence[str]] = None,
    include_classes: Optional[Iterable[str]] = None,
) -> List[dict]:
    """Read ESC-50 fold JSON files or a VAD-augmented metadata JSON."""
    root_path = Path(root)
    requested_folds = list(folds or esc50_fold_names())
    allowed_classes = set(include_classes) if include_classes is not None else None
    metadata = _read_json(Path(metadata_json)) if metadata_json else None
    examples = []

    for fold in requested_folds:
        if fold not in esc50_fold_names():
            raise ValueError("Unknown ESC-50 fold: {!r}".format(fold))
        if metadata is None:
            fold_data = _read_json(root_path / "{}.json".format(fold))
        else:
            fold_data = metadata[fold]
        fold_path = root_path / sample_rate_dir / fold
        for example_id, raw in fold_data.items():
            if metadata is None:
                class_name = raw[0]
                example = {
                    "class": class_name,
                    "class_idx": None,
                    "num_samples": None,
                    "start_sample": 0,
                    "end_sample": None,
                }
            else:
                class_name = raw["class"]
                example = {
                    "class": class_name,
                    "class_idx": raw.get("class_idx"),
                    "num_samples": raw.get("num_samples"),
                    "start_sample": raw.get("start_sample", 0),
                    "end_sample": raw.get("end_sample"),
                }
            if allowed_classes is not None and class_name not in allowed_classes:
                continue
            path = fold_path / example_id
            example.update(
                {
                    "example_id": example_id,
                    "audio_path": {"observation": str(path)},
                    "speaker_id": class_name,
                    "dataset": fold,
                    "sample_rate": int(sample_rate_dir),
                }
            )
            if example["end_sample"] is None:
                example["end_sample"] = example["num_samples"]
            if example["end_sample"] is None:
                _, example["end_sample"] = _audio_length(path)
            if example["num_samples"] is None:
                example["num_samples"] = example["end_sample"]
            examples.append(example)
    return examples


def _audio_length(path: Path):
    import soundfile as sf

    info = sf.info(resolve_audio_path(path))
    return info.samplerate, info.frames


def dump_database(datasets: Dict[str, Dict[str, dict]], path: str) -> None:
    """Write a recipe database without introducing a third-party DB format."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump({"datasets": datasets}, file, indent=2, sort_keys=True)
