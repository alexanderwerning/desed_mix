"""Standalone DESEDMix and DESEDMultiMix recipe generation."""

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .audio import load_waveform
from .classes import classes_for_variant
from .metadata import read_desed_annotations, read_esc50_examples
from .mixing import (
    apply_fade,
    copy_mixup_record,
    deterministic_hash,
    compute_scaling_factor,
    event_source,
    first_boundary,
    last_boundary,
    mapped_label,
    mix_segment,
)


class DESEDMixGenerator:
    """Generate JSON-serializable DESEDMix recipes.

    The generator deliberately does not retain waveform data in the returned
    records. It loads audio only while calculating scaling and event placement.
    """

    def __init__(
        self,
        desed_root: str,
        esc50_root: str,
        esc50_json: Optional[str],
        *,
        variant: str = "non_desed",
        max_speakers: int = 5,
        seed: int = 13,
        multi: bool = False,
        target_sample_rate: int = 16000,
        base_sample_rate: int = 44100,
        duration_seconds: int = 10,
    ):
        self.desed_root = Path(desed_root)
        self.esc50_root = Path(esc50_root)
        self.esc50_json = esc50_json
        self.variant = variant
        self.mix_classes = classes_for_variant(variant)
        self.max_speakers = max_speakers
        self.seed = seed
        self.multi = multi
        self.target_sample_rate = target_sample_rate
        self.base_sample_rate = base_sample_rate
        self.duration_samples = target_sample_rate * duration_seconds

    def _esc50_examples(self) -> List[dict]:
        return read_esc50_examples(
            str(self.esc50_root),
            self.esc50_json,
            include_classes=self.mix_classes,
        )

    def _select_examples(self, record: dict, candidates: Sequence[dict]) -> List[dict]:
        if len(set(record["label"])) + 1 > self.max_speakers:
            return []
        # The original create_json path used the recording hash directly.
        # Keep that ordering so regenerated recipes can be compared with the
        # existing experiment metadata.
        rng = random.Random(deterministic_hash(record["example_id"]))
        if not candidates:
            return []
        selected_candidate = None
        for _ in range(100):
            candidate = rng.choice(candidates)
            if (
                candidate["class"] not in self.mix_classes
                or mapped_label(candidate["class"]) not in record["label"]
            ):
                selected_candidate = candidate
                break
        if selected_candidate is None:
            return []
        selected = [copy_mixup_record(selected_candidate)]
        if not self.multi:
            return selected
        same_class = [
            candidate
            for candidate in candidates
            if candidate["class"] == selected[0]["class"]
            and candidate["example_id"] != selected[0]["example_id"]
        ]
        if not same_class:
            raise ValueError(
                "Need two distinct ESC-50 examples for multi mixup class {!r}.".format(
                    selected[0]["class"]
                )
            )
        selected.append(copy_mixup_record(rng.choice(same_class)))
        return selected

    def _prepare_mixup(
        self, base_audio: np.ndarray, mixup: dict, destination_start: int
    ) -> dict:
        path = mixup["audio_path"]["observation"]
        waveform, _ = load_waveform(
            path,
            sample_rate=mixup.get("sample_rate", self.target_sample_rate),
            target_sample_rate=self.target_sample_rate,
        )
        start = int(first_boundary(mixup["start_sample"]))
        end = int(last_boundary(mixup["end_sample"]))
        if end > len(waveform):
            raise ValueError("ESC-50 metadata exceeds waveform length: {}".format(path))
        scale = compute_scaling_factor(base_audio, waveform)
        fading_length = self.target_sample_rate // 4
        faded = apply_fade(waveform * scale, start, end, fading_length)
        mixed = mix_segment(
            base_audio,
            faded,
            source_start=start,
            source_end=end,
            destination_start=destination_start,
            fading_length=fading_length,
        )
        mixup["scaling_factor"] = float(scale)
        mixup["fading_length"] = fading_length
        mixup["mixup_shift"] = destination_start
        return {"audio": mixed, "mixup": mixup}

    def _add_labels(self, record: dict, mixups: Sequence[dict]) -> None:
        record.setdefault("event_source", ["desed_original"] * len(record["label"]))
        for mixup in mixups:
            starts = mixup["start_sample"]
            ends = mixup["end_sample"]
            label = mapped_label(mixup["class"])
            source = event_source(mixup["class"])
            shift = mixup["mixup_shift"]
            if isinstance(starts, list):
                offset = min(starts)
                record["start_time_seconds"].extend(
                    [(shift + start - offset) / self.target_sample_rate for start in starts]
                )
                record["end_time_seconds"].extend(
                    [(shift + end - offset) / self.target_sample_rate for end in ends]
                )
                record["label"].extend([label] * len(starts))
                record["event_source"].extend([source] * len(starts))
            else:
                record["start_time_seconds"].append(shift / self.target_sample_rate)
                record["end_time_seconds"].append(
                    (shift + ends - starts) / self.target_sample_rate
                )
                record["label"].append(label)
                record["event_source"].append(source)

    def _generate_record(self, record: dict, candidates: Sequence[dict]) -> dict:
        output = dict(record)
        base_audio, _ = load_waveform(
            record["audio_path"],
            sample_rate=record.get("sample_rate", self.base_sample_rate),
            target_sample_rate=self.target_sample_rate,
            length=self.duration_samples,
        )
        mixups = self._select_examples(record, candidates)
        if not mixups:
            return output
        mixed_audio = base_audio
        for index, mixup in enumerate(mixups):
            destination_start = (
                index * 5 * self.target_sample_rate if self.multi else
                random.Random(deterministic_hash(record["example_id"])).randint(
                    0, self.duration_samples - (
                        int(last_boundary(mixup["end_sample"]))
                        - int(first_boundary(mixup["start_sample"]))
                    )
                )
            )
            prepared = self._prepare_mixup(mixed_audio, mixup, destination_start)
            mixed_audio = prepared["audio"]
        self._add_labels(output, mixups)
        output["mixup_example"] = mixups if self.multi else mixups[0]
        output["sample_rate"] = record.get("sample_rate", self.base_sample_rate)
        return output

    def create_dataset(
        self,
        split: str = "eval",
        *,
        example_ids: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> Dict[str, dict]:
        """Generate one split keyed by stable recipe IDs."""
        base_records = read_desed_annotations(
            str(self.desed_root),
            split,
            max_speakers=self.max_speakers,
            audio_sample_rate=self.base_sample_rate,
        )
        if example_ids is not None:
            requested_ids = set(example_ids)
            base_records = [
                record for record in base_records
                if record["example_id"] in requested_ids
            ]
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be non-negative.")
            base_records = base_records[:limit]
        candidates = self._esc50_examples()
        generated = {}
        for record in base_records:
            output = self._generate_record(record, candidates)
            mixup = output.get("mixup_example")
            if mixup:
                selected = mixup if isinstance(mixup, list) else [mixup]
                suffix = "_".join(
                    Path(item["example_id"]).stem for item in selected
                )
                key = "{}+{}".format(record["example_id"], suffix)
            else:
                key = record["example_id"]
            generated[key] = output
        return generated

    def create_database(self, splits: Sequence[str] = ("eval",)) -> dict:
        """Generate a top-level recipe database for the requested splits."""
        return {"datasets": {split: self.create_dataset(split) for split in splits}}
