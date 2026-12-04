"""Generic JSON recipe loading and waveform reconstruction."""

import copy
import json
from pathlib import Path
from typing import Dict, Iterator, Optional

from .audio import load_waveform, resolve_audio_path
from .mixing import apply_fade, first_boundary, last_boundary, mix_segment


class DatasetLoader:
    """Load DESEDMix recipes without depending on ``audio_diary``.

    ``source_id_policy`` is explicit because DESEDMultiMix can contain
    repeated events with the same class. ``class`` preserves the historical
    one-channel-per-class interpretation; ``event`` creates a channel for each
    event.
    """

    def __init__(
        self,
        json_path: str,
        *,
        split: str = "eval",
        desed_root: Optional[str] = None,
        esc50_root: Optional[str] = None,
        source_id_policy: str = "class",
    ):
        if source_id_policy not in {"class", "event"}:
            raise ValueError("source_id_policy must be 'class' or 'event'.")
        self.json_path = Path(json_path)
        self.split = split
        self.desed_root = desed_root
        self.esc50_root = esc50_root
        self.source_id_policy = source_id_policy
        with self.json_path.open(encoding="utf-8") as file:
            database = json.load(file)
        datasets = database.get("datasets", database)
        if split not in datasets:
            raise KeyError("Split {!r} is not present in {}".format(split, json_path))
        self.records = datasets[split]

    def iter_records(self) -> Iterator[dict]:
        """Yield deep copies of metadata records without loading audio."""
        for record_id, record in self.records.items():
            result = copy.deepcopy(record)
            result.setdefault("example_id", record_id)
            yield result

    def _path(self, value: object, root: Optional[str]) -> Path:
        if isinstance(value, dict):
            value = value["observation"]
        return resolve_audio_path(value, root)

    def _reconstruct(self, record: dict):
        sample_rate = int(record.get("sample_rate", 44100))
        base_path = self._path(record["audio_path"], self.desed_root)
        audio, target_rate = load_waveform(
            base_path,
            sample_rate=sample_rate,
            target_sample_rate=16000,
            length=16000 * int(round(record.get("duration_s", 10.0))),
        )
        mixups = record.get("mixup_example")
        if mixups:
            if not isinstance(mixups, list):
                mixups = [mixups]
            for mixup in mixups:
                mix_path = self._path(
                    mixup["audio_path"], self.esc50_root
                )
                mix_audio, _ = load_waveform(
                    mix_path,
                    sample_rate=int(mixup.get("sample_rate", 16000)),
                    target_sample_rate=target_rate,
                )
                start = int(first_boundary(mixup["start_sample"]))
                end = int(last_boundary(mixup["end_sample"]))
                faded = apply_fade(
                    mix_audio * float(mixup["scaling_factor"]),
                    start,
                    end,
                    int(mixup.get("fading_length", 0)),
                )
                audio = mix_segment(
                    audio,
                    faded,
                    source_start=start,
                    source_end=end,
                    destination_start=int(mixup["mixup_shift"]),
                    fading_length=int(mixup.get("fading_length", 0)),
                )
        return audio, target_rate

    def _add_source_ids(self, record: dict) -> None:
        labels = [str(label) for label in record.get("label", [])]
        if self.source_id_policy == "class":
            source_ids = labels
        else:
            source_ids = [
                "{}:{}".format(label, index) for index, label in enumerate(labels)
            ]
        channel_ids = list(dict.fromkeys(source_ids))
        record["source_id"] = source_ids
        record["channel_source_ids"] = channel_ids
        record["channel_labels"] = [
            labels[source_ids.index(source_id)] for source_id in channel_ids
        ]
        record["num_target_sources"] = len(channel_ids)

    def iter_examples(self, *, load_audio: bool = True) -> Iterator[dict]:
        """Yield metadata records, optionally with reconstructed waveforms."""
        for record in self.iter_records():
            self._add_source_ids(record)
            if load_audio:
                waveform, sample_rate = self._reconstruct(record)
                record["audio_data"] = {"observation": waveform}
                record["sample_rate"] = sample_rate
                record["unpadded_duration_s"] = min(
                    len(waveform), 160000
                ) / float(sample_rate)
                record["padded_duration_s"] = len(waveform) / float(sample_rate)
            yield record
