"""Core deterministic recipe and waveform mixing operations."""

import copy
import hashlib
import random
from typing import List, MutableMapping, Sequence, Union

import numpy as np

from .classes import DESED_MAPPED_CLASSES


Number = Union[int, float]


def deterministic_hash(value: str) -> int:
    """Return a stable integer hash for per-recording random choices."""
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest(), 16)


def first_boundary(value: Union[Number, Sequence[Number]]) -> Number:
    """Return the first boundary from a scalar or list-valued boundary."""
    return value[0] if isinstance(value, list) else value


def last_boundary(value: Union[Number, Sequence[Number]]) -> Number:
    """Return the last boundary from a scalar or list-valued boundary."""
    return value[-1] if isinstance(value, list) else value


def compute_scaling_factor(
    base_audio: np.ndarray, mix_audio: np.ndarray, target_snr_db: float = 0.0
) -> float:
    """Scale mix audio to the requested energy ratio relative to base audio."""
    base_energy = float(np.mean(np.square(base_audio)))
    mix_energy = float(np.mean(np.square(mix_audio)))
    if mix_energy == 0:
        raise ValueError("Cannot scale a zero-energy mixup waveform.")
    return 10 ** (target_snr_db / 10) * np.sqrt(base_energy / mix_energy)


def apply_fade(
    audio: np.ndarray, start: int, end: int, fading_length: int
) -> np.ndarray:
    """Keep the selected region and apply linear fades at both boundaries."""
    if start < 0 or end < start or end > len(audio):
        raise ValueError("Invalid selected audio boundaries.")
    result = np.asarray(audio, dtype=np.float32).copy()
    if fading_length <= 0:
        return result
    fader = np.linspace(0, 1, fading_length)
    fade_in = min(fading_length, start)
    fade_out = min(fading_length, len(result) - end)
    if fade_in:
        result[start - fade_in : start] *= fader[-fade_in:]
        result[: start - fade_in] = 0
    if fade_out:
        result[end : end + fade_out] *= fader[:fade_out][::-1]
        result[end + fade_out :] = 0
    return result


def mix_segment(
    base_audio: np.ndarray,
    mix_audio: np.ndarray,
    *,
    source_start: int,
    source_end: int,
    destination_start: int,
    fading_length: int = 0,
) -> np.ndarray:
    """Insert a selected source interval into a destination waveform."""
    event_length = source_end - source_start
    if source_start < 0 or source_end > len(mix_audio) or event_length < 0:
        raise ValueError("Mixup source interval is outside the source waveform.")
    if destination_start < 0 or destination_start + event_length > len(base_audio):
        raise ValueError("Mixup destination interval is outside the base waveform.")
    fade_in = min(fading_length, destination_start, source_start)
    fade_out = min(
        fading_length,
        len(base_audio) - destination_start - event_length,
        len(mix_audio) - source_end,
    )
    source = mix_audio[source_start - fade_in : source_end + fade_out]
    destination = base_audio.copy()
    left = destination_start - fade_in
    right = destination_start + event_length + fade_out
    destination[left:right] += source
    return destination


def mapped_label(class_name: str):
    """Return the DESED label for known classes, or the novel class name."""
    return DESED_MAPPED_CLASSES.get(class_name, class_name)


def event_source(class_name: str) -> str:
    """Return provenance for one ESC-50 class."""
    return "esc50_mapped" if class_name in DESED_MAPPED_CLASSES else "esc50_novel"


def copy_mixup_record(record: MutableMapping[str, object]) -> dict:
    """Deep-copy a recipe record before adding generated fields."""
    return copy.deepcopy(dict(record))


def mixup_event_count(mixup: MutableMapping[str, object]) -> int:
    """Count event intervals represented by one mixup metadata record."""
    starts = mixup.get("start_sample", 0)
    return len(starts) if isinstance(starts, list) else 1
