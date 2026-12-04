"""Small audio I/O and resampling helpers with no project-specific imports."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

PathLike = Union[str, Path]


def resolve_audio_path(path: PathLike, root: Optional[PathLike] = None) -> Path:
    """Resolve an absolute or root-relative audio path."""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute() and root is not None:
        resolved = Path(root).expanduser() / resolved
    if not resolved.is_file():
        raise FileNotFoundError("Audio file does not exist: {}".format(resolved))
    return resolved


def resample_waveform(
    waveform: np.ndarray,
    original_rate: int,
    target_rate: int,
    *,
    backend: str = "torchaudio",
) -> np.ndarray:
    """Resample a mono waveform while preserving a floating-point dtype."""
    if original_rate == target_rate:
        return np.asarray(waveform, dtype=np.float32)
    if original_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive.")
    waveform = np.asarray(waveform, dtype=np.float32)
    if backend == "torchaudio":
        try:
            import torch
            import torchaudio
        except ImportError as error:
            raise ImportError(
                "The torchaudio backend requires torch and torchaudio. "
                "Use backend='scipy' for the dependency-light fallback."
            ) from error
        return torchaudio.transforms.Resample(
            orig_freq=original_rate, new_freq=target_rate
        )(torch.from_numpy(waveform)).numpy().astype(np.float32)
    if backend == "scipy":
        return resample_poly(waveform, target_rate, original_rate).astype(np.float32)
    raise ValueError("Unknown resampling backend: {!r}".format(backend))


def load_waveform(
    path: PathLike,
    *,
    root: Optional[PathLike] = None,
    sample_rate: Optional[int] = None,
    target_sample_rate: int = 16000,
    length: Optional[int] = None,
    resampling_backend: str = "torchaudio",
) -> Tuple[np.ndarray, int]:
    """Load, mono-mix, resample, and optionally pad/trim a waveform."""
    resolved = resolve_audio_path(path, root)
    waveform, file_rate = sf.read(resolved, dtype="float32", always_2d=False)
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    input_rate = int(sample_rate or file_rate)
    waveform = resample_waveform(
        waveform,
        input_rate,
        target_sample_rate,
        backend=resampling_backend,
    )
    if length is not None:
        if length < 0:
            raise ValueError("length must be non-negative.")
        if len(waveform) < length:
            waveform = np.pad(waveform, (0, length - len(waveform)))
        else:
            waveform = waveform[:length]
    return waveform, target_sample_rate
