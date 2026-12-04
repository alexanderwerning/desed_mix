import json

import numpy as np
import soundfile as sf

from desed_mix.classes import classes_for_variant
from desed_mix.loader import DatasetLoader
from desed_mix.mixing import (
    apply_fade,
    compute_scaling_factor,
    deterministic_hash,
    mix_segment,
)


def test_variant_class_sets_are_explicit():
    assert "dog" in classes_for_variant("desed")
    assert "insects" in classes_for_variant("non_desed")
    assert "insects" not in classes_for_variant("non_desed2")


def test_deterministic_hash_is_stable():
    assert deterministic_hash("example") == deterministic_hash("example")
    assert deterministic_hash("example") != deterministic_hash("other")


def test_scaling_and_segment_mix_are_deterministic():
    base = np.ones(20, dtype=np.float32)
    mix = np.ones(20, dtype=np.float32)
    factor = compute_scaling_factor(base, mix)
    assert factor == 1.0
    faded = apply_fade(mix, 5, 15, 2)
    result = mix_segment(
        base,
        faded,
        source_start=5,
        source_end=15,
        destination_start=2,
        fading_length=2,
    )
    assert result.shape == base.shape
    assert np.allclose(result[2:12], 2.0)


def test_loader_exposes_explicit_source_id_policy(tmp_path):
    base_path = tmp_path / "base.wav"
    mix_path = tmp_path / "mix.wav"
    sf.write(base_path, np.zeros(16000, dtype=np.float32), 16000)
    sf.write(mix_path, np.ones(16000, dtype=np.float32), 16000)
    record = {
        "audio_path": "base.wav",
        "sample_rate": 16000,
        "duration_s": 1.0,
        "label": ["Cat", "Cat"],
        "start_time_seconds": [0.0, 0.5],
        "end_time_seconds": [0.25, 0.75],
        "mixup_example": {
            "audio_path": {"observation": "mix.wav"},
            "sample_rate": 16000,
            "start_sample": 0,
            "end_sample": 4000,
            "mixup_shift": 0,
            "scaling_factor": 1.0,
            "fading_length": 0,
        },
    }
    database_path = tmp_path / "database.json"
    database_path.write_text(
        json.dumps({"datasets": {"eval": {"example": record}}}),
        encoding="utf-8",
    )

    class_example = next(
        DatasetLoader(
            str(database_path),
            desed_root=str(tmp_path),
            esc50_root=str(tmp_path),
            source_id_policy="class",
        ).iter_examples()
    )
    event_example = next(
        DatasetLoader(
            str(database_path),
            desed_root=str(tmp_path),
            esc50_root=str(tmp_path),
            source_id_policy="event",
        ).iter_examples()
    )
    assert class_example["channel_source_ids"] == ["Cat"]
    assert event_example["channel_source_ids"] == ["Cat:0", "Cat:1"]
    assert class_example["audio_data"]["observation"].shape == (16000,)
