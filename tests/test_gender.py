# tests/test_gender.py
"""Unit tests for short-utterance padding (0.28s), nearest-neighbor gap fill, F0 pitch fallback, and Wav2Vec2 label mapping."""

from __future__ import annotations

import numpy as np

from app.core.models import DubSegment
from app.engines.gender import (
    GenderVote,
    classify_by_f0_pitch,
    fill_undecided_with_nearest_neighbor,
    map_wav2vec2_label,
    pad_short_utterance,
)


def _sine_wave(freq_hz: float, duration_s: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / float(sr)
    return (0.4 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_short_utterance_padding_down_to_0_28s():
    too_short = _sine_wave(210.0, 0.20)
    assert pad_short_utterance(too_short, 16000) is None

    short_ok = _sine_wave(210.0, 0.30)
    padded = pad_short_utterance(short_ok, 16000)
    assert padded is not None
    assert padded.size == 16000


def test_f0_pitch_fallback_male_vs_female():
    male_clip = _sine_wave(115.0, 0.8)
    female_clip = _sine_wave(235.0, 0.8)

    v_male = classify_by_f0_pitch(male_clip, 16000)
    v_female = classify_by_f0_pitch(female_clip, 16000)

    assert v_male.gender == "male"
    assert v_male.confidence >= 0.55
    assert v_female.gender == "female"
    assert v_female.confidence >= 0.55


def test_nearest_neighbor_gap_fill_for_short_opening_line():
    # Opening line is a short 0.46s undecided utterance followed by confident female speaker
    segs = [
        DubSegment(id="s0", index=0, start=0.00, end=0.46, source_text="Hi"),
        DubSegment(id="s1", index=1, start=0.60, end=2.80, source_text="Welcome everyone"),
        DubSegment(id="s2", index=2, start=10.0, end=12.5, source_text="Good evening"),
    ]
    votes = [
        GenderVote(gender=None, confidence=0.0, source="default"),
        GenderVote(gender="female", confidence=0.92, source="model"),
        GenderVote(gender="male", confidence=0.90, source="model"),
    ]

    resolved = fill_undecided_with_nearest_neighbor(segs, votes)
    assert resolved[0].gender == "female"
    assert resolved[0].source == "neighbor"
    assert resolved[1].gender == "female"
    assert resolved[2].gender == "male"


def test_wav2vec2_id2label_mapping():
    assert map_wav2vec2_label(0, {0: "female", 1: "male"}) == "female"
    assert map_wav2vec2_label(1, {0: "female", 1: "male"}) == "male"
