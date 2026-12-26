# tests/test_stt.py
"""Unit tests for SenseVoiceSmall VAD copy safety, majority-language re-decode, hallucination filtering, and Whisper word snapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.engines.stt_sensevoice import (
    DecodedChunk,
    VADChunk,
    apply_majority_language_redecode,
    extract_vad_segments_safe,
    is_non_speech_hallucination,
    parse_sensevoice_output,
)
from app.engines.stt_whisper import snap_segment_to_words


class _MutatingFakeFront:
    """Simulates sherpa-onnx C++ vad.front whose buffer is invalidated on vad.pop()."""

    def __init__(self, start: int, buf: np.ndarray) -> None:
        self.start = start
        self.samples = buf


class _FakeSherpaVAD:
    def __init__(self, items) -> None:
        self._items = list(items)
        self._current = None

    def empty(self) -> bool:
        return len(self._items) == 0

    @property
    def front(self):
        self._current = self._items[0]
        return self._current

    def pop(self) -> None:
        # Invalidate underlying C++ memory buffer immediately upon pop!
        if self._current is not None:
            self._current.samples[:] = -999.0
            self._current.start = -1
        self._items.pop(0)


def test_vad_extract_copies_before_pop():
    buf1 = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    buf2 = np.array([-0.5, 0.5, -0.25], dtype=np.float32)
    vad = _FakeSherpaVAD([_MutatingFakeFront(1600, buf1), _MutatingFakeFront(8000, buf2)])

    chunks = extract_vad_segments_safe(vad, sample_rate=16000)
    assert len(chunks) == 2
    assert chunks[0].start_sample == 1600
    assert np.allclose(chunks[0].samples, [0.1, 0.2, 0.3, 0.4])
    assert chunks[1].start_sample == 8000
    assert np.allclose(chunks[1].samples, [-0.5, 0.5, -0.25])


def test_parse_and_filter_bgm_and_breath_hallucinations():
    text, lang, tags = parse_sensevoice_output("<|zh|><|BGM|>嗯。")
    assert lang == "zh"
    assert "BGM" in tags
    assert is_non_speech_hallucination(text, tags, 0.5) is True

    for filler in ("The.", "Yeah.", "Oh.", "嗯。", "我。", "   ", "..."):
        assert is_non_speech_hallucination(filler, [], 0.6) is True

    assert is_non_speech_hallucination("Welcome to the dubbing studio.", ["en", "Speech"], 2.1) is False
    assert is_non_speech_hallucination("今天我们来测试视频配音。", ["zh", "Speech"], 2.4) is False


def test_majority_language_redecode_triggers_at_60_percent():
    dummy = VADChunk(0, np.zeros(16000, dtype=np.float32))
    items = [
        DecodedChunk(dummy, "第一句话", "zh", ["zh"]),
        DecodedChunk(dummy, "第二句话", "zh", ["zh"]),
        DecodedChunk(dummy, "第三句话", "zh", ["zh"]),
        DecodedChunk(dummy, "misheard korean", "ko", ["ko"]),
    ]
    calls = []

    def fake_redecode(chunk, forced_lang):
        calls.append(forced_lang)
        return "第四句话", forced_lang, [forced_lang]

    updated, dominant = apply_majority_language_redecode(items, fake_redecode, majority_threshold=0.60)
    assert dominant == "zh"
    assert calls == ["zh"]
    assert updated[3].text == "第四句话"
    assert updated[3].language == "zh"


def test_majority_language_redecode_skips_when_split_50_50():
    dummy = VADChunk(0, np.zeros(16000, dtype=np.float32))
    items = [
        DecodedChunk(dummy, "Hello there", "en", ["en"]),
        DecodedChunk(dummy, "你好世界", "zh", ["zh"]),
    ]
    calls = []
    updated, dominant = apply_majority_language_redecode(
        items, lambda c, fl: (calls.append(fl) or "x", fl, [fl]), majority_threshold=0.60
    )
    assert dominant is None
    assert calls == []
    assert len(updated) == 2


def test_whisper_word_timestamp_snapping():
    @dataclass
    class _W:
        start: float
        end: float

    s, e = snap_segment_to_words(0.0, 5.0, [_W(0.42, 0.90), _W(1.10, 2.35)])
    assert s == 0.42
    assert e == 2.35

    # Fallback when no words present
    s2, e2 = snap_segment_to_words(1.25, 3.75, None)
    assert s2 == 1.25 and e2 == 3.75
