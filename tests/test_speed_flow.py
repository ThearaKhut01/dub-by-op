# tests/test_speed_flow.py
"""Unit tests for the fast-dub flow: pipe-based TTS post-processing, processed-clip cache, cancel gates."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.core.models import DubSegment, StrictVoiceLock
from app.engines.edge_tts_engine import EdgeTTSEngine, find_ffmpeg
from app.engines.edge_warp_tts_engine import EdgeWarpConfig, EdgeWarpTTSEngine
from app.engines import edge_warp_tts_engine as warp


def _ffmpeg_ready() -> bool:
    try:
        return bool(find_ffmpeg(""))
    except Exception:
        return False


class _FakeEdgeClient:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.calls = 0

    async def synthesize_bytes(self, text: str, lock: StrictVoiceLock) -> bytes:
        self.calls += 1
        return self.payload


class _FakeConnector:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


@pytest.mark.skipif(not _ffmpeg_ready(), reason="ffmpeg not available")
def test_trim_and_fit_mp3_pipe_path_produces_valid_mp3(tmp_path):
    engine = EdgeTTSEngine(cache_dir=tmp_path / "cache")
    sr = 44100
    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    silent = np.zeros(int(0.5 * sr), dtype=np.float32)
    wav_path = tmp_path / "tone.wav"
    sf.write(str(wav_path), np.concatenate([silent, tone, silent]), sr, subtype="PCM_16")

    out_mp3 = tmp_path / "out.mp3"
    dur = engine._trim_and_fit_to_mp3(wav_path, out_mp3, slot_duration=2.0)
    assert out_mp3.is_file()
    data = out_mp3.read_bytes()
    assert data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    assert 0.9 < dur < 1.6

    audible, check_dur = engine._check_audible(out_mp3)
    assert audible is True
    assert 0.9 < check_dur < 1.6


@pytest.mark.skipif(not _ffmpeg_ready(), reason="ffmpeg not available")
def test_single_locked_uses_ok_stamp_and_processed_clip_cache(tmp_path, monkeypatch):
    engine = EdgeTTSEngine(cache_dir=tmp_path / "cache")

    # Build a real MP3 once to serve as the fake Edge TTS response.
    sr = 44100
    t = np.arange(int(1.0 * sr), dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    wav_path = tmp_path / "seed.wav"
    sf.write(str(wav_path), tone, sr, subtype="PCM_16")
    seed_mp3 = tmp_path / "seed.mp3"
    engine._trim_and_fit_to_mp3(wav_path, seed_mp3, slot_duration=1.0, already_trimmed=True)
    payload = seed_mp3.read_bytes()

    client = _FakeEdgeClient(payload)
    eng = EdgeTTSEngine(cache_dir=tmp_path / "cache2", client=client)
    calls = {"audible": 0, "fit": 0}
    orig_audible = eng._check_audible
    orig_fit = eng._trim_and_fit_to_mp3

    def counted_audible(path):
        calls["audible"] += 1
        return orig_audible(path)

    def counted_fit(*args, **kwargs):
        calls["fit"] += 1
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(eng, "_check_audible", counted_audible)
    monkeypatch.setattr(eng, "_trim_and_fit_to_mp3", counted_fit)

    seg = DubSegment(
        id="s1",
        index=0,
        start=0.0,
        end=2.0,
        translated_text="សួស្តី",
        language="km",
        gender="male",
        voice_id="km-KH-PisethNeural",
    )
    lock = StrictVoiceLock.bind(seg)

    out1 = tmp_path / "run1" / "seg_0001_male.mp3"
    asyncio.run(eng._synthesize_single_locked(seg, lock, out1))
    assert out1.is_file()
    assert client.calls == 1
    assert calls == {"audible": 1, "fit": 1}
    raw_mp3s = list((tmp_path / "cache2").glob("*.mp3"))
    assert raw_mp3s and any(p.with_name(p.name + ".ok").exists() for p in raw_mp3s)
    assert list((tmp_path / "cache2" / "fitted").glob("*.mp3"))

    # Rerun with identical slot duration: raw .ok stamp skips audible probe, processed cache skips ffmpeg.
    out2 = tmp_path / "run2" / "seg_0001_male.mp3"
    asyncio.run(eng._synthesize_single_locked(seg, lock, out2))
    assert out2.is_file() and out2.read_bytes() == out1.read_bytes()
    assert client.calls == 1
    assert calls == {"audible": 1, "fit": 1}

    # Slot duration changed: still no network or audible probe, but re-fit runs once.
    seg.end = 3.0
    out3 = tmp_path / "run3" / "seg_0001_male.mp3"
    asyncio.run(eng._synthesize_single_locked(seg, lock, out3))
    assert out3.is_file()
    assert client.calls == 1
    assert calls == {"audible": 1, "fit": 2}


def test_warp_parallel_cancel_raises_and_closes_connector(tmp_path, monkeypatch):
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    connector = _FakeConnector()
    monkeypatch.setattr(warp, "make_connector", lambda *a, **k: connector)
    engine = EdgeWarpTTSEngine(
        cache_dir=tmp_path / "cache",
        config=EdgeWarpConfig(
            proxy="socks5://127.0.0.1:40000",
            concurrency=2,
            use_cache=False,
            cache_dir=tmp_path / "chunks",
        ),
    )

    async def _fake_single_locked(seg, lock, out_path):
        raise AssertionError("should not be called when cancelled")

    monkeypatch.setattr(engine, "_synthesize_single_locked", _fake_single_locked)
    segs = [
        DubSegment(id=f"s{i}", index=i, gender="male", translated_text=f"Line {i}", language="km")
        for i in range(3)
    ]
    with pytest.raises(InterruptedError):
        asyncio.run(
            engine.synthesize_segments_async(
                segs,
                tmp_path / "dub",
                resume_completed=False,
                cancel_cb=lambda: True,
            )
        )
    assert connector.closed is True
