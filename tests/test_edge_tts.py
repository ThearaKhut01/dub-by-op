# tests/test_edge_tts.py
"""Unit tests for StrictVoiceLock, SSML voice expansion & escaping, Khmer prosody lock, atempo bounds, batching, silence split, and fallback."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import numpy as np
import pytest

from app.core.models import DubSegment, StrictVoiceLock, VoiceCatalog
from app.engines.edge_tts_engine import (
    build_ssml,
    build_tts_batches,
    compute_atempo_speed,
    compute_tts_cache_key,
    escape_ssml_text,
    expand_ssml_voice_name,
    generate_sec_ms_gec,
    join_khmer_batch_lines,
    split_wav_on_silence,
    verify_success_rate,
)


def test_strict_voice_lock_immutable_and_prevents_swap():
    seg_f = DubSegment(id="seg_f", gender="female")
    lock = StrictVoiceLock.bind(seg_f)
    assert lock.gender == "female"
    assert lock.voice_id == VoiceCatalog.KM_FEMALE.value

    # Immutable frozen dataclass
    with pytest.raises(FrozenInstanceError):
        lock.gender = "male"  # type: ignore[misc]

    # Rejects gender/voice mismatch at construction
    with pytest.raises(ValueError):
        StrictVoiceLock(segment_id="x", gender="male", voice_id=VoiceCatalog.KM_FEMALE.value)

    # Rejects runtime voice swap
    with pytest.raises(RuntimeError):
        lock.assert_matches(VoiceCatalog.KM_MALE.value, "male")


def test_ssml_voice_expansion_escaping_and_khmer_prosody_enforcement():
    assert expand_ssml_voice_name("km-KH-SreymomNeural") == (
        "Microsoft Server Speech Text to Speech Voice (km-KH, SreymomNeural)"
    )
    assert escape_ssml_text("A & B <tag> \"quote\" 'single'") == (
        "A &amp; B &lt;tag&gt; &quot;quote&quot; &apos;single&apos;"
    )

    # CRITICAL FOR KHMER: Must ignore custom rate/pitch and force +0% / +0Hz / +0%
    ssml_km = build_ssml("សួស្តី & <test>", "km-KH-SreymomNeural", rate="+25%", pitch="+10Hz", volume="+15%")
    assert "xml:lang='en-US'" in ssml_km
    assert "Microsoft Server Speech Text to Speech Voice (km-KH, SreymomNeural)" in ssml_km
    assert "rate='+0%'" in ssml_km
    assert "pitch='+0Hz'" in ssml_km
    assert "volume='+0%'" in ssml_km
    assert "&amp; &lt;test&gt;" in ssml_km

    # Non-Khmer voices allow requested prosody
    ssml_en = build_ssml("Hello", "en-US-AndrewNeural", rate="+10%", pitch="+2Hz")
    assert "rate='+10%'" in ssml_en
    assert "pitch='+2Hz'" in ssml_en


def test_atempo_speed_fitting_bounds():
    # Base speed 1.08 when audio already fits
    assert compute_atempo_speed(1.5, 2.0, base_speed=1.08, max_speed=1.60) == 1.08
    # Fits proportionally when slightly longer
    assert compute_atempo_speed(2.6, 2.0, base_speed=1.08, max_speed=1.60) == 1.3
    # Capped at 1.60x max, never exceeds cap
    assert compute_atempo_speed(5.0, 2.0, base_speed=1.08, max_speed=1.60) == 1.6
    # Never < 1.0x even if caller passes low base_speed
    assert compute_atempo_speed(0.5, 5.0, base_speed=0.70, max_speed=1.60) >= 1.0


def test_khmer_batching_no_space_before_khan_and_splits():
    joined = join_khmer_batch_lines(["សួស្តី ", "សុខសប្បាយទេ។", "អរគុណ"])
    assert joined == "សួស្តី។ សុខសប្បាយទេ។ អរគុណ។"
    assert " ។" not in joined

    segs = [
        DubSegment(id="1", index=0, gender="male", translated_text="បន្ទាត់ទីមួយ"),
        DubSegment(id="2", index=1, gender="male", translated_text="បន្ទាត់ទីពីរ"),
        DubSegment(id="3", index=2, gender="female", translated_text="បន្ទាត់ស្រី"),
        DubSegment(id="4", index=3, gender="female", translated_text="ក" * 340),
        DubSegment(id="5", index=4, gender="female", translated_text="ខ" * 40),
    ]
    locks = {s.id: StrictVoiceLock.bind(s) for s in segs}
    batches = build_tts_batches(segs, locks, max_batch_lines=5, max_batch_chars=350)

    # Batch 1: segs 1+2 (male); Batch 2: seg 3 (female); Batch 3: seg 4 (female, >350 with 3); Batch 4: seg 5
    assert batches[0].gender == "male" and len(batches[0].segments) == 2
    assert all(b.gender == "female" for b in batches[1:])
    assert all(len(b.joined_text) <= 350 or len(b.segments) == 1 for b in batches)


def test_silence_splitter_and_success_gate_and_gec():
    sr = 44100
    t = np.arange(int(0.35 * sr), dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sil = np.zeros(int(0.55 * sr), dtype=np.float32)
    wav = np.concatenate([tone, sil, tone, sil, tone])

    clips = split_wav_on_silence(wav, sample_rate=sr, threshold_db=-42.0, min_silence_sec=0.40, pad_ms=25, min_peak_int16=100)
    assert len(clips) == 3

    assert verify_success_rate(20, 19)[0] is True
    assert verify_success_rate(20, 18)[0] is False

    gec1 = generate_sec_ms_gec(unix_time=1700000000.0)
    gec2 = generate_sec_ms_gec(unix_time=1700000000.0)
    assert len(gec1) == 64 and gec1 == gec2
    assert compute_tts_cache_key("km-KH-PisethNeural", "សួស្តី", 1.0) == compute_tts_cache_key(
        "km-KH-PisethNeural", "  សួស្តី  ", 1.0
    )


def test_batch_mismatch_deletes_batch_and_falls_back_with_same_lock(tmp_path):
    """Rule §3.5: On clip count mismatch, delete batch file and fall back 1-by-1 using the exact same StrictVoiceLock."""
    import asyncio
    import subprocess
    from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg
    from app.engines.edge_tts_engine import EdgeTTSEngine

    # Create a real short audible MP3 (1 continuous tone -> silence split produces 1 clip, mismatching 3 segments!)
    tone_mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
            "-c:a", "libmp3lame", str(tone_mp3),
        ],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    tone_bytes = tone_mp3.read_bytes()
    seen_locks = []

    class _FakeClient:
        async def synthesize_bytes(self, text: str, lock: StrictVoiceLock, retries: int = 3) -> bytes:
            seen_locks.append((text, lock.gender, lock.voice_id))
            return tone_bytes

    segs = [
        DubSegment(id="f1", index=0, start=0.0, end=1.0, gender="female", translated_text="បន្ទាត់ទីមួយ"),
        DubSegment(id="f2", index=1, start=1.2, end=2.2, gender="female", translated_text="បន្ទាត់ទីពីរ"),
        DubSegment(id="f3", index=2, start=2.4, end=3.4, gender="female", translated_text="បន្ទាត់ទីបី"),
    ]
    engine = EdgeTTSEngine(cache_dir=tmp_path / "cache", client=_FakeClient())
    run_dir, rate = asyncio.run(engine.synthesize_segments_async(segs, tmp_path / "dub"))

    assert rate == 1.0
    # Batch file must have been deleted on mismatch
    assert not list(run_dir.glob("_batch_*.mp3"))
    # Every fallback call kept the exact locked female voice (never swapped to male)
    assert len(seen_locks) == 4  # 1 batch attempt + 3 sequential 1-by-1 fallbacks
    assert all(g == "female" and v == VoiceCatalog.KM_FEMALE.value for _, g, v in seen_locks)
    assert all(s.tts_status == "ok" and s.audio_path.endswith("_female.mp3") for s in segs)


def test_tts_resume_keeps_completed_clips_and_finishes_remaining(tmp_path):
    """If Edge TTS fails partway (e.g. 75% done), keep completed clips and resume only remaining lines on re-click."""
    import asyncio
    import subprocess
    from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg
    from app.engines.edge_tts_engine import EdgeTTSEngine

    tone_mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
            "-c:a", "libmp3lame", str(tone_mp3),
        ],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    tone_bytes = tone_mp3.read_bytes()
    fail_seg4 = True
    synthesized_ids = []

    class _PartialFailClient:
        async def synthesize_bytes(self, text: str, lock: StrictVoiceLock, retries: int = 3) -> bytes:
            synthesized_ids.append(lock.segment_id)
            if fail_seg4 and lock.segment_id == "m4":
                raise RuntimeError("Simulated temporary network drop on line 4")
            return tone_bytes

    # Alternate genders so each line synthesizes cleanly 1-by-1
    segs = [
        DubSegment(id="m1", index=0, start=0.0, end=1.0, gender="male", translated_text="បន្ទាត់១"),
        DubSegment(id="f2", index=1, start=1.1, end=2.1, gender="female", translated_text="បន្ទាត់២"),
        DubSegment(id="m3", index=2, start=2.2, end=3.2, gender="male", translated_text="បន្ទាត់៣"),
        DubSegment(id="m4", index=3, start=3.3, end=4.3, gender="female", translated_text="បន្ទាត់៤"),
    ]
    engine = EdgeTTSEngine(cache_dir=tmp_path / "cache", client=_PartialFailClient())

    # Run 1: 3/4 succeed (75% < 95%) -> pauses with friendly error, keeps 3 completed clips!
    with pytest.raises(RuntimeError, match="paused at 3/4"):
        asyncio.run(engine.synthesize_segments_async(segs, tmp_path / "dub"))

    assert sum(1 for s in segs if s.tts_status == "ok") == 3
    assert segs[3].tts_status == "error"
    kept_paths = [s.audio_path for s in segs[:3]]

    # Run 2: network recovered -> clicking Dub again ONLY synthesizes m4 and keeps m1..m3 untouched!
    fail_seg4 = False
    synthesized_ids.clear()
    _, rate = asyncio.run(engine.synthesize_segments_async(segs, tmp_path / "dub"))

    assert rate == 1.0
    assert synthesized_ids == ["m4"]
    assert [s.audio_path for s in segs[:3]] == kept_paths
    assert all(s.tts_status == "ok" for s in segs)


def test_sqlite3_tts_clip_recovery_across_restart(tmp_path):
    """Completed TTS clips are persisted to SQLite3 tts_clips immediately and recovered even on fresh DubSegment objects."""
    import asyncio
    import subprocess
    from app.core.config import StoragePaths
    from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg
    from app.core.project_store import ProjectStore
    from app.engines.edge_tts_engine import EdgeTTSEngine

    paths = StoragePaths.resolve(tmp_path / "appdata")
    store = ProjectStore(paths)

    tone_mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
            "-c:a", "libmp3lame", str(tone_mp3),
        ],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    tone_bytes = tone_mp3.read_bytes()
    calls = []

    class _CountingClient:
        async def synthesize_bytes(self, text: str, lock: StrictVoiceLock, retries: int = 3) -> bytes:
            calls.append(lock.segment_id)
            return tone_bytes

    engine = EdgeTTSEngine(cache_dir=paths.cache_tts, client=_CountingClient(), project_store=store)
    segs_run1 = [DubSegment(id="s1", index=0, start=0.0, end=1.0, gender="male", translated_text="សួស្តីសាកល្បង")]
    asyncio.run(engine.synthesize_segments_async(segs_run1, tmp_path / "dub"))
    assert calls == ["s1"]

    # Simulate app restart with fresh pending DubSegment (no audio_path yet) -> recovered straight from SQLite3!
    calls.clear()
    segs_after_restart = [DubSegment(id="s1_new", index=0, start=0.0, end=1.0, gender="male", translated_text="សួស្តីសាកល្បង")]
    asyncio.run(engine.synthesize_segments_async(segs_after_restart, tmp_path / "dub"))
    assert calls == []
    assert segs_after_restart[0].tts_status == "ok"
    assert segs_after_restart[0].audio_path == segs_run1[0].audio_path
