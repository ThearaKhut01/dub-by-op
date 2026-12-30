# app/engines/edge_tts_engine.py
"""Direct WebSocket Edge TTS client with StrictVoiceLock, Khmer prosody safety, batching, silence splitting, atempo fitting, and SHA-256 caching."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import logging
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

import aiohttp
import numpy as np
import soundfile as sf

from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg, probe_media
from app.core.models import DubSegment, StrictVoiceLock, VoiceCatalog

logger = logging.getLogger("dub_by_op.edge_tts")

TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
CHROMIUM_FULL_VERSION = "143.0.3650.75"
SEC_MS_GEC_VERSION = f"2-{CHROMIUM_FULL_VERSION}"
WSS_BASE_URL = (
    "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1"
    f"?TrustedClientToken={TRUSTED_CLIENT_TOKEN}"
)
WIN_EPOCH_OFFSET = 11644473600

try:
    from edge_tts.communicate import SSL_CTX as _EDGE_SSL_CTX  # type: ignore
    from edge_tts.constants import (  # type: ignore
        SEC_MS_GEC_VERSION as _EDGE_GEC_VERSION,
        WSS_HEADERS as _EDGE_WSS_HEADERS,
        WSS_URL as _EDGE_WSS_URL,
    )
    from edge_tts.drm import DRM as _EDGE_DRM  # type: ignore

    SEC_MS_GEC_VERSION = _EDGE_GEC_VERSION
    WSS_BASE_URL = _EDGE_WSS_URL
except Exception:
    _EDGE_DRM = None
    _EDGE_WSS_HEADERS = None
    _EDGE_SSL_CTX = None

# Conservative, onset-preserving trim constants (never use aggressive -45dB start silenceremove!)
TTS_CACHE_VERSION = "v2_raw"
TRIM_ONSET_PEAK_DB = -55.0   # Sensitive peak threshold catches quiet Khmer aspiration (/kʰ/, /pʰ/, /tʰ/, /s/, /p/)
TRIM_OFFSET_PEAK_DB = -50.0  # Conservative tail threshold preserves final Khmer consonants / glottal stops
TRIM_LEAD_PAD_MS = 60        # >= 50ms leading audio preserved before first detected speech sample
TRIM_TRAIL_PAD_MS = 80       # Safe trailing audio margin after last detected speech sample
TRIM_FADE_IN_MS = 5          # Subtle 5ms fade-in strictly on the leading pad edge (zero click, never touches consonant)
TRIM_FADE_OUT_MS = 10        # Subtle 10ms fade-out strictly on the trailing pad edge

# Batch silence-split constants (preserves >= 50ms leading pad; never re-trimmed downstream)
SPLIT_THRESHOLD_DB = -48.0
SPLIT_MIN_SILENCE_SEC = 0.40
SPLIT_PAD_MS = 60
SPLIT_MIN_PEAK_INT16 = 100
MIN_SUCCESS_RATE = 0.95

KHMER_KHAN = "។"


def generate_sec_ms_gec(clock_skew_seconds: float = 0.0, unix_time: Optional[float] = None) -> str:
    """Compute Microsoft Edge DRM Sec-MS-GEC token (uses v2 CS64+SHA256 from edge_tts.drm when available)."""
    if unix_time is None and _EDGE_DRM is not None:
        return _EDGE_DRM.generate_sec_ms_gec()
    ticks = (time.time() if unix_time is None else unix_time) + clock_skew_seconds
    ticks += WIN_EPOCH_OFFSET
    ticks -= ticks % 300
    ticks_100ns = int(ticks * 1e7)
    raw = f"{ticks_100ns}{TRUSTED_CLIENT_TOKEN}".encode("ascii")
    return hashlib.sha256(raw).hexdigest().upper()


def expand_ssml_voice_name(voice_id: str) -> str:
    """Rule §3.5: Always expand short voice IDs to Microsoft's full SSML voice name."""
    v = (voice_id or "").strip()
    if v.startswith("Microsoft Server Speech Text to Speech Voice"):
        return v
    # e.g. km-KH-SreymomNeural -> locale=km-KH, short=SreymomNeural
    parts = v.split("-")
    if len(parts) >= 3:
        locale = f"{parts[0]}-{parts[1]}"
        short = "-".join(parts[2:])
        return f"Microsoft Server Speech Text to Speech Voice ({locale}, {short})"
    return f"Microsoft Server Speech Text to Speech Voice (en-US, {v})"


def escape_ssml_text(text: str) -> str:
    """Escape XML special characters and strip invalid control bytes for Edge SSML."""
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return xml_escape(cleaned, entities={"'": "&apos;", '"': "&quot;"})


def is_khmer_voice(voice_id: str) -> bool:
    v = (voice_id or "").lower()
    return "km-kh" in v


def build_ssml(
    text: str,
    voice_id: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    volume: str = "+0%",
) -> str:
    """Build Microsoft Edge TTS SSML payload.

    Rule §3.5 CRITICAL FOR KHMER: Always force default prosody (+0%, +0Hz, +0%) for km-KH-* voices
    because non-default SSML rate/pitch triggers 0-byte responses from Microsoft Edge for Khmer.
    Always use xml:lang="en-US" and full expanded Microsoft voice name.
    """
    full_voice = expand_ssml_voice_name(voice_id)
    escaped = escape_ssml_text(text)

    if is_khmer_voice(voice_id):
        eff_rate, eff_pitch, eff_vol = "+0%", "+0Hz", "+0%"
    else:
        eff_rate, eff_pitch, eff_vol = rate or "+0%", pitch or "+0Hz", volume or "+0%"

    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
        f"<voice name='{full_voice}'>"
        f"<prosody pitch='{eff_pitch}' rate='{eff_rate}' volume='{eff_vol}'>"
        f"{escaped}"
        "</prosody></voice></speak>"
    )


def compute_atempo_speed(
    raw_duration: float,
    slot_duration: float,
    base_speed: float = 1.08,
    max_speed: float = 1.60,
) -> float:
    """Rule §3.5: Local FFmpeg atempo fitting (1.05x–1.15x base, capped at 1.6x, NEVER < 1.0x, never cut words)."""
    base = max(1.05, min(1.15, float(base_speed)))
    cap = max(1.0, min(1.60, float(max_speed)))
    if raw_duration <= 0.0 or slot_duration <= 0.0:
        return max(1.0, base)
    needed = raw_duration / slot_duration
    target = max(base, needed)
    return round(max(1.0, min(cap, target)), 3)


def build_atempo_filter_chain(speed: float) -> str:
    """Build valid FFmpeg atempo filter expression (clamped >= 1.0, <= 1.6)."""
    s = max(1.0, min(1.60, float(speed)))
    return f"atempo={s:.3f}"


def compute_tts_cache_key(
    voice_id: str,
    text: str,
    speed: float = 1.0,
    cache_version: str = TTS_CACHE_VERSION,
) -> str:
    """Versioned SHA-256 cache key over pipeline version, voice_id, normalized text, and speed."""
    norm = re.sub(r"\s+", " ", (text or "").strip())
    raw = f"{cache_version}|{voice_id}|{norm}|{speed:.3f}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def trim_audio_preserve_onset(
    samples: np.ndarray,
    sample_rate: int = 44100,
    onset_peak_db: float = TRIM_ONSET_PEAK_DB,
    offset_peak_db: float = TRIM_OFFSET_PEAK_DB,
    lead_pad_ms: int = TRIM_LEAD_PAD_MS,
    trail_pad_ms: int = TRIM_TRAIL_PAD_MS,
    fade_in_ms: int = TRIM_FADE_IN_MS,
    fade_out_ms: int = TRIM_FADE_OUT_MS,
) -> np.ndarray:
    """Single-pass, onset-preserving boundary trim for Khmer & multilingual speech.

    Detects the earliest speech sample using a sensitive peak threshold (-55 dB default) and
    rewinds by at least `lead_pad_ms` (60 ms default) so voiceless/aspirated Khmer initial
    consonants (/kʰ/, /pʰ/, /tʰ/, /cʰ/, /s/, /p/) and breath attacks are never clipped.
    Also preserves `trail_pad_ms` (80 ms default) after the final audible sample.
    """
    if samples.ndim > 1:
        mono = np.mean(samples, axis=1)
    else:
        mono = samples

    if np.issubdtype(mono.dtype, np.integer):
        f32 = mono.astype(np.float32) / 32768.0
    else:
        f32 = mono.astype(np.float32, copy=True)

    if f32.size == 0 or sample_rate <= 0:
        return f32

    abs_s = np.abs(f32)
    onset_lin = 10.0 ** (onset_peak_db / 20.0)
    offset_lin = 10.0 ** (offset_peak_db / 20.0)

    onset_hits = np.nonzero(abs_s >= onset_lin)[0]
    if onset_hits.size == 0:
        return f32

    first_speech = int(onset_hits[0])
    offset_hits = np.nonzero(abs_s >= offset_lin)[0]
    last_speech = int(offset_hits[-1]) if offset_hits.size > 0 else int(onset_hits[-1])

    lead_samples = int(round((max(50, int(lead_pad_ms)) / 1000.0) * sample_rate))
    trail_samples = int(round((max(50, int(trail_pad_ms)) / 1000.0) * sample_rate))

    start_idx = max(0, first_speech - lead_samples)
    end_idx = min(len(f32), last_speech + 1 + trail_samples)
    if end_idx <= start_idx:
        return f32

    trimmed = f32[start_idx:end_idx].copy()

    # Apply tiny fade-in ONLY within the quiet pre-roll margin (never touches detected speech)
    available_lead = first_speech - start_idx
    fade_in_n = min(int(round((fade_in_ms / 1000.0) * sample_rate)), max(0, available_lead // 2), len(trimmed))
    if fade_in_n > 1:
        trimmed[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)

    available_trail = end_idx - (last_speech + 1)
    fade_out_n = min(int(round((fade_out_ms / 1000.0) * sample_rate)), max(0, available_trail // 2), len(trimmed))
    if fade_out_n > 1:
        trimmed[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)

    return trimmed


def join_khmer_batch_lines(lines: Sequence[str]) -> str:
    """Rule §3.5: Join 3–5 same-gender lines with '។ ' (NO space before ។)."""
    cleaned: List[str] = []
    for ln in lines:
        s = re.sub(r"\s+", " ", (ln or "").strip())
        # Remove trailing spaces or existing trailing khan/period so we never create " ។" or "។។"
        s = re.sub(r"[\s។\.]+$", "", s)
        if s:
            cleaned.append(s)
    if not cleaned:
        return ""
    return f"{KHMER_KHAN} ".join(cleaned) + KHMER_KHAN


@dataclass
class TTSBatch:
    gender: str
    voice_id: str
    segments: List[DubSegment]
    locks: List[StrictVoiceLock]
    joined_text: str


def build_tts_batches(
    segments: List[DubSegment],
    locks: Dict[str, StrictVoiceLock],
    max_batch_lines: int = 5,
    max_batch_chars: int = 350,
) -> List[TTSBatch]:
    """Rule §3.5: Batch up to 3–5 same-gender lines joined by '។ ', splitting on >350 chars or gender change."""
    batches: List[TTSBatch] = []
    cur_segs: List[DubSegment] = []
    cur_locks: List[StrictVoiceLock] = []
    cur_gender: Optional[str] = None
    cur_voice: Optional[str] = None

    def _flush() -> None:
        nonlocal cur_segs, cur_locks, cur_gender, cur_voice
        if cur_segs and cur_gender and cur_voice:
            joined = join_khmer_batch_lines([s.translated_text or s.source_text for s in cur_segs])
            batches.append(
                TTSBatch(
                    gender=cur_gender,
                    voice_id=cur_voice,
                    segments=list(cur_segs),
                    locks=list(cur_locks),
                    joined_text=joined,
                )
            )
        cur_segs = []
        cur_locks = []
        cur_gender = None
        cur_voice = None

    for seg in segments:
        text = (seg.translated_text or seg.source_text or "").strip()
        if not text:
            continue
        lock = locks[seg.id]
        if cur_segs:
            gender_changed = lock.gender != cur_gender or lock.voice_id != cur_voice
            prospective_text = join_khmer_batch_lines(
                [s.translated_text or s.source_text for s in cur_segs] + [text]
            )
            too_many = len(cur_segs) >= max_batch_lines
            too_long = len(prospective_text) > max_batch_chars
            if gender_changed or too_many or too_long:
                _flush()

        cur_segs.append(seg)
        cur_locks.append(lock)
        cur_gender = lock.gender
        cur_voice = lock.voice_id

    _flush()
    return batches


def split_wav_on_silence(
    samples: np.ndarray,
    sample_rate: int = 44100,
    threshold_db: float = SPLIT_THRESHOLD_DB,
    min_silence_sec: float = SPLIT_MIN_SILENCE_SEC,
    pad_ms: int = SPLIT_PAD_MS,
    min_peak_int16: int = SPLIT_MIN_PEAK_INT16,
) -> List[np.ndarray]:
    """Split 44.1 kHz WAV on silence (-48 dB default, >=0.40s, +60ms leading/trailing pad, peak>=100)."""
    if samples.ndim > 1:
        mono = np.mean(samples, axis=1)
    else:
        mono = samples

    # Convert to float32 in [-1, 1]
    if np.issubdtype(mono.dtype, np.integer):
        f32 = mono.astype(np.float32) / 32768.0
    else:
        f32 = mono.astype(np.float32, copy=False)

    if f32.size == 0:
        return []

    frame_len = max(1, int(0.010 * sample_rate))  # 10ms frames
    n_frames = len(f32) // frame_len
    if n_frames == 0:
        return []

    threshold_lin = 10.0 ** (threshold_db / 20.0)
    frames = f32[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    is_silent = rms < threshold_lin

    min_sil_frames = max(1, int(round(min_silence_sec / 0.010)))
    pad_samples = int(round((pad_ms / 1000.0) * sample_rate))

    # Locate contiguous silent runs >= min_sil_frames
    splits: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for i, s_flag in enumerate(is_silent):
        if s_flag and run_start is None:
            run_start = i
        elif not s_flag and run_start is not None:
            if (i - run_start) >= min_sil_frames:
                splits.append((run_start * frame_len, i * frame_len))
            run_start = None
    if run_start is not None and (n_frames - run_start) >= min_sil_frames:
        splits.append((run_start * frame_len, len(f32)))

    # Derive non-silent intervals between silent gaps
    intervals: List[Tuple[int, int]] = []
    cursor = 0
    for s_start, s_end in splits:
        if s_start > cursor:
            intervals.append((cursor, s_start))
        cursor = s_end
    if cursor < len(f32):
        intervals.append((cursor, len(f32)))

    clips: List[np.ndarray] = []
    for a, b in intervals:
        a_pad = max(0, a - pad_samples)
        b_pad = min(len(f32), b + pad_samples)
        chunk = f32[a_pad:b_pad]
        peak_int16 = float(np.max(np.abs(chunk))) * 32767.0 if chunk.size > 0 else 0.0
        if peak_int16 >= min_peak_int16 and chunk.size >= int(0.05 * sample_rate):
            clips.append(chunk)
    return clips


def verify_success_rate(total: int, succeeded: int, min_rate: float = MIN_SUCCESS_RATE) -> Tuple[bool, float]:
    """Rule §3.5: Verify >= 95% clip success before muxing."""
    if total <= 0:
        return False, 0.0
    rate = succeeded / float(total)
    return (rate >= min_rate), rate


class DirectEdgeTTSClient:
    """Direct asyncio + aiohttp WebSocket client for Microsoft Edge TTS with turn.end + audible verification."""

    def __init__(self, timeout_sec: float = 30.0) -> None:
        self.timeout_sec = timeout_sec
        self._clock_skew_sec = 0.0

    @staticmethod
    def _rfc1123_now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).strftime("%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)")

    async def synthesize_bytes(
        self,
        text: str,
        lock: StrictVoiceLock,
        retries: int = 3,
    ) -> bytes:
        """Synthesize MP3 bytes directly over Edge WebSocket, strictly obeying StrictVoiceLock."""
        ssml = build_ssml(text=text, voice_id=lock.voice_id)
        last_err: Optional[BaseException] = None

        for attempt in range(1, retries + 1):
            try:
                audio = await self._ws_request(ssml)
                if len(audio) <= 100:
                    raise RuntimeError(f"Edge TTS returned insufficient audio ({len(audio)} bytes)")
                return audio
            except aiohttp.ClientResponseError as exc:
                last_err = exc
                if exc.status == 403 and _EDGE_DRM is not None:
                    try:
                        _EDGE_DRM.handle_client_response_error(exc)
                        logger.info(
                            "Adjusted Edge TTS clock skew by %.1fs after HTTP 403; retrying...",
                            _EDGE_DRM.clock_skew_seconds,
                        )
                        continue
                    except Exception as skew_exc:
                        logger.warning("Could not adjust clock skew on 403: %s", skew_exc)
                logger.warning(
                    "Edge TTS attempt %d/%d failed for %s (%s): %s",
                    attempt,
                    retries,
                    lock.segment_id,
                    lock.voice_id,
                    exc,
                )
                if attempt < retries:
                    await asyncio.sleep(0.6 * attempt)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Edge TTS attempt %d/%d failed for %s (%s): %s",
                    attempt,
                    retries,
                    lock.segment_id,
                    lock.voice_id,
                    exc,
                )
                if attempt < retries:
                    await asyncio.sleep(0.6 * attempt)

        # Final fallback via official edge_tts.Communicate preserving StrictVoiceLock & Khmer +0% prosody
        try:
            import edge_tts  # type: ignore

            comm = edge_tts.Communicate(
                text=text,
                voice=lock.voice_id,
                rate="+0%",
                pitch="+0Hz",
                volume="+0%",
            )
            fallback_audio = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    fallback_audio.extend(chunk["data"])
            if len(fallback_audio) > 100:
                logger.info(
                    "Recovered %s (%s) via edge_tts.Communicate fallback (%d bytes).",
                    lock.segment_id,
                    lock.voice_id,
                    len(fallback_audio),
                )
                return bytes(fallback_audio)
        except Exception as fb_exc:
            last_err = fb_exc

        raise RuntimeError(f"Edge TTS failed after {retries} retries for locked voice {lock.voice_id}: {last_err}")

    async def _ws_request(self, ssml: str) -> bytes:
        req_id = uuid.uuid4().hex
        gec = generate_sec_ms_gec(self._clock_skew_sec)
        url = f"{WSS_BASE_URL}&ConnectionId={req_id}&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
        if _EDGE_WSS_HEADERS is not None and _EDGE_DRM is not None:
            headers = _EDGE_DRM.headers_with_muid(_EDGE_WSS_HEADERS)
        else:
            major = CHROMIUM_FULL_VERSION.split(".", 1)[0]
            headers = {
                "Pragma": "no-cache",
                "Cache-Control": "no-cache",
                "Origin": "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold",
                "Sec-WebSocket-Version": "13",
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    f"(KHTML, like Gecko) Chrome/{major}.0.0.0 Safari/537.36 Edg/{major}.0.0.0"
                ),
            }

        saw_turn_end = False
        audio_chunks: List[bytes] = []
        timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
        ws_kwargs: Dict[str, object] = {"compress": 15, "headers": headers}
        if _EDGE_SSL_CTX is not None:
            ws_kwargs["ssl"] = _EDGE_SSL_CTX

        async with aiohttp.ClientSession(trust_env=True, timeout=timeout) as session:
            async with session.ws_connect(url, **ws_kwargs) as ws:
                ts = self._rfc1123_now()
                config_msg = (
                    f"X-Timestamp:{ts}\r\n"
                    "Content-Type:application/json; charset=utf-8\r\n"
                    "Path:speech.config\r\n\r\n"
                    '{"context":{"synthesis":{"audio":{"metadataoptions":'
                    '{"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"false"},'
                    '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
                )
                await ws.send_str(config_msg)

                ssml_msg = (
                    f"X-RequestId:{req_id}\r\n"
                    "Content-Type:application/ssml+xml\r\n"
                    f"X-Timestamp:{ts}Z\r\n"
                    "Path:ssml\r\n\r\n"
                    f"{ssml}"
                )
                await ws.send_str(ssml_msg)

                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        if "Path:turn.end" in msg.data:
                            saw_turn_end = True
                            break
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        raw = msg.data
                        if len(raw) < 2:
                            continue
                        header_len = int.from_bytes(raw[:2], "big")
                        if len(raw) > 2 + header_len:
                            header_bytes = raw[2 : 2 + header_len]
                            if b"Path:audio" in header_bytes:
                                audio_chunks.append(raw[2 + header_len :])
                    elif msg.type in (aiohttp.WSMsgType.ERROR, aiohttp.WSMsgType.CLOSED):
                        break

        if not saw_turn_end:
            raise RuntimeError("WebSocket closed before Path:turn.end (incomplete synthesis / silent close 1006)")

        audio_bytes = b"".join(audio_chunks)
        if len(audio_bytes) <= 100:
            raise RuntimeError(f"Empty audio payload ({len(audio_bytes)} bytes) after turn.end")
        return audio_bytes


class EdgeTTSEngine:
    """High-level dubbing TTS orchestrator: StrictVoiceLock, batching + silence split, local atempo, and SHA-256 caching."""

    def __init__(
        self,
        cache_dir: Path,
        base_speed: float = 1.08,
        max_speed: float = 1.60,
        custom_ffmpeg: str = "",
        client: Optional[DirectEdgeTTSClient] = None,
        project_store=None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_speed = base_speed
        self.max_speed = max_speed
        self.custom_ffmpeg = custom_ffmpeg
        self.client = client or DirectEdgeTTSClient()
        self.project_store = project_store

    def _ffmpeg(self) -> str:
        return find_ffmpeg(self.custom_ffmpeg)

    def _check_audible(self, audio_path: Path) -> Tuple[bool, float]:
        """Decode clip to check audible peak and duration in one ffmpeg pass (no temp files)."""
        cmd = [
            self._ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
        except Exception:
            return False, 0.0
        if proc.returncode != 0 or len(proc.stdout) < 64:
            return False, 0.0
        samples = np.frombuffer(proc.stdout, dtype=np.int16)
        if samples.size == 0:
            return False, 0.0
        peak = int(np.max(np.abs(samples)))
        duration = float(samples.size) / 16000.0
        return (duration > 0.02 and peak >= SPLIT_MIN_PEAK_INT16), duration

    def _trim_and_fit_to_mp3(
        self,
        src_audio: Path,
        out_mp3: Path,
        slot_duration: float,
        already_trimmed: bool = False,
    ) -> float:
        """Decode source audio to float PCM in one ffmpeg pipe, apply a single conservative
        onset-preserving trim (unless already cleanly padded by batch splitting), apply local
        FFmpeg atempo once, and encode MP3 directly from stdin (no temp WAV round-trips)."""
        ffmpeg = self._ffmpeg()
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        sr = 44100
        decode_cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(src_audio),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        dec = subprocess.run(decode_cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
        if dec.returncode != 0 or len(dec.stdout) < 4:
            err = dec.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg decode failed for {src_audio.name}: {err[:200]}")
        samples = np.frombuffer(dec.stdout, dtype="<f4").astype(np.float32, copy=False)

        if not already_trimmed:
            samples = trim_audio_preserve_onset(
                samples,
                sample_rate=sr,
                onset_peak_db=TRIM_ONSET_PEAK_DB,
                offset_peak_db=TRIM_OFFSET_PEAK_DB,
                lead_pad_ms=TRIM_LEAD_PAD_MS,
                trail_pad_ms=TRIM_TRAIL_PAD_MS,
            )

        peak_int16 = float(np.max(np.abs(samples))) * 32767.0 if samples.size > 0 else 0.0
        raw_dur = float(samples.size) / float(sr)
        if peak_int16 < SPLIT_MIN_PEAK_INT16 or raw_dur <= 0.02:
            raise RuntimeError("Trimmed TTS clip is silent or empty.")

        speed = compute_atempo_speed(raw_dur, slot_duration, self.base_speed, self.max_speed)
        af = build_atempo_filter_chain(speed)
        encode_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            af,
            "-ar",
            str(sr),
            "-ac",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(out_mp3),
        ]
        enc = subprocess.run(
            encode_cmd,
            input=np.ascontiguousarray(samples, dtype="<f4").tobytes(),
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
        )
        if enc.returncode != 0:
            err = enc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg encode failed for {out_mp3.name}: {err[:200]}")

        final_info = probe_media(str(out_mp3), custom_ffmpeg=self.custom_ffmpeg)
        return float(final_info.duration)

    async def _synthesize_single_locked(
        self,
        seg: DubSegment,
        lock: StrictVoiceLock,
        out_mp3: Path,
    ) -> Tuple[Path, float]:
        """Synthesize 1 segment using its immutable StrictVoiceLock, preserving the exact unmodified
        Edge-TTS MP3 bytes in the versioned SHA-256 cache before single-pass trim + atempo fitting."""
        text = (seg.translated_text or seg.source_text or "").strip()
        if not text:
            raise ValueError(f"Segment {seg.id} has empty text.")

        lock.assert_matches(lock.voice_id, lock.gender)

        # Versioned cache key storing the ORIGINAL, UNMODIFIED Edge-TTS MP3 bytes
        raw_cache_key = compute_tts_cache_key(lock.voice_id, text, speed=1.0)
        cached_raw_mp3 = self.cache_dir / f"{raw_cache_key}.mp3"
        ok_stamp = cached_raw_mp3.with_name(cached_raw_mp3.name + ".ok")

        if cached_raw_mp3.exists() and cached_raw_mp3.stat().st_size > 100:
            # A validated raw clip keeps its .ok stamp so reruns skip the decode probe entirely.
            if not ok_stamp.exists():
                audible, _ = await asyncio.to_thread(self._check_audible, cached_raw_mp3)
                if not audible:
                    cached_raw_mp3.unlink(missing_ok=True)
                    ok_stamp.unlink(missing_ok=True)
                else:
                    try:
                        ok_stamp.write_text("ok", encoding="utf-8")
                    except OSError:
                        pass
        elif cached_raw_mp3.exists():
            cached_raw_mp3.unlink(missing_ok=True)
            ok_stamp.unlink(missing_ok=True)

        if not cached_raw_mp3.exists():
            audio_bytes = await self.client.synthesize_bytes(text, lock)
            tmp_dl = self.cache_dir / f"{raw_cache_key}.{uuid.uuid4().hex[:6]}.raw.mp3"
            tmp_dl.parent.mkdir(parents=True, exist_ok=True)
            tmp_dl.write_bytes(audio_bytes)
            audible, _ = await asyncio.to_thread(self._check_audible, tmp_dl)
            if not audible:
                tmp_dl.unlink(missing_ok=True)
                raise RuntimeError("Downloaded Edge TTS MP3 failed audible content check.")
            # Preserve exact unmodified Edge-TTS MP3 bytes atomically into cache (never trimmed/re-encoded!)
            tmp_dl.replace(cached_raw_mp3)
            try:
                ok_stamp.write_text("ok", encoding="utf-8")
            except OSError:
                pass

        # Processed-clip cache (trim + atempo already applied) skips ffmpeg entirely on reruns
        # when the slot duration and speed settings are unchanged.
        proc_key = hashlib.sha256(
            f"fit_v1|{raw_cache_key}|{float(seg.duration):.3f}|"
            f"{float(self.base_speed):.3f}|{float(self.max_speed):.3f}".encode("utf-8")
        ).hexdigest()
        fitted_dir = self.cache_dir / "fitted"
        fitted_mp3 = fitted_dir / f"{proc_key}.mp3"
        fitted_dur_path = fitted_dir / f"{proc_key}.dur"
        if fitted_mp3.exists() and fitted_mp3.stat().st_size > 100 and fitted_dur_path.exists():
            try:
                cached_dur = float(fitted_dur_path.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                cached_dur = -1.0
            if cached_dur > 0.0:
                out_mp3.parent.mkdir(parents=True, exist_ok=True)
                tmp_fit = out_mp3.with_name(f"{out_mp3.name}.{uuid.uuid4().hex[:6]}.tmp")
                shutil.copyfile(fitted_mp3, tmp_fit)
                tmp_fit.replace(out_mp3)
                return out_mp3, cached_dur

        # Trim + atempo + MP3 encode run off the asyncio event loop so concurrent WARP slots
        # keep fetching while this clip is being post-processed.
        final_dur = await asyncio.to_thread(
            self._trim_and_fit_to_mp3, cached_raw_mp3, out_mp3, seg.duration, False
        )
        try:
            fitted_dir.mkdir(parents=True, exist_ok=True)
            tmp_cache = fitted_dir / f"{proc_key}.{uuid.uuid4().hex[:6]}.tmp.mp3"
            shutil.copyfile(out_mp3, tmp_cache)
            tmp_cache.replace(fitted_mp3)
            fitted_dur_path.write_text(f"{float(final_dur):.4f}", encoding="utf-8")
        except OSError:
            pass
        return out_mp3, final_dur

    async def _synthesize_batch_with_fallback(
        self,
        batch: TTSBatch,
        run_dir: Path,
    ) -> List[Tuple[DubSegment, Optional[Path], float, str]]:
        """Synthesize a same-gender batch joined by '។ ', convert to 44.1kHz WAV and silence-split;
        on clip count mismatch, delete the batch file and fall back 1-by-1 using identical StrictVoiceLocks."""
        results: List[Tuple[DubSegment, Optional[Path], float, str]] = []

        # Single-item batch goes straight to single locked synthesis (also benefits from SHA-256 cache)
        if len(batch.segments) == 1:
            seg = batch.segments[0]
            lock = batch.locks[0]
            out_path = run_dir / f"seg_{seg.index + 1:04d}_{lock.gender}.mp3"
            try:
                path, dur = await self._synthesize_single_locked(seg, lock, out_path)
                results.append((seg, path, dur, ""))
            except Exception as exc:
                results.append((seg, None, 0.0, str(exc)))
            return results

        batch_mp3 = run_dir / f"_batch_{batch.segments[0].index + 1:04d}_{batch.gender}.mp3"
        batch_wav = batch_mp3.with_suffix(".wav")
        try:
            batch_lock = batch.locks[0]
            audio_bytes = await self.client.synthesize_bytes(batch.joined_text, batch_lock)
            batch_mp3.write_bytes(audio_bytes)

            # Convert batch MP3 -> 44.1 kHz mono WAV for accurate silence splitting
            subprocess.run(
                [
                    self._ffmpeg(),
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(batch_mp3),
                    "-ar",
                    "44100",
                    "-ac",
                    "1",
                    str(batch_wav),
                ],
                check=True,
                creationflags=CREATE_NO_WINDOW,
            )
            samples, sr = sf.read(str(batch_wav), dtype="float32")
            clips = split_wav_on_silence(
                samples,
                sample_rate=sr,
                threshold_db=SPLIT_THRESHOLD_DB,
                min_silence_sec=SPLIT_MIN_SILENCE_SEC,
                pad_ms=SPLIT_PAD_MS,
                min_peak_int16=SPLIT_MIN_PEAK_INT16,
            )

            if len(clips) != len(batch.segments):
                logger.info(
                    "Batch silence-split count mismatch (got %d clips for %d lines); deleting batch and falling back 1-by-1.",
                    len(clips),
                    len(batch.segments),
                )
                batch_mp3.unlink(missing_ok=True)
                batch_wav.unlink(missing_ok=True)
                return await self._fallback_sequential(batch, run_dir)

            # Match! Speed-fit once WITHOUT stripping the splitter's >=50ms leading/trailing padding,
            # and never pollute the raw speed=1.0 cache with speed-adjusted split clips.
            for seg, lock, clip_arr in zip(batch.segments, batch.locks, clips):
                lock.assert_matches(batch.voice_id, batch.gender)
                out_path = run_dir / f"seg_{seg.index + 1:04d}_{lock.gender}.mp3"
                seg_wav = out_path.with_suffix(".split.wav")
                sf.write(str(seg_wav), clip_arr, sr, subtype="PCM_16")
                try:
                    dur = await asyncio.to_thread(
                        self._trim_and_fit_to_mp3, seg_wav, out_path, seg.duration, True
                    )
                    results.append((seg, out_path, dur, ""))
                finally:
                    seg_wav.unlink(missing_ok=True)

            batch_mp3.unlink(missing_ok=True)
            batch_wav.unlink(missing_ok=True)
            return results
        except Exception as exc:
            logger.warning("Batch synthesis failed (%s); deleting batch and falling back 1-by-1.", exc)
            batch_mp3.unlink(missing_ok=True)
            batch_wav.unlink(missing_ok=True)
            return await self._fallback_sequential(batch, run_dir)

    async def _fallback_sequential(
        self,
        batch: TTSBatch,
        run_dir: Path,
    ) -> List[Tuple[DubSegment, Optional[Path], float, str]]:
        """Sequential 1-by-1 fallback using the exact same immutable StrictVoiceLock."""
        results: List[Tuple[DubSegment, Optional[Path], float, str]] = []
        for seg, lock in zip(batch.segments, batch.locks):
            out_path = run_dir / f"seg_{seg.index + 1:04d}_{lock.gender}.mp3"
            try:
                path, dur = await self._synthesize_single_locked(seg, lock, out_path)
                results.append((seg, path, dur, ""))
            except Exception as exc:
                results.append((seg, None, 0.0, str(exc)))
        return results

    @staticmethod
    def is_segment_tts_ready(seg: DubSegment, lock: StrictVoiceLock) -> bool:
        """Return True if segment already has a valid synthesized clip matching its locked voice & current text."""
        if seg.tts_status != "ok" or not seg.audio_path:
            return False
        text = (seg.translated_text or seg.source_text or "").strip()
        if not text:
            return False
        p = Path(seg.audio_path)
        if not p.exists() or p.stat().st_size <= 100:
            return False
        expected_hash = compute_tts_cache_key(lock.voice_id, text, speed=1.0)
        if seg.tts_hash and seg.tts_hash != expected_hash:
            return False
        return seg.voice_id == lock.voice_id

    async def synthesize_segments_async(
        self,
        segments: List[DubSegment],
        project_dub_root: Path,
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        target_language: str = "km",
        progress_cb: Optional[Callable[[int, str], None]] = None,
        resume_completed: bool = True,
        on_checkpoint: Optional[Callable[[], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Path, float]:
        """Bind immutable StrictVoiceLocks to every segment and synthesize into isolated dub/run_<id>/.

        When resume_completed=True, any segment already completed (on segment or indexed in SQLite3 tts_clips)
        is preserved and skipped so clicking Dub again finishes only the remaining unfinished lines.
        """
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        run_dir = Path(project_dub_root) / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Rule §3.5: Bind immutable StrictVoiceLock to EVERY segment BEFORE synthesis begins
        locks: Dict[str, StrictVoiceLock] = {}
        non_empty_segs: List[DubSegment] = []
        already_done: List[DubSegment] = []
        pending_segs: List[DubSegment] = []

        for idx, seg in enumerate(segments):
            seg.index = idx
            lock = StrictVoiceLock.bind(
                seg,
                male_voice=male_voice,
                female_voice=female_voice,
                language=target_language,
            )
            locks[seg.id] = lock
            text = (seg.translated_text or seg.source_text or "").strip()
            if not text:
                seg.voice_id = lock.voice_id
                continue
            non_empty_segs.append(seg)
            expected_hash = compute_tts_cache_key(lock.voice_id, text, speed=1.0)
            if resume_completed and self.is_segment_tts_ready(seg, lock):
                seg.voice_id = lock.voice_id
                seg.tts_hash = expected_hash
                already_done.append(seg)
            elif resume_completed and self.project_store is not None:
                # Recover completed clip from SQLite3 tts_clips even after a crash or app restart!
                hit = self.project_store.lookup_tts_clip(expected_hash)
                if hit is not None and hit.get("voice_id") == lock.voice_id:
                    seg.voice_id = lock.voice_id
                    seg.audio_path = str(hit["audio_path"])
                    seg.audio_duration = float(hit["duration"])
                    seg.tts_status = "ok"
                    seg.tts_hash = expected_hash
                    seg.error_message = ""
                    already_done.append(seg)
                else:
                    seg.voice_id = lock.voice_id
                    pending_segs.append(seg)
            else:
                seg.voice_id = lock.voice_id
                pending_segs.append(seg)

        total_segs = len(non_empty_segs)
        done_segs = len(already_done)
        succeeded = len(already_done)

        if already_done and progress_cb:
            pct = int(done_segs / max(1, total_segs) * 100)
            progress_cb(
                pct,
                f"Resuming TTS: kept {len(already_done)}/{total_segs} completed clip(s) from SQLite/cache, synthesizing {len(pending_segs)} remaining...",
            )

        batches = build_tts_batches(pending_segs, locks, max_batch_lines=5, max_batch_chars=350)

        for batch in batches:
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")
            batch_res = await self._synthesize_batch_with_fallback(batch, run_dir)
            for seg, path, dur, err in batch_res:
                done_segs += 1
                text = (seg.translated_text or seg.source_text or "").strip()
                lock = locks[seg.id]
                if path is not None and not err:
                    t_hash = compute_tts_cache_key(lock.voice_id, text, speed=1.0)
                    seg.audio_path = str(path)
                    seg.audio_duration = dur
                    seg.tts_status = "ok"
                    seg.tts_hash = t_hash
                    seg.error_message = ""
                    succeeded += 1
                    if self.project_store is not None:
                        try:
                            self.project_store.save_tts_clip(
                                tts_hash=t_hash,
                                voice_id=lock.voice_id,
                                gender=lock.gender,
                                text=text,
                                audio_path=str(path),
                                duration=dur,
                            )
                        except Exception as db_exc:
                            logger.debug("SQLite tts_clips checkpoint skipped: %s", db_exc)
                else:
                    seg.tts_status = "error"
                    seg.error_message = err
                if progress_cb:
                    pct = int(done_segs / max(1, total_segs) * 100)
                    progress_cb(pct, f"TTS {done_segs}/{total_segs} ({seg.gender} / {seg.voice_id})")
            if on_checkpoint is not None:
                try:
                    on_checkpoint()
                except Exception:
                    pass

        ok_gate, rate = verify_success_rate(total_segs, succeeded, MIN_SUCCESS_RATE)
        if not ok_gate:
            remaining = max(0, total_segs - succeeded)
            raise RuntimeError(
                f"Edge TTS paused at {succeeded}/{total_segs} ({rate * 100:.1f}%). "
                f"All {succeeded} completed clip(s) were saved to SQLite — click '4. Generate Edge TTS' again to finish the remaining {remaining} line(s)."
            )
        return run_dir, rate

    def synthesize_segments(
        self,
        segments: List[DubSegment],
        project_dub_root: Path,
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        target_language: str = "km",
        progress_cb: Optional[Callable[[int, str], None]] = None,
        resume_completed: bool = True,
        on_checkpoint: Optional[Callable[[], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Path, float]:
        return asyncio.run(
            self.synthesize_segments_async(
                segments=segments,
                project_dub_root=project_dub_root,
                male_voice=male_voice,
                female_voice=female_voice,
                target_language=target_language,
                progress_cb=progress_cb,
                resume_completed=resume_completed,
                on_checkpoint=on_checkpoint,
                cancel_cb=cancel_cb,
            )
        )

    def synthesize_single_segment(
        self,
        segment: DubSegment,
        project_dub_root: Path,
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        target_language: str = "km",
    ) -> Path:
        run_dir = Path(project_dub_root) / "single_edits"
        run_dir.mkdir(parents=True, exist_ok=True)
        lock = StrictVoiceLock.bind(
            segment,
            male_voice=male_voice,
            female_voice=female_voice,
            language=target_language,
        )
        segment.voice_id = lock.voice_id
        out_path = run_dir / f"seg_{segment.index + 1:04d}_{lock.gender}_{uuid.uuid4().hex[:4]}.mp3"
        path, dur = asyncio.run(self._synthesize_single_locked(segment, lock, out_path))
        text = (segment.translated_text or segment.source_text or "").strip()
        t_hash = compute_tts_cache_key(lock.voice_id, text, speed=1.0)
        segment.audio_path = str(path)
        segment.audio_duration = dur
        segment.tts_status = "ok"
        segment.tts_hash = t_hash
        segment.error_message = ""
        if self.project_store is not None:
            try:
                self.project_store.save_tts_clip(t_hash, lock.voice_id, lock.gender, text, str(path), dur)
            except Exception:
                pass
        return path
