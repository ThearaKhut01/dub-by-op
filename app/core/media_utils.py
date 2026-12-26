# app/core/media_utils.py
"""FFmpeg/FFprobe discovery, probing, PyAV 16kHz mono float32 audio decode with FFmpeg pipe fallback, and HW encoder probing."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("dub_by_op.media_utils")

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class MediaInfo:
    path: str
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    duration: float = 0.0
    has_video: bool = True
    has_audio: bool = True
    audio_sample_rate: int = 44100
    audio_channels: int = 2
    codec_video: str = ""
    codec_audio: str = ""


def _candidate_bin_dirs(custom_path: str = "") -> List[Path]:
    dirs: List[Path] = []
    if custom_path:
        cp = Path(custom_path)
        dirs.append(cp.parent if cp.is_file() else cp)

    # PyInstaller frozen bundle or local repo bin/
    if getattr(sys, "frozen", False):
        meipass = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        dirs.extend([meipass / "ffmpeg", meipass / "bin", Path(sys.executable).parent / "ffmpeg"])
    else:
        repo_root = Path(__file__).resolve().parents[2]
        dirs.extend([repo_root / "bin", repo_root / "ffmpeg", repo_root / "tools" / "ffmpeg"])

    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        dirs.append(Path(local_app) / "Dub by OP" / "bin")
    return dirs


def find_ffmpeg(custom_path: str = "") -> str:
    """Locate ffmpeg executable across custom path, bundled folder, and system PATH."""
    if custom_path and Path(custom_path).is_file():
        return str(Path(custom_path))
    for d in _candidate_bin_dirs(custom_path):
        for name in ("ffmpeg.exe", "ffmpeg"):
            cand = d / name
            if cand.is_file():
                return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg executable not found. Install FFmpeg or bundle it under bin/ffmpeg.exe.")


def find_ffprobe(custom_path: str = "") -> str:
    """Locate ffprobe executable alongside ffmpeg or on system PATH."""
    for d in _candidate_bin_dirs(custom_path):
        for name in ("ffprobe.exe", "ffprobe"):
            cand = d / name
            if cand.is_file():
                return str(cand)
    try:
        ffmpeg_path = Path(find_ffmpeg(custom_path))
        sibling = ffmpeg_path.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return str(sibling)
    except FileNotFoundError:
        pass
    found = shutil.which("ffprobe")
    if found:
        return found
    raise FileNotFoundError("ffprobe executable not found.")


def probe_media(path: str, custom_ffmpeg: str = "") -> MediaInfo:
    """Probe video/audio dimensions, fps, duration, and stream presence via ffprobe."""
    ffprobe = find_ffprobe(custom_ffmpeg)
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW, timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout or "{}")
    info = MediaInfo(path=str(path), has_video=False, has_audio=False)
    fmt = data.get("format", {})
    if fmt.get("duration"):
        try:
            info.duration = float(fmt["duration"])
        except ValueError:
            pass

    for stream in data.get("streams", []):
        stype = stream.get("codec_type")
        if stype == "video" and not info.has_video:
            info.has_video = True
            info.width = int(stream.get("width") or 1920)
            info.height = int(stream.get("height") or 1080)
            info.codec_video = str(stream.get("codec_name") or "")
            fps_str = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "30/1"
            if "/" in fps_str:
                num, den = fps_str.split("/", 1)
                if float(den) > 0:
                    info.fps = round(float(num) / float(den), 3)
            if info.duration <= 0 and stream.get("duration"):
                info.duration = float(stream["duration"])
        elif stype == "audio" and not info.has_audio:
            info.has_audio = True
            info.codec_audio = str(stream.get("codec_name") or "")
            info.audio_sample_rate = int(stream.get("sample_rate") or 44100)
            info.audio_channels = int(stream.get("channels") or 2)
            if info.duration <= 0 and stream.get("duration"):
                info.duration = float(stream["duration"])

    return info


def decode_audio_16k_mono_f32(path: str, custom_ffmpeg: str = "") -> np.ndarray:
    """Decode any audio/video file to 16 kHz mono float32 PCM in [-1, 1].

    Uses PyAV (`av`) first for fast in-process decoding, with automatic FFmpeg stdout pipe fallback.
    """
    try:
        return _decode_pyav_16k_mono(path)
    except Exception as exc:
        logger.warning("PyAV decode failed for %s (%s); falling back to FFmpeg pipe.", path, exc)
        return _decode_ffmpeg_pipe_16k_mono(path, custom_ffmpeg=custom_ffmpeg)


def _decode_pyav_16k_mono(path: str) -> np.ndarray:
    import av  # type: ignore

    chunks: List[np.ndarray] = []
    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream found in {path}")
        stream = audio_streams[0]
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(stream):
            out_frames = resampler.resample(frame)
            if out_frames is None:
                continue
            if not isinstance(out_frames, list):
                out_frames = [out_frames]
            for rf in out_frames:
                arr = rf.to_ndarray()
                chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
        # Flush resampler
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rf in flushed:
                chunks.append(np.asarray(rf.to_ndarray(), dtype=np.float32).reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(chunks, axis=0)
    return np.clip(audio, -1.0, 1.0).astype(np.float32, copy=False)


def _decode_ffmpeg_pipe_16k_mono(path: str, custom_ffmpeg: str = "") -> np.ndarray:
    ffmpeg = find_ffmpeg(custom_ffmpeg)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg audio pipe decode failed: {err}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def extract_audio_wav(
    video_path: str,
    out_wav: str,
    sample_rate: int = 44100,
    channels: int = 2,
    custom_ffmpeg: str = "",
) -> Path:
    """Extract PCM WAV audio track from video for separation, STT, and muxing."""
    ffmpeg = find_ffmpeg(custom_ffmpeg)
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg extract_audio_wav failed: {proc.stderr.strip()}")
    return out


def detect_available_video_encoders(custom_ffmpeg: str = "") -> List[str]:
    """Probe working H.264 encoders in priority order: NVENC -> QSV -> AMF -> libx264."""
    ffmpeg = find_ffmpeg(custom_ffmpeg)
    ordered = ["h264_nvenc", "h264_qsv", "h264_amf", "libx264"]
    working: List[str] = []

    try:
        enc_list = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        ).stdout
    except Exception:
        return ["libx264"]

    for enc in ordered:
        if enc not in enc_list:
            continue
        if enc == "libx264":
            working.append(enc)
            continue
        # Quick 1-frame hardware sanity test so broken drivers fall through cleanly
        test_cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-frames:v",
            "1",
            "-c:v",
            enc,
            "-f",
            "null",
            "-",
        ]
        try:
            r = subprocess.run(test_cmd, capture_output=True, timeout=6, creationflags=CREATE_NO_WINDOW)
            if r.returncode == 0:
                working.append(enc)
        except Exception:
            continue

    if "libx264" not in working:
        working.append("libx264")
    return working


def select_video_encoder(preferred: str = "auto", custom_ffmpeg: str = "") -> str:
    """Resolve user encoder preference against probed working encoders."""
    pref = (preferred or "auto").lower()
    mapping = {
        "nvenc": "h264_nvenc",
        "h264_nvenc": "h264_nvenc",
        "qsv": "h264_qsv",
        "h264_qsv": "h264_qsv",
        "amf": "h264_amf",
        "h264_amf": "h264_amf",
        "libx264": "libx264",
        "cpu": "libx264",
    }
    available = detect_available_video_encoders(custom_ffmpeg)
    if pref in mapping and mapping[pref] in available:
        return mapping[pref]
    return available[0]


def extract_video_frame_rgb(video_path: str, timestamp_s: float = 0.0, custom_ffmpeg: str = "") -> Optional[Tuple[np.ndarray, int, int]]:
    """Decode a single RGB24 frame from a video at timestamp_s using PyAV, with FFmpeg fallback."""
    try:
        import av  # type: ignore

        with av.open(str(video_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return None
            stream = v_streams[0]
            if timestamp_s > 0 and stream.time_base:
                target_ts = int(timestamp_s / float(stream.time_base))
                try:
                    container.seek(target_ts, stream=stream, backward=True, any_frame=False)
                except Exception:
                    pass
            last_frame = None
            for frame in container.decode(stream):
                last_frame = frame
                if timestamp_s <= 0.05 or frame.time is None or frame.time >= timestamp_s - 0.04:
                    rgb = frame.to_ndarray(format="rgb24")
                    h, w, _ = rgb.shape
                    return np.ascontiguousarray(rgb), w, h
            if last_frame is not None:
                rgb = last_frame.to_ndarray(format="rgb24")
                h, w, _ = rgb.shape
                return np.ascontiguousarray(rgb), w, h

        # Retry from start without seeking if seek landed past the last keyframe
        if timestamp_s > 0:
            with av.open(str(video_path)) as container:
                v_streams = [s for s in container.streams if s.type == "video"]
                if v_streams:
                    for frame in container.decode(v_streams[0]):
                        rgb = frame.to_ndarray(format="rgb24")
                        h, w, _ = rgb.shape
                        return np.ascontiguousarray(rgb), w, h
    except Exception as exc:
        logger.debug("PyAV extract_video_frame_rgb failed for %s: %s", video_path, exc)

    # Reliable FFmpeg fallback
    try:
        info = probe_media(video_path, custom_ffmpeg=custom_ffmpeg)
        if not info.has_video or info.width <= 0 or info.height <= 0:
            return None
        ffmpeg = find_ffmpeg(custom_ffmpeg)
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, float(timestamp_s)):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=10)
        expected = info.width * info.height * 3
        if proc.returncode == 0 and len(proc.stdout) >= expected:
            arr = np.frombuffer(proc.stdout[:expected], dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            return arr, info.width, info.height
    except Exception as exc:
        logger.debug("FFmpeg extract_video_frame_rgb fallback failed for %s: %s", video_path, exc)
    return None
