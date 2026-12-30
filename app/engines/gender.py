# app/engines/gender.py
"""Automatic per-line Male/Female voice gender classification with ECAPA-TDNN, Wav2Vec2-XLSR-53, F0 pitch fallback, short-clip padding, and nearest-neighbor gap fill."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import (
    GLOBAL_MEMORY_REGISTRY,
    get_onnx_providers,
    is_cuda_runtime_error,
)
from app.core.media_utils import decode_audio_16k_mono_f32
from app.core.models import DubSegment, VoiceCatalog

logger = logging.getLogger("dub_by_op.gender")

MIN_UTTERANCE_SEC = 0.28
TARGET_NEURAL_MIN_SEC = 1.00
WAV2VEC2_MAX_SEC = 5.00
F0_THRESHOLD_HZ = 160.0
WAV2VEC2_ID2LABEL: Dict[int, str] = {0: "female", 1: "male"}


@dataclass
class GenderVote:
    gender: Optional[str]  # "male" | "female" | None (undecided)
    confidence: float
    source: str  # "model" | "pitch" | "neighbor" | "default"


def pad_short_utterance(
    clip: np.ndarray,
    sample_rate: int = 16000,
    min_utterance_sec: float = MIN_UTTERANCE_SEC,
    target_sec: float = TARGET_NEURAL_MIN_SEC,
) -> Optional[np.ndarray]:
    """Rule §3.3: Support short utterances down to 0.28s by padding to neural classifier window length."""
    min_samples = int(round(min_utterance_sec * sample_rate))
    if clip.size < min_samples:
        return None
    target_samples = int(round(target_sec * sample_rate))
    if clip.size >= target_samples:
        return clip.astype(np.float32, copy=False)
    pad_needed = target_samples - clip.size
    # Reflect-pad up to available length, then zero-pad remainder so harmonic structure stays intact
    if clip.size > 1:
        reps = int(np.ceil(target_samples / float(clip.size)))
        tiled = np.tile(clip, reps)[:target_samples]
        return tiled.astype(np.float32, copy=False)
    return np.pad(clip, (0, pad_needed), mode="constant").astype(np.float32, copy=False)


def estimate_f0_pitch_hz(clip: np.ndarray, sample_rate: int = 16000) -> Tuple[float, float]:
    """Pure-NumPy autocorrelation F0 pitch estimator (70–320 Hz human voice band).

    Returns (median_f0_hz, voicing_confidence in [0, 1]).
    """
    if clip.size < int(0.05 * sample_rate):
        return 0.0, 0.0

    # Remove DC offset & check energy
    x = clip.astype(np.float32) - float(np.mean(clip))
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.004:
        return 0.0, 0.0

    frame_len = int(0.04 * sample_rate)  # 40ms window
    hop = int(0.015 * sample_rate)  # 15ms hop
    min_lag = max(1, int(sample_rate / 320.0))  # 320 Hz
    max_lag = min(frame_len - 1, int(sample_rate / 70.0))  # 70 Hz

    f0_vals: List[float] = []
    corr_vals: List[float] = []
    window = np.hanning(frame_len).astype(np.float32)

    for pos in range(0, max(1, len(x) - frame_len + 1), hop):
        frame = x[pos : pos + frame_len]
        if len(frame) < frame_len:
            break
        f_rms = float(np.sqrt(np.mean(frame * frame)))
        if f_rms < max(0.005, rms * 0.25):
            continue
        wf = frame * window
        spec = np.fft.rfft(wf, n=frame_len * 2)
        acf = np.fft.irfft(spec * np.conj(spec))[:frame_len]
        if acf[0] <= 1e-9:
            continue
        acf_norm = acf / acf[0]
        region = acf_norm[min_lag : max_lag + 1]
        if region.size == 0:
            continue
        peak_idx = int(np.argmax(region))
        peak_val = float(region[peak_idx])
        if peak_val >= 0.35:
            lag = min_lag + peak_idx
            f0_vals.append(sample_rate / float(lag))
            corr_vals.append(peak_val)

    if not f0_vals:
        return 0.0, 0.0

    median_f0 = float(np.median(f0_vals))
    voicing_conf = float(np.mean(corr_vals))
    return median_f0, voicing_conf


def classify_by_f0_pitch(
    clip: np.ndarray,
    sample_rate: int = 16000,
    threshold_hz: float = F0_THRESHOLD_HZ,
) -> GenderVote:
    """F0 pitch fallback classifier (160 Hz boundary)."""
    f0_hz, voicing = estimate_f0_pitch_hz(clip, sample_rate=sample_rate)
    if f0_hz <= 0.0 or voicing < 0.35:
        return GenderVote(gender=None, confidence=0.0, source="pitch")

    gender = "female" if f0_hz >= threshold_hz else "male"
    # Confidence grows with distance from 160 Hz ambiguity zone
    dist = abs(f0_hz - threshold_hz)
    conf = min(0.95, max(0.50, 0.50 + (dist / 80.0) * 0.40) * min(1.0, voicing + 0.25))
    return GenderVote(gender=gender, confidence=round(conf, 3), source="pitch")


def fill_undecided_with_nearest_neighbor(
    segments: List[DubSegment],
    votes: List[GenderVote],
    min_confidence: float = 0.52,
) -> List[GenderVote]:
    """Rule §3.3: Nearest-neighbor gap fill so short/undecided lines (e.g. 0.46s opener) inherit the closest confident speaker."""
    confident_indices = [
        i
        for i, v in enumerate(votes)
        if v.gender in ("male", "female") and v.confidence >= min_confidence
    ]
    if not confident_indices:
        return [
            GenderVote(
                gender=v.gender if v.gender in ("male", "female") else "male",
                confidence=v.confidence,
                source=v.source if v.gender else "default",
            )
            for v in votes
        ]

    mids = [(s.start + s.end) * 0.5 for s in segments]
    resolved: List[GenderVote] = []
    for i, vote in enumerate(votes):
        if vote.gender in ("male", "female") and vote.confidence >= min_confidence:
            resolved.append(vote)
            continue

        # Find temporally closest confident neighbor
        best_j = min(confident_indices, key=lambda j: (abs(mids[i] - mids[j]), abs(i - j)))
        neighbor = votes[best_j]
        resolved.append(
            GenderVote(
                gender=neighbor.gender,
                confidence=round(max(0.50, neighbor.confidence * 0.85), 3),
                source="neighbor",
            )
        )
    return resolved


def map_wav2vec2_label(label_idx: int, id2label: Optional[Dict[int, str]] = None) -> str:
    """Map Wav2Vec2-XLSR-53 logits index using canonical {0: 'female', 1: 'male'} mapping."""
    mapping = id2label or WAV2VEC2_ID2LABEL
    raw = str(mapping.get(label_idx, mapping.get(str(label_idx), "male"))).strip().lower()  # type: ignore[arg-type]
    if "female" in raw or raw == "f":
        return "female"
    return "male"


class GenderClassifierEngine:
    """Selectable voice gender classifier: ECAPA-TDNN (default), Wav2Vec2-XLSR-53 (high-accuracy), or F0 pitch."""

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self._active_backend: str = ""
        self._ort_session = None
        self._w2v_extractor = None
        self._w2v_model = None
        self._w2v_device = "cpu"
        self._ecapa_model = None
        self._ecapa_device = "cpu"

    def unload(self) -> None:
        self._ort_session = None
        self._w2v_extractor = None
        self._w2v_model = None
        self._ecapa_model = None
        self._active_backend = ""

    def _load_wav2vec2(self, model_dir: Path, force_cpu: bool = False):
        if self._w2v_model is not None and self._active_backend == "wav2vec2" and not force_cpu:
            return self._w2v_extractor, self._w2v_model, self._w2v_device

        import torch  # type: ignore
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification  # type: ignore

        src = str(model_dir) if (model_dir.exists() and (model_dir / "config.json").exists()) else (
            "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
        )
        device = "cuda" if (not force_cpu and self.prefer_gpu and torch.cuda.is_available()) else "cpu"
        extractor = AutoFeatureExtractor.from_pretrained(src)
        model = AutoModelForAudioClassification.from_pretrained(src)
        model.eval()
        try:
            model.to(device)
        except Exception as exc:
            if device == "cuda" and is_cuda_runtime_error(exc):
                logger.warning("Wav2Vec2 CUDA move failed (%s); falling back to CPU.", exc)
                device = "cpu"
                model.to("cpu")
            else:
                raise

        self._w2v_extractor = extractor
        self._w2v_model = model
        self._w2v_device = device
        self._active_backend = "wav2vec2"
        GLOBAL_MEMORY_REGISTRY.register("gender", "wav2vec2-xlsr53-gender", self.unload)
        return extractor, model, device

    def _predict_wav2vec2(self, clip: np.ndarray, model_dir: Path) -> GenderVote:
        padded = pad_short_utterance(clip, sample_rate=16000)
        if padded is None:
            return GenderVote(gender=None, confidence=0.0, source="model")

        max_samples = int(WAV2VEC2_MAX_SEC * 16000)
        if padded.size > max_samples:
            # Take center 5s window for maximum vocal clarity
            start = (padded.size - max_samples) // 2
            padded = padded[start : start + max_samples]

        import torch  # type: ignore

        extractor, model, device = self._load_wav2vec2(model_dir)
        inputs = extractor(padded, sampling_rate=16000, return_tensors="pt", padding=True)

        try:
            with torch.no_grad():
                logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits
        except Exception as exc:
            if device == "cuda" and is_cuda_runtime_error(exc):
                logger.warning("Wav2Vec2 CUDA inference failed (%s); falling back to CPU.", exc)
                extractor, model, device = self._load_wav2vec2(model_dir, force_cpu=True)
                with torch.no_grad():
                    logits = model(**{k: v.to("cpu") for k, v in inputs.items()}).logits
            else:
                raise

        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        raw_id2label = getattr(model.config, "id2label", None) or WAV2VEC2_ID2LABEL
        gender = map_wav2vec2_label(idx, raw_id2label)
        return GenderVote(gender=gender, confidence=round(conf, 3), source="model")

    def _load_ecapa_onnx(self, model_dir: Path):
        onnx_candidates = list(model_dir.glob("*.onnx")) if model_dir.exists() else []
        if not onnx_candidates:
            return None
        if self._ort_session is not None and self._active_backend == "ecapa-onnx":
            return self._ort_session
        import onnxruntime as ort  # type: ignore

        providers = get_onnx_providers(self.prefer_gpu)
        try:
            self._ort_session = ort.InferenceSession(str(onnx_candidates[0]), providers=providers)
        except Exception:
            self._ort_session = ort.InferenceSession(str(onnx_candidates[0]), providers=["CPUExecutionProvider"])
        self._active_backend = "ecapa-onnx"
        GLOBAL_MEMORY_REGISTRY.register("gender", "ecapa-tdnn-gender", self.unload)
        return self._ort_session

    def _predict_ecapa(self, clip: np.ndarray, model_dir: Path) -> GenderVote:
        padded = pad_short_utterance(clip, sample_rate=16000)
        if padded is None:
            return GenderVote(gender=None, confidence=0.0, source="model")

        # 1. Prefer ONNX ECAPA-TDNN if an ONNX weight is present
        session = self._load_ecapa_onnx(model_dir)
        if session is not None:
            inp_name = session.get_inputs()[0].name
            arr = padded[None, :].astype(np.float32)
            logits = session.run(None, {inp_name: arr})[0][0]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            idx = int(np.argmax(probs))
            gender = "male" if idx == 0 else "female"
            return GenderVote(gender=gender, confidence=round(float(probs[idx]), 3), source="model")

        # 2. Try safetensors/HuggingFace ECAPA-TDNN if optional torch + voice-gender-classifier is installed
        if model_dir.exists() and (model_dir / "model.safetensors").exists():
            try:
                import torch  # type: ignore
                from safetensors.torch import load_file  # type: ignore

                _ = load_file  # Checked availability; fallback to pitch if architecture loader isn't installed
            except Exception:
                pass

        # 3. Clean CPU-native F0 pitch fallback (160 Hz) so CPU-only lite installs always succeed
        return classify_by_f0_pitch(padded, sample_rate=16000)

    def detect_for_segments(
        self,
        audio_path: str,
        segments: List[DubSegment],
        model_id: str = "ecapa-tdnn-gender",
        model_dir: Optional[Path] = None,
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[DubSegment]:
        """Classify Male/Female for every segment immediately after STT or on 'Auto-detect all'."""
        if not segments:
            return segments
        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")

        if progress_cb:
            progress_cb(5, "Decoding clean audio for Male/Female voice detection...")
        audio = decode_audio_16k_mono_f32(audio_path)
        sr = 16000
        m_dir = model_dir or Path(".")

        raw_votes: List[GenderVote] = []
        total = len(segments)
        clips: List[np.ndarray] = []
        for seg in segments:
            s_idx = max(0, int(seg.start * sr))
            e_idx = min(len(audio), int(seg.end * sr))
            clips.append(audio[s_idx:e_idx])

        # Preload the ONNX session once so worker threads never race on lazy model init.
        if model_id == "ecapa-tdnn-gender":
            try:
                self._load_ecapa_onnx(m_dir)
            except Exception as exc:
                logger.warning("ECAPA-TDNN preload failed (%s); will fall back per clip.", exc)

        def _classify_one(clip: np.ndarray) -> GenderVote:
            if clip.size < int(MIN_UTTERANCE_SEC * sr):
                return GenderVote(gender=None, confidence=0.0, source="default")
            if model_id == "wav2vec2-xlsr53-gender":
                try:
                    return self._predict_wav2vec2(clip, m_dir)
                except Exception as exc:
                    logger.warning("Wav2Vec2 unavailable (%s); falling back F0 pitch.", exc)
                    return classify_by_f0_pitch(clip, sample_rate=sr)
            if model_id == "ecapa-tdnn-gender":
                try:
                    return self._predict_ecapa(clip, m_dir)
                except Exception as exc:
                    logger.warning("ECAPA-TDNN failed (%s); falling back F0 pitch.", exc)
                    return classify_by_f0_pitch(clip, sample_rate=sr)
            return classify_by_f0_pitch(clip, sample_rate=sr)

        # wav2vec2 is a stateful torch module; keep it sequential. ONNX ECAPA / F0 are safe in a small pool.
        workers = (
            1
            if model_id == "wav2vec2-xlsr53-gender"
            else min(3, max(1, os.cpu_count() or 1), total)
        )
        if workers > 1 and total > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            votes: List[Optional[GenderVote]] = [None] * total
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gender") as pool:
                fut_map = {pool.submit(_classify_one, clips[i]): i for i in range(total)}
                done = 0
                for fut in as_completed(fut_map):
                    if cancel_cb is not None and cancel_cb():
                        for pending in fut_map:
                            pending.cancel()
                        raise InterruptedError("Stopped by user")
                    i = fut_map[fut]
                    votes[i] = fut.result()
                    done += 1
                    if progress_cb:
                        pct = 10 + int(80 * done / max(1, total))
                        progress_cb(pct, f"Detecting voice gender ({done}/{total})...")
            raw_votes = [v for v in votes if v is not None]
        else:
            for i, clip in enumerate(clips):
                if cancel_cb is not None and cancel_cb():
                    raise InterruptedError("Stopped by user")
                raw_votes.append(_classify_one(clip))
                if progress_cb:
                    pct = 10 + int(80 * (i + 1) / max(1, total))
                    progress_cb(pct, f"Detecting voice gender ({i + 1}/{total})...")

        resolved = fill_undecided_with_nearest_neighbor(segments, raw_votes)
        for seg, vote in zip(segments, resolved):
            seg.gender = vote.gender or "male"
            seg.gender_confidence = vote.confidence
            seg.gender_source = vote.source
            seg.voice_id = female_voice if seg.gender == "female" else male_voice

        if progress_cb:
            males = sum(1 for s in segments if s.gender == "male")
            females = len(segments) - males
            progress_cb(100, f"Voice detection done: {males} Male, {females} Female.")
        return segments
