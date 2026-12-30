# app/engines/stt_whisper.py
"""Faster-Whisper (CTranslate2) transcription engine with vad_filter=True, word_timestamps=True, and boundary snapping."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple

from app.core.config import GLOBAL_MEMORY_REGISTRY, is_cuda_runtime_error
from app.core.media_utils import decode_audio_16k_mono_f32
from app.core.models import DubSegment
from app.engines.stt_sensevoice import is_non_speech_hallucination

logger = logging.getLogger("dub_by_op.stt_whisper")

WHISPER_ID_MAP = {
    "whisper-tiny": "tiny",
    "whisper-base": "base",
    "whisper-small": "small",
    "whisper-medium": "medium",
    "whisper-large-v3-turbo": "large-v3-turbo",
}


def snap_segment_to_words(seg_start: float, seg_end: float, words: Optional[Iterable[Any]]) -> Tuple[float, float]:
    """Rule §3.2: Snap Faster-Whisper segment boundaries to first and last word timestamps."""
    if not words:
        return round(float(seg_start), 3), round(float(seg_end), 3)

    valid_starts: List[float] = []
    valid_ends: List[float] = []
    for w in words:
        ws = getattr(w, "start", None)
        we = getattr(w, "end", None)
        if ws is not None:
            valid_starts.append(float(ws))
        if we is not None:
            valid_ends.append(float(we))

    if valid_starts and valid_ends:
        snapped_start = max(0.0, valid_starts[0])
        snapped_end = max(snapped_start + 0.05, valid_ends[-1])
        return round(snapped_start, 3), round(snapped_end, 3)

    return round(float(seg_start), 3), round(float(seg_end), 3)


class FasterWhisperSTTEngine:
    """CTranslate2 Faster-Whisper engine with automatic CUDA -> CPU fallback and word-timestamp snapping."""

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self._model = None
        self._loaded_key: str = ""
        self._device_used = "cpu"

    def unload(self) -> None:
        self._model = None
        self._loaded_key = ""

    def _load_model(self, model_id: str, model_dir: Optional[Path], force_cpu: bool = False):
        from faster_whisper import WhisperModel  # type: ignore

        model_ref = (
            str(model_dir)
            if (model_dir is not None and (model_dir / "model.bin").exists())
            else WHISPER_ID_MAP.get(model_id, model_id)
        )
        key = f"{model_ref}:{'cpu' if force_cpu else 'auto'}"
        if self._model is not None and self._loaded_key == key:
            return self._model

        use_cuda = False
        if not force_cpu and self.prefer_gpu:
            try:
                import ctranslate2  # type: ignore

                use_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                use_cuda = False

        if use_cuda:
            try:
                self._model = WhisperModel(model_ref, device="cuda", compute_type="int8_float16")
                self._device_used = "cuda"
            except Exception as exc:
                if is_cuda_runtime_error(exc):
                    logger.warning("Faster-Whisper CUDA load failed (%s); falling back to CPU int8.", exc)
                    self._model = WhisperModel(model_ref, device="cpu", compute_type="int8")
                    self._device_used = "cpu"
                else:
                    raise
        else:
            self._model = WhisperModel(model_ref, device="cpu", compute_type="int8")
            self._device_used = "cpu"

        self._loaded_key = key
        GLOBAL_MEMORY_REGISTRY.register("stt", f"whisper:{model_id}", self.unload)
        return self._model

    def transcribe(
        self,
        audio_path: str,
        model_id: str,
        model_dir: Optional[Path] = None,
        language: str = "auto",
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[DubSegment]:
        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")
        if progress_cb:
            progress_cb(5, f"Loading Faster-Whisper ({model_id})...")

        audio = decode_audio_16k_mono_f32(audio_path)
        if audio.size == 0:
            return []

        model = self._load_model(model_id, model_dir)
        lang_arg = None if (not language or language.lower() == "auto") else language.lower()

        if progress_cb:
            progress_cb(20, f"Transcribing with Faster-Whisper on {self._device_used.upper()}...")

        try:
            raw_segments, info = model.transcribe(
                audio,
                language=lang_arg,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350},
                word_timestamps=True,
                beam_size=5,
            )
            raw_list = list(raw_segments)
        except Exception as exc:
            if self._device_used == "cuda" and is_cuda_runtime_error(exc):
                logger.warning("Faster-Whisper CUDA inference failed (%s); retrying on CPU.", exc)
                model = self._load_model(model_id, model_dir, force_cpu=True)
                raw_segments, info = model.transcribe(
                    audio,
                    language=lang_arg,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 350},
                    word_timestamps=True,
                    beam_size=5,
                )
                raw_list = list(raw_segments)
            else:
                raise

        detected_lang = getattr(info, "language", "") or (lang_arg or "")
        segments: List[DubSegment] = []
        seg_idx = 0
        total = max(1, len(raw_list))

        for i, seg in enumerate(raw_list):
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")
            text = (getattr(seg, "text", "") or "").strip()
            start, end = snap_segment_to_words(seg.start, seg.end, getattr(seg, "words", None))
            if is_non_speech_hallucination(text, (), end - start):
                continue
            segments.append(
                DubSegment(
                    index=seg_idx,
                    start=start,
                    end=end,
                    source_text=text,
                    language=detected_lang,
                )
            )
            seg_idx += 1
            if progress_cb:
                pct = 25 + int(70 * (i + 1) / total)
                progress_cb(pct, f"Processed Whisper segment {i + 1}/{total}")

        if progress_cb:
            progress_cb(100, f"Faster-Whisper complete: {len(segments)} segments ({detected_lang}).")
        return segments
