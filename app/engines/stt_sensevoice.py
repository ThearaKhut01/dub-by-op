# app/engines/stt_sensevoice.py
"""SenseVoiceSmall int8 ONNX + Silero VAD transcription engine with safe VAD copy, majority-language re-decode, and hallucination filtering."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from app.core.config import GLOBAL_MEMORY_REGISTRY, is_cuda_runtime_error
from app.core.media_utils import decode_audio_16k_mono_f32
from app.core.models import DubSegment

logger = logging.getLogger("dub_by_op.stt_sensevoice")

TAG_PATTERN = re.compile(r"<\|([^|]+)\|>")
LANGUAGE_CODES = {"zh", "en", "ja", "ko", "yue"}
NON_SPEECH_TAGS = {"bgm", "nospeech", "applause", "laughter", "crying", "cough", "sneeze", "music"}

# Single-word breath / filler hallucinations commonly emitted by ASR on background noise or breaths
FILLER_HALLUCINATIONS = {
    "the",
    "a",
    "an",
    "yeah",
    "yes",
    "oh",
    "uh",
    "um",
    "ah",
    "hmm",
    "hm",
    "huh",
    "mm",
    "hey",
    "okay",
    "ok",
    "so",
    "and",
    "you",
    "i",
    "thank you",
    "thanks",
    "嗯",
    "啊",
    "哦",
    "呃",
    "我",
    "的",
    "好",
    "诶",
    "唉",
    "唔",
    "哈",
    "那个",
    "あ",
    "え",
    "うん",
    "어",
    "음",
}


@dataclass
class VADChunk:
    start_sample: int
    samples: np.ndarray
    sample_rate: int = 16000

    @property
    def start_sec(self) -> float:
        return self.start_sample / float(self.sample_rate)

    @property
    def end_sec(self) -> float:
        return (self.start_sample + len(self.samples)) / float(self.sample_rate)

    @property
    def duration_sec(self) -> float:
        return len(self.samples) / float(self.sample_rate)


@dataclass
class DecodedChunk:
    chunk: VADChunk
    text: str
    language: str
    tags: List[str] = field(default_factory=list)


def extract_vad_segments_safe(vad, sample_rate: int = 16000) -> List[VADChunk]:
    """Rule §3.2: ALWAYS copy seg.start and np.array(seg.samples, dtype=np.float32, copy=True) BEFORE calling vad.pop()!

    sherpa-onnx's `vad.front` is a C++ reference invalidated immediately upon `vad.pop()`.
    """
    chunks: List[VADChunk] = []
    while not vad.empty():
        seg = vad.front
        start_sample = int(seg.start)
        samples_copy = np.array(seg.samples, dtype=np.float32, copy=True)
        vad.pop()
        if samples_copy.size > 0:
            chunks.append(VADChunk(start_sample=start_sample, samples=samples_copy, sample_rate=sample_rate))
    return chunks


def parse_sensevoice_output(raw_text: str, explicit_lang: str = "") -> Tuple[str, str, List[str]]:
    """Extract inline SenseVoice metadata tags (<|zh|>, <|BGM|>, etc.) and clean text."""
    raw = raw_text or ""
    tags = [m.group(1).strip() for m in TAG_PATTERN.finditer(raw)]
    cleaned = TAG_PATTERN.sub("", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)

    detected_lang = (explicit_lang or "").lower().strip()
    if not detected_lang:
        for t in tags:
            tl = t.lower()
            if tl in LANGUAGE_CODES:
                detected_lang = tl
                break

    return cleaned, detected_lang, tags


def _strip_edge_punct(text: str) -> str:
    return re.sub(r"^[\s.,!?;:\"'~…，。！？；：、—\-]+|[\s.,!?;:\"'~…，。！？；：、—\-]+$", "", text or "").strip()


def is_non_speech_hallucination(text: str, tags: Sequence[str] = (), duration_sec: float = 0.0) -> bool:
    """Filter <|BGM|>/<|NOSPEECH|> non-speech events and 1-word breath/filler hallucinations."""
    lower_tags = {t.lower() for t in tags}
    if lower_tags & NON_SPEECH_TAGS:
        # If <|BGM|> or <|NOSPEECH|> is tagged alongside empty or very short filler text, drop it
        bare = _strip_edge_punct(text).lower()
        if not bare or bare in FILLER_HALLUCINATIONS or len(bare) <= 4:
            return True

    bare = _strip_edge_punct(text).lower()
    if not bare:
        return True

    # Single-word breath / filler hallucinations (e.g., "The.", "Yeah.", "Oh.", "嗯。", "我。")
    if bare in FILLER_HALLUCINATIONS:
        return True

    # Reject pure punctuation/symbols
    if not re.search(r"[\w\u1780-\u17FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]", bare):
        return True

    # Very short (< 0.25s) 1-char artifact
    if duration_sec > 0 and duration_sec < 0.22 and len(bare) <= 1:
        return True

    return False


def apply_majority_language_redecode(
    decoded_items: List[DecodedChunk],
    decode_with_lang_fn: Callable[[VADChunk, str], Tuple[str, str, List[str]]],
    majority_threshold: float = 0.60,
) -> Tuple[List[DecodedChunk], Optional[str]]:
    """Rule §3.2: If language='auto' detects a dominant language (>= 60%), re-decode divergent minority chunks with forced language."""
    valid_langs = [item.language for item in decoded_items if item.language in LANGUAGE_CODES and item.text.strip()]
    if not valid_langs:
        return decoded_items, None

    counts = Counter(valid_langs)
    dominant_lang, dominant_count = counts.most_common(1)[0]
    ratio = dominant_count / float(len(valid_langs))
    if ratio < majority_threshold:
        return decoded_items, None

    logger.info(
        "Majority language detected: %s (%.1f%% of %d chunks); re-decoding divergent segments.",
        dominant_lang,
        ratio * 100.0,
        len(valid_langs),
    )

    updated: List[DecodedChunk] = []
    for item in decoded_items:
        if item.language != dominant_lang:
            new_text, new_lang, new_tags = decode_with_lang_fn(item.chunk, dominant_lang)
            updated.append(
                DecodedChunk(
                    chunk=item.chunk,
                    text=new_text,
                    language=new_lang or dominant_lang,
                    tags=new_tags,
                )
            )
        else:
            updated.append(item)
    return updated, dominant_lang


class SenseVoiceSTTEngine:
    """sherpa-onnx SenseVoiceSmall int8 + Silero VAD transcription engine."""

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self._recognizers: dict[str, object] = {}
        self._loaded_dir: Optional[Path] = None
        self._provider = "cpu"

    def unload(self) -> None:
        self._recognizers.clear()
        self._loaded_dir = None

    def _get_recognizer(self, model_dir: Path, language: str = "auto", num_threads: int = 4):
        import sherpa_onnx  # type: ignore

        lang_key = (language or "auto").lower()
        if self._loaded_dir == model_dir and lang_key in self._recognizers:
            return self._recognizers[lang_key]

        model_file = model_dir / "model.int8.onnx"
        if not model_file.exists():
            onnx_alt = list(model_dir.glob("*.onnx"))
            onnx_alt = [p for p in onnx_alt if "vad" not in p.name.lower()]
            if not onnx_alt:
                raise FileNotFoundError(f"SenseVoice ONNX model missing in {model_dir}")
            model_file = onnx_alt[0]

        tokens_file = model_dir / "tokens.txt"
        if not tokens_file.exists():
            raise FileNotFoundError(f"SenseVoice tokens.txt missing in {model_dir}")

        provider = "cuda" if self.prefer_gpu else "cpu"
        try:
            rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_file),
                tokens=str(tokens_file),
                num_threads=num_threads,
                use_itn=True,
                language="" if lang_key == "auto" else lang_key,
                provider=provider,
            )
            self._provider = provider
        except Exception as exc:
            if provider == "cuda" and is_cuda_runtime_error(exc):
                logger.warning("SenseVoice CUDA init failed (%s); falling back to CPU.", exc)
                rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(model_file),
                    tokens=str(tokens_file),
                    num_threads=num_threads,
                    use_itn=True,
                    language="" if lang_key == "auto" else lang_key,
                    provider="cpu",
                )
                self._provider = "cpu"
            else:
                raise

        if self._loaded_dir != model_dir:
            self._recognizers.clear()
            self._loaded_dir = model_dir
        self._recognizers[lang_key] = rec
        GLOBAL_MEMORY_REGISTRY.register("stt", f"sensevoice:{model_dir.name}", self.unload)
        return rec

    def _run_silero_vad(self, audio: np.ndarray, vad_model: Path, sample_rate: int = 16000) -> List[VADChunk]:
        import sherpa_onnx  # type: ignore

        if not vad_model.exists():
            # Energy-based fallback if silero_vad.onnx was omitted
            return self._energy_vad_fallback(audio, sample_rate)

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(vad_model)
        config.silero_vad.threshold = 0.45
        config.silero_vad.min_silence_duration = 0.35
        config.silero_vad.min_speech_duration = 0.25
        config.silero_vad.max_speech_duration = 15.0
        config.silero_vad.window_size = 512
        config.sample_rate = sample_rate
        config.num_threads = 2
        config.provider = "cpu"

        vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60.0)
        window = config.silero_vad.window_size
        chunks: List[VADChunk] = []

        for offset in range(0, len(audio), window):
            frame = audio[offset : offset + window]
            if len(frame) < window:
                frame = np.pad(frame, (0, window - len(frame)), mode="constant")
            vad.accept_waveform(frame)
            if not vad.empty():
                chunks.extend(extract_vad_segments_safe(vad, sample_rate))

        vad.flush()
        if not vad.empty():
            chunks.extend(extract_vad_segments_safe(vad, sample_rate))
        return chunks

    @staticmethod
    def _energy_vad_fallback(audio: np.ndarray, sample_rate: int = 16000) -> List[VADChunk]:
        frame_len = int(0.03 * sample_rate)
        n_frames = len(audio) // frame_len
        if n_frames == 0:
            return []
        rms = np.sqrt(np.mean(audio[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1))
        thresh = max(0.01, float(np.percentile(rms, 65)) * 0.4)
        active = rms > thresh
        chunks: List[VADChunk] = []
        in_speech = False
        start_f = 0
        for i, flag in enumerate(active):
            if flag and not in_speech:
                in_speech = True
                start_f = i
            elif not flag and in_speech:
                in_speech = False
                if (i - start_f) * 0.03 >= 0.25:
                    s = start_f * frame_len
                    e = i * frame_len
                    chunks.append(VADChunk(s, audio[s:e].copy(), sample_rate))
        if in_speech:
            s = start_f * frame_len
            chunks.append(VADChunk(s, audio[s:].copy(), sample_rate))
        return chunks

    def _parse_result(self, res: object, language: str) -> Tuple[str, str, List[str]]:
        raw_text = getattr(res, "text", "") or ""
        res_lang = getattr(res, "lang", "") or ""
        # sherpa-onnx may expose lang as "<|zh|>" or "zh"
        res_lang = TAG_PATTERN.sub(r"\1", res_lang).strip().lower()
        text, parsed_lang, tags = parse_sensevoice_output(raw_text, explicit_lang=res_lang)
        return text, parsed_lang or ("" if language == "auto" else language), tags

    def _decode_chunk(self, model_dir: Path, chunk: VADChunk, language: str) -> Tuple[str, str, List[str]]:
        rec = self._get_recognizer(model_dir, language=language)
        stream = rec.create_stream()
        stream.accept_waveform(chunk.sample_rate, chunk.samples)
        rec.decode_stream(stream)
        return self._parse_result(stream.result, language)

    def _decode_chunks(
        self,
        model_dir: Path,
        vad_chunks: List[VADChunk],
        language: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[Tuple[str, str, List[str]]]:
        """Decode VAD chunks using sherpa-onnx batched decode_streams when available, with a
        per-chunk fallback so older runtime builds keep working."""
        total = len(vad_chunks)
        if not vad_chunks:
            return []
        rec = self._get_recognizer(model_dir, language=language)
        if total > 1 and hasattr(rec, "decode_streams"):
            try:
                batch_size = 8
                batched: List[Tuple[str, str, List[str]]] = []
                for start in range(0, total, batch_size):
                    if cancel_cb is not None and cancel_cb():
                        raise InterruptedError("Stopped by user")
                    group = vad_chunks[start : start + batch_size]
                    streams = []
                    for chunk in group:
                        st = rec.create_stream()
                        st.accept_waveform(chunk.sample_rate, chunk.samples)
                        streams.append(st)
                    rec.decode_streams(streams)
                    for st in streams:
                        batched.append(self._parse_result(st.result, language))
                    if progress_cb:
                        done = min(total, start + len(group))
                        progress_cb(20 + int(60 * done / max(1, total)), f"SenseVoice decoding ({done}/{total})...")
                if len(batched) == total:
                    return batched
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batched SenseVoice decode failed (%s); falling back per chunk.", exc)

        results: List[Tuple[str, str, List[str]]] = []
        for idx, chunk in enumerate(vad_chunks):
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")
            results.append(self._decode_chunk(model_dir, chunk, language=language))
            if progress_cb:
                pct = 20 + int(60 * (idx + 1) / max(1, total))
                progress_cb(pct, f"SenseVoice decoding ({idx + 1}/{total})...")
        return results

    def transcribe(
        self,
        audio_path: str,
        model_dir: Path,
        language: str = "auto",
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[DubSegment]:
        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")
        if progress_cb:
            progress_cb(5, "Decoding 16 kHz mono audio for SenseVoiceSmall...")
        audio = decode_audio_16k_mono_f32(audio_path)
        if audio.size == 0:
            return []
        if cancel_cb is not None and cancel_cb():
            raise InterruptedError("Stopped by user")

        if progress_cb:
            progress_cb(15, "Running Silero VAD speech segmentation...")
        vad_chunks = self._run_silero_vad(audio, model_dir / "silero_vad.onnx", sample_rate=16000)
        if not vad_chunks:
            return []

        decoded_tuples = self._decode_chunks(
            model_dir, vad_chunks, language, progress_cb=progress_cb, cancel_cb=cancel_cb
        )
        decoded: List[DecodedChunk] = [
            DecodedChunk(chunk=chunk, text=text, language=lang, tags=tags)
            for chunk, (text, lang, tags) in zip(vad_chunks, decoded_tuples)
        ]

        if (language or "auto").lower() == "auto":
            if progress_cb:
                progress_cb(85, "Checking majority language consistency...")
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")

            def _redecode(c: VADChunk, forced_lang: str) -> Tuple[str, str, List[str]]:
                if cancel_cb is not None and cancel_cb():
                    raise InterruptedError("Stopped by user")
                return self._decode_chunk(model_dir, c, language=forced_lang)

            decoded, _ = apply_majority_language_redecode(
                decoded,
                _redecode,
                majority_threshold=0.60,
            )

        segments: List[DubSegment] = []
        seg_idx = 0
        for item in decoded:
            if is_non_speech_hallucination(item.text, item.tags, item.chunk.duration_sec):
                continue
            segments.append(
                DubSegment(
                    index=seg_idx,
                    start=round(item.chunk.start_sec, 3),
                    end=round(item.chunk.end_sec, 3),
                    source_text=item.text,
                    language=item.language or ("" if language == "auto" else language),
                )
            )
            seg_idx += 1

        if progress_cb:
            progress_cb(100, f"SenseVoiceSmall complete: {len(segments)} speech segments.")
        return segments
