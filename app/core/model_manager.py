# app/core/model_manager.py
"""On-demand AI Model Manager with resumable HTTP Range downloads, disk-space checks, and lifecycle control."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from app.core.config import AppSettings, GLOBAL_MEMORY_REGISTRY, StoragePaths

logger = logging.getLogger("dub_by_op.model_manager")


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    url: str
    size_hint_mb: float = 0.0
    required: bool = True


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    step: int  # 1: STT, 2: Audio & Gender, 3: Translation, 4: Optional GPU Pack
    category: str  # "stt" | "separator" | "gender" | "translation" | "cuda_pack"
    engine: str
    size_mb: int
    description: str
    subdir: str
    files: Tuple[ModelFileSpec, ...]
    recommended: bool = False
    requires_optional_pkg: str = ""
    hf_repo: str = ""


MODEL_CATALOG: Tuple[ModelSpec, ...] = (
    # --- Step 1: Transcribe (STT) ---
    ModelSpec(
        id="sensevoice-small-int8",
        name="SenseVoiceSmall int8 ONNX + Silero VAD",
        step=1,
        category="stt",
        engine="sherpa-onnx",
        size_mb=229,
        description="Fast CPU/GPU multilingual ASR (zh, en, ja, ko, yue) with Silero VAD. Best default for Asian & English videos.",
        subdir="stt/sensevoice-small-int8",
        recommended=True,
        hf_repo="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        files=(
            ModelFileSpec(
                filename="model.int8.onnx",
                url="https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
                size_hint_mb=227.0,
            ),
            ModelFileSpec(
                filename="tokens.txt",
                url="https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
                size_hint_mb=0.5,
            ),
            ModelFileSpec(
                filename="silero_vad.onnx",
                url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
                size_hint_mb=1.8,
            ),
        ),
    ),
    ModelSpec(
        id="whisper-tiny",
        name="Faster-Whisper Tiny (CTranslate2)",
        step=1,
        category="stt",
        engine="faster-whisper",
        size_mb=75,
        description="Ultra-lightweight multilingual Whisper model (~75 MB). Runs fast on any CPU.",
        subdir="stt/whisper-tiny",
        hf_repo="Systran/faster-whisper-tiny",
        files=(
            ModelFileSpec("config.json", "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/config.json", 0.01),
            ModelFileSpec("model.bin", "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/model.bin", 74.0),
            ModelFileSpec("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/tokenizer.json", 2.2),
            ModelFileSpec("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/vocabulary.txt", 0.5),
        ),
    ),
    ModelSpec(
        id="whisper-base",
        name="Faster-Whisper Base (CTranslate2)",
        step=1,
        category="stt",
        engine="faster-whisper",
        size_mb=145,
        description="Balanced lightweight multilingual Whisper (~145 MB) with word-level timestamp snapping.",
        subdir="stt/whisper-base",
        hf_repo="Systran/faster-whisper-base",
        files=(
            ModelFileSpec("config.json", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/config.json", 0.01),
            ModelFileSpec("model.bin", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/model.bin", 142.0),
            ModelFileSpec("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/tokenizer.json", 2.2),
            ModelFileSpec("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-base/resolve/main/vocabulary.txt", 0.5),
        ),
    ),
    ModelSpec(
        id="whisper-small",
        name="Faster-Whisper Small (CTranslate2)",
        step=1,
        category="stt",
        engine="faster-whisper",
        size_mb=485,
        description="High-accuracy multilingual Whisper Small (~485 MB) with Silero VAD filter.",
        subdir="stt/whisper-small",
        hf_repo="Systran/faster-whisper-small",
        files=(
            ModelFileSpec("config.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/config.json", 0.01),
            ModelFileSpec("model.bin", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin", 482.0),
            ModelFileSpec("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/tokenizer.json", 2.2),
            ModelFileSpec("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-small/resolve/main/vocabulary.txt", 0.5),
        ),
    ),
    ModelSpec(
        id="whisper-medium",
        name="Faster-Whisper Medium (CTranslate2)",
        step=1,
        category="stt",
        engine="faster-whisper",
        size_mb=1520,
        description="Very high-accuracy Whisper Medium (~1.5 GB). Recommended for NVIDIA GPU or 16 GB+ RAM.",
        subdir="stt/whisper-medium",
        hf_repo="Systran/faster-whisper-medium",
        files=(
            ModelFileSpec("config.json", "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/config.json", 0.01),
            ModelFileSpec("model.bin", "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/model.bin", 1515.0),
            ModelFileSpec("tokenizer.json", "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/tokenizer.json", 2.2),
            ModelFileSpec("vocabulary.txt", "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/vocabulary.txt", 0.5),
        ),
    ),
    ModelSpec(
        id="whisper-large-v3-turbo",
        name="Faster-Whisper Large-v3-Turbo (CTranslate2)",
        step=1,
        category="stt",
        engine="faster-whisper",
        size_mb=1610,
        description="Flagship multilingual speed/accuracy Whisper Large-v3-Turbo (~1.6 GB).",
        subdir="stt/whisper-large-v3-turbo",
        hf_repo="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        files=(
            ModelFileSpec("config.json", "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/config.json", 0.01),
            ModelFileSpec("model.bin", "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/model.bin", 1605.0),
            ModelFileSpec("tokenizer.json", "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/tokenizer.json", 2.4),
            ModelFileSpec("preprocessor_config.json", "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/preprocessor_config.json", 0.01),
            ModelFileSpec("vocabulary.json", "https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/vocabulary.json", 1.1),
        ),
    ),
    # --- Step 2: Audio Separation & Voice Gender ---
    ModelSpec(
        id="mdx-uvr-kim-vocal-2",
        name="UVR MDX-Net Kim Vocal 2 (ONNX)",
        step=2,
        category="separator",
        engine="onnxruntime",
        size_mb=64,
        description="Lightweight (~64 MB) ONNX vocal/BGM separator. Runs cleanly on CPU or CUDA via onnxruntime.",
        subdir="separator/mdx-uvr-kim-vocal-2",
        recommended=True,
        hf_repo="Politrees/UVR_resources",
        files=(
            ModelFileSpec(
                filename="Kim_Vocal_2.onnx",
                url="https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx",
                size_hint_mb=64.0,
            ),
        ),
    ),
    ModelSpec(
        id="htdemucs-6s",
        name="HTDemucs 6-Stem (Optional PyTorch)",
        step=2,
        category="separator",
        engine="demucs",
        size_mb=84,
        description="Optional 6-stem separator (vocals/drums/bass/guitar/piano/other). Requires optional PyTorch + Demucs.",
        subdir="separator/htdemucs-6s",
        requires_optional_pkg="demucs",
        files=(
            ModelFileSpec(
                filename="5c90dfd2-34c22ccb.th",
                url="https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th",
                size_hint_mb=84.0,
            ),
        ),
    ),
    ModelSpec(
        id="ecapa-tdnn-gender",
        name="ECAPA-TDNN Voice Gender Classifier",
        step=2,
        category="gender",
        engine="ecapa-tdnn",
        size_mb=59,
        description="Fast lightweight Male/Female voice classifier (JaesungHuh/voice-gender-classifier, ~59 MB). Recommended default.",
        subdir="gender/ecapa-tdnn",
        recommended=True,
        hf_repo="JaesungHuh/voice-gender-classifier",
        files=(
            ModelFileSpec(
                filename="config.json",
                url="https://huggingface.co/JaesungHuh/voice-gender-classifier/resolve/main/config.json",
                size_hint_mb=0.01,
            ),
            ModelFileSpec(
                filename="model.safetensors",
                url="https://huggingface.co/JaesungHuh/voice-gender-classifier/resolve/main/model.safetensors",
                size_hint_mb=59.0,
            ),
        ),
    ),
    ModelSpec(
        id="wav2vec2-xlsr53-gender",
        name="Wav2Vec2-XLSR-53 Gender Recognition (High Accuracy)",
        step=2,
        category="gender",
        engine="wav2vec2",
        size_mb=1210,
        description="High-accuracy multilingual gender classifier (alefiury/wav2vec2-large-xlsr-53, ~1.2 GB, CUDA with CPU fallback).",
        subdir="gender/wav2vec2-xlsr53",
        requires_optional_pkg="transformers",
        hf_repo="alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech",
        files=(
            ModelFileSpec(
                "config.json",
                "https://huggingface.co/alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech/resolve/main/config.json",
                0.01,
            ),
            ModelFileSpec(
                "preprocessor_config.json",
                "https://huggingface.co/alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech/resolve/main/preprocessor_config.json",
                0.01,
            ),
            ModelFileSpec(
                "model.safetensors",
                "https://huggingface.co/alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech/resolve/main/model.safetensors",
                1210.0,
            ),
        ),
    ),
    # --- Step 3: Optional Offline Translation ---
    ModelSpec(
        id="qwen3-4b-gguf",
        name="Qwen3 4B Instruct (GGUF Q4_K_M Offline Translator)",
        step=3,
        category="translation",
        engine="llama-cpp",
        size_mb=2500,
        description="Optional offline LLM translation (~2.5 GB) via llama-cpp-python. Online APIs (Gemini/OpenAI/Google) need 0 MB.",
        subdir="translation/qwen3-4b-gguf",
        requires_optional_pkg="llama_cpp",
        hf_repo="Qwen/Qwen3-4B-GGUF",
        files=(
            ModelFileSpec(
                filename="Qwen3-4B-Q4_K_M.gguf",
                url="https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
                size_hint_mb=2500.0,
            ),
        ),
    ),
    # --- Step 4: Optional NVIDIA CUDA Acceleration Pack ---
    ModelSpec(
        id="nvidia-cuda-pack",
        name="NVIDIA CUDA 12 + cuBLAS/cuDNN Runtime Pack",
        step=4,
        category="cuda_pack",
        engine="cuda",
        size_mb=480,
        description="Optional NVIDIA GPU runtime DLLs for CTranslate2 & ONNX GPU acceleration. Not needed on CPU-only PCs.",
        subdir="cuda_pack",
        hf_repo="Purfview/whisper-standalone-win",
        files=(
            ModelFileSpec(
                filename="cuBLAS_cuDNN_README.txt",
                url="https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/README.md",
                size_hint_mb=0.02,
                required=False,
            ),
        ),
    ),
)

CATALOG_BY_ID: Dict[str, ModelSpec] = {m.id: m for m in MODEL_CATALOG}


@dataclass
class DownloadProgress:
    model_id: str
    file_name: str
    file_index: int
    total_files: int
    bytes_downloaded: int
    total_bytes: int
    status: str = "downloading"  # downloading | done | cancelled | error
    message: str = ""

    @property
    def percent(self) -> int:
        if self.total_bytes <= 0:
            return 0
        return max(0, min(100, int((self.bytes_downloaded / self.total_bytes) * 100)))


class ModelManager:
    """Manages on-demand model downloads, resumable HTTP Range transfers, disk space, and active selection."""

    def __init__(self, paths: StoragePaths, settings: AppSettings) -> None:
        self.paths = paths
        self.settings = settings
        self._lock = threading.RLock()

    def catalog(self, step: Optional[int] = None) -> List[ModelSpec]:
        if step is None:
            return list(MODEL_CATALOG)
        return [m for m in MODEL_CATALOG if m.step == step]

    def get_spec(self, model_id: str) -> Optional[ModelSpec]:
        return CATALOG_BY_ID.get(model_id)

    def model_dir(self, model_id: str) -> Path:
        spec = CATALOG_BY_ID[model_id]
        return self.paths.models / spec.subdir

    def is_installed(self, model_id: str) -> bool:
        spec = CATALOG_BY_ID.get(model_id)
        if spec is None:
            return False
        target_dir = self.model_dir(model_id)
        if not target_dir.exists():
            return False
        if model_id == "nvidia-cuda-pack":
            return any(target_dir.rglob("*.dll")) or (target_dir / ".installed").exists()
        for f in spec.files:
            if f.required:
                fp = target_dir / f.filename
                if not fp.exists() or fp.stat().st_size == 0:
                    return False
        return True

    def installed_size_bytes(self, model_id: str) -> int:
        target_dir = self.model_dir(model_id)
        if not target_dir.exists():
            return 0
        total = 0
        for p in target_dir.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    def check_disk_space(self, required_mb: int, safety_margin_mb: int = 256) -> Tuple[bool, int]:
        """Return (has_enough_space, free_mb) on the models drive."""
        self.paths.models.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(self.paths.models)
        free_mb = int(usage.free // (1024 * 1024))
        return (free_mb >= (required_mb + safety_margin_mb)), free_mb

    def disk_usage_summary(self) -> Dict[str, int]:
        """Compute byte totals across models, TTS cache, overlays, projects, and drive free space."""
        def dir_bytes(path: Path) -> int:
            if not path.exists():
                return 0
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

        free_bytes = shutil.disk_usage(self.paths.root).free
        return {
            "models_bytes": dir_bytes(self.paths.models),
            "cache_tts_bytes": dir_bytes(self.paths.cache_tts),
            "overlays_bytes": dir_bytes(self.paths.overlays),
            "projects_bytes": dir_bytes(self.paths.projects),
            "free_bytes": free_bytes,
        }

    def clear_tts_cache(self) -> int:
        removed = 0
        if self.paths.cache_tts.exists():
            for p in list(self.paths.cache_tts.iterdir()):
                try:
                    if p.is_file():
                        removed += p.stat().st_size
                        p.unlink()
                    elif p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                except OSError:
                    pass
        return removed

    def delete_model(self, model_id: str) -> bool:
        spec = CATALOG_BY_ID.get(model_id)
        if spec is None:
            return False
        GLOBAL_MEMORY_REGISTRY.unload_slot(spec.category)
        target_dir = self.model_dir(model_id)
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
            logger.info("Deleted model %s from %s", model_id, target_dir)
            return True
        return False

    def select_active_model(self, model_id: str) -> None:
        spec = CATALOG_BY_ID.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        # Auto-unload previous heavy model for this slot
        GLOBAL_MEMORY_REGISTRY.unload_slot(spec.category)

        if spec.category == "stt":
            self.settings.active_stt_model = model_id
        elif spec.category == "separator":
            self.settings.active_separator_model = model_id
        elif spec.category == "gender":
            self.settings.active_gender_model = model_id
        elif spec.category == "translation":
            self.settings.active_offline_translator_model = model_id
        self.settings.save(self.paths.settings_file)

    def download_model(
        self,
        model_id: str,
        progress_cb: Optional[Callable[[DownloadProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        hf_token: Optional[str] = None,
    ) -> Path:
        """Download all files for a model with HTTP Range resume support and disk-space verification."""
        spec = CATALOG_BY_ID.get(model_id)
        if spec is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        ok_space, free_mb = self.check_disk_space(spec.size_mb)
        if not ok_space:
            raise IOError(
                f"Insufficient disk space for {spec.name}: requires ~{spec.size_mb} MB "
                f"(+256 MB buffer), only {free_mb} MB free."
            )

        target_dir = self.model_dir(model_id)
        target_dir.mkdir(parents=True, exist_ok=True)

        total_files = len(spec.files)
        for idx, file_spec in enumerate(spec.files, start=1):
            if cancel_event is not None and cancel_event.is_set():
                if progress_cb:
                    progress_cb(
                        DownloadProgress(
                            model_id=model_id,
                            file_name=file_spec.filename,
                            file_index=idx,
                            total_files=total_files,
                            bytes_downloaded=0,
                            total_bytes=0,
                            status="cancelled",
                            message="Download paused/cancelled (partial file preserved for resume).",
                        )
                    )
                raise InterruptedError("Download cancelled by user")

            dest = target_dir / file_spec.filename
            if dest.exists() and dest.stat().st_size > 0:
                if progress_cb:
                    size = dest.stat().st_size
                    progress_cb(
                        DownloadProgress(
                            model_id=model_id,
                            file_name=file_spec.filename,
                            file_index=idx,
                            total_files=total_files,
                            bytes_downloaded=size,
                            total_bytes=size,
                            status="downloading",
                            message="Already present",
                        )
                    )
                continue

            self._download_file_resumable(
                model_id=model_id,
                url=file_spec.url,
                dest=dest,
                file_index=idx,
                total_files=total_files,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                hf_token=hf_token,
            )

        if model_id == "nvidia-cuda-pack":
            (target_dir / ".installed").write_text("cuda-pack-ready\n", encoding="utf-8")

        if progress_cb:
            progress_cb(
                DownloadProgress(
                    model_id=model_id,
                    file_name="complete",
                    file_index=total_files,
                    total_files=total_files,
                    bytes_downloaded=1,
                    total_bytes=1,
                    status="done",
                    message=f"{spec.name} installed.",
                )
            )
        return target_dir

    def _download_file_resumable(
        self,
        model_id: str,
        url: str,
        dest: Path,
        file_index: int,
        total_files: int,
        progress_cb: Optional[Callable[[DownloadProgress], None]],
        cancel_event: Optional[threading.Event],
        hf_token: Optional[str],
    ) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_suffix(dest.suffix + ".part")
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0

        headers = {"User-Agent": "DubByOP/1.0"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing_bytes > 0:
                # Range not satisfiable -> already complete
                part_path.replace(dest)
                return
            raise

        with resp:
            status_code = getattr(resp, "status", 200)
            content_len = int(resp.headers.get("Content-Length") or 0)
            if status_code == 206 and existing_bytes > 0:
                total_bytes = existing_bytes + content_len
                mode = "ab"
                downloaded = existing_bytes
            else:
                total_bytes = content_len
                mode = "wb"
                downloaded = 0

            chunk_size = 256 * 1024
            with open(part_path, mode) as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Download cancelled by user")
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(
                            DownloadProgress(
                                model_id=model_id,
                                file_name=dest.name,
                                file_index=file_index,
                                total_files=total_files,
                                bytes_downloaded=downloaded,
                                total_bytes=total_bytes or downloaded,
                                status="downloading",
                            )
                        )

        part_path.replace(dest)
