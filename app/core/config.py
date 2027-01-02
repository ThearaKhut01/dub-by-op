# app/core/config.py
"""Application storage layout, settings persistence, hardware detection, and model memory manager."""

from __future__ import annotations

import gc
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("dub_by_op.config")

APP_NAME = "Dub by OP"
APP_VERSION = "1.0.0"


@dataclass
class StoragePaths:
    """Resolved %LOCALAPPDATA%\\Dub by OP\\ storage hierarchy."""

    root: Path
    models: Path
    cache_tts: Path
    overlays: Path
    projects: Path
    logs: Path
    settings_file: Path
    db_file: Path
    cuda_pack: Path
    gateways: Path

    @classmethod
    def resolve(cls, override_root: Optional[Path] = None) -> "StoragePaths":
        if override_root is not None:
            root = Path(override_root)
        else:
            local_app_data = os.environ.get("LOCALAPPDATA")
            if local_app_data:
                root = Path(local_app_data) / APP_NAME
            else:
                root = Path.home() / "AppData" / "Local" / APP_NAME

        paths = cls(
            root=root,
            models=root / "models",
            cache_tts=root / "cache" / "tts",
            overlays=root / "overlays",
            projects=root / "projects",
            logs=root / "logs",
            settings_file=root / "settings.json",
            db_file=root / "projects" / "dub_by_op.db",
            cuda_pack=root / "models" / "cuda_pack",
            gateways=root / "gateways",
        )
        paths.ensure_directories()
        return paths

    def ensure_directories(self) -> None:
        for folder in (
            self.root,
            self.models,
            self.models / "stt",
            self.models / "separator",
            self.models / "gender",
            self.models / "translation",
            self.cuda_pack,
            self.gateways,
            self.cache_tts,
            self.overlays,
            self.projects,
            self.logs,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@dataclass
class HardwareProfile:
    """Detected CPU/GPU capabilities with graceful CPU-only fallback."""

    cpu_count: int = 4
    os_info: str = ""
    has_nvidia_gpu: bool = False
    gpu_name: str = ""
    gpu_vram_mb: int = 0
    cuda_pack_installed: bool = False
    onnx_providers: List[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    ctranslate2_cuda: bool = False
    torch_cuda: bool = False
    preferred_device: str = "cpu"  # "cuda" or "cpu"


def register_cuda_pack_dlls(cuda_pack_dir: Path) -> bool:
    """Register optional downloaded NVIDIA CUDA DLL folders on Windows."""
    if not cuda_pack_dir.exists():
        return False

    dll_dirs: List[Path] = []
    for candidate in [
        cuda_pack_dir,
        cuda_pack_dir / "bin",
        cuda_pack_dir / "lib",
        cuda_pack_dir / "cudnn" / "bin",
        cuda_pack_dir / "cublas" / "bin",
    ]:
        if candidate.is_dir() and any(candidate.glob("*.dll")):
            dll_dirs.append(candidate)

    if not dll_dirs:
        return False

    for d in dll_dirs:
        d_str = str(d)
        if d_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d_str)
            except OSError:
                pass
    return True


def detect_hardware(cuda_pack_dir: Optional[Path] = None, force_cpu: bool = False) -> HardwareProfile:
    """Detect CPU and NVIDIA CUDA capabilities safely without crashing on CPU-only PCs."""
    profile = HardwareProfile(
        cpu_count=max(1, os.cpu_count() or 4),
        os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
    )

    if cuda_pack_dir is not None:
        profile.cuda_pack_installed = register_cuda_pack_dlls(cuda_pack_dir)

    # 1. Probe NVIDIA GPU via nvidia-smi (fast, zero-import check)
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                profile.has_nvidia_gpu = True
                profile.gpu_name = parts[0] if parts else "NVIDIA GPU"
                if len(parts) > 1 and parts[1].isdigit():
                    profile.gpu_vram_mb = int(parts[1])
        except Exception:
            pass

    # 2. Check ONNX Runtime execution providers
    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
        if providers:
            profile.onnx_providers = providers
    except Exception:
        profile.onnx_providers = ["CPUExecutionProvider"]

    # 3. Check CTranslate2 CUDA count
    try:
        import ctranslate2  # type: ignore

        if hasattr(ctranslate2, "get_cuda_device_count"):
            profile.ctranslate2_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        profile.ctranslate2_cuda = False

    # 4. Check optional PyTorch CUDA without requiring torch
    try:
        import torch  # type: ignore

        profile.torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        profile.torch_cuda = False

    cuda_usable = (
        not force_cpu
        and profile.has_nvidia_gpu
        and (
            "CUDAExecutionProvider" in profile.onnx_providers
            or profile.ctranslate2_cuda
            or profile.torch_cuda
        )
    )
    profile.preferred_device = "cuda" if cuda_usable else "cpu"
    return profile


def get_onnx_providers(prefer_gpu: bool = True) -> List[str]:
    """Return ordered ONNX Runtime providers with safe CPU fallback."""
    try:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]

    if prefer_gpu and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if prefer_gpu and "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def is_cuda_runtime_error(exc: BaseException) -> bool:
    """Detect CUDA OOM, missing DLL, or driver errors so engines can fall back to CPU."""
    msg = str(exc).lower()
    markers = (
        "cuda",
        "cublas",
        "cudnn",
        "out of memory",
        "oom",
        "nvrtc",
        "curand",
        "cusolver",
        "cudaexecutionprovider",
        "onnxruntime_providers_cuda",
        "dll load failed",
        "could not load library",
    )
    return any(m in msg for m in markers)


@dataclass
class AppSettings:
    """Persistent user preferences stored under %LOCALAPPDATA%\\Dub by OP\\settings.json."""

    active_stt_model: str = "sensevoice-small-int8"
    active_separator_model: str = "mdx-uvr-kim-vocal-2"
    active_gender_model: str = "ecapa-tdnn-gender"
    active_offline_translator_model: str = ""
    active_translation_provider: str = "gemini"
    source_language: str = "auto"
    target_language: str = "km"
    voice_mode: str = "dual"  # "dual" | "male_only" | "female_only"
    male_voice: str = "km-KH-PisethNeural"
    female_voice: str = "km-KH-SreymomNeural"
    use_vocal_separation: bool = True
    auto_detect_gender: bool = True
    force_cpu: bool = False
    preferred_encoder: str = "auto"  # auto | nvenc | qsv | amf | libx264
    ffmpeg_custom_path: str = ""
    tts_base_speed: float = 1.08
    tts_max_speed: float = 1.60
    # TTS engine selection: "edge" (existing direct engine) | "edge_warp" (Cloudflare WARP proxy)
    active_tts_engine: str = "edge"
    # Edge TTS (WARP) options; blank proxy/cache/cli values fall back to env/defaults.
    tts_warp_proxy: str = ""
    tts_warp_direct: bool = False
    tts_warp_concurrency: int = 12
    tts_warp_chunk_chars: int = 1200
    tts_warp_cache_dir: str = ""
    tts_warp_use_cache: bool = True
    tts_warp_reconnect: bool = True
    tts_warp_max_reconnects: int = 2
    tts_warp_warp_cli: str = ""
    tts_warp_rate: str = "+0%"
    tts_warp_pitch: str = "+0Hz"
    tts_warp_volume: str = "+0%"
    # Egress pool: e.g. "warp-1=socks5://127.0.0.1:40000, chrome-bridge" (blank = legacy proxy/direct).
    tts_warp_egresses: str = ""
    tts_warp_per_egress_concurrency: int = 8
    tts_warp_bridge_batch: bool = False
    ducking_enabled: bool = True
    ducking_threshold_db: float = -24.0
    ducking_ratio: float = 6.0
    loudnorm_target_lufs: float = -16.0
    custom_openai_base_url: str = "https://api.openai.com/v1"
    custom_openai_model: str = "gpt-4o-mini"
    local_web_base_url: str = "http://127.0.0.1:8000"
    local_web_model: str = "gemini-2.5-flash"
    local_web_browser: str = "auto"
    gemini_model: str = "gemini-3.8-flash"
    openai_model: str = "gpt-4o-mini"
    # Local Open-Source AI Gateways (9Router port 20128 & Gemini Web2API port 8007)
    gateway_9router_endpoint: str = "http://127.0.0.1:20128/v1"
    gateway_9router_translate_model: str = ""
    gateway_9router_asr_model: str = ""
    gateway_9router_api_key: str = ""
    gateway_gemini_web2api_endpoint: str = "http://127.0.0.1:8007/v1"
    gateway_gemini_web2api_translate_model: str = "gemini-auto"
    gateway_gemini_web2api_asr_model: str = "gemini-auto"
    gateway_gemini_web2api_api_key: str = ""
    last_project_id: str = ""
    window_geometry: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def get_gateway_settings(self, gateway_id: str) -> Dict[str, str]:
        gid = (gateway_id or "").strip().lower()
        if gid in ("9router", "gateway:9router"):
            return {
                "endpoint": self.gateway_9router_endpoint or "http://127.0.0.1:20128/v1",
                "translate_model": self.gateway_9router_translate_model or "",
                "asr_model": self.gateway_9router_asr_model or "",
                "api_key": self.gateway_9router_api_key or "",
            }
        if gid in ("gemini_web2api", "gemini-web2api", "gateway:gemini_web2api"):
            return {
                "endpoint": self.gateway_gemini_web2api_endpoint or "http://127.0.0.1:8007/v1",
                "translate_model": self.gateway_gemini_web2api_translate_model or "gemini-auto",
                "asr_model": self.gateway_gemini_web2api_asr_model or "gemini-auto",
                "api_key": self.gateway_gemini_web2api_api_key or "",
            }
        raise ValueError(f"Unknown gateway id: {gateway_id}")

    def set_gateway_settings(
        self,
        gateway_id: str,
        *,
        endpoint: Optional[str] = None,
        translate_model: Optional[str] = None,
        asr_model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        gid = (gateway_id or "").strip().lower()
        if gid in ("9router", "gateway:9router"):
            if endpoint is not None:
                self.gateway_9router_endpoint = endpoint.strip() or "http://127.0.0.1:20128/v1"
            if translate_model is not None:
                self.gateway_9router_translate_model = translate_model.strip()
            if asr_model is not None:
                self.gateway_9router_asr_model = asr_model.strip()
            if api_key is not None:
                self.gateway_9router_api_key = api_key.strip()
            return
        if gid in ("gemini_web2api", "gemini-web2api", "gateway:gemini_web2api"):
            if endpoint is not None:
                self.gateway_gemini_web2api_endpoint = endpoint.strip() or "http://127.0.0.1:8007/v1"
            if translate_model is not None:
                self.gateway_gemini_web2api_translate_model = translate_model.strip() or "gemini-auto"
            if asr_model is not None:
                self.gateway_gemini_web2api_asr_model = asr_model.strip() or "gemini-auto"
            if api_key is not None:
                self.gateway_gemini_web2api_api_key = api_key.strip()
            return
        raise ValueError(f"Unknown gateway id: {gateway_id}")

    @classmethod
    def load(cls, path: Path) -> "AppSettings":
        if not path.exists():
            settings = cls()
            settings.save(path)
            return settings
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            known = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in raw.items() if k in known}
            # Old builds persisted the conservative 4/4 concurrency defaults.
            # There is no settings UI for these, so upgrade the legacy values.
            if filtered.get("tts_warp_concurrency") == 4:
                filtered["tts_warp_concurrency"] = 12
            if filtered.get("tts_warp_per_egress_concurrency") == 4:
                filtered["tts_warp_per_egress_concurrency"] = 8
            # Bridge batching was enabled by default in an earlier build; live
            # Khmer benchmarks showed per-line requests are much faster.
            if filtered.get("tts_warp_bridge_batch") is True:
                filtered["tts_warp_bridge_batch"] = False
            return cls(**filtered)
        except Exception as exc:
            logger.warning("Failed to load settings from %s (%s); using defaults.", path, exc)
            return cls()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


class ModelMemoryRegistry:
    """Tracks loaded heavy AI engines and auto-unloads inactive models to reclaim RAM/VRAM."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._slots: Dict[str, tuple[str, Callable[[], None]]] = {}

    def register(self, slot: str, model_id: str, unload_fn: Callable[[], None]) -> None:
        with self._lock:
            existing = self._slots.get(slot)
            if existing is not None and existing[0] != model_id:
                self._unload_entry(slot, existing[0], existing[1])
            self._slots[slot] = (model_id, unload_fn)

    def unload_slot(self, slot: str) -> None:
        with self._lock:
            existing = self._slots.pop(slot, None)
            if existing is not None:
                self._unload_entry(slot, existing[0], existing[1])

    def unload_except(self, keep_slot: str) -> None:
        """Unload all other heavy slots (useful on low-RAM/VRAM systems before loading a heavy model)."""
        with self._lock:
            to_drop = [s for s in list(self._slots.keys()) if s != keep_slot]
            for slot in to_drop:
                existing = self._slots.pop(slot, None)
                if existing is not None:
                    self._unload_entry(slot, existing[0], existing[1])

    def unload_all(self) -> None:
        with self._lock:
            for slot, (model_id, fn) in list(self._slots.items()):
                self._unload_entry(slot, model_id, fn)
            self._slots.clear()

    def active_models(self) -> Dict[str, str]:
        with self._lock:
            return {slot: entry[0] for slot, entry in self._slots.items()}

    @staticmethod
    def _unload_entry(slot: str, model_id: str, unload_fn: Callable[[], None]) -> None:
        logger.info("Auto-unloading inactive model [%s]: %s", slot, model_id)
        try:
            unload_fn()
        except Exception as exc:
            logger.debug("Error unloading %s (%s): %s", slot, model_id, exc)
        gc.collect()
        if "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass


def configure_logging(logs_dir: Path) -> Path:
    """Configure rotating file + console logging for crash diagnostics."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "dub_by_op.log"
    root_logger = logging.getLogger("dub_by_op")
    root_logger.setLevel(logging.INFO)
    if not root_logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)
        if sys.stdout is not None and getattr(sys.stdout, "name", "") != os.devnull:
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            root_logger.addHandler(sh)
    return log_path


GLOBAL_MEMORY_REGISTRY = ModelMemoryRegistry()
