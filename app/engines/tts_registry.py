# app/engines/tts_registry.py
"""TTS engine registry and factory: existing direct Edge TTS + new Edge TTS (WARP)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.config import AppSettings
from app.engines import edge_bridge
from app.engines.edge_tts_engine import EdgeTTSEngine
from app.engines.edge_warp_tts_engine import (
    DEFAULT_CACHE_DIR,
    DISPLAY_NAME as EDGE_WARP_DISPLAY_NAME,
    ENGINE_ID as EDGE_WARP_ENGINE_ID,
    EdgeWarpConfig,
    EdgeWarpTTSEngine,
    resolve_proxy,
)

DEFAULT_TTS_ENGINE_ID = "edge"

_ALIASES = {
    "edge": "edge",
    "edge_tts": "edge",
    "edge-tts": "edge",
    "direct": "edge",
    "edge_warp": "edge_warp",
    "edge-warp": "edge_warp",
    "edge_warp_tts": "edge_warp",
    "warp": "edge_warp",
}


@dataclass(frozen=True)
class TTSEngineSpec:
    """Descriptor shown in UI/CLI/readiness labels."""

    id: str
    display_name: str
    description: str
    uses_warp_proxy: bool = False


_REGISTRY: Dict[str, TTSEngineSpec] = {}
_FACTORIES: Dict[str, Callable[..., EdgeTTSEngine]] = {}


def register_tts_engine(
    spec: TTSEngineSpec,
    factory: Callable[..., EdgeTTSEngine],
) -> None:
    _REGISTRY[spec.id] = spec
    _FACTORIES[spec.id] = factory


def normalize_tts_engine_id(engine_id: Optional[str]) -> str:
    """Canonical engine id; unknown/blank values fall back to the untouched Edge engine."""
    key = str(engine_id or "").strip().lower()
    return _ALIASES.get(key, DEFAULT_TTS_ENGINE_ID)


def list_tts_engines() -> List[TTSEngineSpec]:
    return list(_REGISTRY.values())


def get_tts_engine_spec(engine_id: Optional[str]) -> TTSEngineSpec:
    return _REGISTRY[normalize_tts_engine_id(engine_id)]


def _create_edge_engine(
    cache_dir: Path,
    settings: AppSettings,
    project_store: Any = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EdgeTTSEngine:
    return EdgeTTSEngine(
        cache_dir=cache_dir,
        base_speed=settings.tts_base_speed,
        max_speed=settings.tts_max_speed,
        custom_ffmpeg=settings.ffmpeg_custom_path,
        project_store=project_store,
    )


def _create_edge_warp_engine(
    cache_dir: Path,
    settings: AppSettings,
    project_store: Any = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EdgeTTSEngine:
    config_text = str(settings.tts_warp_cache_dir or "").strip()
    chunk_cache_dir = Path(config_text).expanduser() if config_text else Path(DEFAULT_CACHE_DIR)
    config = EdgeWarpConfig(
        # Empty settings value means: WARP_PROXY env if set, otherwise the 127.0.0.1:40000 default.
        proxy=resolve_proxy(settings.tts_warp_proxy or None, None),
        direct=bool(settings.tts_warp_direct),
        concurrency=settings.tts_warp_concurrency,
        chunk_chars=settings.tts_warp_chunk_chars,
        cache_dir=chunk_cache_dir,
        use_cache=bool(settings.tts_warp_use_cache),
        reconnect=bool(settings.tts_warp_reconnect),
        max_reconnects=settings.tts_warp_max_reconnects,
        warp_cli=settings.tts_warp_warp_cli or "",
        rate=settings.tts_warp_rate or "+0%",
        pitch=settings.tts_warp_pitch or "+0Hz",
        volume=settings.tts_warp_volume or "+0%",
        egresses=str(getattr(settings, "tts_warp_egresses", "") or ""),
        per_egress_concurrency=int(
            getattr(settings, "tts_warp_per_egress_concurrency", 8) or 8
        ),
        bridge_batch=bool(getattr(settings, "tts_warp_bridge_batch", False)),
    )
    # Start the bridge hub as soon as the WARP engine is constructed so an
    # already-open bridge Chrome profile can reconnect before the first run.
    # maybe_autostart is a no-op under pytest unless explicitly enabled.
    try:
        edge_bridge.maybe_autostart()
    except Exception:
        pass
    return EdgeWarpTTSEngine(
        cache_dir=cache_dir,
        base_speed=settings.tts_base_speed,
        max_speed=settings.tts_max_speed,
        custom_ffmpeg=settings.ffmpeg_custom_path,
        project_store=project_store,
        config=config,
        log_fn=log_fn,
    )


def create_tts_engine(
    engine_id: Optional[str],
    *,
    cache_dir: Path,
    settings: AppSettings,
    project_store: Any = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EdgeTTSEngine:
    """Instantiate the selected TTS engine without touching the other engine's code path."""
    canonical = normalize_tts_engine_id(engine_id)
    factory = _FACTORIES[canonical]
    return factory(
        cache_dir=Path(cache_dir),
        settings=settings,
        project_store=project_store,
        log_fn=log_fn,
    )


register_tts_engine(
    TTSEngineSpec(
        id="edge",
        display_name="Edge TTS",
        description="Existing direct Edge TTS WebSocket engine (unchanged default).",
        uses_warp_proxy=False,
    ),
    _create_edge_engine,
)

register_tts_engine(
    TTSEngineSpec(
        id=EDGE_WARP_ENGINE_ID,
        display_name=EDGE_WARP_DISPLAY_NAME,
        description="Edge TTS through Cloudflare One Client local proxy (SOCKS5).",
        uses_warp_proxy=True,
    ),
    _create_edge_warp_engine,
)
