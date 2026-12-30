# app/engines/edge_warp_tts_engine.py
"""Edge TTS through Cloudflare One Client (WARP) local proxy.

Standalone client + dubbing engine adapter + CLI:
  * SOCKS5 via WARP "Local proxy" mode (default socks5://127.0.0.1:40000)
  * sentence-aware chunking, bounded concurrency, retries with jitter/Retry-After
  * serialized WARP reconnect recovery via warp-cli
  * per-chunk on-disk cache (.tts_cache/<sha256>.mp3) with atomic writes
  * voice listing through the same proxy connector
  * direct mode (--no-proxy) fallback

The existing direct EdgeTTSEngine in edge_tts_engine.py is untouched and remains
the default engine; this module is a separate, selectable engine ("edge_warp").
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import email.utils
import hashlib
import importlib.metadata
import logging
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import aiohttp
import edge_tts
from aiohttp_socks import ProxyConnector

from app.core.models import DubSegment, StrictVoiceLock, VoiceCatalog
from app.engines.edge_tts_engine import (
    MIN_SUCCESS_RATE,
    EdgeTTSEngine,
    compute_tts_cache_key,
    verify_success_rate,
)

logger = logging.getLogger("dub_by_op.edge_warp_tts")

ENGINE_ID = "edge_warp"
DISPLAY_NAME = "Edge TTS (WARP)"

DEFAULT_PROXY = "socks5://127.0.0.1:40000"
TRACE_URL = "https://www.cloudflare.com/cdn-cgi/trace"

DEFAULT_VOICE = "en-US-AriaNeural"
DEFAULT_CONCURRENCY = 4
MAX_CONCURRENCY = 8
DEFAULT_CHUNK_CHARS = 1200
MIN_CHUNK_CHARS = 100
MAX_CHUNK_CHARS = 1200

DEFAULT_RETRIES = 5
DEFAULT_RETRY_BASE = 1.5
MAX_RETRY_DELAY = 30.0
MAX_RETRY_AFTER_DELAY = 120.0
JITTER_MIN = 0.7
JITTER_MAX = 1.3

DEFAULT_MAX_RECONNECTS = 2
RECONNECT_COOLDOWN = 45.0
RECONNECT_DISCONNECT_WAIT = 2.0
RECONNECT_POLL_TIMEOUT = 20.0

DEFAULT_CACHE_DIR = Path(".tts_cache")
DEFAULT_CONNECT_TIMEOUT = 15
DEFAULT_RECEIVE_TIMEOUT = 90
DEFAULT_PROXY_CHECK_TIMEOUT = 1.5

WARP_CLI_FALLBACK = r"C:\Program Files\Cloudflare\Cloudflare WARP\warp-cli.exe"
WARP_CLI_MISSING_MESSAGE = (
    "warp-cli was not found, so WARP cannot be reconnected automatically. "
    "Open Cloudflare One Client, click Disconnect then Connect, and rerun "
    "(cached chunks will be reused)."
)

WARP_PROXY_GUIDANCE = (
    "Open Cloudflare One Client (WARP) -> Connected, Mode = Local proxy, "
    "or use direct mode (--no-proxy / tts_warp_direct=true)."
)

_SENTENCE_END_RE = re.compile(r"(?<=[.!?。！？…；;។៕])\s*")
_SPACE_RE = re.compile(r"[ \t]+")


class EdgeWarpError(RuntimeError):
    """Base error for the WARP Edge TTS engine."""


class EdgeWarpConfigError(EdgeWarpError, ValueError):
    """Invalid proxy/URL configuration."""


class EdgeWarpProxyError(EdgeWarpError):
    """Local WARP proxy is not reachable."""


class EdgeWarpSynthesisError(EdgeWarpError):
    """One or more chunks failed after all retries/recovery."""

    def __init__(self, failures: Sequence[Tuple[int, BaseException]], total_chunks: int) -> None:
        self.failures: List[Tuple[int, BaseException]] = list(failures)
        self.total_chunks = int(total_chunks)
        shown = "; ".join(
            f"chunk {idx}: {describe_error(exc)}" for idx, exc in self.failures[:4]
        )
        if len(self.failures) > 4:
            shown += f"; ... (+{len(self.failures) - 4} more)"
        super().__init__(
            f"{len(self.failures)}/{self.total_chunks} chunk(s) failed: {shown}"
        )


def normalize_proxy(proxy: str) -> str:
    """Normalize a SOCKS proxy URL; remote DNS is requested by rdns=True."""
    value = str(proxy or "").strip()
    if not value:
        return DEFAULT_PROXY
    if value.startswith("socks5h://"):
        value = "socks5://" + value[len("socks5h://") :]
    elif "://" not in value:
        value = "socks5://" + value
    return value


def resolve_proxy(proxy: Optional[str] = None, config_proxy: Optional[str] = None) -> str:
    """Resolve proxy: explicit option > config > WARP_PROXY env > built-in default."""
    for candidate in (proxy, config_proxy):
        if candidate is not None and str(candidate).strip():
            return normalize_proxy(str(candidate))
    env_proxy = (os.environ.get("WARP_PROXY") or "").strip()
    if env_proxy:
        return normalize_proxy(env_proxy)
    return DEFAULT_PROXY


def proxy_host_port(proxy: str) -> Tuple[str, int]:
    normalized = normalize_proxy(proxy)
    parsed = urlsplit(normalized)
    host = parsed.hostname or "127.0.0.1"
    try:
        port = parsed.port
    except ValueError as exc:
        raise EdgeWarpConfigError(f"Invalid proxy URL port: {proxy!r}") from exc
    if not port:
        raise EdgeWarpConfigError(f"Proxy URL is missing a port: {proxy!r}")
    return host, int(port)


def proxy_not_reachable_message(proxy: str) -> str:
    try:
        host, port = proxy_host_port(proxy)
        where = f"{host}:{port}"
    except Exception:
        where = str(proxy)
    return (
        f"WARP local proxy is not reachable at {where}. "
        f"{WARP_PROXY_GUIDANCE} Proxy configured: {proxy}"
    )


def proxy_port_open(proxy: str, timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT) -> bool:
    """TCP-check the local proxy port without sending any traffic through it."""
    try:
        host, port = proxy_host_port(proxy)
    except Exception:
        return False
    try:
        with socket.create_connection((host, port), timeout=max(0.05, float(timeout))):
            return True
    except OSError:
        return False


def require_proxy_port(proxy: str, timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT) -> None:
    if not proxy_port_open(proxy, timeout=timeout):
        raise EdgeWarpProxyError(proxy_not_reachable_message(proxy))


def get_edge_tts_version() -> str:
    try:
        return importlib.metadata.version("edge-tts")
    except Exception:
        return str(getattr(edge_tts, "__version__", "unknown"))


def find_warp_cli(preferred: str = "") -> Optional[str]:
    """Locate warp-cli: explicit path, PATH, then the default Windows install path."""
    candidates: List[str] = []
    if preferred:
        candidates.append(preferred)
    which = shutil.which("warp-cli")
    if which:
        candidates.append(which)
    candidates.append(WARP_CLI_FALLBACK)
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return str(path)
    return None


def make_connector(proxy: str, limit: int) -> ProxyConnector:
    """Build the one shared SOCKS5 connector used by all Communicate calls in a run."""
    normalized = normalize_proxy(proxy)
    return ProxyConnector.from_url(normalized, rdns=True, limit=max(1, int(limit)))


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Extract Retry-After (seconds or HTTP-date) from a 429 error, if present."""
    status = exception_status(exc)
    if status != 429:
        return None
    headers = getattr(exc, "headers", None)
    if not headers:
        return None
    value = None
    try:
        for key, raw in headers.items():
            if str(key).lower() == "retry-after":
                value = raw
                break
    except Exception:
        value = None
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(text)
            if when.tzinfo is None:
                when = when.replace(tzinfo=datetime.timezone.utc)
            seconds = (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        except Exception:
            return None
    return max(0.0, seconds)


def retry_delay(exc: BaseException, attempt: int, base: float = DEFAULT_RETRY_BASE) -> float:
    """Backoff: base * 2^(attempt-1), capped at 30s, jitter 0.7-1.3; 429 honors Retry-After."""
    retry_after = retry_after_seconds(exc)
    if retry_after is not None:
        return min(MAX_RETRY_AFTER_DELAY, retry_after)
    exponent = max(0, int(attempt) - 1)
    raw = min(MAX_RETRY_DELAY, max(0.0, float(base)) * (2 ** exponent))
    jittered = raw * random.uniform(JITTER_MIN, JITTER_MAX)
    return min(MAX_RETRY_DELAY, max(0.0, jittered))


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    depth = 0
    while current is not None and id(current) not in seen and depth < 8:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__
        depth += 1


def exception_status(exc: BaseException) -> Optional[int]:
    for item in _exception_chain(exc):
        status = getattr(item, "status", None)
        if isinstance(status, int):
            return status
    return None


def _exception_close_code(exc: BaseException) -> Optional[int]:
    for item in _exception_chain(exc):
        for attr in ("close_code", "code"):
            code = getattr(item, attr, None)
            if isinstance(code, int):
                return code
    return None


def describe_error(exc: BaseException) -> str:
    status = exception_status(exc)
    name = type(exc).__name__
    message = str(exc).strip().replace("\n", " ")
    if status is not None:
        prefix = f"HTTP {status} {name}"
    else:
        prefix = name
    text = f"{prefix}: {message}" if message else prefix
    return text[:400]


_RETRYABLE_STATUS = {403, 408, 409, 425, 429}


def is_retryable(exc: BaseException) -> bool:
    """403/429, timeouts, connection/network failures, and Edge TTS stream errors."""
    status = exception_status(exc)
    if status is not None:
        if status in _RETRYABLE_STATUS or status >= 500:
            return True
        return False
    for item in _exception_chain(exc):
        if isinstance(
            item,
            (
                asyncio.TimeoutError,
                TimeoutError,
                aiohttp.ClientError,
                ConnectionError,
                OSError,
                edge_tts.exceptions.EdgeTTSException,
            ),
        ):
            return True
    # Internal no-audio/stream errors and unknown transport-level failures are
    # treated like NoAudioReceived, matching the reference implementation.
    return True


def is_block_like(exc: BaseException) -> bool:
    """Errors that can mean WARP egress is blocked and a reconnect may help."""
    if exception_status(exc) == 403:
        return True
    if _exception_close_code(exc) == 1006:
        return True
    block_names = {
        "ConnectionClosedBeforeAudio",
        "NoAudioReceived",
        "IncompleteAudio",
    }
    return any(type(item).__name__ in block_names for item in _exception_chain(exc))


def looks_like_mp3(data: bytes) -> bool:
    if not data:
        return False
    if data.startswith(b"ID3"):
        return True
    return len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def split_chunks(text: str, max_chars: int = DEFAULT_CHUNK_CHARS) -> List[str]:
    """Sentence-aware chunks up to max_chars; empty/whitespace-only chunks skipped."""
    if not text:
        return []
    limit = max(1, int(max_chars))
    chunks: List[str] = []

    def _flush(buffer: List[str]) -> None:
        if buffer:
            joined = " ".join(buffer).strip()
            if joined:
                chunks.append(joined)
            buffer.clear()

    for paragraph in re.split(r"\n+", str(text)):
        paragraph = _SPACE_RE.sub(" ", paragraph).strip()
        if not paragraph:
            continue
        sentences = [s.strip() for s in _SENTENCE_END_RE.split(paragraph) if s and s.strip()]
        if not sentences:
            sentences = [paragraph]
        buffer: List[str] = []
        current_len = 0
        for sentence in sentences:
            if len(sentence) > limit:
                _flush(buffer)
                current_len = 0
                for start in range(0, len(sentence), limit):
                    piece = sentence[start : start + limit].strip()
                    if piece:
                        chunks.append(piece)
                continue
            extra = len(sentence) + (1 if buffer else 0)
            if buffer and current_len + extra > limit:
                _flush(buffer)
                current_len = 0
            buffer.append(sentence)
            current_len += len(sentence) + (1 if len(buffer) > 1 else 0)
        _flush(buffer)
    return [chunk for chunk in chunks if chunk.strip()]


def compute_chunk_cache_key(
    voice: str,
    rate: str,
    pitch: str,
    volume: str,
    text: str,
) -> str:
    """sha256(voice|rate|pitch|volume|text), exactly as documented for .tts_cache."""
    payload = "|".join([str(voice), str(rate), str(pitch), str(volume), str(text)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_cache_path(cache_dir: Path, key: str) -> Path:
    return Path(cache_dir) / f"{key}.mp3"


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write via a same-directory temp file and os.replace, cleaning temp on failure."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def read_cached_chunk(path: Path) -> Optional[bytes]:
    """Return cached MP3 bytes only when non-empty and header-valid; bad files are evicted."""
    target = Path(path)
    try:
        if not target.is_file():
            return None
        data = target.read_bytes()
    except OSError:
        return None
    if not data or not looks_like_mp3(data):
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return data


def filter_voices(voices: Sequence[Mapping[str, Any]], needle: str = "") -> List[Mapping[str, Any]]:
    """Case-insensitive substring filter across ShortName, Locale, Gender, FriendlyName."""
    query = str(needle or "").strip().lower()
    result: List[Mapping[str, Any]] = []
    for voice in voices:
        if not query:
            result.append(voice)
            continue
        haystack = " ".join(
            str(voice.get(field, "") or "")
            for field in ("ShortName", "Locale", "Gender", "FriendlyName", "Name")
        ).lower()
        if query in haystack:
            result.append(voice)
    return sorted(result, key=lambda item: str(item.get("ShortName", "")))


def _parse_trace(text: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for line in str(text).splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


async def trace_through(
    proxy: Optional[str],
    timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT * 10,
) -> Dict[str, str]:
    """GET Cloudflare's /cdn-cgi/trace and return its key=value pairs."""
    connector: Optional[ProxyConnector] = None
    session_kwargs: Dict[str, Any] = {}
    if proxy:
        connector = make_connector(proxy, limit=4)
        session_kwargs["connector"] = connector
        session_kwargs["connector_owner"] = False
    client_timeout = aiohttp.ClientTimeout(
        total=max(1.0, float(timeout)),
        connect=max(1.0, float(timeout)),
        sock_read=max(1.0, float(timeout)),
    )
    try:
        async with aiohttp.ClientSession(timeout=client_timeout, **session_kwargs) as session:
            async with session.get(
                TRACE_URL, headers={"User-Agent": "dub-by-op-edge-warp/1.0"}
            ) as response:
                if response.status != 200:
                    raise EdgeWarpError(f"Cloudflare trace returned HTTP {response.status}")
                body = await response.text(encoding="utf-8", errors="replace")
        return _parse_trace(body)
    finally:
        if connector is not None:
            try:
                await connector.close()
            except Exception:
                pass


async def check_warp_async(
    proxy: Optional[str] = None,
    direct: bool = False,
    proxy_timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT,
) -> Dict[str, Any]:
    """Self-test: TCP-check proxy, fetch trace, verify warp=on, report loc/colo/IP/version."""
    resolved = resolve_proxy(proxy, None)
    version = get_edge_tts_version()
    if direct:
        return {
            "mode": "direct",
            "proxy": None,
            "edge_tts_version": version,
            "ready": True,
        }
    host, port = proxy_host_port(resolved)
    result: Dict[str, Any] = {
        "mode": "proxy",
        "proxy": resolved,
        "host": host,
        "port": port,
        "edge_tts_version": version,
        "ready": False,
    }
    require_proxy_port(resolved, timeout=proxy_timeout)
    result["proxy_open"] = True
    trace = await trace_through(resolved)
    result.update(trace)
    result["warp"] = trace.get("warp", "")
    result["loc"] = trace.get("loc", "")
    result["colo"] = trace.get("colo", "")
    result["ip"] = trace.get("ip", "")
    result["ready"] = result["warp"] == "on"
    return result


async def list_voices_async(
    filter_text: str = "",
    proxy: Optional[str] = None,
    direct: bool = False,
    proxy_timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT,
) -> List[Mapping[str, Any]]:
    """List Edge voices through the proxy connector (or direct), with optional substring filter."""
    resolved = resolve_proxy(proxy, None)
    connector: Optional[ProxyConnector] = None
    try:
        if direct:
            voices = await edge_tts.list_voices()
        else:
            require_proxy_port(resolved, timeout=proxy_timeout)
            connector = make_connector(resolved, limit=DEFAULT_CONCURRENCY * 2 + 4)
            voices = await edge_tts.list_voices(connector=connector)
        return filter_voices(voices, filter_text)
    finally:
        if connector is not None:
            try:
                await connector.close()
            except Exception:
                pass


@dataclass
class EdgeWarpConfig:
    proxy: str = field(default_factory=lambda: resolve_proxy(None, None))
    direct: bool = False
    concurrency: int = DEFAULT_CONCURRENCY
    chunk_chars: int = DEFAULT_CHUNK_CHARS
    retries: int = DEFAULT_RETRIES
    retry_base: float = DEFAULT_RETRY_BASE
    cache_dir: Path = field(default_factory=lambda: Path(DEFAULT_CACHE_DIR))
    use_cache: bool = True
    reconnect: bool = True
    max_reconnects: int = DEFAULT_MAX_RECONNECTS
    reconnect_cooldown: float = RECONNECT_COOLDOWN
    warp_cli: str = ""
    rate: str = "+0%"
    pitch: str = "+0Hz"
    volume: str = "+0%"
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT
    receive_timeout: int = DEFAULT_RECEIVE_TIMEOUT
    proxy_check_timeout: float = DEFAULT_PROXY_CHECK_TIMEOUT
    trace_timeout: float = 15.0

    def __post_init__(self) -> None:
        self.proxy = normalize_proxy(self.proxy)
        self.direct = bool(self.direct)
        self.concurrency = max(1, min(MAX_CONCURRENCY, int(self.concurrency)))
        self.chunk_chars = max(MIN_CHUNK_CHARS, min(MAX_CHUNK_CHARS, int(self.chunk_chars)))
        self.retries = max(1, int(self.retries))
        self.retry_base = max(0.0, float(self.retry_base))
        self.cache_dir = Path(self.cache_dir) if str(self.cache_dir) else Path(DEFAULT_CACHE_DIR)
        self.use_cache = bool(self.use_cache)
        self.reconnect = bool(self.reconnect)
        self.max_reconnects = max(0, int(self.max_reconnects))
        self.reconnect_cooldown = max(0.0, float(self.reconnect_cooldown))
        self.warp_cli = str(self.warp_cli or "")
        self.rate = str(self.rate or "+0%")
        self.pitch = str(self.pitch or "+0Hz")
        self.volume = str(self.volume or "+0%")
        self.connect_timeout = max(1, int(self.connect_timeout))
        self.receive_timeout = max(1, int(self.receive_timeout))
        self.proxy_check_timeout = max(0.05, float(self.proxy_check_timeout))
        self.trace_timeout = max(1.0, float(self.trace_timeout))


@dataclass
class SynthesisResult:
    audio: bytes = field(repr=False)
    chunks: int
    cached: int
    network: int
    retries: int
    reconnects: int
    elapsed_sec: float
    out_path: Optional[Path] = None

    @property
    def size_bytes(self) -> int:
        return len(self.audio)


@dataclass
class _RunState:
    total: int
    reconnects: int = 0
    retries: int = 0
    warp_verified_on: bool = False
    reconnect_hint: str = ""
    reconnect_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class EdgeWarpClient:
    """Low-level text -> MP3 client using Edge TTS over the WARP SOCKS5 connector."""

    def __init__(
        self,
        config: Optional[EdgeWarpConfig] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or EdgeWarpConfig()
        self._log_fn = log_fn
        self._last_reconnect_monotonic: float = 0.0
        self.last_result: Optional[SynthesisResult] = None

    def _log(self, message: str) -> None:
        if self._log_fn is not None:
            try:
                self._log_fn(message)
            except Exception:
                logger.info("%s", message)
        else:
            logger.info("%s", message)

    def preflight(self) -> None:
        """Refuse to synthesize when proxy mode is selected but the local port is closed."""
        if self.config.direct:
            return
        require_proxy_port(self.config.proxy, timeout=self.config.proxy_check_timeout)

    async def check_async(self) -> Dict[str, Any]:
        return await check_warp_async(
            proxy=self.config.proxy,
            direct=self.config.direct,
            proxy_timeout=self.config.proxy_check_timeout,
        )

    async def list_voices_async(self, filter_text: str = "") -> List[Mapping[str, Any]]:
        return await list_voices_async(
            filter_text=filter_text,
            proxy=self.config.proxy,
            direct=self.config.direct,
            proxy_timeout=self.config.proxy_check_timeout,
        )

    def _prosody(
        self,
        rate: Optional[str],
        pitch: Optional[str],
        volume: Optional[str],
    ) -> Tuple[str, str, str]:
        return (
            self.config.rate if rate in (None, "") else str(rate),
            self.config.pitch if pitch in (None, "") else str(pitch),
            self.config.volume if volume in (None, "") else str(volume),
        )

    async def _stream_once(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        connector: Optional[ProxyConnector],
    ) -> bytes:
        kwargs: Dict[str, Any] = {
            "voice": voice,
            "rate": rate,
            "pitch": pitch,
            "volume": volume,
            "connect_timeout": self.config.connect_timeout,
            "receive_timeout": self.config.receive_timeout,
            "max_retries": 0,
        }
        # Never pass proxy= together with connector=; direct mode passes neither.
        if connector is not None:
            kwargs["connector"] = connector
        communicate = edge_tts.Communicate(text, **kwargs)
        audio = bytearray()
        async for message in communicate.stream():
            if message.get("type") == "audio":
                data = message.get("data") or b""
                if data:
                    audio.extend(data)
        if not audio:
            raise edge_tts.exceptions.NoAudioReceived("Service returned no audio data")
        return bytes(audio)

    async def _run_warp_cli(self, cli: str, action: str, timeout: float = 25.0) -> bool:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = await asyncio.create_subprocess_exec(
                cli,
                action,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
        except (FileNotFoundError, OSError) as exc:
            self._log(f"warp-cli {action} could not start: {exc}")
            return False
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
            self._log(f"warp-cli {action} timed out after {timeout:.0f}s")
            return False
        if proc.returncode != 0:
            detail = (stderr or stdout or b"").decode("utf-8", errors="replace").strip()
            if detail:
                self._log(f"warp-cli {action} failed (exit {proc.returncode}): {detail[:240]}")
            else:
                self._log(f"warp-cli {action} failed (exit {proc.returncode})")
            return False
        return True

    async def _poll_warp_on(self, timeout: float = RECONNECT_POLL_TIMEOUT) -> bool:
        """Poll trace until warp=on or timeout; used only during reconnect recovery."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        first = True
        last_error = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sleep_for = min(1.5 if first else 2.0, remaining)
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            first = False
            if time.monotonic() > deadline + 0.25:
                break
            try:
                trace = await trace_through(
                    self.config.proxy,
                    timeout=min(8.0, max(2.0, self.config.trace_timeout)),
                )
            except Exception as exc:
                last_error = describe_error(exc)
                continue
            if trace.get("warp") == "on":
                self._log(
                    "WARP reconnect OK: warp=on "
                    f"loc={trace.get('loc', '?')} ip={trace.get('ip', '?')}"
                )
                return True
            last_error = f"warp={trace.get('warp', '?')}"
        self._log(
            f"WARP reconnect not confirmed within {timeout:.0f}s "
            f"({last_error or 'trace unavailable'}); ensuring WARP stays connected."
        )
        return False

    async def _ensure_warp_connected(self, cli: Optional[str] = None) -> bool:
        """Leave WARP connected even when a reconnect attempt could not be confirmed."""
        if self.config.direct:
            return True
        try:
            trace = await trace_through(
                self.config.proxy,
                timeout=min(8.0, max(2.0, self.config.trace_timeout)),
            )
            if trace.get("warp") == "on":
                return True
        except Exception:
            pass
        cli = cli or find_warp_cli(self.config.warp_cli)
        if not cli:
            self._log(WARP_CLI_MISSING_MESSAGE)
            return False
        self._log("WARP not confirmed on; issuing 'warp-cli connect' so it is left connected...")
        if not await self._run_warp_cli(cli, "connect"):
            await self._run_warp_cli(cli, "connect")
        return await self._poll_warp_on(RECONNECT_POLL_TIMEOUT)

    async def _reconnect_warp(self, cli: str) -> bool:
        await self._run_warp_cli(cli, "disconnect")
        await asyncio.sleep(RECONNECT_DISCONNECT_WAIT)
        if not await self._run_warp_cli(cli, "connect"):
            await self._run_warp_cli(cli, "connect")
        return await self._poll_warp_on(RECONNECT_POLL_TIMEOUT)

    async def _maybe_reconnect_warp(self, state: _RunState) -> Tuple[bool, str]:
        """Serialize WARP reconnects with lock + cooldown + per-run cap."""
        async with state.reconnect_lock:
            if state.reconnects >= self.config.max_reconnects:
                return False, (
                    f"maximum WARP reconnects ({self.config.max_reconnects}) reached for this run"
                )
            now = time.monotonic()
            if (
                self._last_reconnect_monotonic > 0.0
                and (now - self._last_reconnect_monotonic) < self.config.reconnect_cooldown
            ):
                remaining = self.config.reconnect_cooldown - (now - self._last_reconnect_monotonic)
                return False, f"WARP reconnect cooldown active ({remaining:.0f}s remaining)"
            cli = find_warp_cli(self.config.warp_cli)
            if not cli:
                state.reconnect_hint = WARP_CLI_MISSING_MESSAGE
                self._log(WARP_CLI_MISSING_MESSAGE)
                return False, WARP_CLI_MISSING_MESSAGE

            self._last_reconnect_monotonic = now
            state.reconnects += 1
            self._log(
                f"WARP block persists - reconnecting WARP "
                f"({state.reconnects}/{self.config.max_reconnects}) via warp-cli ..."
            )
            ok = await self._reconnect_warp(cli)
            state.warp_verified_on = ok
            if ok:
                state.reconnect_hint = ""
                return True, ""
            hint = (
                "WARP reconnect failed; open Cloudflare One Client and reconnect manually, "
                "then rerun (finished chunks are cached)."
            )
            state.reconnect_hint = hint
            # The reconnect routine already calls connect; confirm/repair so WARP is
            # never left disconnected after this run.
            if not await self._ensure_warp_connected(cli):
                state.warp_verified_on = False
            return False, hint

    async def _fetch_chunk(
        self,
        index: int,
        total: int,
        text: str,
        cache_path: Path,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        connector: Optional[ProxyConnector],
        semaphore: asyncio.Semaphore,
        state: _RunState,
        progress_cb: Optional[Callable[[int, int], None]],
    ) -> bytes:
        async with semaphore:
            started = time.perf_counter()
            last_exc: Optional[BaseException] = None
            for attempt in range(1, self.config.retries + 1):
                try:
                    audio = await self._stream_once(
                        text, voice, rate, pitch, volume, connector
                    )
                    if not audio or not looks_like_mp3(audio):
                        raise EdgeWarpError("Service returned audio without a valid MP3 header")
                    if self.config.use_cache:
                        write_bytes_atomic(cache_path, audio)
                    elapsed = time.perf_counter() - started
                    self._log(
                        f"[{index}/{total}] ok  {len(audio) / 1024:.0f} KB in {elapsed:.1f}s"
                    )
                    if progress_cb is not None:
                        try:
                            progress_cb(index, total)
                        except Exception:
                            pass
                    return audio
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt >= self.config.retries or not is_retryable(exc):
                        break
                    state.retries += 1
                    delay = retry_delay(exc, attempt, self.config.retry_base)
                    self._log(
                        f"[{index}/{total}] attempt {attempt}/{self.config.retries} failed "
                        f"({describe_error(exc)}) - retry in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)

            assert last_exc is not None
            if (
                self.config.reconnect
                and not self.config.direct
                and is_block_like(last_exc)
            ):
                ok, _reason = await self._maybe_reconnect_warp(state)
                if ok:
                    try:
                        audio = await self._stream_once(
                            text, voice, rate, pitch, volume, connector
                        )
                        if not audio or not looks_like_mp3(audio):
                            raise EdgeWarpError(
                                "Service returned audio without a valid MP3 header"
                            )
                        if self.config.use_cache:
                            write_bytes_atomic(cache_path, audio)
                        self._log(
                            f"[{index}/{total}] ok after WARP reconnect "
                            f"({len(audio) / 1024:.0f} KB)"
                        )
                        if progress_cb is not None:
                            try:
                                progress_cb(index, total)
                            except Exception:
                                pass
                        return audio
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        last_exc = exc
            hint = f" ({state.reconnect_hint})" if state.reconnect_hint else ""
            raise EdgeWarpError(f"chunk {index} failed: {describe_error(last_exc)}{hint}")

    async def _synthesize_core(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        run_state: Optional["_RunState"] = None,
        shared_connector: Optional[ProxyConnector] = None,
    ) -> SynthesisResult:
        started = time.perf_counter()
        rate, pitch, volume = self._prosody(rate, pitch, volume)
        voice = str(voice or "").strip() or DEFAULT_VOICE
        chunks = split_chunks(text, self.config.chunk_chars)
        if not chunks:
            raise ValueError("Input text is empty.")
        total = len(chunks)
        state = run_state if run_state is not None else _RunState(total=total)
        cache_paths = [
            chunk_cache_path(
                self.config.cache_dir,
                compute_chunk_cache_key(voice, rate, pitch, volume, chunk),
            )
            for chunk in chunks
        ]
        results: List[Optional[bytes]] = [None] * total
        pending: List[Tuple[int, str, Path]] = []
        cached_count = 0

        for idx, (chunk, cache_path) in enumerate(zip(chunks, cache_paths), start=1):
            cached = read_cached_chunk(cache_path) if self.config.use_cache else None
            if cached is not None:
                results[idx - 1] = cached
                cached_count += 1
                self._log(f"[{idx}/{total}] cache hit")
                if progress_cb is not None:
                    try:
                        progress_cb(idx, total)
                    except Exception:
                        pass
            else:
                pending.append((idx, chunk, cache_path))

        if pending:
            # Preflight only when network is actually needed; an all-cached rerun
            # must succeed instantly even if WARP is temporarily closed.
            self.preflight()
            connector: Optional[ProxyConnector] = shared_connector
            owns_connector = False
            if not self.config.direct and connector is None:
                # One shared connector for every chunk; limit = concurrency * 2 + 4.
                connector = make_connector(
                    self.config.proxy, limit=self.config.concurrency * 2 + 4
                )
                owns_connector = True
            semaphore = asyncio.Semaphore(self.config.concurrency)
            outcomes: List[Any] = []
            try:
                tasks = [
                    asyncio.create_task(
                        self._fetch_chunk(
                            idx,
                            total,
                            chunk,
                            cache_path,
                            voice,
                            rate,
                            pitch,
                            volume,
                            connector,
                            semaphore,
                            state,
                            progress_cb,
                        )
                    )
                    for idx, chunk, cache_path in pending
                ]
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if owns_connector and connector is not None:
                    try:
                        await connector.close()
                    except Exception:
                        pass
                if state.reconnects > 0 and not state.warp_verified_on:
                    async with state.reconnect_lock:
                        if not state.warp_verified_on:
                            try:
                                state.warp_verified_on = await self._ensure_warp_connected()
                            except Exception:
                                pass

            failures: List[Tuple[int, BaseException]] = []
            for (idx, _chunk, _cache_path), outcome in zip(pending, outcomes):
                if isinstance(outcome, BaseException):
                    failures.append((idx, outcome))
                elif isinstance(outcome, (bytes, bytearray)):
                    results[idx - 1] = bytes(outcome)
                else:
                    failures.append((idx, EdgeWarpError("chunk returned no audio")))
            if failures:
                raise EdgeWarpSynthesisError(failures, total)

        assembled = b"".join(chunk for chunk in results if chunk is not None)
        if len(assembled) == 0 or not looks_like_mp3(assembled):
            raise EdgeWarpError("Synthesized audio is empty or not a valid MP3 stream")
        elapsed = time.perf_counter() - started
        result = SynthesisResult(
            audio=assembled,
            chunks=total,
            cached=cached_count,
            network=total - cached_count,
            retries=state.retries,
            reconnects=state.reconnects,
            elapsed_sec=elapsed,
        )
        self.last_result = result
        return result

    async def synthesize_bytes_async(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        run_state: Optional["_RunState"] = None,
        shared_connector: Optional[ProxyConnector] = None,
    ) -> bytes:
        result = await self._synthesize_core(
            text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
            progress_cb=progress_cb,
            run_state=run_state,
            shared_connector=shared_connector,
        )
        return result.audio

    def synthesize_bytes(
        self,
        text: str,
        voice: str = DEFAULT_VOICE,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> bytes:
        return asyncio.run(
            self.synthesize_bytes_async(
                text, voice=voice, rate=rate, pitch=pitch, volume=volume, progress_cb=progress_cb
            )
        )

    async def synthesize_to_file_async(
        self,
        text: str,
        out_path: Path,
        voice: str = DEFAULT_VOICE,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> SynthesisResult:
        result = await self._synthesize_core(
            text, voice=voice, rate=rate, pitch=pitch, volume=volume, progress_cb=progress_cb
        )
        target = Path(out_path)
        write_bytes_atomic(target, result.audio)
        result.out_path = target
        self.last_result = result
        return result

    def synthesize_to_file(
        self,
        text: str,
        out_path: Path,
        voice: str = DEFAULT_VOICE,
        rate: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> SynthesisResult:
        return asyncio.run(
            self.synthesize_to_file_async(
                text,
                out_path,
                voice=voice,
                rate=rate,
                pitch=pitch,
                volume=volume,
                progress_cb=progress_cb,
            )
        )


class _WarpDubbingClient:
    """Adapts EdgeWarpClient to EdgeTTSEngine's client.synthesize_bytes(text, lock, retries=...)."""

    def __init__(self, client: EdgeWarpClient, enforce_khmer_prosody: bool = True) -> None:
        self._client = client
        self._enforce_khmer_prosody = bool(enforce_khmer_prosody)
        # Run-wide state + connector are attached by EdgeWarpTTSEngine.synthesize_segments_async.
        self.run_state: Optional["_RunState"] = None
        self.shared_connector: Optional[ProxyConnector] = None

    async def synthesize_bytes(
        self,
        text: str,
        lock: StrictVoiceLock,
        retries: int = 3,
    ) -> bytes:
        rate = self._client.config.rate
        pitch = self._client.config.pitch
        volume = self._client.config.volume
        if self._enforce_khmer_prosody and "km-kh" in str(lock.voice_id).lower():
            # Mirrors the existing Edge engine's Khmer prosody safety: non-default
            # prosody can yield empty audio from Microsoft's endpoint for Khmer.
            rate, pitch, volume = "+0%", "+0Hz", "+0%"
        return await self._client.synthesize_bytes_async(
            text,
            voice=lock.voice_id,
            rate=rate,
            pitch=pitch,
            volume=volume,
            run_state=self.run_state,
            shared_connector=self.shared_connector,
        )


class EdgeWarpTTSEngine(EdgeTTSEngine):
    """Dubbing engine with the exact EdgeTTSEngine interface, synthesized via WARP."""

    ENGINE_ID = ENGINE_ID
    DISPLAY_NAME = DISPLAY_NAME

    def __init__(
        self,
        cache_dir: Path,
        base_speed: float = 1.08,
        max_speed: float = 1.60,
        custom_ffmpeg: str = "",
        project_store=None,
        config: Optional[EdgeWarpConfig] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        enforce_khmer_prosody: bool = True,
    ) -> None:
        self.warp_config = config or EdgeWarpConfig()
        self.warp_client = EdgeWarpClient(self.warp_config, log_fn=log_fn)
        self._warp_dubbing_client = _WarpDubbingClient(
            self.warp_client, enforce_khmer_prosody
        )
        super().__init__(
            cache_dir=cache_dir,
            base_speed=base_speed,
            max_speed=max_speed,
            custom_ffmpeg=custom_ffmpeg,
            client=self._warp_dubbing_client,
            project_store=project_store,
        )

    def _preflight_if_needed(self) -> None:
        if not self.warp_config.direct:
            require_proxy_port(
                self.warp_config.proxy, timeout=self.warp_config.proxy_check_timeout
            )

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
        """Synthesize segments in bounded parallel (one shared connector per run).

        The inherited batch path joins 3-5 lines and often falls back 1-by-1 for Khmer
        when silence splitting cannot recover the exact clip count. WARP already provides
        chunking/retries per request, so this run synthesizes pending segments directly,
        `warp_config.concurrency` at a time, while keeping StrictVoiceLock, resume,
        SQLite checkpoints, progress, and the same success gate.
        """
        self._preflight_if_needed()
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        run_dir = Path(project_dub_root) / f"run_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)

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

        if pending_segs:
            concurrency = max(1, int(self.warp_config.concurrency))
            semaphore = asyncio.Semaphore(concurrency)
            progress_lock = asyncio.Lock()
            run_state = _RunState(total=len(pending_segs))
            shared_connector: Optional[ProxyConnector] = None
            if not self.warp_config.direct:
                shared_connector = make_connector(
                    self.warp_config.proxy, limit=concurrency * 2 + 4
                )
            self._warp_dubbing_client.run_state = run_state
            self._warp_dubbing_client.shared_connector = shared_connector

            async def _synthesize_one(seg: DubSegment, lock: StrictVoiceLock) -> None:
                nonlocal done_segs, succeeded
                if cancel_cb is not None and cancel_cb():
                    raise InterruptedError("Stopped by user")
                async with semaphore:
                    if cancel_cb is not None and cancel_cb():
                        raise InterruptedError("Stopped by user")
                    out_path = run_dir / f"seg_{seg.index + 1:04d}_{lock.gender}.mp3"
                    try:
                        path, dur = await self._synthesize_single_locked(seg, lock, out_path)
                        err = ""
                    except InterruptedError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        path = None
                        dur = 0.0
                        err = str(exc)
                text = (seg.translated_text or seg.source_text or "").strip()
                async with progress_lock:
                    done_segs += 1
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
                            except Exception as db_exc:  # noqa: BLE001
                                logger.debug("SQLite tts_clips checkpoint skipped: %s", db_exc)
                    else:
                        seg.tts_status = "error"
                        seg.error_message = err
                    if progress_cb:
                        pct = int(done_segs / max(1, total_segs) * 100)
                        progress_cb(
                            pct,
                            f"TTS {done_segs}/{total_segs} ({seg.gender} / {seg.voice_id})",
                        )
                    if on_checkpoint is not None:
                        try:
                            on_checkpoint()
                        except Exception:
                            pass

            cancelled = False
            try:
                outcomes = await asyncio.gather(
                    *[_synthesize_one(seg, locks[seg.id]) for seg in pending_segs],
                    return_exceptions=True,
                )
                for outcome in outcomes:
                    if isinstance(outcome, InterruptedError):
                        cancelled = True
                        break
                    if isinstance(outcome, BaseException):
                        raise outcome
            finally:
                self._warp_dubbing_client.run_state = None
                self._warp_dubbing_client.shared_connector = None
                if shared_connector is not None:
                    try:
                        await shared_connector.close()
                    except Exception:
                        pass
                if run_state.reconnects > 0 and not run_state.warp_verified_on:
                    try:
                        await self.warp_client._ensure_warp_connected()
                    except Exception:
                        pass
            if cancelled:
                raise InterruptedError("Stopped by user")

        ok_gate, rate = verify_success_rate(total_segs, succeeded, MIN_SUCCESS_RATE)
        if not ok_gate:
            remaining = max(0, total_segs - succeeded)
            raise RuntimeError(
                f"Edge TTS paused at {succeeded}/{total_segs} ({rate * 100:.1f}%). "
                f"All {succeeded} completed clip(s) were saved to SQLite — click '4. Generate Edge TTS' again to finish the remaining {remaining} line(s)."
            )
        return run_dir, rate

    def synthesize_single_segment(
        self,
        segment: DubSegment,
        project_dub_root: Path,
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        target_language: str = "km",
    ) -> Path:
        self._preflight_if_needed()
        return super().synthesize_single_segment(
            segment,
            project_dub_root,
            male_voice=male_voice,
            female_voice=female_voice,
            target_language=target_language,
        )

    async def check_async(self) -> Dict[str, Any]:
        return await self.warp_client.check_async()

    async def list_voices_async(self, filter_text: str = "") -> List[Mapping[str, Any]]:
        return await self.warp_client.list_voices_async(filter_text)


# --------------------------------------------------------------------------- CLI


def _setup_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.engines.edge_warp_tts_engine",
        description="Edge TTS through Cloudflare One Client (WARP) local proxy (SOCKS5).",
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize (UTF-8)")
    parser.add_argument("-f", "--file", help="Read UTF-8 text from file")
    parser.add_argument("-o", "--out", default="out.mp3", help="Output MP3 path (default: out.mp3)")
    parser.add_argument("-v", "--voice", default=DEFAULT_VOICE, help=f"Voice ShortName (default: {DEFAULT_VOICE})")
    parser.add_argument("--rate", default="+0%", help="Edge TTS rate, e.g. +10%% (default: +0%%)")
    parser.add_argument("--pitch", default="+0Hz", help="Edge TTS pitch, e.g. +0Hz (default: +0Hz)")
    parser.add_argument("--volume", default="+0%", help="Edge TTS volume (default: +0%%)")
    parser.add_argument(
        "--proxy",
        default=None,
        help=f"Proxy URL (default: WARP_PROXY env or {DEFAULT_PROXY})",
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="Direct mode (no proxy, no WARP reconnect)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Parallel chunks, 1-{MAX_CONCURRENCY} (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=DEFAULT_CHUNK_CHARS,
        help=f"Sentence-aware chunk size, {MIN_CHUNK_CHARS}-{MAX_CHUNK_CHARS} (default: {DEFAULT_CHUNK_CHARS})",
    )
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="Attempts per chunk (default: 5)")
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help=f"Chunk cache directory (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable per-chunk disk cache")
    parser.add_argument("--no-reconnect", action="store_true", help="Disable automatic WARP reconnect")
    parser.add_argument(
        "--max-reconnects",
        type=int,
        default=DEFAULT_MAX_RECONNECTS,
        help=f"Max WARP reconnects per run (default: {DEFAULT_MAX_RECONNECTS})",
    )
    parser.add_argument("--warp-cli", default="", help="Explicit path to warp-cli.exe (auto-detected by default)")
    parser.add_argument(
        "--check",
        "--self-test",
        dest="check",
        action="store_true",
        help="Self-test: TCP-check proxy, GET Cloudflare trace, verify warp=on",
    )
    parser.add_argument(
        "--list-voices",
        "--voices",
        dest="list_voices",
        nargs="?",
        const="",
        default=None,
        metavar="FILTER",
        help="List voices through the proxy, optional substring filter (e.g. km-KH)",
    )
    parser.add_argument("--version", action="version", version=f"edge-tts {get_edge_tts_version()}")
    return parser


def _print_check_result(result: Dict[str, Any]) -> int:
    print(f"edge-tts: {result.get('edge_tts_version', 'unknown')}")
    if result.get("mode") == "direct":
        print("mode: direct (proxy disabled)")
        print("OK: direct mode selected - WARP check skipped.")
        return 0
    print(f"mode: WARP local proxy ({result.get('proxy')})")
    print(f"local proxy {result.get('host')}:{result.get('port')}: open")
    print(
        "egress: "
        f"warp={result.get('warp', '?')} "
        f"loc={result.get('loc', '?')} "
        f"colo={result.get('colo', '?')} "
        f"ip={result.get('ip', '?')}"
    )
    if result.get("warp") == "on":
        print("OK: WARP local proxy is ready for Edge TTS.")
        return 0
    print(
        "ERROR: WARP egress is not on "
        f"(warp={result.get('warp', '?')}). Open Cloudflare One Client -> Connected, "
        "Mode = Local proxy, or toggle WARP off/on.",
        file=sys.stderr,
    )
    return 3


def _cmd_list_voices(args: argparse.Namespace, proxy: str) -> int:
    try:
        voices = asyncio.run(
            list_voices_async(
                filter_text=args.list_voices or "",
                proxy=proxy,
                direct=args.no_proxy,
            )
        )
    except EdgeWarpProxyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1
    query = (args.list_voices or "").strip()
    if not voices:
        print(f"No voices matched {query!r}.")
        return 0
    for voice in voices:
        print(
            f"{str(voice.get('ShortName', '')):<32} "
            f"{str(voice.get('Gender', '')):<7} "
            f"{str(voice.get('Locale', ''))}"
        )
    suffix = f" matching {query!r}" if query else ""
    print(f"{len(voices)} voice(s){suffix}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup_utf8_console()
    parser = _build_parser()
    args = parser.parse_args(argv)

    proxy = resolve_proxy(args.proxy, None)
    concurrency_raw = int(args.concurrency)
    config = EdgeWarpConfig(
        proxy=proxy,
        direct=bool(args.no_proxy),
        concurrency=concurrency_raw,
        chunk_chars=args.chunk_chars,
        retries=args.retries,
        retry_base=DEFAULT_RETRY_BASE,
        cache_dir=Path(args.cache_dir),
        use_cache=not args.no_cache,
        reconnect=not args.no_reconnect,
        max_reconnects=args.max_reconnects,
        warp_cli=args.warp_cli,
        rate=args.rate,
        pitch=args.pitch,
        volume=args.volume,
    )

    if args.check:
        try:
            result = asyncio.run(
                check_warp_async(
                    proxy=args.proxy,
                    direct=args.no_proxy,
                    proxy_timeout=config.proxy_check_timeout,
                )
            )
        except EdgeWarpProxyError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
            return 3
        return _print_check_result(result)

    if args.list_voices is not None:
        return _cmd_list_voices(args, proxy)

    text = ""
    if args.file:
        try:
            text = Path(args.file).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            print(f"ERROR: could not read UTF-8 text file {args.file!r}: {exc}", file=sys.stderr)
            return 2
    elif args.text is not None:
        text = args.text
    else:
        parser.error("provide TEXT or --file (or use --check / --list-voices)")

    chunks = split_chunks(text, config.chunk_chars)
    if not chunks:
        parser.error("input text is empty")

    if concurrency_raw != config.concurrency:
        print(
            f"concurrency {concurrency_raw} bounded to {config.concurrency} (max {MAX_CONCURRENCY})",
            file=sys.stderr,
        )
    mode_txt = "direct (no proxy)" if config.direct else config.proxy
    print(
        f"edge-tts {get_edge_tts_version()} | voice={args.voice} | chunks={len(chunks)} | "
        f"concurrency={config.concurrency} | cache={config.cache_dir if config.use_cache else 'off'} | mode={mode_txt}"
    )

    client = EdgeWarpClient(config, log_fn=print)
    out_path = Path(args.out)
    try:
        result = asyncio.run(
            client.synthesize_to_file_async(
                text,
                out_path,
                voice=args.voice,
                rate=args.rate,
                pitch=args.pitch,
                volume=args.volume,
            )
        )
    except KeyboardInterrupt:
        print(
            "\nInterrupted. Re-run to resume (cached chunks are reused).",
            file=sys.stderr,
        )
        return 130
    except EdgeWarpProxyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except EdgeWarpSynthesisError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            "Partial progress is cached; fix the connection and re-run to resume.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1

    print(
        f"DONE: {out_path} | {result.size_bytes} bytes | {result.chunks} chunk(s) "
        f"({result.cached} cached, {result.network} network) | retries={result.retries} | "
        f"reconnects={result.reconnects} | {result.elapsed_sec:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
