# app/engines/edge_bridge.py
"""Chrome VPN bridge for Edge TTS.

A local WebSocket hub (default ``ws://127.0.0.1:20199``, override with
``EDGE_BRIDGE_PORT``) plus a bundled Chrome MV3 extension. The extension runs
the Edge TTS WebSocket inside a Chrome profile (for example one with Urban VPN),
so requests leave through that browser profile's VPN IP/region.

Python builds the Edge TTS handshake (Sec-MS-GEC URL, speech.config frame and
SSML) and sends it as JSON; the extension returns audio (base64) and, when
requested, WordBoundary timing events in 100 ns ticks so a multi-line batch can
be cut back into exact per-line clips.
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape

import aiohttp
from aiohttp import WSMsgType, web

logger = logging.getLogger("dub_by_op.edge_bridge")

BRIDGE_HOST = "127.0.0.1"
BRIDGE_PORT = 20199
BRIDGE_FALLBACK_PORTS = tuple(range(BRIDGE_PORT + 1, BRIDGE_PORT + 11))
BRIDGE_SPEC = "bridge://chrome"
BRIDGE_LABEL = "chrome-bridge"
URBAN_VPN_STORE_URL = "https://chromewebstore.google.com/detail/urban-vpn-proxy/eppiocemhmnlbhjplcgkofciiegomcon"
BRIDGE_TIMEOUT_SECONDS = 24.0
MAX_BRIDGE_AUDIO_BYTES = 24 * 1024 * 1024
MAX_BRIDGE_BASE64_CHARS = ((MAX_BRIDGE_AUDIO_BYTES + 2) // 3) * 4 + 8
MAX_BRIDGE_EVENTS = 20_000
MAX_BRIDGE_EVENT_TEXT = 500
EXTENSION_SOURCE_DIR = Path(__file__).resolve().parent / "chrome_bridge_extension"
BRIDGE_RELAY_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Dub by OP Bridge Relay</title></head>
<body><script>
(function () {
  var parentWin = window.parent;
  var ws = null;
  function post(msg) {
    try { parentWin.postMessage(msg, "*"); } catch (e) {}
  }
  function connect() {
    var proto = location.protocol === "https:" ? "wss://" : "ws://";
    try {
      ws = new WebSocket(proto + location.host + "/ws");
    } catch (e) {
      post({ type: "hub_closed", code: 1006, error: String(e) });
      return;
    }
    ws.onopen = function () { post({ type: "hub_open" }); };
    ws.onmessage = function (ev) {
      if (typeof ev.data === "string") post({ type: "hub_msg", data: ev.data });
    };
    ws.onclose = function (ev) { post({ type: "hub_closed", code: ev.code || 1006 }); };
    ws.onerror = function () { try { ws.close(); } catch (e) {} };
  }
  window.addEventListener("message", function (ev) {
    if (ev.source !== parentWin) return;
    var d = ev.data || {};
    if (d.type === "hub_send" && typeof d.data === "string" && ws && ws.readyState === 1) {
      try { ws.send(d.data); } catch (e) {}
    } else if (d.type === "hub_reconnect") {
      try { if (ws) ws.close(); } catch (e) {}
      connect();
    }
  });
  connect();
})();
</script></body></html>
"""
EXTENSION_FILES = (
    "manifest.json",
    "background.js",
    "offscreen.html",
    "offscreen.js",
    "protocol.js",
    "popup.html",
    "popup.js",
)


class ChromeBridgeError(ConnectionError):
    """A bridge request failed (worker error, timeout, malformed response)."""


class ChromeBridgeUnavailableError(ChromeBridgeError):
    """No bridge hub/worker is available to serve a request."""


def _env_port() -> int:
    raw = (os.environ.get("EDGE_BRIDGE_PORT") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return BRIDGE_PORT


def bridge_port() -> int:
    return _env_port()


def bridge_url(port: Optional[int] = None) -> str:
    return f"ws://{BRIDGE_HOST}:{int(port or bridge_port())}"


def _storage_root() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
    root = Path(base) / "Dub by OP"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        root = Path.home() / ".dub_by_op"
        root.mkdir(parents=True, exist_ok=True)
    return root


def ensure_extension_dir(port: Optional[int] = None) -> Path:
    """Copy the bundled extension to a writable folder and inject bridge_config.json."""
    override = (os.environ.get("EDGE_BRIDGE_EXT_DIR") or "").strip()
    target = Path(override) if override else _storage_root() / "chrome_bridge_extension"
    target.mkdir(parents=True, exist_ok=True)
    for name in EXTENSION_FILES:
        src = EXTENSION_SOURCE_DIR / name
        if not src.is_file():
            continue
        dst = target / name
        try:
            if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime or src.read_bytes() != dst.read_bytes():
                shutil.copy2(src, dst)
        except OSError as exc:
            logger.warning("Could not copy bridge extension file %s: %s", name, exc)
    resolved_port = int(port or bridge_port())
    cfg_path = target / "bridge_config.json"
    cfg = {"url": bridge_url(resolved_port), "port": resolved_port}
    try:
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write bridge_config.json: %s", exc)
    return target


# --------------------------------------------------------------------------- #
# Request builder
# --------------------------------------------------------------------------- #
class _Protocol:
    """Lazy access to edge-tts protocol helpers (never imports at module load)."""

    def __init__(self) -> None:
        constants = importlib.import_module("edge_tts.constants")
        drm = importlib.import_module("edge_tts.drm")
        protocol = importlib.import_module("edge_tts.protocol")
        text_mod = importlib.import_module("edge_tts.text")
        self.wss_url = constants.WSS_URL
        self.sec_ms_gec_version = constants.SEC_MS_GEC_VERSION
        self.generate_sec_ms_gec = drm.DRM.generate_sec_ms_gec
        self.connect_id = protocol.connect_id
        self.date_to_string = protocol.date_to_string
        self.mkssml = protocol.mkssml
        self.ssml_headers_plus_data = protocol.ssml_headers_plus_data
        self.remove_incompatible_characters = text_mod.remove_incompatible_characters
        self.split_text_by_byte_length = text_mod.split_text_by_byte_length


class _SpeechConfig:
    __slots__ = ("voice", "rate", "pitch", "volume")

    def __init__(self, voice: str, rate: str, pitch: str, volume: str) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.volume = volume


def _speech_config_frame(timestamp: str, word_boundary: bool) -> str:
    wb = "true" if word_boundary else "false"
    return (
        f"X-Timestamp:{timestamp}\r\n"
        "Content-Type:application/json; charset=utf-8\r\n"
        "Path:speech.config\r\n\r\n"
        '{"context":{"synthesis":{"audio":{"metadataoptions":'
        f'{{"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"{wb}"}},'
        '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
    )


def build_tts_requests(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    volume: str = "+0%",
    *,
    protocol: Any | None = None,
    gec_token: Optional[str] = None,
    word_boundary: bool = False,
) -> List[Dict[str, Any]]:
    """Build Edge TTS WebSocket handshake frames for the Chrome worker.

    Returns a list of dicts with ``wsUrl``, ``speechConfig``, ``ssml`` and
    ``boundary``. Long text is split on the same 4096-byte limit edge-tts uses.
    """
    proto = protocol or _Protocol()
    clean = proto.remove_incompatible_characters(str(text or ""))
    escaped = xml_escape(clean)
    escaped_bytes = escaped.encode("utf-8")
    pieces = [
        piece.decode("utf-8") if isinstance(piece, bytes) else str(piece)
        for piece in proto.split_text_by_byte_length(escaped_bytes, 4096 - 50)
    ]
    gec = gec_token or proto.generate_sec_ms_gec()
    ws_url = (
        f"{proto.wss_url}&Sec-MS-GEC={gec}"
        f"&Sec-MS-GEC-Version={proto.sec_ms_gec_version}"
    )
    config = _SpeechConfig(str(voice), str(rate), str(pitch), str(volume))
    requests: List[Dict[str, Any]] = []
    for piece in pieces:
        timestamp = proto.date_to_string()
        connection_id = proto.connect_id()
        # Same parameter set as edge-tts' own handshake URL.
        ws = (
            f"{proto.wss_url}&ConnectionId={connection_id}"
            f"&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={proto.sec_ms_gec_version}"
        )
        requests.append(
            {
                "wsUrl": ws,
                "speechConfig": _speech_config_frame(timestamp, word_boundary),
                "ssml": proto.ssml_headers_plus_data(
                    connection_id, timestamp, proto.mkssml(config, piece)
                ),
                "boundary": "WordBoundary" if word_boundary else "SentenceBoundary",
            }
        )
    return requests


# --------------------------------------------------------------------------- #
# Worker and server
# --------------------------------------------------------------------------- #
class _Worker:
    __slots__ = (
        "worker_id",
        "ws",
        "country",
        "ip",
        "colo",
        "warp",
        "served",
        "total_ms",
        "avg_ms",
        "in_flight",
        "connected_at",
        "geo_at",
        "geo_err",
    )

    def __init__(self, worker_id: str, ws: Any) -> None:
        self.worker_id = worker_id or f"chrome_{uuid.uuid4().hex[:6]}"
        self.ws = ws
        self.country = "??"
        self.ip = ""
        self.colo = ""
        self.warp = "off"
        self.served = 0
        self.total_ms = 0
        self.avg_ms = 0
        self.in_flight = 0
        self.connected_at = time.time()
        self.geo_at = 0.0
        self.geo_err = ""

    def snapshot(self) -> Dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "country": self.country,
            "ip": self.ip,
            "colo": self.colo,
            "warp": self.warp,
            "served": self.served,
            "avg_ms": self.avg_ms,
            "in_flight": self.in_flight,
            "connected_at": self.connected_at,
            "geo_updated_at": self.geo_at,
            "geo_error": self.geo_err,
        }


def _parse_bridge_events(raw: Any) -> List[Tuple[int, int, str]]:
    """Validate boundary events from a worker; malformed entries are dropped."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ChromeBridgeError("bridge returned malformed boundary events")
    events: List[Tuple[int, int, str]] = []
    for item in raw[:MAX_BRIDGE_EVENTS]:
        if isinstance(item, dict):
            offset = item.get("offset", item.get("Offset"))
            duration = item.get("duration", item.get("Duration"))
            text = item.get("text", item.get("Text"))
            if isinstance(text, dict):
                text = text.get("Text")
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            offset, duration, text = item[0], item[1], item[2]
        else:
            continue
        if isinstance(offset, bool) or isinstance(duration, bool):
            continue
        if not isinstance(offset, (int, float)) or not isinstance(duration, (int, float)):
            continue
        offset_i = int(offset)
        duration_i = int(duration)
        if offset_i < 0 or duration_i < 0 or offset_i > 10**15 or duration_i > 10**15:
            continue
        if text is None:
            text = ""
        if not isinstance(text, str):
            continue
        events.append((offset_i, duration_i, text[:MAX_BRIDGE_EVENT_TEXT]))
    return events


class ChromeBridgeServer:
    """Local WebSocket hub that Chrome extension workers connect to."""

    def __init__(self, host: str = BRIDGE_HOST, port: Optional[int] = None) -> None:
        self.host = host
        self._port_override = port
        self.port = int(port) if port is not None else bridge_port()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._started = threading.Event()
        self._state_lock = threading.Lock()
        self._workers: Dict[str, _Worker] = {}
        self._pending: Dict[str, asyncio.Future] = {}
        self._pending_worker: Dict[str, str] = {}
        self._cursor = 0
        self._running = False
        self._last_error: Optional[str] = None
        self._start_error: Optional[str] = None

    @property
    def running(self) -> bool:
        return bool(self._running and self._thread is not None and self._thread.is_alive())

    def start(self, timeout: float = 6.0) -> bool:
        with self._state_lock:
            if self.running:
                return True
            self._started.clear()
            self._start_error = None
            ports = [self.port] if self._port_override is not None and self.port == 0 else []
            if self._port_override is None:
                ports.extend([self.port, *BRIDGE_FALLBACK_PORTS])
            else:
                ports.append(self.port)
            self._thread = threading.Thread(
                target=self._thread_main, args=(ports,), name="edge-bridge-hub", daemon=True
            )
            self._thread.start()
        self._started.wait(max(0.1, float(timeout)))
        return bool(self._running)

    def _thread_main(self, candidate_ports: List[int]) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve(candidate_ports))
        except Exception as exc:  # pragma: no cover - rare startup failure
            self._start_error = str(exc)
            self._last_error = str(exc)
            logger.warning("Chrome bridge hub failed: %s", exc)
            self._started.set()
            try:
                loop.close()
            except Exception:
                pass
            return
        try:
            loop.run_forever()
        finally:
            try:
                self._running = False
                pending = list(self._pending.values())
                self._pending.clear()
                for future in pending:
                    if not future.done():
                        future.set_exception(ChromeBridgeUnavailableError("Chrome bridge hub stopped"))
                loop.run_until_complete(self._shutdown_cleanup())
            except Exception:
                pass
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
                self._loop = None

    async def _serve(self, candidate_ports: List[int]) -> None:
        self._stop_event = asyncio.Event()
        app = web.Application()
        app.router.add_get("/ws", self._handle_ws)
        app.router.add_get("/status", self._handle_status)
        app.router.add_get("/bridge-iframe", self._handle_relay_page)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        self._runner = runner
        self._site = None
        last_exc: Optional[BaseException] = None
        for port in candidate_ports:
            site = web.TCPSite(runner, self.host, int(port))
            try:
                await site.start()
            except OSError as exc:
                last_exc = exc
                continue
            self._site = site
            bound_port = int(port)
            try:
                sockets = getattr(getattr(site, "_server", None), "sockets", None) or []
                if sockets and int(port) == 0:
                    bound_port = int(sockets[0].getsockname()[1])
            except Exception:
                pass
            self.port = bound_port
            self._running = True
            self._start_error = None
            logger.info("Chrome bridge hub listening on ws://%s:%s", self.host, self.port)
            self._started.set()
            return
        self._start_error = (
            f"could not bind {self.host}:{candidate_ports[0]} ({last_exc})"
            if last_exc
            else "could not bind bridge port"
        )
        self._last_error = self._start_error
        await runner.cleanup()
        self._runner = None
        self._started.set()

    async def _shutdown_cleanup(self) -> None:
        site = getattr(self, "_site", None)
        runner = getattr(self, "_runner", None)
        if site is not None:
            try:
                await site.stop()
            except Exception:
                pass
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception:
                pass
        self._site = None
        self._runner = None

    def stop(self, timeout: float = 6.0) -> None:
        thread = self._thread
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
        if thread is not None:
            thread.join(timeout=max(0.1, float(timeout)))
        self._thread = None
        self._running = False
        with self._state_lock:
            self._workers.clear()

    async def _handle_status(self, request: web.Request) -> web.Response:
        return web.json_response(self.status())

    async def _handle_relay_page(self, request: web.Request) -> web.Response:
        """Loopback-origin relay page embedded by the extension offscreen worker.

        Chrome 147+ Local Network Access blocks WebSockets opened directly from an
        extension origin to 127.0.0.1 unless a user grants the permission. A hidden
        iframe served from the hub's own loopback origin is exempt, so the iframe
        owns the WebSocket and relays JSON frames to the offscreen parent.
        """
        return web.Response(
            text=BRIDGE_RELAY_HTML,
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Options": "ALLOWALL",
                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; connect-src ws://127.0.0.1:* ws://localhost:*; frame-ancestors chrome-extension:",
            },
        )

    async def _handle_ws(self, request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=25.0, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        worker = _Worker("", ws)
        registered = False
        try:
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                        break
                    continue
                try:
                    data = json.loads(message.data)
                except (ValueError, TypeError):
                    continue
                if not isinstance(data, dict):
                    continue
                kind = data.get("type")
                if kind == "hello":
                    worker_id = str(data.get("workerId") or "").strip()[:64]
                    if worker_id:
                        worker.worker_id = worker_id
                    worker.country = str(data.get("country") or "??").upper()[:8] or "??"
                    worker.ip = str(data.get("ip") or "")[:64]
                    worker.colo = str(data.get("colo") or "")[:16]
                    warp = data.get("warp")
                    worker.warp = str(warp).strip().lower()[:16] if warp is not None else "off"
                    if isinstance(data.get("served"), (int, float)) and 0 <= data["served"] <= 10**9:
                        worker.served = int(data["served"])
                    if isinstance(data.get("avgMs"), (int, float)) and 0 <= data["avgMs"] <= 600_000:
                        worker.avg_ms = int(data["avgMs"])
                    geo_at = data.get("geoAt")
                    if isinstance(geo_at, (int, float)) and not isinstance(geo_at, bool):
                        # Extension sends epoch milliseconds; store epoch seconds.
                        seconds = float(geo_at) / 1000.0
                        if 1_600_000_000.0 <= seconds <= time.time() + 86_400.0:
                            worker.geo_at = seconds
                    worker.geo_err = str(data.get("geoError") or "")[:200]
                    with self._state_lock:
                        for old_id, old in list(self._workers.items()):
                            if old_id == worker.worker_id and old is not worker:
                                self._workers.pop(old_id, None)
                        self._workers[worker.worker_id] = worker
                    registered = True
                    try:
                        await ws.send_str(json.dumps({"type": "hello_ok", "port": self.port}))
                    except Exception:
                        break
                elif kind == "ping":
                    try:
                        await ws.send_str(json.dumps({"type": "pong"}))
                    except Exception:
                        break
                elif kind == "tts_res":
                    self._resolve_response(data)
                elif kind == "worker_error":
                    request_id = str(data.get("id") or "")
                    if request_id:
                        self._resolve_error(request_id, ChromeBridgeError(str(data.get("error") or "worker error")))
        finally:
            if registered:
                self._drop_worker(worker)
            try:
                await ws.close()
            except Exception:
                pass
        return ws

    def _drop_worker(self, worker: _Worker) -> None:
        with self._state_lock:
            if self._workers.get(worker.worker_id) is worker:
                self._workers.pop(worker.worker_id, None)
        for request_id, worker_id in list(self._pending_worker.items()):
            if worker_id == worker.worker_id and request_id in self._pending:
                self._resolve_error(request_id, ChromeBridgeError("Chrome bridge worker disconnected"))

    def _resolve_error(self, request_id: str, exc: BaseException) -> None:
        with self._state_lock:
            self._pending_worker.pop(request_id, None)
            future = self._pending.pop(request_id, None)
        if future is not None and not future.done():
            future.set_exception(exc)

    def _resolve_response(self, message: Dict[str, Any]) -> None:
        request_id = str(message.get("id") or "")
        if not request_id:
            return
        with self._state_lock:
            worker_id = self._pending_worker.pop(request_id, None)
            future = self._pending.pop(request_id, None)
            worker = self._workers.get(worker_id or "")
        if future is None or future.done():
            return
        if message.get("ok") and isinstance(message.get("audioBase64"), str):
            encoded = message["audioBase64"]
            if len(encoded) > MAX_BRIDGE_BASE64_CHARS:
                future.set_exception(ChromeBridgeError("Chrome VPN Bridge returned oversized audio"))
                return
            try:
                audio = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                future.set_exception(ChromeBridgeError(f"bridge returned invalid audio: {exc}"))
                return
            if len(audio) < 100:
                future.set_exception(
                    ChromeBridgeError(f"Chrome VPN Bridge returned tiny audio ({len(audio)} bytes)")
                )
                return
            if len(audio) > MAX_BRIDGE_AUDIO_BYTES:
                future.set_exception(ChromeBridgeError("Chrome VPN Bridge returned oversized audio"))
                return
            if not (
                bytes(audio[:3]) == b"ID3"
                or (len(audio) >= 2 and audio[0] == 0xFF and (audio[1] & 0xE0) == 0xE0)
            ):
                future.set_exception(ChromeBridgeError("Chrome VPN Bridge returned non-MP3 audio"))
                return
            try:
                events = _parse_bridge_events(message.get("events"))
            except ChromeBridgeError as exc:
                future.set_exception(exc)
                return
            elapsed = message.get("elapsedMs")
            if worker is not None:
                worker.served += 1
                if isinstance(elapsed, (int, float)) and 0 <= elapsed <= 600_000:
                    worker.total_ms += int(elapsed)
                worker.avg_ms = round(worker.total_ms / max(1, worker.served))
            future.set_result((bytes(audio), events))
        else:
            err = message.get("error") or message.get("message") or "Chrome VPN Bridge request failed"
            future.set_exception(ChromeBridgeError(f"{err}"))

    def _pick_worker(self, regions: Optional[List[str]] = None) -> Optional[_Worker]:
        with self._state_lock:
            workers = [
                worker
                for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            ]
            if not workers:
                return None
            if regions:
                wanted = {region.upper() for region in regions if region}
                preferred = [w for w in workers if w.country.upper() in wanted]
                if preferred:
                    workers = preferred
            self._cursor += 1
            start = self._cursor % len(workers)
            ordered = workers[start:] + workers[:start]
            worker = min(ordered, key=lambda item: (item.in_flight, item.served, item.connected_at))
            worker.in_flight += 1
            return worker

    def _release_worker(self, worker: _Worker) -> None:
        with self._state_lock:
            if worker.in_flight > 0:
                worker.in_flight -= 1

    async def _request_from_worker(
        self, worker: _Worker, request: Dict[str, Any], timeout: float
    ) -> Tuple[bytes, List[Tuple[int, int, str]]]:
        loop = asyncio.get_running_loop()
        request_id = f"tts_{int(time.time() * 1000):x}_{uuid.uuid4().hex[:8]}"
        future: asyncio.Future = loop.create_future()
        with self._state_lock:
            self._pending[request_id] = future
            self._pending_worker[request_id] = worker.worker_id
        payload = {
            "type": "tts_req",
            "id": request_id,
            "wsUrl": request["wsUrl"],
            "speechConfig": request["speechConfig"],
            "ssml": request["ssml"],
            "boundary": str(request.get("boundary") or "SentenceBoundary"),
            "timeoutMs": max(1000, min(60000, int(timeout * 1000) - 500)),
        }
        try:
            await worker.ws.send_str(json.dumps(payload, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            self._resolve_error(request_id, ChromeBridgeError(f"could not send request to Chrome worker: {exc}"))
            raise ChromeBridgeError(f"could not send request to Chrome worker: {exc}") from exc
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._resolve_error(request_id, ChromeBridgeError(f"Chrome bridge worker timed out after {timeout:.0f}s"))
            raise ChromeBridgeError(f"Chrome bridge worker timed out after {timeout:.0f}s") from exc

    async def synthesize_with_boundaries(
        self,
        text: str,
        voice: str,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        volume: str = "+0%",
        *,
        word_boundary: bool = False,
        regions: Optional[List[str]] = None,
        timeout: float = BRIDGE_TIMEOUT_SECONDS,
    ) -> Tuple[bytes, List[Tuple[int, int, str]]]:
        """Synthesize through the hub; safe to await from any event loop."""
        if not self.running or self._loop is None:
            raise ChromeBridgeUnavailableError(
                "Chrome VPN bridge hub is not running. Start it from the WARP Bridge panel."
            )
        coro = self._synthesize_on_loop(
            text, voice, rate, pitch, volume,
            regions=regions, timeout=timeout, word_boundary=word_boundary,
        )
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    async def _synthesize_on_loop(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        *,
        regions: Optional[List[str]],
        timeout: float,
        word_boundary: bool,
    ) -> Tuple[bytes, List[Tuple[int, int, str]]]:
        if not self._workers:
            raise ChromeBridgeUnavailableError(
                "No Chrome VPN bridge worker connected. Launch the bridge Chrome window and "
                "make sure the DubVibe bridge extension is enabled."
            )
        requests = await asyncio.to_thread(
            build_tts_requests, text, voice, rate, pitch, volume, word_boundary=word_boundary
        )
        audio = bytearray()
        events: List[Tuple[int, int, str]] = []
        for request in requests:
            worker = self._pick_worker(regions)
            if worker is None:
                raise ChromeBridgeUnavailableError("No Chrome VPN bridge worker connected.")
            try:
                piece, piece_events = await self._request_from_worker(worker, request, timeout)
            finally:
                self._release_worker(worker)
            audio.extend(piece)
            events.extend(piece_events)
        if len(requests) > 1:
            events = []
        return bytes(audio), events

    async def synthesize_async(
        self,
        text: str,
        voice: str,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        volume: str = "+0%",
        *,
        boundary: Optional[str] = None,
        regions: Optional[List[str]] = None,
        timeout: float = BRIDGE_TIMEOUT_SECONDS,
    ) -> Tuple[bytes, List[Tuple[int, int, str]]]:
        return await self.synthesize_with_boundaries(
            text,
            voice,
            rate=rate,
            pitch=pitch,
            volume=volume,
            word_boundary=boundary == "WordBoundary",
            regions=regions,
            timeout=timeout,
        )

    def request_refresh_geo(self) -> int:
        loop = self._loop
        if not self.running or loop is None:
            return 0
        future = asyncio.run_coroutine_threadsafe(self._broadcast_refresh_geo(), loop)
        try:
            return int(future.result(timeout=2.0))
        except Exception:
            return 0

    async def _broadcast_refresh_geo(self) -> int:
        with self._state_lock:
            workers = [
                worker for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            ]
        notified = 0
        for worker in workers:
            try:
                await worker.ws.send_str(json.dumps({"type": "refresh_geo"}))
                notified += 1
            except Exception:
                continue
        return notified

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            workers = [
                worker.snapshot()
                for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            ]
        workers.sort(key=lambda item: (str(item.get("country", "")), str(item.get("worker_id", ""))))
        return {
            "running": self.running,
            "host": self.host,
            "port": int(self.port),
            "url": bridge_url(self.port),
            "worker_count": len(workers),
            "workers": workers,
            "extension_dir": str(ensure_extension_dir(self.port)),
            "error": self._start_error or self._last_error,
            "launch": dict(_launch_state),
        }

    def worker_count(self) -> int:
        with self._state_lock:
            return sum(
                1 for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            )


bridge_server = ChromeBridgeServer()


def bridge_status() -> Dict[str, Any]:
    return bridge_server.status()


def bridge_available() -> bool:
    return bool(bridge_server.running and bridge_server.worker_count() > 0)


def _running_under_pytest() -> bool:
    return "pytest" in sys.modules


def maybe_autostart() -> Dict[str, Any]:
    """Start the hub once in production so extension workers can connect."""
    if os.environ.get("EDGE_WARP_BRIDGE_AUTOSTART", "").strip() == "0":
        return bridge_status()
    if _running_under_pytest() and not os.environ.get("EDGE_WARP_BRIDGE_AUTOSTART"):
        return bridge_status()
    if not bridge_server.running:
        bridge_server.start(timeout=3.0)
    return bridge_status()


async def synthesize_via_bridge_async(
    text: str,
    voice: str,
    rate: str = "+0%",
    pitch: str = "+0Hz",
    volume: str = "+0%",
    *,
    boundary: Optional[str] = None,
    timeout: float = BRIDGE_TIMEOUT_SECONDS,
) -> Tuple[bytes, List[Tuple[int, int, str]]]:
    return await bridge_server.synthesize_async(
        text, voice, rate=rate, pitch=pitch, volume=volume, boundary=boundary, timeout=timeout
    )


def refresh_worker_geo() -> int:
    return bridge_server.request_refresh_geo()


# --------------------------------------------------------------------------- #
# Chrome launcher
# --------------------------------------------------------------------------- #
def find_chrome_executable() -> Optional[str]:
    env = (os.environ.get("CHROME_PATH") or "").strip()
    if env and Path(env).is_file():
        return env
    candidates: List[str] = []
    if os.name == "nt":
        for root in (
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ):
            if not root:
                continue
            candidates.extend(
                [
                    str(Path(root) / "Google/Chrome/Application/chrome.exe"),
                    str(Path(root) / "Chromium/Application/chrome.exe"),
                    str(Path(root) / "Microsoft/Edge/Application/msedge.exe"),
                ]
            )
    else:
        for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    return None


_launch_lock = threading.Lock()
_launch_state: Dict[str, Any] = {"ok": None, "message": "", "updated_at": 0.0}


def _set_launch_state(ok: Optional[bool], message: str) -> None:
    global _launch_state
    with _launch_lock:
        _launch_state = {"ok": ok, "message": message, "updated_at": time.time()}


def _terminate_bridge_profile_browsers(profile: Path, browser_exe: str) -> None:
    """Close any Chrome/Edge instance using the dedicated bridge profile.

    A previously opened window would keep the profile lock and silently ignore
    new automation flags, so relaunch starts from a clean process.
    """
    if os.name != "nt":
        return
    exe_name = Path(browser_exe).name
    env = dict(os.environ)
    env["DUB_BRIDGE_PROFILE"] = str(profile)
    env["DUB_BRIDGE_EXE"] = exe_name
    script = (
        "$procs = Get-CimInstance Win32_Process -Filter \"Name='$env:DUB_BRIDGE_EXE'\" | "
        "Where-Object { $_.CommandLine -like ('*' + $env:DUB_BRIDGE_PROFILE + '*') "
        "-and $_.CommandLine -notlike '*--type=*' }; "
        "foreach ($p in $procs) { & taskkill.exe /F /T /PID $p.ProcessId | Out-Null }"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
        )
    except Exception:
        pass
    time.sleep(0.5)


def _wait_devtools_port(profile: Path, timeout: float) -> Optional[int]:
    port_file = profile / "DevToolsActivePort"
    deadline = time.time() + max(1.0, timeout)
    while time.time() < deadline:
        try:
            if port_file.is_file():
                lines = port_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if lines and lines[0].strip().isdigit():
                    port = int(lines[0].strip())
                    if 1 <= port <= 65535:
                        return port
        except OSError:
            pass
        time.sleep(0.2)
    return None


def _cdp_browser_command(
    port: int, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 8.0
) -> Dict[str, Any]:
    """Run one browser-level Chrome DevTools Protocol command against localhost."""
    async def _call() -> Dict[str, Any]:
        client_timeout = aiohttp.ClientTimeout(total=max(1.0, timeout))
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.get(f"http://127.0.0.1:{port}/json/version") as resp:
                version = await resp.json()
            ws_url = str(version.get("webSocketDebuggerUrl") or "")
            if not ws_url:
                return {"error": {"message": "DevTools endpoint has no browser WebSocket URL"}}
            async with session.ws_connect(ws_url, max_msg_size=16 * 1024 * 1024) as ws:
                await ws.send_json({"id": 1, "method": method, "params": params or {}})
                deadline = time.time() + max(1.0, timeout)
                while time.time() < deadline:
                    remaining = max(0.2, deadline - time.time())
                    try:
                        msg = await ws.receive_json(timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                    if isinstance(msg, dict) and msg.get("id") == 1:
                        return msg
                return {"error": {"message": f"Timed out waiting for {method}"}}

    return asyncio.run(_call())


def _cdp_load_unpacked_extension(port: int, ext_dir: Path, timeout: float = 8.0) -> Dict[str, Any]:
    """Ask Chrome DevTools to load the unpacked extension (Chrome 137+ requirement)."""
    return _cdp_browser_command(port, "Extensions.loadUnpacked", {"path": str(ext_dir)}, timeout=timeout)


def _auto_load_extension(profile: Path, ext_dir: Path, timeout: float = 16.0) -> None:
    _set_launch_state(None, "Chrome bridge window launched — loading extension automatically...")
    port = _wait_devtools_port(profile, timeout)
    if not port:
        _set_launch_state(
            False,
            "Chrome opened but its DevTools port did not become ready. Close the bridge Chrome window and click Launch Chrome Bridge again.",
        )
        return
    try:
        response = _cdp_load_unpacked_extension(port, ext_dir, timeout=8.0)
    except Exception as exc:
        _set_launch_state(
            False,
            f"Automatic extension load failed ({exc}). In the opened chrome://extensions tab enable Developer mode, "
            f"click Load unpacked and pick: {ext_dir}",
        )
        return
    result = response.get("result") if isinstance(response, dict) else None
    error = response.get("error") if isinstance(response, dict) else None
    if isinstance(result, dict) and result.get("id"):
        _set_launch_state(
            True,
            f"Extension loaded automatically ({result['id']}). Enable Urban VPN in that Chrome profile; the worker will connect within a few seconds.",
        )
        return
    error_msg = ""
    if isinstance(error, dict):
        error_msg = str(error.get("message") or error)
    elif error:
        error_msg = str(error)
    if "not available" in error_msg.lower() or "not supported" in error_msg.lower():
        _set_launch_state(
            True,
            "Extension loaded from the browser launch flag. Enable Urban VPN in that Chrome profile; the worker will connect within a few seconds.",
        )
        return
    _set_launch_state(
        False,
        f"Automatic extension load failed ({error_msg or 'unknown error'}). In the opened chrome://extensions tab enable "
        f"Developer mode, click Load unpacked and pick: {ext_dir}",
    )


def launch_chrome_bridge(port: Optional[int] = None) -> Dict[str, Any]:
    """Launch a dedicated Chrome profile and auto-load the bridge extension.

    Google Chrome 137+ ignores ``--load-extension``. The launcher starts Chrome
    with a temporary DevTools port and calls ``Extensions.loadUnpacked`` in a
    background thread, which works on branded Chrome and still keeps
    ``--load-extension`` for Chromium/Edge builds that honor it.
    """
    chrome = find_chrome_executable()
    if not chrome:
        return {
            "ok": False,
            "message": "Chrome/Edge was not found. Install Chrome or set CHROME_PATH, then load the extension folder manually.",
        }
    ext_dir = ensure_extension_dir(port if port is not None else bridge_server.port)
    profile = _storage_root() / "chrome_bridge_profile"
    profile.mkdir(parents=True, exist_ok=True)
    _terminate_bridge_profile_browsers(profile, chrome)
    try:
        (profile / "DevToolsActivePort").unlink()
    except OSError:
        pass
    args = [
        chrome,
        f"--user-data-dir={profile}",
        "--remote-debugging-port=0",
        "--enable-unsafe-extension-debugging",
        f"--load-extension={ext_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "chrome://extensions/",
    ]
    try:
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "DETACHED_PROCESS", 0
            )
        proc = subprocess.Popen(
            args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags
        )
    except OSError as exc:
        _set_launch_state(False, f"Could not launch Chrome: {exc}")
        return {"ok": False, "message": f"Could not launch Chrome: {exc}"}
    try:
        (profile / ".dub_bridge_pid").write_text(str(proc.pid), encoding="utf-8")
    except OSError:
        pass
    _set_launch_state(None, "Chrome bridge window launched — loading extension automatically...")
    threading.Thread(
        target=_auto_load_extension,
        args=(profile, ext_dir),
        name="edge-bridge-autoload",
        daemon=True,
    ).start()
    return {
        "ok": True,
        "pid": proc.pid,
        "profile": str(profile),
        "extension_dir": str(ext_dir),
        "auto_load": True,
        "message": "Chrome bridge window launched — extension is loading automatically; wait a few seconds for the worker to connect.",
    }


def _devtools_port_for_profile(profile: Path) -> Optional[int]:
    port_file = profile / "DevToolsActivePort"
    try:
        if port_file.is_file():
            lines = port_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            if lines and lines[0].strip().isdigit():
                port = int(lines[0].strip())
                if 1 <= port <= 65535:
                    return port
    except OSError:
        pass
    return None


def open_urban_vpn_store(url: str = URBAN_VPN_STORE_URL) -> Dict[str, Any]:
    """Open the Urban VPN Chrome Web Store install page in the bridge Chrome profile."""
    store_url = str(url or URBAN_VPN_STORE_URL)
    profile = _storage_root() / "chrome_bridge_profile"
    port = _devtools_port_for_profile(profile)
    if port:
        try:
            response = _cdp_browser_command(port, "Target.createTarget", {"url": store_url}, timeout=5.0)
            if isinstance(response, dict) and response.get("result"):
                return {
                    "ok": True,
                    "url": store_url,
                    "method": "devtools",
                    "message": f"Opened Urban VPN install page in the bridge Chrome profile: {store_url}",
                }
        except Exception:
            pass
    chrome = find_chrome_executable()
    if not chrome:
        return {
            "ok": False,
            "url": store_url,
            "message": f"Chrome not found. Open that link in the bridge Chrome window: {store_url}",
        }
    profile.mkdir(parents=True, exist_ok=True)
    try:
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "DETACHED_PROCESS", 0
            )
        subprocess.Popen(
            [
                chrome,
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                store_url,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except OSError as exc:
        return {
            "ok": False,
            "url": store_url,
            "message": f"Could not open Chrome ({exc}). Open manually in the bridge Chrome window: {store_url}",
        }
    return {
        "ok": True,
        "url": store_url,
        "method": "chrome",
        "message": f"Opened Urban VPN install page in the bridge Chrome profile: {store_url}",
    }


def open_extension_folder() -> str:
    return str(ensure_extension_dir(bridge_server.port))
