# app/core/local_server_bridge.py
"""Embedded lifecycle controller connecting local_api_server (FastAPI + Uvicorn + 15-Slot HTTP/2 Client)
directly into the Dub by OP desktop studio."""

from __future__ import annotations

import asyncio
import logging
import socket
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from app.core.config import StoragePaths
from local_api_server.config import SERVER_HOST, SERVER_PORT, ServerConfig
from local_api_server.slot_manager import DuplicateAccountError, MultiAccountSlotManager

logger = logging.getLogger("dub_by_op.local_server")


def _parse_host_port(base_url: str) -> Tuple[str, int]:
    try:
        parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
        host = parsed.hostname or SERVER_HOST
        port = parsed.port or SERVER_PORT
        return host, port
    except Exception:
        return SERVER_HOST, SERVER_PORT


def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class LocalServerBridge:
    """Runs the local FastAPI + Uvicorn API server on a background daemon thread and exposes
    thread-safe slot login, removal, and live status hooks for the Qt UI."""

    def __init__(
        self,
        paths: StoragePaths,
        base_url: str = f"http://{SERVER_HOST}:{SERVER_PORT}",
        default_browser: str = "auto",
    ) -> None:
        self.paths = paths
        host, port = _parse_host_port(base_url)
        self.host = host
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}"
        self.storage_dir: Path = self.paths.root / "web_slots"

        self.config = ServerConfig(
            host=self.host,
            port=self.port,
            storage_dir=self.storage_dir,
            default_browser=default_browser,
        )
        self.slot_manager = MultiAccountSlotManager(config=self.config)

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._uvicorn_server: Optional[Any] = None
        self._external_server_detected: bool = False
        self._last_error: str = ""

    @property
    def is_running(self) -> bool:
        if self._uvicorn_server is not None and bool(getattr(self._uvicorn_server, "started", False)):
            return True
        if self._external_server_detected and _port_open(self.host, self.port):
            return True
        return False

    @property
    def last_error(self) -> str:
        return self._last_error

    def start(self, wait_timeout: float = 4.0) -> bool:
        """Start embedded Uvicorn on http://127.0.0.1:8000 in a background thread."""
        with self._lock:
            if self.is_running:
                return True

            if _port_open(self.host, self.port):
                self._external_server_detected = True
                logger.info("Detected existing local API server listening on %s.", self.base_url)
                return True

            self._external_server_detected = False
            self._last_error = ""
            ready_event = threading.Event()

            def _serve_thread() -> None:
                import uvicorn
                from local_api_server.server import create_app

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                try:
                    app = create_app(config=self.config, slot_manager=self.slot_manager)
                    uv_config = uvicorn.Config(
                        app=app,
                        host=self.host,
                        port=self.port,
                        log_level="warning",
                        log_config=None,
                        access_log=False,
                        loop="asyncio",
                    )
                    server = uvicorn.Server(uv_config)
                    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
                    self._uvicorn_server = server

                    async def _boot() -> None:
                        serve_task = asyncio.create_task(server.serve())
                        deadline = time.monotonic() + wait_timeout
                        while not server.started and not serve_task.done() and time.monotonic() < deadline:
                            await asyncio.sleep(0.05)
                        ready_event.set()
                        await serve_task

                    loop.run_until_complete(_boot())
                except Exception as exc:
                    self._last_error = str(exc)
                    logger.warning("Embedded local API server stopped with error: %s", exc, exc_info=True)
                    ready_event.set()
                finally:
                    try:
                        loop.run_until_complete(self.slot_manager.close_all())
                    except Exception:
                        pass
                    try:
                        loop.close()
                    except Exception:
                        pass
                    self._loop = None
                    self._uvicorn_server = None

            self._thread = threading.Thread(
                target=_serve_thread,
                name="DubByOP-LocalAPIServer",
                daemon=True,
            )
            self._thread.start()

        ready_event.wait(timeout=wait_timeout)
        if self.is_running:
            logger.info("Embedded Local API Server running on %s (storage: %s).", self.base_url, self.storage_dir)
        return self.is_running

    def stop(self, timeout: float = 3.0) -> None:
        """Gracefully shut down the embedded Uvicorn server and close all slot HTTP/2 clients."""
        with self._lock:
            server = self._uvicorn_server
            thread = self._thread
            if server is not None:
                server.should_exit = True
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._thread = None
            self._uvicorn_server = None
            self._loop = None

    def _run_coro_blocking(self, coro: Any, timeout: float = 330.0) -> Any:
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return fut.result(timeout=timeout)
        return asyncio.run(coro)

    def login_slot(self, slot_id: str, browser: str = "auto") -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Trigger isolated Playwright Chrome/Opera login for `slot_id`, verify Gmail uniqueness,
        and persist encrypted cookies (or reject & discard duplicates)."""
        try:
            state = self._run_coro_blocking(
                self.slot_manager.login_slot(slot_id=slot_id, browser=browser),
                timeout=self.config.login_timeout + 30.0,
            )
            return True, f"Logged in {slot_id} ({state.email}).", state.to_status_dict()
        except DuplicateAccountError as exc:
            return False, str(exc), None
        except Exception as exc:
            return False, str(exc) or "Browser login failed.", None

    def remove_slot(self, slot_id: str) -> bool:
        try:
            return bool(self._run_coro_blocking(self.slot_manager.remove_slot(slot_id), timeout=15.0))
        except Exception as exc:
            logger.warning("Failed removing slot %s: %s", slot_id, exc)
            return False

    def get_status(self) -> Dict[str, Any]:
        pool = self.slot_manager.get_status()
        pool["running"] = self.is_running
        pool["base_url"] = self.base_url
        pool["external"] = self._external_server_detected
        pool["last_error"] = self._last_error or None
        return pool

    def active_slot_count(self) -> int:
        return int(self.slot_manager.get_status().get("active_slots", 0))

    def healthy_slot_count(self) -> int:
        return int(self.slot_manager.get_status().get("healthy_slots", 0))
