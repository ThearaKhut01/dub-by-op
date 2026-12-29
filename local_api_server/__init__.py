# local_api_server/__init__.py
"""Local FastAPI Server & Multi-Account Direct Web HTTP/2 Client (lazy exports for fast startup)."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.1.0"

_LAZY_EXPORTS = {
    "BrowserLoginError": ("local_api_server.browser_login", "BrowserLoginError"),
    "BrowserLoginResult": ("local_api_server.browser_login", "BrowserLoginResult"),
    "IsolatedBrowserLogin": ("local_api_server.browser_login", "IsolatedBrowserLogin"),
    "MAX_SLOTS": ("local_api_server.config", "MAX_SLOTS"),
    "SLOT_IDS": ("local_api_server.config", "SLOT_IDS"),
    "ServerConfig": ("local_api_server.config", "ServerConfig"),
    "AuthExpiredError": ("local_api_server.http_client", "AuthExpiredError"),
    "CookieHealthReport": ("local_api_server.http_client", "CookieHealthReport"),
    "DirectWebHTTPClient": ("local_api_server.http_client", "DirectWebHTTPClient"),
    "GenerationResult": ("local_api_server.http_client", "GenerationResult"),
    "MalformedResponseError": ("local_api_server.http_client", "MalformedResponseError"),
    "RateLimitError": ("local_api_server.http_client", "RateLimitError"),
    "SessionTokens": ("local_api_server.http_client", "SessionTokens"),
    "WebClientError": ("local_api_server.http_client", "WebClientError"),
    "BalancedBracketParser": ("local_api_server.parser", "BalancedBracketParser"),
    "StreamChunkParser": ("local_api_server.parser", "StreamChunkParser"),
    "StreamFrame": ("local_api_server.parser", "StreamFrame"),
    "AsyncFIFOScheduler": ("local_api_server.scheduler", "AsyncFIFOScheduler"),
    "IdempotencyCache": ("local_api_server.scheduler", "IdempotencyCache"),
    "create_app": ("local_api_server.server", "create_app"),
    "run_server": ("local_api_server.server", "run_server"),
    "DuplicateAccountError": ("local_api_server.slot_manager", "DuplicateAccountError"),
    "InvalidSlotError": ("local_api_server.slot_manager", "InvalidSlotError"),
    "MultiAccountSlotManager": ("local_api_server.slot_manager", "MultiAccountSlotManager"),
    "NoAvailableSlotError": ("local_api_server.slot_manager", "NoAvailableSlotError"),
    "SlotState": ("local_api_server.slot_manager", "SlotState"),
    "SRTBlock": ("local_api_server.srt", "SRTBlock"),
    "chunk_srt_blocks": ("local_api_server.srt", "chunk_srt_blocks"),
    "format_srt": ("local_api_server.srt", "format_srt"),
    "is_srt_content": ("local_api_server.srt", "is_srt_content"),
    "parse_srt": ("local_api_server.srt", "parse_srt"),
    "CookieRecord": ("local_api_server.storage", "CookieRecord"),
    "FernetCookieStore": ("local_api_server.storage", "FernetCookieStore"),
    "SlotSessionData": ("local_api_server.storage", "SlotSessionData"),
}

__all__ = sorted(["__version__", *_LAZY_EXPORTS.keys()])


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
