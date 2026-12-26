# local_api_server/__init__.py
"""Local FastAPI Server & Multi-Account Direct Web HTTP/2 Client."""

from __future__ import annotations

from local_api_server.browser_login import BrowserLoginError, BrowserLoginResult, IsolatedBrowserLogin
from local_api_server.config import MAX_SLOTS, SLOT_IDS, ServerConfig
from local_api_server.http_client import (
    AuthExpiredError,
    DirectWebHTTPClient,
    GenerationResult,
    SessionTokens,
    WebClientError,
)
from local_api_server.parser import BalancedBracketParser, StreamChunkParser, StreamFrame
from local_api_server.server import create_app, run_server
from local_api_server.slot_manager import (
    DuplicateAccountError,
    InvalidSlotError,
    MultiAccountSlotManager,
    NoAvailableSlotError,
    SlotState,
)
from local_api_server.storage import CookieRecord, FernetCookieStore, SlotSessionData

__version__ = "1.0.0"

__all__ = [
    "AuthExpiredError",
    "BalancedBracketParser",
    "BrowserLoginError",
    "BrowserLoginResult",
    "CookieRecord",
    "DirectWebHTTPClient",
    "DuplicateAccountError",
    "FernetCookieStore",
    "GenerationResult",
    "InvalidSlotError",
    "IsolatedBrowserLogin",
    "MAX_SLOTS",
    "MultiAccountSlotManager",
    "NoAvailableSlotError",
    "SLOT_IDS",
    "ServerConfig",
    "SessionTokens",
    "SlotSessionData",
    "SlotState",
    "StreamChunkParser",
    "StreamFrame",
    "WebClientError",
    "__version__",
    "create_app",
    "run_server",
]
