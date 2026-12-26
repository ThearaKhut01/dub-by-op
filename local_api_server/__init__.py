# local_api_server/__init__.py
"""Local FastAPI Server & Multi-Account Direct Web HTTP/2 Client."""

from __future__ import annotations

from local_api_server.browser_login import BrowserLoginError, BrowserLoginResult, IsolatedBrowserLogin
from local_api_server.config import MAX_SLOTS, SLOT_IDS, ServerConfig
from local_api_server.http_client import (
    AuthExpiredError,
    CookieHealthReport,
    DirectWebHTTPClient,
    GenerationResult,
    MalformedResponseError,
    RateLimitError,
    SessionTokens,
    WebClientError,
)
from local_api_server.parser import BalancedBracketParser, StreamChunkParser, StreamFrame
from local_api_server.scheduler import AsyncFIFOScheduler, IdempotencyCache
from local_api_server.server import create_app, run_server
from local_api_server.slot_manager import (
    DuplicateAccountError,
    InvalidSlotError,
    MultiAccountSlotManager,
    NoAvailableSlotError,
    SlotState,
)
from local_api_server.srt import (
    SRTBlock,
    chunk_srt_blocks,
    format_srt,
    is_srt_content,
    parse_srt,
)
from local_api_server.storage import CookieRecord, FernetCookieStore, SlotSessionData

__version__ = "1.1.0"

__all__ = [
    "AsyncFIFOScheduler",
    "AuthExpiredError",
    "BalancedBracketParser",
    "BrowserLoginError",
    "BrowserLoginResult",
    "CookieHealthReport",
    "CookieRecord",
    "DirectWebHTTPClient",
    "DuplicateAccountError",
    "FernetCookieStore",
    "GenerationResult",
    "IdempotencyCache",
    "InvalidSlotError",
    "IsolatedBrowserLogin",
    "MAX_SLOTS",
    "MalformedResponseError",
    "MultiAccountSlotManager",
    "NoAvailableSlotError",
    "RateLimitError",
    "SLOT_IDS",
    "SRTBlock",
    "ServerConfig",
    "SessionTokens",
    "SlotSessionData",
    "SlotState",
    "StreamChunkParser",
    "StreamFrame",
    "WebClientError",
    "__version__",
    "chunk_srt_blocks",
    "create_app",
    "format_srt",
    "is_srt_content",
    "parse_srt",
    "run_server",
]
