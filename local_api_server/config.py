# local_api_server/config.py
"""Configuration, storage paths, slot identifiers, and model hash defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000

MAX_SLOTS = 15
SLOT_PREFIX = "gemini_acc_"
SLOT_IDS: Tuple[str, ...] = tuple(f"{SLOT_PREFIX}{i}" for i in range(MAX_SLOTS))
SLOT_ID_SET = frozenset(SLOT_IDS)

GEMINI_BASE_URL = "https://gemini.google.com"
GEMINI_APP_URL = "https://gemini.google.com/app"
GEMINI_STREAM_GENERATE_URL = (
    "https://gemini.google.com/_/BardChatUi/data/"
    "assistant.lamda.BardFrontendService/StreamGenerate"
)
GOOGLE_LIST_ACCOUNTS_URL = (
    "https://accounts.google.com/ListAccounts"
    "?gpsia=1&source=ogb&mo=1&origin=https://gemini.google.com"
)

# Cookies required to consider a captured browser session authenticated
REQUIRED_AUTH_COOKIES: Tuple[str, ...] = ("__Secure-1PSID",)
SECONDARY_AUTH_COOKIES: Tuple[str, ...] = ("__Secure-1PSIDTS", "__Secure-1PSIDCC", "SID")

# Legacy/deprecated hashes that cause Gemini StreamGenerate to stall or return soft errors
LEGACY_STALE_MODEL_HASHES = frozenset(
    {
        "9d8ca3786ebdfbea",
        "4af6c7f5da75d65d",
        "f299729663a2343f",
        "7ca48d02d802f20a",
    }
)

# Model header hashes are dynamically extracted from live bootstrap HTML when present.
# Leaving friendly names empty lets Gemini route directly to the live default model without stale-hash stalls.
DEFAULT_MODEL_HASHES: Dict[str, str] = {
    "default": "",
    "gemini-2.5-flash": "",
    "gemini-2.5-pro": "",
    "gemini-2.0-flash": "",
    "gemini-2.0-flash-thinking": "",
}

# Fallback/alternate modelHash candidates cycled automatically on non-JSON / malformed payload responses
DEFAULT_FALLBACK_MODEL_HASHES: Tuple[str, ...] = (
    "",
    "56fdd199312815e2",
    "e051ce1aa80aa576",
)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/134.0.0.0 Safari/537.36"
)


def validate_slot_id(slot_id: str) -> str:
    """Ensure slot_id is strictly within gemini_acc_0 .. gemini_acc_14."""
    cleaned = (slot_id or "").strip()
    if cleaned not in SLOT_ID_SET:
        raise ValueError(
            f"Invalid slot_id '{slot_id}'. Expected one of '{SLOT_IDS[0]}' .. '{SLOT_IDS[-1]}'."
        )
    return cleaned


def default_storage_root() -> Path:
    """Resolve persistent storage root directory."""
    env_override = os.environ.get("LOCAL_API_STORAGE_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (Path(local_app_data) / "LocalAPIServer").resolve()
    return (Path.home() / ".local_api_server").resolve()


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration for the local FastAPI server and multi-account client."""

    host: str = SERVER_HOST
    port: int = SERVER_PORT
    storage_dir: Path = field(default_factory=default_storage_root)
    key_file: Optional[Path] = None
    fernet_key: Optional[str] = None
    request_timeout: float = 45.0
    bootstrap_timeout: float = 30.0
    login_timeout: float = 300.0
    token_ttl_seconds: float = 1800.0
    post_request_cooldown_seconds: float = 2.0
    health_check_interval_seconds: float = 180.0
    idempotency_ttl_seconds: float = 3600.0
    idempotency_max_entries: int = 2048
    srt_default_chunk_size: int = 30
    rate_limit_cooldown_seconds: float = 60.0
    auth_error_cooldown_seconds: float = 300.0
    default_browser: str = "auto"
    user_agent: str = DEFAULT_USER_AGENT
    model_hashes: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODEL_HASHES))
    fallback_model_hashes: Tuple[str, ...] = DEFAULT_FALLBACK_MODEL_HASHES

    @property
    def slots_dir(self) -> Path:
        return self.storage_dir / "slots"

    @property
    def resolved_key_file(self) -> Path:
        if self.key_file is not None:
            return Path(self.key_file)
        return self.storage_dir / ".fernet.key"

    def slot_file_path(self, slot_id: str) -> Path:
        validated = validate_slot_id(slot_id)
        return self.slots_dir / f"{validated}.enc"

    def ensure_directories(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.slots_dir.mkdir(parents=True, exist_ok=True)
