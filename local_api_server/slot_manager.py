# local_api_server/slot_manager.py
"""Multi-Account Slot Manager supporting up to 15 completely isolated slots (gemini_acc_0 .. gemini_acc_14)
with post-login Gmail verification, duplicate-account rejection, and round-robin failover."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from local_api_server.browser_login import BrowserLoginResult, IsolatedBrowserLogin
from local_api_server.config import MAX_SLOTS, SLOT_IDS, ServerConfig, validate_slot_id
from local_api_server.http_client import (
    AuthExpiredError,
    DirectWebHTTPClient,
    GenerationResult,
    RateLimitError,
    WebClientError,
)
from local_api_server.parser import StreamFrame
from local_api_server.storage import CookieRecord, FernetCookieStore, SlotSessionData

logger = logging.getLogger("local_api_server.slot_manager")


class InvalidSlotError(ValueError):
    """Raised when a slot identifier is outside gemini_acc_0 .. gemini_acc_14."""


class DuplicateAccountError(RuntimeError):
    """Raised when a newly logged-in Gmail already exists in another active slot."""

    def __init__(self, email: str, existing_slot_id: str, attempted_slot_id: str) -> None:
        super().__init__(
            f"Login rejected for {attempted_slot_id}: Gmail '{email}' is already active in slot '{existing_slot_id}'."
        )
        self.email = email
        self.existing_slot_id = existing_slot_id
        self.attempted_slot_id = attempted_slot_id


class NoAvailableSlotError(RuntimeError):
    """Raised when no active, non-cooldown account slot is available for inference."""


def normalize_gmail(email: str) -> str:
    """Normalize display email address (trimmed lowercase)."""
    cleaned = (email or "").strip().lower()
    if "@" not in cleaned:
        raise ValueError(f"Invalid Gmail address: '{email}'")
    return cleaned


def canonicalize_gmail(email: str) -> str:
    """Canonical Gmail key for strict duplicate detection:
    - lowercase & trimmed
    - normalizes `@googlemail.com` -> `@gmail.com`
    - ignores dots and `+alias` in Gmail local part so aliases of the same mailbox cannot duplicate slots.
    """
    normalized = normalize_gmail(email)
    local, domain = normalized.split("@", 1)
    if domain in ("gmail.com", "googlemail.com"):
        local = local.split("+", 1)[0].replace(".", "")
        domain = "gmail.com"
    return f"{local}@{domain}"


@dataclass
class SlotState:
    """Runtime status snapshot for a single isolated account slot."""

    slot_id: str
    email: str = ""
    active: bool = False
    healthy: bool = False
    cooldown_until: float = 0.0
    last_used_at: float = 0.0
    request_count: int = 0
    error_count: int = 0
    cookie_rotation_count: int = 0
    cookie_count: int = 0
    tokens_ready: bool = False
    model_hash: str = ""
    last_error: str = ""

    def is_available(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        return self.active and self.healthy and t >= self.cooldown_until

    def remaining_cooldown(self, now: Optional[float] = None) -> float:
        t = time.time() if now is None else now
        return max(0.0, round(self.cooldown_until - t, 2))

    def to_status_dict(self, now: Optional[float] = None) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "email": self.email or None,
            "active": self.active,
            "healthy": self.healthy,
            "available": self.is_available(now),
            "cooldown_remaining_seconds": self.remaining_cooldown(now),
            "request_count": self.request_count,
            "error_count": self.error_count,
            "cookie_count": self.cookie_count,
            "cookie_rotation_count": self.cookie_rotation_count,
            "tokens_ready": self.tokens_ready,
            "model_hash": self.model_hash or None,
            "last_error": self.last_error or None,
        }


class MultiAccountSlotManager:
    """Manages up to 15 completely isolated account slots (`gemini_acc_0` .. `gemini_acc_14`)."""

    def __init__(
        self,
        config: Optional[ServerConfig] = None,
        store: Optional[FernetCookieStore] = None,
        browser_login: Optional[IsolatedBrowserLogin] = None,
        transport_factory: Optional[Callable[[str], Optional[httpx.AsyncBaseTransport]]] = None,
    ) -> None:
        self.config = config or ServerConfig()
        self.config.ensure_directories()
        self.store = store or FernetCookieStore(
            storage_dir=self.config.storage_dir,
            key_file=self.config.resolved_key_file,
            fernet_key=self.config.fernet_key,
        )
        self.browser_login = browser_login or IsolatedBrowserLogin(
            browser=self.config.default_browser,
            timeout_seconds=self.config.login_timeout,
        )
        self._transport_factory = transport_factory

        self._lock = asyncio.Lock()
        self._rr_cursor: int = 0
        self._clients: Dict[str, DirectWebHTTPClient] = {}
        self._states: Dict[str, SlotState] = {slot_id: SlotState(slot_id=slot_id) for slot_id in SLOT_IDS}

        self._load_existing_slots()

    @staticmethod
    def _ensure_valid_slot(slot_id: str) -> str:
        try:
            return validate_slot_id(slot_id)
        except ValueError as exc:
            raise InvalidSlotError(str(exc)) from exc

    def _create_client(
        self,
        slot_id: str,
        initial_session: Optional[SlotSessionData] = None,
        persist_enabled: bool = True,
    ) -> DirectWebHTTPClient:
        transport = self._transport_factory(slot_id) if self._transport_factory else None
        return DirectWebHTTPClient(
            slot_id=slot_id,
            store=self.store,
            config=self.config,
            initial_session=initial_session,
            persist_enabled=persist_enabled,
            transport=transport,
        )

    def _sync_state_from_client(self, slot_id: str, client: DirectWebHTTPClient) -> SlotState:
        state = self._states[slot_id]
        state.email = client.email
        state.active = True
        state.cookie_count = client.cookie_count
        state.cookie_rotation_count = client.cookie_rotation_count
        state.tokens_ready = client.tokens is not None
        state.model_hash = client.tokens.model_hash if client.tokens else ""
        return state

    def _load_existing_slots(self) -> None:
        """Load all persisted encrypted slots into isolated clients, enforcing unique Gmail addresses."""
        seen_emails: Dict[str, str] = {}
        for slot_id in self.store.list_stored_slots():
            session = self.store.load_slot(slot_id)
            if session is None or not session.cookies:
                continue

            if session.email:
                try:
                    canonical = canonicalize_gmail(session.email)
                except ValueError:
                    canonical = ""
                if canonical and canonical in seen_emails:
                    logger.warning(
                        "Skipping duplicate stored Gmail '%s' in %s (already active in %s).",
                        session.email,
                        slot_id,
                        seen_emails[canonical],
                    )
                    continue
                if canonical:
                    seen_emails[canonical] = slot_id

            client = self._create_client(slot_id, initial_session=session, persist_enabled=True)
            self._clients[slot_id] = client
            state = self._sync_state_from_client(slot_id, client)
            state.healthy = True

    def _find_duplicate_email_slot(self, email: str, exclude_slot_id: str) -> Optional[str]:
        target_canonical = canonicalize_gmail(email)
        for other_id, state in self._states.items():
            if other_id == exclude_slot_id:
                continue
            if not state.active or not state.email:
                continue
            try:
                if canonicalize_gmail(state.email) == target_canonical:
                    return other_id
            except ValueError:
                continue
        return None

    async def register_captured_session(
        self,
        slot_id: str,
        cookies: List[Dict[str, Any]],
        email_hint: Optional[str] = None,
        verify_via_http: bool = True,
    ) -> SlotState:
        """Verify Gmail identity for captured cookies, reject and discard duplicates across active slots,
        and atomically persist encrypted storage for the isolated slot."""
        validated_slot = self._ensure_valid_slot(slot_id)
        normalized_cookies = [
            CookieRecord.from_dict(c).to_dict()
            for c in cookies
            if isinstance(c, dict) and c.get("name")
        ]
        if not normalized_cookies:
            raise ValueError(f"No valid cookies provided for {validated_slot}.")

        temp_session = SlotSessionData(
            slot_id=validated_slot,
            email=(email_hint or "").strip().lower(),
            cookies=normalized_cookies,
            tokens={},
        )
        # Keep persistence disabled until Gmail verification and duplicate check both pass!
        candidate_client = self._create_client(
            validated_slot,
            initial_session=temp_session,
            persist_enabled=False,
        )

        try:
            if verify_via_http:
                verified_email = await candidate_client.verify_account_email(email_hint=email_hint)
            else:
                if not email_hint:
                    raise ValueError("Gmail verification requires a verified email address.")
                verified_email = normalize_gmail(email_hint)

            verified_email = normalize_gmail(verified_email)

            async with self._lock:
                existing_slot = self._find_duplicate_email_slot(verified_email, exclude_slot_id=validated_slot)
                if existing_slot is not None:
                    logger.warning(
                        "Rejected login for %s: Gmail %s already exists in active slot %s. Discarding session.",
                        validated_slot,
                        verified_email,
                        existing_slot,
                    )
                    await candidate_client.aclose()
                    raise DuplicateAccountError(
                        email=verified_email,
                        existing_slot_id=existing_slot,
                        attempted_slot_id=validated_slot,
                    )

                # Close any previous client bound to this same slot before replacing
                old_client = self._clients.pop(validated_slot, None)
                if old_client is not None:
                    await old_client.aclose()

                candidate_client.enable_persistence_and_save(email=verified_email)
                self._clients[validated_slot] = candidate_client

                state = self._sync_state_from_client(validated_slot, candidate_client)
                state.healthy = True
                state.cooldown_until = 0.0
                state.last_error = ""
                logger.info("Activated slot %s for verified Gmail %s.", validated_slot, verified_email)
                return state
        except Exception:
            if self._clients.get(validated_slot) is not candidate_client:
                await candidate_client.aclose()
            raise

    async def login_slot(
        self,
        slot_id: str,
        browser: Optional[str] = None,
        verify_via_http: bool = True,
    ) -> SlotState:
        """Trigger isolated Playwright Chrome/Opera login for `slot_id`, verify Gmail uniqueness,
        and save encrypted cookies atomically (or discard immediately if duplicate)."""
        validated_slot = self._ensure_valid_slot(slot_id)
        login_result: BrowserLoginResult = await self.browser_login.login_async(
            slot_id=validated_slot,
            browser=browser,
        )
        return await self.register_captured_session(
            slot_id=validated_slot,
            cookies=login_result.cookies,
            email_hint=login_result.email_hint,
            verify_via_http=verify_via_http,
        )

    async def remove_slot(self, slot_id: str) -> bool:
        """Disconnect a slot, close its HTTP/2 client, and remove its encrypted cookie files."""
        validated_slot = self._ensure_valid_slot(slot_id)
        async with self._lock:
            client = self._clients.pop(validated_slot, None)
            if client is not None:
                await client.aclose()
            deleted = self.store.delete_slot(validated_slot)
            self._states[validated_slot] = SlotState(slot_id=validated_slot)
            return deleted or (client is not None)

    async def close_all(self) -> None:
        """Close all isolated HTTP/2 client pools cleanly."""
        async with self._lock:
            for client in self._clients.values():
                await client.aclose()
            self._clients.clear()

    def get_slot_client(self, slot_id: str) -> Optional[DirectWebHTTPClient]:
        validated_slot = self._ensure_valid_slot(slot_id)
        return self._clients.get(validated_slot)

    async def _ordered_candidate_slots(self, requested_slot: Optional[str] = None) -> List[str]:
        now = time.time()
        async with self._lock:
            if requested_slot is not None:
                validated = self._ensure_valid_slot(requested_slot)
                state = self._states[validated]
                if not state.active or validated not in self._clients:
                    raise NoAvailableSlotError(f"Requested slot '{validated}' is not active.")
                if not state.is_available(now):
                    raise NoAvailableSlotError(
                        f"Requested slot '{validated}' is unavailable (cooldown {state.remaining_cooldown(now)}s)."
                    )
                return [validated]

            active_available: List[str] = []
            for offset in range(MAX_SLOTS):
                idx = (self._rr_cursor + offset) % MAX_SLOTS
                sid = SLOT_IDS[idx]
                if sid in self._clients and self._states[sid].is_available(now):
                    active_available.append(sid)

            if not active_available:
                raise NoAvailableSlotError(
                    "No active healthy account slots available. Log into a slot (gemini_acc_0..gemini_acc_14) first."
                )

            # Advance round-robin cursor past chosen primary slot
            chosen_idx = SLOT_IDS.index(active_available[0])
            self._rr_cursor = (chosen_idx + 1) % MAX_SLOTS
            return active_available

    def _record_success(self, slot_id: str) -> None:
        state = self._states[slot_id]
        client = self._clients.get(slot_id)
        if client is not None:
            self._sync_state_from_client(slot_id, client)
        state.healthy = True
        state.cooldown_until = 0.0
        state.last_used_at = time.time()
        state.request_count += 1
        state.last_error = ""

    def _record_failure(self, slot_id: str, exc: Exception) -> None:
        state = self._states[slot_id]
        now = time.time()
        state.error_count += 1
        state.last_error = str(exc)
        if isinstance(exc, RateLimitError):
            state.cooldown_until = now + self.config.rate_limit_cooldown_seconds
        elif isinstance(exc, AuthExpiredError):
            state.healthy = False
            state.cooldown_until = now + self.config.auth_error_cooldown_seconds
        else:
            state.cooldown_until = now + min(15.0, self.config.rate_limit_cooldown_seconds)

    async def generate(
        self,
        prompt: str,
        model: str = "default",
        slot_id: Optional[str] = None,
    ) -> GenerationResult:
        """Run non-streaming generation across active isolated slots with automatic failover."""
        candidates = await self._ordered_candidate_slots(requested_slot=slot_id)
        last_error: Optional[Exception] = None

        for sid in candidates:
            client = self._clients.get(sid)
            if client is None:
                continue
            try:
                result = await client.generate(prompt=prompt, model=model)
                self._record_success(sid)
                return result
            except (RateLimitError, AuthExpiredError, WebClientError) as exc:
                self._record_failure(sid, exc)
                last_error = exc
                logger.warning("Slot %s failed (%s); trying next healthy slot.", sid, exc)
                if slot_id is not None:
                    raise

        if last_error is not None:
            raise last_error
        raise NoAvailableSlotError("All active slots failed during generation.")

    async def stream_generate(
        self,
        prompt: str,
        model: str = "default",
        slot_id: Optional[str] = None,
    ) -> Tuple[str, AsyncIterator[StreamFrame]]:
        """Acquire a healthy slot and return `(slot_id, async_frame_iterator)` for SSE streaming."""
        candidates = await self._ordered_candidate_slots(requested_slot=slot_id)
        chosen_slot = candidates[0]
        client = self._clients[chosen_slot]

        async def _iter() -> AsyncIterator[StreamFrame]:
            try:
                async for frame in client.stream_generate(prompt=prompt, model=model):
                    yield frame
                self._record_success(chosen_slot)
            except (RateLimitError, AuthExpiredError, WebClientError) as exc:
                self._record_failure(chosen_slot, exc)
                raise

        return chosen_slot, _iter()

    def get_status(self) -> Dict[str, Any]:
        """Return full multi-account pool status for `GET /v1/status`."""
        now = time.time()
        slots_info: List[Dict[str, Any]] = []
        active_count = 0
        healthy_count = 0

        for slot_id in SLOT_IDS:
            client = self._clients.get(slot_id)
            if client is not None:
                self._sync_state_from_client(slot_id, client)
            state = self._states[slot_id]
            if state.active:
                active_count += 1
            if state.is_available(now):
                healthy_count += 1
            slots_info.append(state.to_status_dict(now))

        return {
            "max_slots": MAX_SLOTS,
            "active_slots": active_count,
            "healthy_slots": healthy_count,
            "slots": slots_info,
        }
