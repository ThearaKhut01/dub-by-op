# local_api_server/slot_manager.py
"""Multi-Account Slot Manager supporting up to 15 completely isolated slots (gemini_acc_0 .. gemini_acc_14)
with post-login Gmail verification, duplicate-account rejection, async FIFO queue + Round-Robin scheduling,
per-slot asyncio.Lock + mandatory 2-second cooldown, request_id idempotency, background health-check/keep-alive,
and self-healing 401/403/429/malformed-response recovery."""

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
    MalformedResponseError,
    RateLimitError,
    WebClientError,
)
from local_api_server.parser import StreamFrame
from local_api_server.scheduler import AsyncFIFOScheduler, IdempotencyCache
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
    rate_limited: bool = False
    cooldown_until: float = 0.0
    last_used_at: float = 0.0
    request_count: int = 0
    error_count: int = 0
    cookie_rotation_count: int = 0
    cookie_count: int = 0
    tokens_ready: bool = False
    model_hash: str = ""
    cookie_health: str = "unknown"
    last_health_check_at: float = 0.0
    keep_alive_count: int = 0
    last_error: str = ""

    def is_available(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        if self.rate_limited and t >= self.cooldown_until:
            self.rate_limited = False
        return self.active and self.healthy and t >= self.cooldown_until

    def remaining_cooldown(self, now: Optional[float] = None) -> float:
        t = time.time() if now is None else now
        return max(0.0, round(self.cooldown_until - t, 2))

    def to_status_dict(
        self,
        now: Optional[float] = None,
        busy: bool = False,
        post_request_cooldown: float = 0.0,
    ) -> Dict[str, Any]:
        avail = self.is_available(now) and not busy and post_request_cooldown <= 0.0
        return {
            "slot_id": self.slot_id,
            "email": self.email or None,
            "active": self.active,
            "healthy": self.healthy,
            "available": avail,
            "busy": busy,
            "rate_limited": self.rate_limited and self.remaining_cooldown(now) > 0,
            "cooldown_remaining_seconds": round(max(self.remaining_cooldown(now), post_request_cooldown), 2),
            "request_count": self.request_count,
            "error_count": self.error_count,
            "cookie_count": self.cookie_count,
            "cookie_rotation_count": self.cookie_rotation_count,
            "tokens_ready": self.tokens_ready,
            "model_hash": self.model_hash or None,
            "cookie_health": self.cookie_health,
            "last_health_check_at": self.last_health_check_at or None,
            "keep_alive_count": self.keep_alive_count,
            "last_error": self.last_error or None,
        }


class MultiAccountSlotManager:
    """Manages up to 15 completely isolated account slots (`gemini_acc_0` .. `gemini_acc_14`)
    with FIFO queueing, Round-Robin idle slot dispatch, per-slot asyncio.Lock + 2s cooldown,
    idempotency caching, periodic keep-alive health checks, and automatic error recovery."""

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

        self.idempotency = IdempotencyCache(
            ttl_seconds=self.config.idempotency_ttl_seconds,
            max_entries=self.config.idempotency_max_entries,
        )
        self.scheduler = AsyncFIFOScheduler(
            slot_ids=SLOT_IDS,
            select_idle_slot=self._select_idle_slot_for_fifo,
            post_request_cooldown_seconds=self.config.post_request_cooldown_seconds,
        )

        self._health_task: Optional[asyncio.Task[None]] = None
        self._health_running: bool = False
        self._health_cycles: int = 0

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
            report = client.check_cookie_health()
            state.cookie_health = report.status
            state.healthy = report.status not in ("expired", "missing")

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

                old_client = self._clients.pop(validated_slot, None)
                if old_client is not None:
                    await old_client.aclose()

                candidate_client.enable_persistence_and_save(email=verified_email)
                self._clients[validated_slot] = candidate_client

                state = self._sync_state_from_client(validated_slot, candidate_client)
                report = candidate_client.check_cookie_health()
                state.cookie_health = report.status
                state.healthy = True
                state.rate_limited = False
                state.cooldown_until = 0.0
                state.last_error = ""
                self.scheduler.notify_slot_ready()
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

    # ------------------------------------------------------------------ Background Tasks (Health Check & Keep-Alive)
    def start_background_tasks(self) -> None:
        """Start the FIFO scheduler dispatcher and periodic Health Check & Keep-Alive task."""
        self.scheduler.ensure_started()
        if self._health_task is None or self._health_task.done():
            self._health_running = True
            self._health_task = asyncio.create_task(
                self._health_check_loop(),
                name="local_api_health_keepalive",
            )

    async def stop_background_tasks(self) -> None:
        """Cancel the periodic health-check task and cleanly drain/stop the FIFO scheduler."""
        self._health_running = False
        if self._health_task is not None and not self._health_task.done():
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass
        self._health_task = None
        await self.scheduler.stop()

    async def _health_check_loop(self) -> None:
        interval = max(1.0, float(self.config.health_check_interval_seconds))
        while self._health_running:
            try:
                await asyncio.sleep(interval)
                if not self._health_running:
                    break
                await self.run_health_check_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic health-check cycle encountered error: %s", exc)

    async def run_health_check_once(self) -> Dict[str, Any]:
        """Inspect every active slot's encrypted cookie jar + live `httpx.Cookies` for expiration
        and send lightweight keep-alive pings on idle slots to prevent session timeout."""
        self._health_cycles += 1
        checked: Dict[str, Dict[str, Any]] = {}

        for slot_id in SLOT_IDS:
            client = self._clients.get(slot_id)
            if client is None:
                continue

            state = self._states[slot_id]
            report = client.check_cookie_health()
            state.cookie_health = report.status
            state.last_health_check_at = time.time()

            if report.status in ("expired", "missing"):
                state.healthy = False
                state.last_error = (
                    f"Cookie health '{report.status}' "
                    f"(missing={report.missing_required}, expired={report.expired_cookies})"
                )
                checked[slot_id] = {"cookie_health": report.status, "ping": "skipped_invalid"}
                continue

            # Skip busy slots so health checks never contend with active user requests
            if self.scheduler.is_slot_busy(slot_id):
                checked[slot_id] = {"cookie_health": report.status, "ping": "skipped_busy"}
                continue

            slot_lock = self.scheduler.slot_lock(slot_id)
            if slot_lock.locked():
                checked[slot_id] = {"cookie_health": report.status, "ping": "skipped_locked"}
                continue

            async with slot_lock:
                ok, detail = await client.keep_alive_ping()
                self._sync_state_from_client(slot_id, client)
                state.last_health_check_at = time.time()
                if ok:
                    state.healthy = True
                    state.keep_alive_count += 1
                    state.last_error = ""
                    state.cookie_health = client.check_cookie_health().status
                    self.scheduler.notify_slot_ready()
                else:
                    state.last_error = detail
                    if "expired" in detail.lower() or "401" in detail or "403" in detail:
                        state.healthy = False
                checked[slot_id] = {"cookie_health": state.cookie_health, "ping_ok": ok, "detail": detail}

        return {"cycle": self._health_cycles, "slots": checked}

    async def close_all(self) -> None:
        """Stop background tasks and close all isolated HTTP/2 client pools cleanly."""
        await self.stop_background_tasks()
        async with self._lock:
            for client in self._clients.values():
                await client.aclose()
            self._clients.clear()

    def get_slot_client(self, slot_id: str) -> Optional[DirectWebHTTPClient]:
        validated_slot = self._ensure_valid_slot(slot_id)
        return self._clients.get(validated_slot)

    # ------------------------------------------------------------------ Round-Robin Idle Slot Selector (for FIFO Queue)
    def _select_idle_slot_for_fifo(
        self,
        requested_slot: Optional[str],
        busy_slots: set[str],
        excluded_slots: Optional[set[str]] = None,
    ) -> Tuple[Optional[str], Optional[float], Optional[Exception]]:
        """Select the next idle, available account slot in Round-Robin order.

        Returns `(slot_id, wait_seconds, fatal_error)`:
        - `(slot_id, None, None)` when an idle slot is ready now.
        - `(None, wait_s, None)` when active slots exist but are currently busy / in 2s post-request cooldown.
        - `(None, None, NoAvailableSlotError)` when no active healthy slot can serve the request.
        """
        now = time.time()
        excluded = excluded_slots or set()

        if requested_slot is not None:
            try:
                validated = self._ensure_valid_slot(requested_slot)
            except InvalidSlotError as exc:
                return None, None, exc

            state = self._states[validated]
            if not state.active or validated not in self._clients:
                return None, None, NoAvailableSlotError(f"Requested slot '{validated}' is not active.")
            if not state.healthy:
                return None, None, NoAvailableSlotError(f"Requested slot '{validated}' is unhealthy.")
            if validated in busy_slots or self.scheduler.is_slot_busy(validated):
                rem = self.scheduler.slot_post_cooldown_remaining(validated)
                return None, max(0.05, rem), None
            if not state.is_available(now):
                return None, None, NoAvailableSlotError(
                    f"Requested slot '{validated}' is rate-limited/in cooldown ({state.remaining_cooldown(now)}s)."
                )
            return validated, None, None

        active_healthy = [
            sid
            for sid in SLOT_IDS
            if sid in self._clients and self._states[sid].active and self._states[sid].healthy and sid not in excluded
        ]
        if not active_healthy:
            return (
                None,
                None,
                NoAvailableSlotError(
                    "No active healthy account slots available. Log into a slot (gemini_acc_0..gemini_acc_14) first."
                ),
            )

        # Round-Robin scan for an idle, non-cooldown slot
        for offset in range(MAX_SLOTS):
            idx = (self._rr_cursor + offset) % MAX_SLOTS
            sid = SLOT_IDS[idx]
            if sid not in self._clients or sid in excluded:
                continue
            if sid in busy_slots or self.scheduler.is_slot_busy(sid):
                continue
            if self._states[sid].is_available(now):
                self._rr_cursor = (idx + 1) % MAX_SLOTS
                return sid, None, None

        # If any active healthy slot is currently busy (running or in 2s cooldown), wait for it!
        busy_healthy = [sid for sid in active_healthy if sid in busy_slots or self.scheduler.is_slot_busy(sid)]
        if busy_healthy:
            waits = [self.scheduler.slot_post_cooldown_remaining(sid) for sid in busy_healthy]
            min_wait = min((w for w in waits if w > 0), default=0.1)
            return None, max(0.05, min_wait), None

        # All active healthy slots are rate-limited (429 cooldown)
        soonest = min(self._states[sid].remaining_cooldown(now) for sid in active_healthy)
        return (
            None,
            None,
            RateLimitError(
                f"All {len(active_healthy)} active account slot(s) are currently rate-limited "
                f"(next available in {soonest:.1f}s)."
            ),
        )

    def _record_success(self, slot_id: str) -> None:
        state = self._states[slot_id]
        client = self._clients.get(slot_id)
        if client is not None:
            self._sync_state_from_client(slot_id, client)
        state.healthy = True
        state.rate_limited = False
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
            state.rate_limited = True
            state.cooldown_until = now + self.config.rate_limit_cooldown_seconds
        elif isinstance(exc, AuthExpiredError):
            state.healthy = False
            state.cooldown_until = now + self.config.auth_error_cooldown_seconds
        else:
            state.cooldown_until = now + min(10.0, self.config.rate_limit_cooldown_seconds)

    async def _run_on_fifo_queue(
        self,
        prompt: str,
        model: str,
        slot_id: Optional[str],
        validate_output: Optional[Callable[[str], Optional[str]]],
    ) -> GenerationResult:
        """Dispatch through the async FIFO queue with per-slot asyncio.Lock + 2s cooldown,
        and seamless Round-Robin failover on HTTP 429 or auth failure."""
        max_failovers = 1 if slot_id is not None else max(1, len(self._clients))
        last_error: Optional[Exception] = None

        for _attempt in range(max_failovers):
            async def _runner(assigned_slot_id: str) -> GenerationResult:
                client = self._clients[assigned_slot_id]
                try:
                    result = await client.generate(
                        prompt=prompt,
                        model=model,
                        validate_output=validate_output,
                    )
                    self._record_success(assigned_slot_id)
                    return result
                except (RateLimitError, AuthExpiredError, MalformedResponseError, WebClientError) as exc:
                    self._record_failure(assigned_slot_id, exc)
                    raise

            try:
                return await self.scheduler.submit(_runner, requested_slot_id=slot_id)
            except RateLimitError as exc:
                last_error = exc
                if slot_id is not None:
                    raise
                logger.warning("HTTP 429 rate limit encountered (%s); failing over seamlessly to next idle slot.", exc)
                continue
            except AuthExpiredError as exc:
                last_error = exc
                if slot_id is not None:
                    raise
                logger.warning("Slot auth failed after token refresh (%s); failing over to next idle slot.", exc)
                continue
            except (MalformedResponseError, WebClientError) as exc:
                last_error = exc
                if slot_id is not None:
                    raise
                logger.warning("Slot request failed (%s); attempting failover to next idle slot.", exc)
                continue

        if last_error is not None:
            raise last_error
        raise NoAvailableSlotError("All active slots failed during generation.")

    async def generate(
        self,
        prompt: str,
        model: str = "default",
        slot_id: Optional[str] = None,
        request_id: Optional[str] = None,
        validate_output: Optional[Callable[[str], Optional[str]]] = None,
    ) -> GenerationResult:
        """Run non-streaming generation through the FIFO queue, Round-Robin idle-slot scheduler,
        per-slot asyncio.Lock + 2s cooldown, and optional `request_id` idempotency cache."""
        result, _cached = await self.idempotency.get_or_execute(
            request_id,
            lambda: self._run_on_fifo_queue(
                prompt=prompt,
                model=model,
                slot_id=slot_id,
                validate_output=validate_output,
            ),
        )
        return result

    async def stream_generate(
        self,
        prompt: str,
        model: str = "default",
        slot_id: Optional[str] = None,
    ) -> Tuple[str, AsyncIterator[StreamFrame]]:
        """Acquire the next idle Round-Robin slot through the FIFO scheduler, hold its per-slot
        `asyncio.Lock` during streaming, and enforce the mandatory 2-second cooldown afterward."""
        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[Tuple[str, asyncio.Queue[Optional[Any]]]] = loop.create_future()

        async def _stream_runner(assigned_slot_id: str) -> None:
            frame_q: asyncio.Queue[Optional[Any]] = asyncio.Queue()
            if not ready_fut.done():
                ready_fut.set_result((assigned_slot_id, frame_q))
            client = self._clients[assigned_slot_id]
            try:
                async for frame in client.stream_generate(prompt=prompt, model=model):
                    await frame_q.put(frame)
                self._record_success(assigned_slot_id)
            except BaseException as exc:
                if isinstance(exc, (RateLimitError, AuthExpiredError, WebClientError)):
                    self._record_failure(assigned_slot_id, exc)
                await frame_q.put(exc)
            finally:
                await frame_q.put(None)

        # Launch submission on background task so FIFO queue controls slot acquisition & 2s cooldown
        submit_task = asyncio.create_task(self.scheduler.submit(_stream_runner, requested_slot_id=slot_id))

        def _propagate_early_failure(done_task: asyncio.Task[Any]) -> None:
            if not ready_fut.done():
                exc = done_task.exception() if not done_task.cancelled() else RuntimeError("Stream cancelled.")
                if exc is not None:
                    ready_fut.set_exception(exc)

        submit_task.add_done_callback(_propagate_early_failure)
        chosen_slot, frame_queue = await ready_fut

        async def _iter() -> AsyncIterator[StreamFrame]:
            try:
                while True:
                    item = await frame_queue.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
            finally:
                # Ensure background cooldown completes cleanly without unawaited task warnings
                if submit_task.done() and not submit_task.cancelled():
                    _ = submit_task.exception()

        return chosen_slot, _iter()

    def get_status(self) -> Dict[str, Any]:
        """Return full multi-account pool, FIFO queue, idempotency, and health-check status for `GET /v1/status`."""
        now = time.time()
        slots_info: List[Dict[str, Any]] = []
        active_count = 0
        healthy_count = 0

        for slot_id in SLOT_IDS:
            client = self._clients.get(slot_id)
            if client is not None:
                self._sync_state_from_client(slot_id, client)
            state = self._states[slot_id]
            busy = self.scheduler.is_slot_busy(slot_id)
            post_cd = self.scheduler.slot_post_cooldown_remaining(slot_id)
            if state.active:
                active_count += 1
            if state.is_available(now) and not busy and post_cd <= 0.0:
                healthy_count += 1
            slots_info.append(state.to_status_dict(now, busy=busy, post_request_cooldown=post_cd))

        return {
            "max_slots": MAX_SLOTS,
            "active_slots": active_count,
            "healthy_slots": healthy_count,
            "health_check_running": bool(self._health_task is not None and not self._health_task.done()),
            "health_check_cycles": self._health_cycles,
            "queue": self.scheduler.snapshot(),
            "idempotency": self.idempotency.snapshot(),
            "slots": slots_info,
        }
