# local_api_server/http_client.py
"""Direct Web HTTP/2 Client using httpx with persistent per-slot cookies, dynamic token refresh,
application/x-www-form-urlencoded POST requests, rotated Set-Cookie capture, and chunked parsing."""

from __future__ import annotations

import asyncio
import http.cookies
import json
import logging
import random
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from local_api_server.config import (
    DEFAULT_FALLBACK_MODEL_HASHES,
    DEFAULT_MODEL_HASHES,
    DEFAULT_USER_AGENT,
    GEMINI_APP_URL,
    GEMINI_BASE_URL,
    GEMINI_STREAM_GENERATE_URL,
    GOOGLE_LIST_ACCOUNTS_URL,
    LEGACY_STALE_MODEL_HASHES,
    REQUIRED_AUTH_COOKIES,
    SECONDARY_AUTH_COOKIES,
    ServerConfig,
    validate_slot_id,
)
from local_api_server.parser import (
    StreamChunkParser,
    StreamFrame,
    extract_email_from_list_accounts,
    extract_session_tokens_from_html,
)
from local_api_server.storage import CookieRecord, FernetCookieStore, SlotSessionData

logger = logging.getLogger("local_api_server.http_client")


GOOGLE_ROTATE_COOKIES_URL = "https://accounts.google.com/RotateCookies"


class WebClientError(RuntimeError):
    """Base error for direct web HTTP inference failures."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class AuthExpiredError(WebClientError):
    """Raised when a slot's cookies or session tokens are rejected or expired."""

    def __init__(self, message: str = "Session cookies expired or unauthorized.") -> None:
        super().__init__(message, status_code=401)


class RateLimitError(WebClientError):
    """Raised when the upstream endpoint throttles the slot."""

    def __init__(self, message: str = "Rate limit exceeded for account slot.") -> None:
        super().__init__(message, status_code=429)


class MalformedResponseError(WebClientError):
    """Raised when an upstream response is non-JSON or fails payload structure validation."""

    def __init__(self, message: str = "Upstream returned a non-JSON or malformed payload.") -> None:
        super().__init__(message, status_code=502)


@dataclass
class CookieHealthReport:
    """Cookie jar inspection snapshot produced by periodic health checks."""

    status: str  # "valid" | "expiring_soon" | "expired" | "missing"
    total_cookies: int = 0
    missing_required: List[str] = field(default_factory=list)
    expired_cookies: List[str] = field(default_factory=list)
    expiring_soon_cookies: List[str] = field(default_factory=list)
    encrypted_file_valid: bool = True


_GEMINI_SOFT_ERROR_MARKERS = (
    "i seem to be encountering an error",
    "i encountered an error doing what you asked",
    "something went wrong. please try again",
)


def _is_gemini_soft_error(text: str) -> bool:
    normalized = (text or "").strip().lower()
    if not normalized or len(normalized) > 220:
        return False
    return any(marker in normalized for marker in _GEMINI_SOFT_ERROR_MARKERS)


@dataclass
class SessionTokens:
    """Dynamic web session context tokens maintained per slot."""

    at: str
    bl: str
    f_sid: str
    model_hash: str
    fetched_at: float
    email: Optional[str] = None

    def to_dict(self) -> Dict[str, str]:
        data = {
            "at": self.at,
            "bl": self.bl,
            "f.sid": self.f_sid,
            "modelHash": self.model_hash,
            "fetched_at": str(self.fetched_at),
        }
        if self.email:
            data["email"] = self.email
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> Optional["SessionTokens"]:
        at = (data.get("at") or "").strip()
        bl = (data.get("bl") or "").strip()
        f_sid = (data.get("f.sid") or "").strip()
        model_hash = (data.get("modelHash") or DEFAULT_MODEL_HASHES.get("default", "")).strip()
        if model_hash in LEGACY_STALE_MODEL_HASHES:
            model_hash = ""
        if not (at and bl and f_sid):
            return None
        try:
            fetched_at = float(data.get("fetched_at", "0"))
        except ValueError:
            fetched_at = 0.0
        email = (data.get("email") or "").strip().lower() or None
        return cls(
            at=at,
            bl=bl,
            f_sid=f_sid,
            model_hash=model_hash,
            fetched_at=fetched_at,
            email=email,
        )

    def is_fresh(self, ttl_seconds: float, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        return bool(self.at and self.bl and self.f_sid) and (t - self.fetched_at) < ttl_seconds


@dataclass
class GenerationResult:
    """Aggregated result of a direct HTTP/2 streaming generation request."""

    text: str
    thoughts: str
    slot_id: str
    model: str
    conversation_id: Optional[str] = None
    response_id: Optional[str] = None
    choice_id: Optional[str] = None
    cookies_rotated: bool = False
    model_hash_used: str = ""


class DirectWebHTTPClient:
    """Direct HTTP/2 client bound to an isolated account slot with persistent `httpx.Cookies`."""

    def __init__(
        self,
        slot_id: str,
        store: FernetCookieStore,
        config: Optional[ServerConfig] = None,
        initial_session: Optional[SlotSessionData] = None,
        persist_enabled: bool = True,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.slot_id = validate_slot_id(slot_id)
        self._store = store
        self._config = config or ServerConfig()
        self._persist_enabled = persist_enabled
        self._transport = transport

        self._lock = asyncio.Lock()
        self._reqid: int = random.randint(100_000, 999_999)
        self._cookie_records: Dict[Tuple[str, str, str], CookieRecord] = {}
        self._cookies = httpx.Cookies()
        self._tokens: Optional[SessionTokens] = None
        self._email: str = ""
        self._created_at: float = time.time()
        self._cookie_rotation_count: int = 0
        self._client: Optional[httpx.AsyncClient] = None

        if initial_session is not None:
            self._apply_session_data(initial_session)
        elif persist_enabled:
            loaded = self._store.load_slot(self.slot_id)
            if loaded is not None:
                self._apply_session_data(loaded)

    @property
    def email(self) -> str:
        return self._email

    @property
    def tokens(self) -> Optional[SessionTokens]:
        return self._tokens

    @property
    def cookie_rotation_count(self) -> int:
        return self._cookie_rotation_count

    @property
    def cookie_count(self) -> int:
        return len(self._cookie_records)

    def _apply_session_data(self, session: SlotSessionData) -> None:
        self._email = (session.email or "").strip().lower()
        self._created_at = session.created_at
        self._cookie_rotation_count = session.cookie_rotation_count
        self._cookie_records.clear()
        self._cookies = httpx.Cookies()

        for raw_cookie in session.cookies:
            rec = CookieRecord.from_dict(raw_cookie)
            if not rec.name:
                continue
            self._cookie_records[rec.identity_key] = rec
            self._cookies.set(rec.name, rec.value, domain=rec.domain, path=rec.path)

        if session.tokens:
            self._tokens = SessionTokens.from_dict(session.tokens)

    def export_session_data(self) -> SlotSessionData:
        return SlotSessionData(
            slot_id=self.slot_id,
            email=self._email,
            cookies=[rec.to_dict() for rec in self._cookie_records.values()],
            tokens=self._tokens.to_dict() if self._tokens else {},
            created_at=self._created_at,
            updated_at=time.time(),
            cookie_rotation_count=self._cookie_rotation_count,
        )

    def enable_persistence_and_save(self, email: Optional[str] = None) -> None:
        """Enable encrypted disk persistence and atomically write the current session."""
        if email:
            self._email = email.strip().lower()
        self._persist_enabled = True
        self._store.save_slot(self.export_session_data())

    def _default_headers(self) -> Dict[str, str]:
        return {
            "User-Agent": self._config.user_agent or DEFAULT_USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": GEMINI_BASE_URL,
            "Referer": f"{GEMINI_BASE_URL}/",
            "X-Same-Domain": "1",
        }

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            client_kwargs: Dict[str, Any] = {
                "http2": True,
                "cookies": self._cookies,
                "headers": self._default_headers(),
                "follow_redirects": True,
                "timeout": httpx.Timeout(self._config.request_timeout, connect=20.0),
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._client = httpx.AsyncClient(**client_kwargs)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    def _next_reqid(self) -> int:
        self._reqid += 100_000
        return self._reqid

    def _resolve_model_hash(self, model: str, override: Optional[str] = None) -> str:
        if override is not None:
            return override.strip()
        requested = (model or "default").strip().lower()
        configured = self._config.model_hashes.get(requested, "")
        if configured and configured not in LEGACY_STALE_MODEL_HASHES:
            return configured
        if self._tokens and self._tokens.model_hash and self._tokens.model_hash not in LEGACY_STALE_MODEL_HASHES:
            return self._tokens.model_hash
        # Accept an explicit 16+ char hex hash passed directly as model name
        if len(requested) >= 16 and all(c in "0123456789abcdef" for c in requested):
            return requested
        return ""

    def get_fallback_model_hashes(self, primary_hash: str) -> List[str]:
        """Return ordered distinct fallback/alternate `modelHash` values to try on malformed responses."""
        candidates: List[str] = []
        configured = tuple(getattr(self._config, "fallback_model_hashes", DEFAULT_FALLBACK_MODEL_HASHES))
        for candidate in configured:
            val = (candidate or "").strip()
            if val != primary_hash and val not in candidates:
                candidates.append(val)
        if "" != primary_hash and "" not in candidates:
            candidates.append("")
        return candidates

    def check_cookie_health(self, warn_window_seconds: float = 3600.0) -> CookieHealthReport:
        """Inspect both encrypted cookie storage and live `httpx.Cookies` jar for missing or expired cookies."""
        now = time.time()
        encrypted_ok = True
        if self._persist_enabled:
            stored = self._store.load_slot(self.slot_id)
            encrypted_ok = stored is not None and bool(stored.cookies)

        present_names: Dict[str, List[CookieRecord]] = {}
        for rec in self._cookie_records.values():
            if rec.name and rec.value:
                present_names.setdefault(rec.name, []).append(rec)

        # Also inspect live httpx.Cookies jar entries
        jar = self._client.cookies.jar if (self._client is not None and not self._client.is_closed) else self._cookies.jar
        for jar_cookie in jar:
            if jar_cookie.name and jar_cookie.value:
                rec = CookieRecord(
                    name=jar_cookie.name,
                    value=str(jar_cookie.value),
                    domain=jar_cookie.domain or ".google.com",
                    path=jar_cookie.path or "/",
                    expires=float(jar_cookie.expires) if jar_cookie.expires else None,
                    secure=bool(jar_cookie.secure),
                )
                present_names.setdefault(rec.name, []).append(rec)

        missing_required = [name for name in REQUIRED_AUTH_COOKIES if name not in present_names]
        has_secondary = any(name in present_names for name in SECONDARY_AUTH_COOKIES)

        expired: List[str] = []
        expiring_soon: List[str] = []
        critical_names = set(REQUIRED_AUTH_COOKIES) | set(SECONDARY_AUTH_COOKIES)

        for name in critical_names:
            recs = present_names.get(name) or []
            if not recs:
                continue
            # If all instances of a critical cookie are expired, flag expired
            expiries = [r.expires for r in recs if r.expires is not None]
            if expiries:
                latest_exp = max(expiries)
                if latest_exp <= now:
                    expired.append(name)
                elif latest_exp <= now + warn_window_seconds:
                    expiring_soon.append(name)

        if missing_required or not encrypted_ok:
            status = "missing"
        elif expired:
            status = "expired"
        elif expiring_soon or not has_secondary:
            status = "expiring_soon"
        else:
            status = "valid"

        return CookieHealthReport(
            status=status,
            total_cookies=len(self._cookie_records),
            missing_required=missing_required,
            expired_cookies=sorted(expired),
            expiring_soon_cookies=sorted(expiring_soon),
            encrypted_file_valid=encrypted_ok,
        )

    async def rotate_cookies(self) -> bool:
        """Call Google's RotateCookies endpoint to refresh short-lived __Secure-1PSIDTS cookies."""
        client = self._ensure_client()
        try:
            resp = await client.post(
                GOOGLE_ROTATE_COOKIES_URL,
                content='[000,"-0000000000000000000"]',
                headers={"Content-Type": "application/json"},
                timeout=self._config.bootstrap_timeout,
            )
            return self._capture_rotated_cookies(resp)
        except httpx.HTTPError as exc:
            logger.debug("RotateCookies failed for %s: %s", self.slot_id, exc)
            return False

    async def keep_alive_ping(self) -> Tuple[bool, str]:
        """Send lightweight RotateCookies + HTTP/2 keep-alive ping to prevent session timeout
        and persist any rotated cookies into encrypted storage."""
        try:
            await self.rotate_cookies()
            tokens = await self.bootstrap_session(force=True)
            return True, f"Keep-alive OK (bl={tokens.bl[:28]}, rotations={self._cookie_rotation_count})"
        except AuthExpiredError as exc:
            return False, str(exc)
        except WebClientError as exc:
            return False, str(exc)

    def _capture_rotated_cookies(self, response: httpx.Response) -> bool:
        """Inspect `Set-Cookie` response headers and the live `httpx.Cookies` jar,
        update isolated slot cookies, and persist atomically whenever rotation occurs."""
        rotated = False
        request_host = (response.request.url.host if response.request else None) or "gemini.google.com"

        # 1. Explicitly parse every Set-Cookie header from the response
        for raw_header in response.headers.get_list("set-cookie"):
            parsed = http.cookies.SimpleCookie()
            try:
                parsed.load(raw_header)
            except http.cookies.CookieError:
                continue

            for name, morsel in parsed.items():
                value = morsel.value
                domain = (morsel["domain"] or request_host).strip()
                path = (morsel["path"] or "/").strip() or "/"
                secure = bool(morsel["secure"]) or name.startswith("__Secure-") or name.startswith("__Host-")
                http_only = bool(morsel["httponly"])
                same_site = (morsel["samesite"] or "").strip() or None

                expires_val: Optional[float] = None
                max_age_str = (morsel["max-age"] or "").strip()
                if max_age_str:
                    try:
                        max_age = int(max_age_str)
                        if max_age > 0:
                            expires_val = time.time() + max_age
                    except ValueError:
                        pass

                rec = CookieRecord(
                    name=name,
                    value=value,
                    domain=domain,
                    path=path,
                    expires=expires_val,
                    http_only=http_only,
                    secure=secure,
                    same_site=same_site,
                )
                key = rec.identity_key
                prev = self._cookie_records.get(key)
                if prev is None or prev.value != rec.value:
                    self._cookie_records[key] = rec
                    self._cookies.set(rec.name, rec.value, domain=rec.domain, path=rec.path)
                    rotated = True

        # 2. Sync any cookies updated directly by httpx's internal cookiejar
        if self._client is not None:
            for jar_cookie in self._client.cookies.jar:
                rec = CookieRecord(
                    name=jar_cookie.name,
                    value=jar_cookie.value or "",
                    domain=jar_cookie.domain or request_host,
                    path=jar_cookie.path or "/",
                    expires=float(jar_cookie.expires) if jar_cookie.expires else None,
                    secure=bool(jar_cookie.secure),
                )
                key = rec.identity_key
                prev = self._cookie_records.get(key)
                if prev is None or prev.value != rec.value:
                    self._cookie_records[key] = rec
                    rotated = True

        if rotated:
            self._cookie_rotation_count += 1
            logger.info(
                "Captured rotated Set-Cookie header(s) for %s (rotation #%d).",
                self.slot_id,
                self._cookie_rotation_count,
            )
            if self._persist_enabled:
                self._store.save_slot(self.export_session_data())

        return rotated

    async def bootstrap_session(self, force: bool = False) -> SessionTokens:
        """Fetch and refresh dynamic web session context tokens (`at`, `bl`, `f.sid`, `modelHash`)
        and authenticated Gmail identity using direct HTTP/2 GET."""
        if (
            not force
            and self._tokens is not None
            and self._tokens.is_fresh(self._config.token_ttl_seconds)
        ):
            return self._tokens

        async with self._lock:
            if (
                not force
                and self._tokens is not None
                and self._tokens.is_fresh(self._config.token_ttl_seconds)
            ):
                return self._tokens

            client = self._ensure_client()
            try:
                response = await client.get(
                    GEMINI_APP_URL,
                    timeout=self._config.bootstrap_timeout,
                    headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
                )
            except httpx.HTTPError as exc:
                raise WebClientError(f"Bootstrap request failed for {self.slot_id}: {exc}", status_code=503) from exc

            self._capture_rotated_cookies(response)

            if response.status_code in (401, 403):
                raise AuthExpiredError(f"Slot {self.slot_id} rejected during bootstrap (HTTP {response.status_code}).")
            if response.status_code == 429:
                raise RateLimitError(f"Slot {self.slot_id} rate-limited during bootstrap.")
            if response.status_code >= 400:
                raise WebClientError(
                    f"Bootstrap failed for {self.slot_id} with HTTP {response.status_code}.",
                    status_code=response.status_code,
                )

            final_host = (response.url.host or "").lower()
            if "accounts.google.com" in final_host:
                raise AuthExpiredError(f"Slot {self.slot_id} redirected to sign-in page; cookies expired.")

            extracted = extract_session_tokens_from_html(response.text)
            at_token = extracted.get("at", "")
            bl_token = extracted.get("bl", "")
            fsid_token = extracted.get("f.sid", "")
            raw_hash = (extracted.get("modelHash") or "").strip()
            model_hash = "" if raw_hash in LEGACY_STALE_MODEL_HASHES else raw_hash
            email = extracted.get("email")

            if not (at_token and bl_token and fsid_token):
                # Attempt automatic __Secure-1PSIDTS rotation once before declaring session expired
                if await self.rotate_cookies():
                    try:
                        retry_resp = await client.get(
                            GEMINI_APP_URL,
                            timeout=self._config.bootstrap_timeout,
                            headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
                        )
                        self._capture_rotated_cookies(retry_resp)
                        extracted = extract_session_tokens_from_html(retry_resp.text)
                        at_token = extracted.get("at", "")
                        bl_token = extracted.get("bl", "")
                        fsid_token = extracted.get("f.sid", "")
                        raw_hash = (extracted.get("modelHash") or "").strip()
                        model_hash = "" if raw_hash in LEGACY_STALE_MODEL_HASHES else raw_hash
                        email = extracted.get("email") or email
                    except httpx.HTTPError:
                        pass

            if not (at_token and bl_token and fsid_token):
                raise AuthExpiredError(
                    f"Session expired for {self.slot_id} (missing at/bl/f.sid tokens). Please Re-Login this slot."
                )

            if email:
                self._email = email.strip().lower()

            self._tokens = SessionTokens(
                at=at_token,
                bl=bl_token,
                f_sid=fsid_token,
                model_hash=model_hash,
                fetched_at=time.time(),
                email=self._email or None,
            )

            if self._persist_enabled:
                self._store.save_slot(self.export_session_data())

            return self._tokens

    async def verify_account_email(self, email_hint: Optional[str] = None) -> str:
        """Verify the authenticated Gmail address for this slot using direct HTTP/2 requests."""
        tokens = await self.bootstrap_session(force=True)
        if tokens.email and "@" in tokens.email:
            self._email = tokens.email.strip().lower()
            return self._email

        # Fallback: query Google's ListAccounts endpoint with the same isolated cookie jar
        client = self._ensure_client()
        try:
            resp = await client.post(
                GOOGLE_LIST_ACCOUNTS_URL,
                content="",
                headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
                timeout=self._config.bootstrap_timeout,
            )
            self._capture_rotated_cookies(resp)
            if resp.status_code == 200:
                parsed_email = extract_email_from_list_accounts(resp.text)
                if parsed_email:
                    self._email = parsed_email.strip().lower()
                    if self._tokens is not None:
                        self._tokens.email = self._email
                    return self._email
        except httpx.HTTPError as exc:
            logger.debug("ListAccounts fallback failed for %s: %s", self.slot_id, exc)

        if email_hint and "@" in email_hint:
            self._email = email_hint.strip().lower()
            if self._tokens is not None:
                self._tokens.email = self._email
            return self._email

        raise AuthExpiredError(f"Unable to verify Gmail address for slot {self.slot_id}.")

    def _build_stream_generate_request(
        self,
        prompt: str,
        tokens: SessionTokens,
        model: str = "default",
        conversation_context: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
        include_model_hash: bool = True,
        model_hash_override: Optional[str] = None,
    ) -> Tuple[Dict[str, str], str, Dict[str, str], str]:
        """Build query parameters, `application/x-www-form-urlencoded` body, headers, and active modelHash."""
        cid, rid, rcid = conversation_context or (None, None, None)
        inner_payload = [
            [prompt],
            None,
            [cid or "", rid or "", rcid or ""],
        ]
        f_req = json.dumps(
            [None, json.dumps(inner_payload, ensure_ascii=False, separators=(",", ":"))],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        params = {
            "bl": tokens.bl,
            "f.sid": tokens.f_sid,
            "_reqid": str(self._next_reqid()),
            "rt": "c",
        }
        encoded_body = urllib.parse.urlencode({"f.req": f_req, "at": tokens.at})

        model_hash = self._resolve_model_hash(model, override=model_hash_override) if include_model_hash else ""
        headers = {
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "X-Same-Domain": "1",
            "Origin": GEMINI_BASE_URL,
            "Referer": f"{GEMINI_BASE_URL}/",
        }
        if model_hash:
            headers["x-goog-ext-525001261-jspb"] = f'[1,null,null,null,"{model_hash}"]'

        return params, encoded_body, headers, model_hash

    async def stream_generate(
        self,
        prompt: str,
        model: str = "default",
        conversation_context: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
        include_model_hash: bool = True,
        model_hash_override: Optional[str] = None,
    ) -> AsyncIterator[StreamFrame]:
        """Send an HTTP/2 POST (`application/x-www-form-urlencoded`) request, automatically capture
        rotated `Set-Cookie` headers, auto-refresh tokens on 401/403/stale session, and yield parsed frames."""
        tokens = await self.bootstrap_session(force=False)

        for attempt in range(2):
            client = self._ensure_client()
            params, encoded_body, headers, _used_hash = self._build_stream_generate_request(
                prompt=prompt,
                tokens=tokens,
                model=model,
                conversation_context=conversation_context,
                include_model_hash=include_model_hash,
                model_hash_override=model_hash_override,
            )
            parser = StreamChunkParser()
            yielded_any = False
            raw_chunks_len = 0
            parsed_frame_count = 0

            try:
                async with client.stream(
                    "POST",
                    GEMINI_STREAM_GENERATE_URL,
                    params=params,
                    content=encoded_body,
                    headers=headers,
                ) as response:
                    self._capture_rotated_cookies(response)

                    if response.status_code == 429:
                        raise RateLimitError(f"Slot {self.slot_id} hit HTTP 429 rate limit.")

                    if response.status_code in (400, 401, 403):
                        if attempt == 0:
                            logger.info(
                                "Slot %s returned HTTP %d; refreshing dynamic session tokens (at/bl/f.sid) and retrying.",
                                self.slot_id,
                                response.status_code,
                            )
                            tokens = await self.bootstrap_session(force=True)
                            continue
                        raise AuthExpiredError(
                            f"Slot {self.slot_id} authentication rejected (HTTP {response.status_code})."
                        )

                    if response.status_code >= 500:
                        raise WebClientError(
                            f"Upstream server error HTTP {response.status_code} on {self.slot_id}.",
                            status_code=response.status_code,
                        )

                    retry_for_token = False
                    async for chunk in response.aiter_text():
                        raw_chunks_len += len(chunk)
                        frames = parser.feed(chunk)
                        for frame in frames:
                            parsed_frame_count += 1
                            if frame.error_code in (1013, 1052, 1060) and attempt == 0 and not parser.accumulated_text:
                                retry_for_token = True
                                break
                            yielded_any = True
                            yield frame
                        if retry_for_token:
                            break

                    if retry_for_token:
                        logger.info(
                            "Slot %s detected stale session RPC error; refreshing at/bl/f.sid and retrying.",
                            self.slot_id,
                        )
                        tokens = await self.bootstrap_session(force=True)
                        continue

                    for tail_frame in parser.finalize():
                        parsed_frame_count += 1
                        yielded_any = True
                        yield tail_frame

                    if raw_chunks_len > 0 and parsed_frame_count == 0:
                        raise MalformedResponseError(
                            f"Upstream returned non-JSON / malformed body ({raw_chunks_len} bytes) on {self.slot_id}."
                        )
                    return
            except httpx.HTTPError as exc:
                if attempt == 0 and not yielded_any:
                    logger.warning(
                        "HTTP/2 stream stalled/failed on %s (%s); resetting connection and retrying once.",
                        self.slot_id,
                        exc,
                    )
                    await self.aclose()
                    continue
                raise WebClientError(
                    f"HTTP/2 stream request failed on {self.slot_id}: {exc}",
                    status_code=503,
                ) from exc

    async def generate(
        self,
        prompt: str,
        model: str = "default",
        conversation_context: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
        validate_output: Optional[Callable[[str], Optional[str]]] = None,
    ) -> GenerationResult:
        """Consume the chunked streaming response with self-healing error recovery:
        - HTTP 401/403 or stale session -> refresh dynamic tokens (`at`, `bl`, `f.sid`) & retry
        - Non-JSON / malformed payload -> switch to fallback/alternate `modelHash` & retry
        - HTTP 429 -> raises `RateLimitError` immediately so SlotManager fails over to next idle slot
        """
        before_rotations = self._cookie_rotation_count
        tokens = await self.bootstrap_session(force=False)
        primary_hash = self._resolve_model_hash(model)
        hash_plan: List[str] = [primary_hash] + self.get_fallback_model_hashes(primary_hash)

        last_error: Optional[Exception] = None
        for idx, active_hash in enumerate(hash_plan):
            final_text = ""
            final_thoughts = ""
            cid: Optional[str] = None
            rid: Optional[str] = None
            rcid: Optional[str] = None

            try:
                async for frame in self.stream_generate(
                    prompt=prompt,
                    model=model,
                    conversation_context=conversation_context,
                    include_model_hash=bool(active_hash),
                    model_hash_override=active_hash,
                ):
                    if frame.text:
                        final_text = frame.text
                    if frame.thoughts:
                        final_thoughts = frame.thoughts
                    if frame.conversation_id:
                        cid = frame.conversation_id
                    if frame.response_id:
                        rid = frame.response_id
                    if frame.choice_id:
                        rcid = frame.choice_id

                if not final_text or _is_gemini_soft_error(final_text):
                    raise MalformedResponseError(
                        f"Empty or soft-error reply on {self.slot_id}: {final_text[:120]!r}"
                    )

                if validate_output is not None:
                    validation_err = validate_output(final_text)
                    if validation_err:
                        raise MalformedResponseError(validation_err)

                return GenerationResult(
                    text=final_text,
                    thoughts=final_thoughts,
                    slot_id=self.slot_id,
                    model=model,
                    conversation_id=cid,
                    response_id=rid,
                    choice_id=rcid,
                    cookies_rotated=self._cookie_rotation_count > before_rotations,
                    model_hash_used=active_hash,
                )
            except RateLimitError:
                # Propagate immediately so MultiAccountSlotManager marks rate-limited & fails over
                raise
            except MalformedResponseError as exc:
                last_error = exc
                if idx + 1 < len(hash_plan):
                    next_hash = hash_plan[idx + 1]
                    logger.warning(
                        "Slot %s received non-JSON/malformed payload (%s); switching modelHash %r -> %r and retrying.",
                        self.slot_id,
                        exc,
                        active_hash or "<default>",
                        next_hash or "<default>",
                    )
                    continue
                raise
            except AuthExpiredError:
                raise
            except WebClientError as exc:
                last_error = exc
                if idx + 1 < len(hash_plan):
                    await self.aclose()
                    await self.bootstrap_session(force=True)
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise MalformedResponseError(f"Failed generating valid response on {self.slot_id}.")
