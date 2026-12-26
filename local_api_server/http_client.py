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
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from local_api_server.config import (
    DEFAULT_MODEL_HASHES,
    DEFAULT_USER_AGENT,
    GEMINI_APP_URL,
    GEMINI_BASE_URL,
    GEMINI_STREAM_GENERATE_URL,
    GOOGLE_LIST_ACCOUNTS_URL,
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
        model_hash = (data.get("modelHash") or DEFAULT_MODEL_HASHES["default"]).strip()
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

    def _resolve_model_hash(self, model: str) -> str:
        requested = (model or "default").strip().lower()
        if requested in self._config.model_hashes:
            return self._config.model_hashes[requested]
        if self._tokens and self._tokens.model_hash:
            return self._tokens.model_hash
        return self._config.model_hashes.get("default", DEFAULT_MODEL_HASHES["default"])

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
            model_hash = extracted.get("modelHash") or self._resolve_model_hash("default")
            email = extracted.get("email")

            if not (at_token and bl_token and fsid_token):
                raise AuthExpiredError(
                    f"Missing dynamic session tokens (at/bl/f.sid) in bootstrap response for {self.slot_id}."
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
    ) -> Tuple[Dict[str, str], str, Dict[str, str]]:
        """Build query parameters, `application/x-www-form-urlencoded` body, and headers."""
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

        model_hash = self._resolve_model_hash(model)
        headers = {
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "X-Same-Domain": "1",
            "Origin": GEMINI_BASE_URL,
            "Referer": f"{GEMINI_BASE_URL}/",
        }
        if model_hash:
            headers["x-goog-ext-525001261-jspb"] = f'[1,null,null,null,"{model_hash}"]'

        return params, encoded_body, headers

    async def stream_generate(
        self,
        prompt: str,
        model: str = "default",
        conversation_context: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
    ) -> AsyncIterator[StreamFrame]:
        """Send an HTTP/2 POST (`application/x-www-form-urlencoded`) request, automatically capture
        rotated `Set-Cookie` headers, and yield parsed `StreamFrame` objects incrementally."""
        tokens = await self.bootstrap_session(force=False)
        client = self._ensure_client()

        for attempt in range(2):
            params, encoded_body, headers = self._build_stream_generate_request(
                prompt=prompt,
                tokens=tokens,
                model=model,
                conversation_context=conversation_context,
            )
            parser = StreamChunkParser()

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
                                "Slot %s returned HTTP %d; refreshing dynamic session tokens and retrying once.",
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
                        frames = parser.feed(chunk)
                        for frame in frames:
                            if frame.error_code in (1013, 1052, 1060) and attempt == 0 and not parser.accumulated_text:
                                retry_for_token = True
                                break
                            yield frame
                        if retry_for_token:
                            break

                    if retry_for_token:
                        tokens = await self.bootstrap_session(force=True)
                        continue

                    for tail_frame in parser.finalize():
                        yield tail_frame
                    return
            except httpx.HTTPError as exc:
                raise WebClientError(
                    f"HTTP/2 stream request failed on {self.slot_id}: {exc}",
                    status_code=503,
                ) from exc

    async def generate(
        self,
        prompt: str,
        model: str = "default",
        conversation_context: Optional[Tuple[Optional[str], Optional[str], Optional[str]]] = None,
    ) -> GenerationResult:
        """Consume the chunked streaming response and return the full `GenerationResult`."""
        before_rotations = self._cookie_rotation_count
        final_text = ""
        final_thoughts = ""
        cid: Optional[str] = None
        rid: Optional[str] = None
        rcid: Optional[str] = None

        async for frame in self.stream_generate(
            prompt=prompt,
            model=model,
            conversation_context=conversation_context,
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

        if not final_text:
            raise WebClientError(
                f"Upstream stream completed without any extracted candidate text on {self.slot_id}.",
                status_code=502,
            )

        return GenerationResult(
            text=final_text,
            thoughts=final_thoughts,
            slot_id=self.slot_id,
            model=model,
            conversation_id=cid,
            response_id=rid,
            choice_id=rcid,
            cookies_rotated=self._cookie_rotation_count > before_rotations,
        )
