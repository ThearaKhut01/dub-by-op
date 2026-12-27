# app/core/key_store.py
"""Windows Credential Manager API key store (keyring) + multi-key cooldown & failover pool."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("dub_by_op.key_store")

SERVICE_NAME = "DubByOP"
FAILOVER_STATUS_CODES = {401, 402, 429, 500, 502, 503, 504}


@dataclass
class KeyHealth:
    provider: str
    key_index: int
    masked_key: str
    cooldown_until: float = 0.0
    last_status: int = 200
    last_error: str = ""
    success_count: int = 0
    error_count: int = 0

    def is_available(self, now: Optional[float] = None) -> bool:
        t = time.time() if now is None else now
        return t >= self.cooldown_until

    def remaining_cooldown(self, now: Optional[float] = None) -> float:
        t = time.time() if now is None else now
        return max(0.0, self.cooldown_until - t)


def mask_api_key(key: str) -> str:
    k = (key or "").strip()
    if len(k) <= 8:
        return "*" * len(k)
    return f"{k[:4]}...{k[-4:]}"


class CredentialKeyStore:
    """Persists multi-key lists securely in Windows Credential Manager via keyring."""

    def __init__(self, service_name: str = SERVICE_NAME) -> None:
        self.service_name = service_name
        self._memory_fallback: Dict[str, List[str]] = {}
        self._keyring_available = self._probe_keyring()

    @staticmethod
    def _probe_keyring() -> bool:
        try:
            import keyring  # type: ignore

            _ = keyring.get_keyring()
            return True
        except Exception as exc:
            logger.warning("keyring unavailable (%s); using session-only memory store.", exc)
            return False

    def get_keys(self, provider: str) -> List[str]:
        provider = provider.strip().lower()
        if self._keyring_available:
            try:
                import keyring  # type: ignore

                raw = keyring.get_password(self.service_name, f"keys:{provider}")
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return [str(k).strip() for k in parsed if str(k).strip()]
            except Exception as exc:
                logger.warning("Failed reading keyring for %s: %s", provider, exc)
        return list(self._memory_fallback.get(provider, []))

    def set_keys(self, provider: str, keys: List[str]) -> None:
        provider = provider.strip().lower()
        cleaned: List[str] = []
        seen = set()
        for k in keys:
            s = (k or "").strip()
            if s and s not in seen:
                cleaned.append(s)
                seen.add(s)
        self._memory_fallback[provider] = cleaned

        if self._keyring_available:
            try:
                import keyring  # type: ignore

                keyring.set_password(self.service_name, f"keys:{provider}", json.dumps(cleaned))
            except Exception as exc:
                logger.warning("Failed saving keyring for %s: %s", provider, exc)

    def add_key(self, provider: str, key: str) -> List[str]:
        keys = self.get_keys(provider)
        k = (key or "").strip()
        if k and k not in keys:
            keys.append(k)
            self.set_keys(provider, keys)
        return keys

    def remove_key(self, provider: str, index: int) -> List[str]:
        keys = self.get_keys(provider)
        if 0 <= index < len(keys):
            keys.pop(index)
            self.set_keys(provider, keys)
        return keys


class KeyPoolManager:
    """Tracks per-key cooldowns on HTTP 429/401/402/5xx and live monitor events."""

    def __init__(self, store: Optional[CredentialKeyStore] = None) -> None:
        self.store = store or CredentialKeyStore()
        self._lock = threading.RLock()
        self._health: Dict[Tuple[str, str], KeyHealth] = {}
        self._events: List[Dict[str, str]] = []
        self._rr_cursor: Dict[str, int] = {}

    def _entry(self, provider: str, key: str, idx: int) -> KeyHealth:
        tk = (provider, key)
        if tk not in self._health:
            self._health[tk] = KeyHealth(
                provider=provider,
                key_index=idx,
                masked_key=mask_api_key(key),
            )
        else:
            self._health[tk].key_index = idx
        return self._health[tk]

    def acquire_key(self, provider: str, explicit_keys: Optional[List[str]] = None) -> Optional[str]:
        """Return next non-cooled-down API key for provider, or None if all keys are cooling down."""
        provider = provider.strip().lower()
        keys = explicit_keys if explicit_keys is not None else self.store.get_keys(provider)
        if not keys:
            return None

        now = time.time()
        with self._lock:
            start = self._rr_cursor.get(provider, 0) % len(keys)
            for offset in range(len(keys)):
                idx = (start + offset) % len(keys)
                key = keys[idx]
                h = self._entry(provider, key, idx)
                if h.is_available(now):
                    self._rr_cursor[provider] = (idx + 1) % len(keys)
                    return key
            return None

    def next_available_wait(self, provider: str, explicit_keys: Optional[List[str]] = None) -> float:
        provider = provider.strip().lower()
        keys = explicit_keys if explicit_keys is not None else self.store.get_keys(provider)
        if not keys:
            return 0.0
        now = time.time()
        with self._lock:
            waits = [self._entry(provider, k, i).remaining_cooldown(now) for i, k in enumerate(keys)]
            return min(waits) if waits else 0.0

    def report_success(self, provider: str, key: str) -> None:
        provider = provider.strip().lower()
        with self._lock:
            h = self._entry(provider, key, 0)
            h.success_count += 1
            h.last_status = 200
            h.last_error = ""
            h.cooldown_until = 0.0
            self._record_event(provider, h.masked_key, "200 OK", "ok")

    def report_failure(
        self,
        provider: str,
        key: str,
        status_code: int,
        error_msg: str = "",
        retry_after: Optional[float] = None,
    ) -> float:
        """Apply cooldown based on HTTP status code (429/401/402/5xx) and return cooldown duration."""
        provider = provider.strip().lower()
        if retry_after is not None and retry_after > 0:
            cooldown = float(retry_after)
        elif status_code in (401, 402):
            cooldown = 3600.0  # Invalid or out-of-credit key -> quarantine 1 hour
        elif status_code == 429:
            cooldown = 60.0  # Rate-limited -> 60s cooldown
        elif status_code >= 500:
            cooldown = 20.0  # Transient server error -> 20s cooldown
        else:
            cooldown = 10.0

        with self._lock:
            h = self._entry(provider, key, 0)
            h.error_count += 1
            h.last_status = status_code
            h.last_error = error_msg[:200]
            h.cooldown_until = time.time() + cooldown
            self._record_event(
                provider,
                h.masked_key,
                f"HTTP {status_code} (cooldown {int(cooldown)}s): {error_msg[:80]}",
                "error",
            )
        return cooldown

    def record_event(self, provider: str, key_label: str, detail: str, level: str = "info") -> None:
        """Public thread-safe hook for recording live translation / failover events from any provider."""
        with self._lock:
            self._record_event(provider.strip().lower(), key_label, detail, level)

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()

    def _record_event(self, provider: str, masked: str, detail: str, level: str) -> None:
        self._events.append(
            {
                "time": time.strftime("%H:%M:%S"),
                "provider": provider,
                "key": masked,
                "detail": detail,
                "level": level,
            }
        )
        if len(self._events) > 200:
            self._events = self._events[-200:]

    def purge_key(self, provider: str, key: str) -> None:
        """Remove runtime health entry for a deleted API key so it never lingers in Live Monitor."""
        tk = (provider.strip().lower(), (key or "").strip())
        with self._lock:
            self._health.pop(tk, None)

    def snapshot_health(
        self,
        include_stored: bool = False,
        stored_providers: Tuple[str, ...] = ("gemini", "openai", "custom_openai"),
    ) -> List[KeyHealth]:
        with self._lock:
            if not include_stored:
                return list(self._health.values())
            merged: List[KeyHealth] = []
            stored_set = set(stored_providers)
            for prov in stored_providers:
                for idx, raw_key in enumerate(self.store.get_keys(prov)):
                    tk = (prov, raw_key)
                    existing = self._health.get(tk)
                    if existing is not None:
                        merged.append(existing)
                    else:
                        merged.append(
                            KeyHealth(
                                provider=prov,
                                key_index=idx,
                                masked_key=mask_api_key(raw_key),
                            )
                        )
            for tk, h in self._health.items():
                if tk[0] not in stored_set:
                    merged.append(h)
            return merged

    def snapshot_events(self) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._events)
