# local_api_server/storage.py
"""Fernet-encrypted cookie & session storage with atomic .tmp -> .bak -> rename writes."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.fernet import Fernet, InvalidToken

from local_api_server.config import SLOT_IDS, validate_slot_id

logger = logging.getLogger("local_api_server.storage")


@dataclass
class CookieRecord:
    """Normalized HTTP cookie representation compatible with Playwright and httpx."""

    name: str
    value: str
    domain: str = ".google.com"
    path: str = "/"
    expires: Optional[float] = None
    http_only: bool = False
    secure: bool = True
    same_site: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CookieRecord":
        expires_raw = data.get("expires")
        expires_val: Optional[float] = None
        if expires_raw is not None:
            try:
                parsed = float(expires_raw)
                if parsed > 0:
                    expires_val = parsed
            except (TypeError, ValueError):
                expires_val = None

        return cls(
            name=str(data.get("name", "")).strip(),
            value=str(data.get("value", "")),
            domain=str(data.get("domain") or ".google.com"),
            path=str(data.get("path") or "/"),
            expires=expires_val,
            http_only=bool(data.get("http_only", data.get("httpOnly", False))),
            secure=bool(data.get("secure", True)),
            same_site=data.get("same_site", data.get("sameSite")),
        )

    @property
    def identity_key(self) -> tuple[str, str, str]:
        return (self.name, self.domain.lstrip(".").lower(), self.path or "/")


@dataclass
class SlotSessionData:
    """Encrypted payload schema persisted per account slot."""

    slot_id: str
    email: str = ""
    cookies: List[Dict[str, Any]] = field(default_factory=list)
    tokens: Dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cookie_rotation_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "email": self.email,
            "cookies": self.cookies,
            "tokens": self.tokens,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "cookie_rotation_count": self.cookie_rotation_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SlotSessionData":
        slot_id = validate_slot_id(str(data.get("slot_id", "")))
        cookies_raw = data.get("cookies") or []
        tokens_raw = data.get("tokens") or {}
        now = time.time()
        return cls(
            slot_id=slot_id,
            email=str(data.get("email", "")).strip().lower(),
            cookies=[CookieRecord.from_dict(c).to_dict() for c in cookies_raw if isinstance(c, dict) and c.get("name")],
            tokens={str(k): str(v) for k, v in tokens_raw.items() if v is not None},
            created_at=float(data.get("created_at", now)),
            updated_at=float(data.get("updated_at", now)),
            cookie_rotation_count=int(data.get("cookie_rotation_count", 0)),
        )


def atomic_write_bytes(target_path: Path, payload: bytes) -> Path:
    """Atomically write bytes to disk:
    1. Write full payload + fsync to <target>.tmp
    2. If <target> already exists, back it up to <target>.bak
    3. Atomically rename <target>.tmp -> <target> via os.replace()
    """
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    bak_path = target_path.with_name(f"{target_path.name}.bak")
    bak_tmp_path = target_path.with_name(f"{target_path.name}.bak.tmp")

    try:
        with open(tmp_path, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        if target_path.exists():
            shutil.copy2(target_path, bak_tmp_path)
            with open(bak_tmp_path, "rb+") as bak_handle:
                bak_handle.flush()
                os.fsync(bak_handle.fileno())
            os.replace(bak_tmp_path, bak_path)

        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        for leftover in (tmp_path, bak_tmp_path):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
        raise


class FernetCookieStore:
    """Isolated per-slot Fernet-encrypted session store using atomic disk writes."""

    def __init__(
        self,
        storage_dir: Path,
        key_file: Optional[Path] = None,
        fernet_key: Optional[str | bytes] = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.slots_dir = self.storage_dir / "slots"
        self.key_file = Path(key_file) if key_file is not None else (self.storage_dir / ".fernet.key")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.slots_dir.mkdir(parents=True, exist_ok=True)

        self._global_lock = threading.RLock()
        self._slot_locks: Dict[str, threading.RLock] = {
            slot_id: threading.RLock() for slot_id in SLOT_IDS
        }
        self._fernet = Fernet(self._resolve_key(fernet_key))

    def _resolve_key(self, explicit_key: Optional[str | bytes]) -> bytes:
        if explicit_key is not None:
            return explicit_key.encode("utf-8") if isinstance(explicit_key, str) else explicit_key

        env_key = os.environ.get("LOCAL_API_FERNET_KEY", "").strip()
        if env_key:
            return env_key.encode("utf-8")

        with self._global_lock:
            if self.key_file.exists():
                raw = self.key_file.read_bytes().strip()
                if raw:
                    return raw

            generated = Fernet.generate_key()
            atomic_write_bytes(self.key_file, generated)
            try:
                os.chmod(self.key_file, 0o600)
            except OSError:
                pass
            return generated

    def slot_path(self, slot_id: str) -> Path:
        validated = validate_slot_id(slot_id)
        return self.slots_dir / f"{validated}.enc"

    def backup_path(self, slot_id: str) -> Path:
        path = self.slot_path(slot_id)
        return path.with_name(f"{path.name}.bak")

    def save_slot(self, session: SlotSessionData) -> Path:
        """Encrypt and atomically persist a slot's cookies and dynamic tokens."""
        slot_id = validate_slot_id(session.slot_id)
        session.slot_id = slot_id
        session.updated_at = time.time()

        plaintext = json.dumps(
            session.to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        encrypted = self._fernet.encrypt(plaintext)

        target = self.slot_path(slot_id)
        with self._slot_locks[slot_id]:
            return atomic_write_bytes(target, encrypted)

    def _decrypt_file(self, file_path: Path) -> SlotSessionData:
        ciphertext = file_path.read_bytes().strip()
        plaintext = self._fernet.decrypt(ciphertext)
        parsed = json.loads(plaintext.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Decrypted slot session payload is not a JSON object.")
        return SlotSessionData.from_dict(parsed)

    def load_slot(self, slot_id: str) -> Optional[SlotSessionData]:
        """Decrypt and load a slot's stored session, falling back to .bak if needed."""
        validated = validate_slot_id(slot_id)
        target = self.slot_path(validated)
        backup = self.backup_path(validated)

        with self._slot_locks[validated]:
            if target.exists():
                try:
                    return self._decrypt_file(target)
                except (InvalidToken, ValueError, json.JSONDecodeError, OSError) as exc:
                    logger.warning(
                        "Primary encrypted file for %s failed (%s); attempting .bak recovery.",
                        validated,
                        exc,
                    )

            if backup.exists():
                try:
                    recovered = self._decrypt_file(backup)
                    logger.info("Recovered slot %s from backup %s.", validated, backup.name)
                    return recovered
                except (InvalidToken, ValueError, json.JSONDecodeError, OSError) as exc:
                    logger.error("Backup encrypted file for %s also unreadable: %s", validated, exc)
                    return None

            return None

    def delete_slot(self, slot_id: str) -> bool:
        """Delete a slot's encrypted primary, backup, and temporary files."""
        validated = validate_slot_id(slot_id)
        target = self.slot_path(validated)
        removed_any = False

        with self._slot_locks[validated]:
            for suffix in ("", ".bak", ".tmp", ".bak.tmp"):
                candidate = target.with_name(f"{target.name}{suffix}")
                if candidate.exists():
                    try:
                        candidate.unlink()
                        removed_any = True
                    except OSError as exc:
                        logger.warning("Failed deleting %s: %s", candidate, exc)
        return removed_any

    def list_stored_slots(self) -> List[str]:
        """Return sorted valid slot IDs that have an encrypted file (or backup) on disk."""
        found: List[str] = []
        for slot_id in SLOT_IDS:
            if self.slot_path(slot_id).exists() or self.backup_path(slot_id).exists():
                found.append(slot_id)
        return found
