# local_api_server/browser_login.py
"""Isolated Playwright browser login (real Chrome or Opera) with temporary profile cleanup."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from local_api_server.config import (
    GEMINI_APP_URL,
    REQUIRED_AUTH_COOKIES,
    SECONDARY_AUTH_COOKIES,
    validate_slot_id,
)
from local_api_server.storage import CookieRecord

logger = logging.getLogger("local_api_server.browser_login")


class BrowserLoginError(RuntimeError):
    """Raised when isolated browser login fails, times out, or cannot launch a browser."""


@dataclass
class BrowserLoginResult:
    """Cookies and metadata captured from a completed isolated browser login."""

    slot_id: str
    cookies: List[Dict[str, Any]] = field(default_factory=list)
    email_hint: Optional[str] = None
    browser_used: str = ""
    profile_deleted: bool = False


def _candidate_browser_paths(browser: str) -> List[Path]:
    """Return candidate executable paths for real Chrome or Opera installations."""
    system = platform.system().lower()
    choice = (browser or "auto").strip().lower()
    candidates: List[Path] = []

    if system == "windows":
        pf = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files"))
        pf86 = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))

        chrome_paths = [
            pf / "Google" / "Chrome" / "Application" / "chrome.exe",
            pf86 / "Google" / "Chrome" / "Application" / "chrome.exe",
            local_app / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        opera_paths = [
            local_app / "Programs" / "Opera" / "opera.exe",
            local_app / "Programs" / "Opera GX" / "opera.exe",
            pf / "Opera" / "opera.exe",
            pf86 / "Opera" / "opera.exe",
            local_app / "Programs" / "Opera" / "launcher.exe",
        ]
    elif system == "darwin":
        chrome_paths = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ]
        opera_paths = [
            Path("/Applications/Opera.app/Contents/MacOS/Opera"),
            Path("/Applications/Opera GX.app/Contents/MacOS/Opera"),
        ]
    else:
        chrome_paths = [
            Path("/usr/bin/google-chrome"),
            Path("/usr/bin/google-chrome-stable"),
            Path("/usr/bin/chromium"),
            Path("/usr/bin/chromium-browser"),
        ]
        opera_paths = [
            Path("/usr/bin/opera"),
            Path("/usr/bin/opera-stable"),
            Path("/snap/bin/opera"),
        ]

    if choice == "chrome":
        candidates.extend(chrome_paths)
        for bin_name in ("chrome", "google-chrome", "google-chrome-stable"):
            resolved = shutil.which(bin_name)
            if resolved:
                candidates.append(Path(resolved))
    elif choice == "opera":
        candidates.extend(opera_paths)
        for bin_name in ("opera", "opera-stable"):
            resolved = shutil.which(bin_name)
            if resolved:
                candidates.append(Path(resolved))
    elif choice == "auto":
        candidates.extend(chrome_paths)
        candidates.extend(opera_paths)
        for bin_name in ("chrome", "google-chrome", "opera"):
            resolved = shutil.which(bin_name)
            if resolved:
                candidates.append(Path(resolved))
    else:
        explicit = Path(browser).expanduser()
        if explicit.exists():
            candidates.append(explicit)

    seen = set()
    unique: List[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def resolve_browser_launch_target(browser: str = "auto") -> Tuple[Optional[str], Optional[str], str]:
    """Resolve `(executable_path, playwright_channel, display_name)` for real Chrome or Opera."""
    choice = (browser or "auto").strip().lower()
    for candidate in _candidate_browser_paths(browser):
        if candidate.is_file():
            label = "opera" if "opera" in candidate.name.lower() or "opera" in str(candidate).lower() else "chrome"
            return str(candidate), None, label

    if choice in ("chrome", "auto"):
        return None, "chrome", "chrome"

    raise BrowserLoginError(
        f"Could not locate a real '{browser}' browser installation on this machine."
    )


def _handle_readonly_unlink(func: Any, path: str, _exc_info: Any) -> None:
    """Clear read-only attributes on Windows before retrying file/dir removal."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def force_delete_directory(directory: Path, retries: int = 12, delay_seconds: float = 0.25) -> bool:
    """Immediately delete a temporary browser profile directory with Windows lock-retry handling."""
    target = Path(directory)
    if not target.exists():
        return True

    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            shutil.rmtree(target, onerror=_handle_readonly_unlink)
        except OSError as exc:
            last_error = exc
        if not target.exists():
            return True
        time.sleep(delay_seconds * (1.0 + attempt * 0.25))

    if target.exists():
        logger.warning(
            "Temporary profile directory %s could not be fully removed (%s).",
            target,
            last_error,
        )
        return False
    return True


def _cookies_indicate_authenticated(cookies: List[Dict[str, Any]]) -> bool:
    names = {
        str(c.get("name", "")): str(c.get("value", ""))
        for c in cookies
        if isinstance(c, dict) and c.get("name") and c.get("value")
    }
    if not all(req in names for req in REQUIRED_AUTH_COOKIES):
        return False
    return any(sec in names for sec in SECONDARY_AUTH_COOKIES)


def _is_authenticated_gemini_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    if host != "gemini.google.com":
        return False
    path = (parsed.path or "").lower()
    return not path.startswith("/signin")


class IsolatedBrowserLogin:
    """Launches a real Chrome or Opera browser via Playwright with an isolated temporary
    user profile directory, captures all session cookies upon successful login, closes
    the browser, and immediately deletes the temporary profile directory."""

    def __init__(
        self,
        browser: str = "auto",
        login_url: str = GEMINI_APP_URL,
        timeout_seconds: float = 300.0,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.browser = browser
        self.login_url = login_url
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds

    def login_sync(self, slot_id: str, browser: Optional[str] = None) -> BrowserLoginResult:
        """Run interactive isolated browser login synchronously and return captured cookies."""
        validated_slot = validate_slot_id(slot_id)
        chosen_browser = browser or self.browser
        executable_path, channel, browser_label = resolve_browser_launch_target(chosen_browser)

        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserLoginError(
                "Playwright is not installed. Install it with `pip install playwright`."
            ) from exc

        profile_dir = Path(tempfile.mkdtemp(prefix=f"isolated_profile_{validated_slot}_"))
        context = None
        captured_cookies: List[Dict[str, Any]] = []
        email_hint: Optional[str] = None

        try:
            with sync_playwright() as pw:
                launch_kwargs: Dict[str, Any] = {
                    "user_data_dir": str(profile_dir),
                    "headless": False,
                    "args": [
                        "--disable-blink-features=AutomationControlled",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--disable-default-apps",
                    ],
                    "viewport": {"width": 1200, "height": 840},
                }
                if executable_path:
                    launch_kwargs["executable_path"] = executable_path
                elif channel:
                    launch_kwargs["channel"] = channel

                logger.info(
                    "Launching isolated %s login window for %s (temp profile: %s).",
                    browser_label,
                    validated_slot,
                    profile_dir,
                )
                context = pw.chromium.launch_persistent_context(**launch_kwargs)
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(self.login_url, wait_until="domcontentloaded", timeout=60_000)

                deadline = time.monotonic() + self.timeout_seconds
                authenticated = False

                while time.monotonic() < deadline:
                    if context.pages:
                        active_page = context.pages[0]
                    else:
                        raise BrowserLoginError("Browser window was closed before login completed.")

                    raw_cookies = context.cookies()
                    current_url = active_page.url or ""

                    if _is_authenticated_gemini_url(current_url) and _cookies_indicate_authenticated(raw_cookies):
                        # Brief settle wait so secondary rotation cookies (__Secure-1PSIDTS) finalize
                        time.sleep(1.5)
                        raw_cookies = context.cookies()
                        try:
                            email_val = active_page.evaluate(
                                "() => (window.WIZ_global_data && window.WIZ_global_data.oPEP7c) || ''"
                            )
                            if isinstance(email_val, str) and "@" in email_val:
                                email_hint = email_val.strip().lower()
                        except Exception:
                            pass

                        captured_cookies = [
                            CookieRecord.from_dict(c).to_dict()
                            for c in raw_cookies
                            if isinstance(c, dict) and c.get("name")
                        ]
                        authenticated = True
                        break

                    time.sleep(self.poll_interval_seconds)

                if not authenticated:
                    raise BrowserLoginError(
                        f"Timed out after {self.timeout_seconds:.0f}s waiting for login on {validated_slot}."
                    )
        finally:
            if context is not None:
                try:
                    context.close()
                except Exception as exc:
                    logger.debug("Error closing browser context for %s: %s", validated_slot, exc)

            # Immediately delete the temporary user profile directory once browser closes
            deleted = force_delete_directory(profile_dir)
            if not deleted:
                logger.error("Failed to remove temporary browser profile %s.", profile_dir)

        return BrowserLoginResult(
            slot_id=validated_slot,
            cookies=captured_cookies,
            email_hint=email_hint,
            browser_used=browser_label,
            profile_deleted=not profile_dir.exists(),
        )

    async def login_async(self, slot_id: str, browser: Optional[str] = None) -> BrowserLoginResult:
        """Run isolated browser login on a worker thread without blocking the async event loop."""
        return await asyncio.to_thread(self.login_sync, slot_id, browser)
