# app/ui/window_chrome.py
"""Native Windows 10/11 dark titlebar (DWM), taskbar AppUserModelID, and Dub by OP app icon helpers."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

_APP_ICON_CACHE: Optional[QIcon] = None


def get_asset_path(filename: str) -> Path:
    """Resolve bundled asset path for both source runs and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        cand = base / "app" / "assets" / filename
        if cand.exists():
            return cand
        cand2 = base / "assets" / filename
        if cand2.exists():
            return cand2
    return Path(__file__).resolve().parents[1] / "assets" / filename


def load_app_icon() -> QIcon:
    global _APP_ICON_CACHE
    if _APP_ICON_CACHE is not None and not _APP_ICON_CACHE.isNull():
        return _APP_ICON_CACHE
    icon = QIcon()
    for name in ("app_icon.ico", "app_icon.png"):
        p = get_asset_path(name)
        if p.exists():
            icon = QIcon(str(p))
            if not icon.isNull():
                break
    _APP_ICON_CACHE = icon
    return icon


def load_brand_pixmap(size: int = 38) -> Optional[QPixmap]:
    p = get_asset_path("app_icon.png")
    if not p.exists():
        return None
    pm = QPixmap(str(p))
    if pm.isNull():
        return None
    from PySide6.QtCore import Qt

    return pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def set_windows_app_id(app_id: str = "OPStudio.DubByOP.Studio.1") -> None:
    """Set Windows AppUserModelID so the Windows Taskbar displays the Dub by OP icon instead of python.exe."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def _hex_to_colorref(hex_rgb: str) -> int:
    """Convert #RRGGBB to Win32 COLORREF (0x00BBGGRR)."""
    h = hex_rgb.lstrip("#")
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b << 16) | (g << 8) | r


def apply_dark_titlebar(widget: QWidget) -> None:
    """Apply dark Windows 10/11 title bar (#0B1120) and Dub by OP icon to any top-level window or dialog."""
    icon = load_app_icon()
    if not icon.isNull():
        widget.setWindowIcon(icon)

    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        use_dark = ctypes.c_int(1)
        # Windows 10 20H1+ & Windows 11 immersive dark mode
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
        # Older Windows 10 fallback attribute
        dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
        # Windows 11 exact dark studio navy caption, crisp light text, and subtle border
        caption_col = ctypes.c_int(_hex_to_colorref("#0B1120"))
        text_col = ctypes.c_int(_hex_to_colorref("#F8FAFC"))
        border_col = ctypes.c_int(_hex_to_colorref("#1E293B"))
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption_col), ctypes.sizeof(caption_col))
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_col), ctypes.sizeof(text_col))
        dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border_col), ctypes.sizeof(border_col))
    except Exception:
        pass


class _GlobalDarkTitleBarFilter(QObject):
    """Automatically styles every QMainWindow, QDialog, and QMessageBox when shown."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            apply_dark_titlebar(obj)
        return super().eventFilter(obj, event)


def install_global_dark_titlebar(app: QApplication) -> _GlobalDarkTitleBarFilter:
    flt = _GlobalDarkTitleBarFilter(app)
    app.installEventFilter(flt)
    return flt
