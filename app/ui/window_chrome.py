# app/ui/window_chrome.py
"""Windows 10/11 taskbar AppUserModelID, DWM theme-aware titlebar, and Dub by OP icon helpers."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette, QPixmap
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QDialog, QWidget
from qfluentwidgets import Dialog, isDarkTheme

_APP_ICON_CACHE: Optional[QIcon] = None
_BUNDLED_KHMER_FONTS: List[str] = []

SINGLE_INSTANCE_SERVER_NAME = "OPStudio.DubByOP.SingleInstance"
SINGLE_INSTANCE_MUTEX_NAME = "OPStudio.DubByOP.SingleInstanceMutex"


class SingleInstanceGuard(QObject):
    """Enforces a single running desktop instance and focuses the existing window on duplicate launch."""

    activationRequested = Signal()

    def __init__(
        self,
        server_name: str = SINGLE_INSTANCE_SERVER_NAME,
        mutex_name: str = SINGLE_INSTANCE_MUTEX_NAME,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.server_name = server_name
        self.mutex_name = mutex_name
        self._server: Optional[QLocalServer] = None
        self._mutex_handle: Optional[int] = None

    def acquire_or_activate_existing(self) -> bool:
        """Return True if this process is the primary instance.
        Return False if another instance is already running (after signaling it to come to the front)."""
        # 1. Try signaling an already-running primary instance over QLocalSocket
        probe = QLocalSocket(self)
        probe.connectToServer(self.server_name)
        if probe.waitForConnected(250):
            try:
                probe.write(b"ACTIVATE")
                probe.flush()
                probe.waitForBytesWritten(250)
            finally:
                probe.disconnectFromServer()
                probe.close()
            return False

        # 2. Acquire OS-level named mutex on Windows (also honored by Inno Setup AppMutex)
        if sys.platform == "win32":
            try:
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.CreateMutexW(None, False, self.mutex_name)
                last_err = kernel32.GetLastError()
                ERROR_ALREADY_EXISTS = 183
                if handle and last_err == ERROR_ALREADY_EXISTS:
                    kernel32.CloseHandle(handle)
                    return False
                self._mutex_handle = int(handle) if handle else None
            except Exception:
                pass

        # 3. Clean up any stale socket left after a previous crash and start QLocalServer
        QLocalServer.removeServer(self.server_name)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if server.listen(self.server_name):
            self._server = server
        return True

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(150)
            _ = sock.readAll()
            sock.disconnectFromServer()
            sock.close()
            self.activationRequested.emit()

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None
        if self._mutex_handle and sys.platform == "win32":
            try:
                ctypes.windll.kernel32.CloseHandle(self._mutex_handle)
            except Exception:
                pass
            self._mutex_handle = None


def bring_window_to_front(window: QWidget) -> None:
    """Restore a minimized or tray-hidden window while preserving Maximized state cleanly."""
    was_maximized = bool(window.windowState() & Qt.WindowState.WindowMaximized)
    if window.isMinimized():
        if was_maximized:
            window.showMaximized()
        else:
            window.showNormal()
    elif not window.isVisible():
        if was_maximized:
            window.showMaximized()
        else:
            window.show()
    window.raise_()
    window.activateWindow()
    if sys.platform == "win32":
        try:
            hwnd = int(window.winId())
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


class FluentMessageDialog(Dialog):
    """Native FramelessDialog-based Fluent modal message box (avoids MaskDialogBase translucent/click issues on Windows)."""

    def __init__(
        self,
        title: str,
        content: str,
        parent: Optional[QWidget] = None,
        ok_text: str = "OK",
        cancel_text: Optional[str] = None,
    ) -> None:
        super().__init__(title, content, parent)
        self.setTitleBarVisible(False)
        self.setWindowTitle(title)
        self.contentLabel.setWordWrap(True)
        self.yesButton.setText(ok_text)
        if cancel_text is None:
            self.hideCancelButton()
        else:
            self.cancelButton.setText(cancel_text)

        # Clean compact width without stretching to parent's full 1500px width
        self.setMinimumSize(380, 150)
        self.setMaximumSize(540, 620)
        self.contentLabel.setMaximumWidth(480)
        self.titleLabel.setMaximumWidth(480)
        self.adjustSize()
        w = max(380, min(520, self.sizeHint().width() + 24))
        h = max(160, min(600, self.sizeHint().height() + 12))
        self.setFixedSize(w, h)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.yesButton.setDefault(True)
        self.yesButton.setAutoDefault(True)

        if parent is not None and parent.isVisible():
            center = parent.frameGeometry().center()
            self.move(center.x() - self.width() // 2, center.y() - self.height() // 2)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)


def apply_fluent_dialog_surface(dialog: QDialog) -> None:
    """Match standalone QDialog surface to the active Fluent Dark/Light theme."""
    pal = dialog.palette()
    bg = QColor("#202020") if isDarkTheme() else QColor("#F3F3F3")
    fg = QColor("#F8FAFC") if isDarkTheme() else QColor("#1E293B")
    pal.setColor(QPalette.ColorRole.Window, bg)
    pal.setColor(QPalette.ColorRole.WindowText, fg)
    dialog.setPalette(pal)
    dialog.setAutoFillBackground(True)
    apply_dark_titlebar(dialog)


def get_fonts_dir() -> Path:
    """Resolve bundled Khmer fonts folder for both source runs and PyInstaller builds."""
    if getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        for cand in (base / "app" / "assets" / "fonts", base / "assets" / "fonts"):
            if cand.is_dir():
                return cand
    return Path(__file__).resolve().parents[1] / "assets" / "fonts"


def register_bundled_khmer_fonts() -> List[str]:
    """Load bundled Khmer TTF fonts into Qt and register them as global fallbacks for Segoe UI
    so Fluent widgets never fall back to Windows' tiny DaunPenh font."""
    global _BUNDLED_KHMER_FONTS
    loaded: List[str] = []
    fonts_dir = get_fonts_dir()
    if fonts_dir.is_dir():
        for font_file in sorted(fonts_dir.glob("*.ttf")) + sorted(fonts_dir.glob("*.otf")):
            fid = QFontDatabase.addApplicationFont(str(font_file))
            if fid >= 0:
                for fam in QFontDatabase.applicationFontFamilies(fid):
                    if fam and fam not in loaded:
                        loaded.append(fam)

    _BUNDLED_KHMER_FONTS = loaded
    preferred_order = [
        f
        for f in ("Noto Sans Khmer", "Kantumruy Pro", "Battambang", "Leelawadee UI", "Khmer UI")
        if f in loaded or f in ("Leelawadee UI", "Khmer UI")
    ]
    for fam in loaded:
        if fam not in preferred_order:
            preferred_order.insert(0, fam)

    for base_family in (
        "Segoe UI",
        "Segoe UI Variable",
        "Segoe UI Variable Text",
        "Segoe UI Variable Display",
        "Arial",
        "MS Shell Dlg 2",
        "Microsoft YaHei",
    ):
        QFont.insertSubstitutions(base_family, preferred_order)

    return list(_BUNDLED_KHMER_FONTS)


def get_preferred_khmer_font() -> str:
    """Return the highest-priority registered Khmer font family."""
    for candidate in ("Noto Sans Khmer", "Kantumruy Pro", "Battambang"):
        if candidate in _BUNDLED_KHMER_FONTS:
            return candidate
    return "Leelawadee UI"


def get_available_caption_fonts() -> List[str]:
    """Return ordered Khmer-ready base font families that resolve 1:1 in both Qt preview and FFmpeg/libass."""
    subweight_suffixes = (" thin", " extralight", " light", " medium", " semibold", " extrabold", " black")
    ordered: List[str] = []
    for fam in _BUNDLED_KHMER_FONTS:
        low = fam.lower()
        if any(low.endswith(s) for s in subweight_suffixes):
            continue
        if fam not in ordered:
            ordered.append(fam)
    for fallback in ("Noto Sans Khmer", "Kantumruy Pro", "Battambang", "Leelawadee UI", "Khmer UI", "Arial"):
        if fallback not in ordered:
            ordered.append(fallback)
    return ordered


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
    return pm.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


def set_windows_app_id(app_id: str = "OPStudio.DubByOP.Studio.1") -> None:
    """Set Windows AppUserModelID so the Windows Taskbar displays the Dub by OP icon instead of python.exe."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def apply_dark_titlebar(widget: QWidget) -> None:
    """Apply theme-aware Windows 10/11 DWM immersive mode and app icon to standalone dialogs."""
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
        use_dark = ctypes.c_int(1 if isDarkTheme() else 0)
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
        dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
    except Exception:
        pass


class _GlobalThemeTitleBarFilter(QObject):
    """Applies app icon and theme-aware DWM dark/light caption to top-level dialogs."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            apply_dark_titlebar(obj)
        return super().eventFilter(obj, event)


def install_global_dark_titlebar(app: QApplication) -> _GlobalThemeTitleBarFilter:
    flt = _GlobalThemeTitleBarFilter(app)
    app.installEventFilter(flt)
    return flt
