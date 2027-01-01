# app/main.py
"""Dub by OP — PySide6-Fluent-Widgets entry point and crash logger."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path


def _ensure_safe_stdio() -> None:
    """Guarantee valid stdout/stderr/stdin in PyInstaller --windowed builds.

    Without a console window on Windows, PyInstaller sets sys.stdout and sys.stderr
    to None. Libraries such as tqdm, torch.hub, demucs, transformers, faster-whisper,
    llama-cpp-python, and qfluentwidgets call .write()/.flush() on stdio streams and
    would otherwise crash with: AttributeError: 'NoneType' object has no attribute 'write'.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if sys.stdin is None:
        sys.stdin = open(os.devnull, "r", encoding="utf-8", errors="replace")
    if getattr(sys, "__stdout__", None) is None:
        sys.__stdout__ = sys.stdout
    if getattr(sys, "__stderr__", None) is None:
        sys.__stderr__ = sys.stderr
    if getattr(sys, "__stdin__", None) is None:
        sys.__stdin__ = sys.stdin


_ensure_safe_stdio()

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from qfluentwidgets import Theme, setTheme, setThemeColor

from app.core.config import (
    APP_NAME,
    AppSettings,
    StoragePaths,
    configure_logging,
)
from app.core.key_store import KeyPoolManager
from app.core.local_gateways import GatewayConfig, LocalGatewayManager
from app.core.local_server_bridge import LocalServerBridge
from app.core.model_manager import ModelManager
from app.core.project_store import ProjectStore
from app.ui.main_window import MainWindow
from app.ui.window_chrome import (
    FluentMessageDialog,
    SingleInstanceGuard,
    bring_window_to_front,
    load_app_icon,
    register_bundled_khmer_fonts,
    set_windows_app_id,
)


def _install_crash_handler(logs_dir: Path) -> None:
    crash_file = logs_dir / "crash.log"

    def _handle_exception(exc_type, exc_value, exc_tb) -> None:
        tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.getLogger("dub_by_op").critical("Unhandled exception:\n%s", tb_str)
        try:
            with open(crash_file, "a", encoding="utf-8") as fh:
                fh.write("\n" + "=" * 60 + "\n")
                fh.write(tb_str)
        except OSError:
            pass
        app_inst = QApplication.instance()
        if app_inst is not None:
            parent = app_inst.activeWindow()
            if parent is not None:
                msg = (
                    f"{str(exc_value) or 'An unexpected error occurred.'}\n\n"
                    f"Diagnostic details were saved to:\n{crash_file}"
                )
                box = FluentMessageDialog(f"{APP_NAME} — Unexpected Issue", msg, parent, ok_text="OK")
                box.exec()

    sys.excepthook = _handle_exception


def main() -> int:
    try:
        import av  # type: ignore

        av.logging.set_level(av.logging.FATAL)
    except Exception:
        pass

    set_windows_app_id()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(load_app_icon())
    # Keep running in the Windows system tray when the main window is closed with X
    app.setQuitOnLastWindowClosed(False)

    # Single-instance guard: if Dub by OP is already open, focus it and exit immediately
    instance_guard = SingleInstanceGuard(parent=app)
    if not instance_guard.acquire_or_activate_existing():
        return 0

    paths = StoragePaths.resolve()
    configure_logging(paths.logs)
    _install_crash_handler(paths.logs)

    settings = AppSettings.load(paths.settings_file)
    project_store = ProjectStore(paths)
    model_manager = ModelManager(paths, settings)
    key_pool = KeyPoolManager()
    local_server = LocalServerBridge(
        paths=paths,
        base_url=settings.local_web_base_url,
        default_browser=settings.local_web_browser,
    )
    # Lazy-start embedded FastAPI/Uvicorn only at boot when Local Web Gemini is the active provider
    if settings.active_translation_provider == "local_web_api":
        local_server.start()

    def _get_gw_cfg(gid: str) -> GatewayConfig:
        d = settings.get_gateway_settings(gid)
        return GatewayConfig(
            gateway_id=gid,
            endpoint=d["endpoint"],
            translate_model=d["translate_model"],
            asr_model=d["asr_model"],
            api_key=d["api_key"],
        )

    gateway_manager = LocalGatewayManager(
        gateways_dir=paths.gateways,
        config_getter=_get_gw_cfg,
        custom_ffmpeg=settings.ffmpeg_custom_path,
    )

    # Register bundled Khmer TTF fonts & Segoe UI substitutions before creating UI
    register_bundled_khmer_fonts()

    # Initialize native Windows 11 Fluent theme engine before creating MainWindow
    setTheme(Theme.DARK)
    setThemeColor("#0284C7")

    window = MainWindow(
        paths=paths,
        settings=settings,
        project_store=project_store,
        model_manager=model_manager,
        key_pool=key_pool,
        local_server=local_server,
        gateway_manager=gateway_manager,
    )
    instance_guard.activationRequested.connect(lambda: bring_window_to_front(window))
    app.aboutToQuit.connect(window.shutdown_for_quit)
    window.show()
    try:
        return app.exec()
    finally:
        window.shutdown_for_quit()
        instance_guard.release()


if __name__ == "__main__":
    raise SystemExit(main())
