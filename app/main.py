# app/main.py
"""Dub by OP — PySide6 / Qt6 application entry point, dark modern theme, and crash logger."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.config import (
    APP_NAME,
    AppSettings,
    StoragePaths,
    configure_logging,
)
from app.core.key_store import KeyPoolManager
from app.core.local_server_bridge import LocalServerBridge
from app.core.model_manager import ModelManager
from app.core.project_store import ProjectStore
from app.ui.main_window import MainWindow
from app.ui.window_chrome import (
    install_global_dark_titlebar,
    load_app_icon,
    set_windows_app_id,
)

DARK_STYLESHEET = """
QWidget {
    background-color: #0B1120;
    color: #E2E8F0;
    font-family: "Segoe UI", "Leelawadee UI", sans-serif;
    font-size: 12px;
    outline: none;
}
QPushButton:focus, QListWidget:focus, QListWidget::item:focus, QTableWidget:focus, QTabBar::tab:focus, QCheckBox:focus, QComboBox:focus {
    outline: none;
}
QMainWindow {
    background-color: #060B16;
}
QTabWidget::pane {
    border: 1px solid #1E293B;
    border-radius: 8px;
    background-color: #0F172A;
}
QTabBar::tab {
    background-color: #111827;
    color: #94A3B8;
    padding: 7px 14px;
    margin-right: 3px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background-color: #1E293B;
    color: #38BDF8;
    font-weight: 700;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #475569;
}
QPushButton:disabled {
    background-color: #0F172A;
    color: #475569;
    border-color: #1E293B;
}
QLineEdit, QComboBox, QSpinBox, QTextEdit {
    background-color: #111827;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 6px;
}
QTableWidget {
    background-color: #0F172A;
    alternate-background-color: #111827;
    gridline-color: #1E293B;
    border: 1px solid #1E293B;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 6px;
    border: none;
    font-weight: 600;
}
QListWidget {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 4px;
}
QListWidget::item {
    padding: 10px 10px;
    border-radius: 6px;
    color: #CBD5E1;
}
QListWidget::item:selected {
    background-color: #0369A1;
    color: #FFFFFF;
    font-weight: 700;
}
QProgressBar {
    background-color: #111827;
    border: 1px solid #1E293B;
    border-radius: 6px;
    text-align: center;
    color: #F8FAFC;
    font-size: 10px;
}
QProgressBar::chunk {
    background-color: #0284C7;
    border-radius: 5px;
}
"""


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
        if QApplication.instance() is not None:
            box = QMessageBox()
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(f"{APP_NAME} — Unexpected Issue")
            box.setText(str(exc_value) or "An unexpected error occurred.")
            box.setInformativeText(f"Diagnostic details were saved to:\n{crash_file}")
            box.setDetailedText(tb_str)
            box.exec()

    sys.excepthook = _handle_exception


def main() -> int:
    try:
        import av  # type: ignore

        av.logging.set_level(av.logging.FATAL)
    except Exception:
        pass
    set_windows_app_id()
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
    local_server.start()

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(load_app_icon())
    app.setFont(QFont("Segoe UI", 9))
    app.setStyleSheet(DARK_STYLESHEET)
    _chrome_filter = install_global_dark_titlebar(app)

    window = MainWindow(
        paths=paths,
        settings=settings,
        project_store=project_store,
        model_manager=model_manager,
        key_pool=key_pool,
        local_server=local_server,
    )
    window.show()
    try:
        return app.exec()
    finally:
        local_server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
