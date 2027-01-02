# app/ui/edge_bridge_dialog.py
"""Chrome VPN bridge control panel for Edge TTS (WARP)."""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QVBoxLayout

from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    StrongBodyLabel,
    isDarkTheme,
)

from app.engines import edge_bridge
from app.ui.window_chrome import apply_dark_titlebar


def _apply_fluent_dialog_surface(dialog: QDialog) -> None:
    """Match dialog window surface to the active Fluent Dark/Light theme without global QSS."""
    pal = dialog.palette()
    bg = QColor("#202020") if isDarkTheme() else QColor("#F3F3F3")
    fg = QColor("#F8FAFC") if isDarkTheme() else QColor("#1E293B")
    pal.setColor(QPalette.ColorRole.Window, bg)
    pal.setColor(QPalette.ColorRole.WindowText, fg)
    pal.setColor(QPalette.ColorRole.Base, QColor("#111827") if isDarkTheme() else QColor("#FFFFFF"))
    pal.setColor(QPalette.ColorRole.Text, fg)
    dialog.setPalette(pal)
    dialog.setAutoFillBackground(True)
    apply_dark_titlebar(dialog)


class EdgeBridgeDialog(QDialog):
    """Shows bridge hub state, connected workers and controls (launch/start/stop/refresh)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("WARP / Chrome Bridge — Edge TTS")
        self.resize(680, 540)
        _apply_fluent_dialog_surface(self)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(8)

        root.addWidget(StrongBodyLabel("Chrome bridge hub", self))
        self.lbl_hub = BodyLabel("Checking bridge status...", self)
        self.lbl_hub.setWordWrap(True)
        root.addWidget(self.lbl_hub)
        self.lbl_guidance = CaptionLabel(
            "1) Start Hub  2) Launch Chrome Bridge  3) Click Install Urban VPN in that Chrome profile, "
            "enable it and pick a country (warp=off is valid for Urban VPN)  4) Refresh Country. "
            "A connected chrome-bridge is added automatically when tts_warp_egresses is blank; "
            "WARP is used alongside it when its local proxy port is open.",
            self,
        )
        self.lbl_guidance.setWordWrap(True)
        root.addWidget(self.lbl_guidance)

        row = QHBoxLayout()
        self.btn_start = PrimaryPushButton("Start Hub", self)
        self.btn_stop = PushButton("Stop Hub", self)
        self.btn_launch = PushButton("Launch Chrome Bridge", self)
        for button in (self.btn_start, self.btn_stop, self.btn_launch):
            row.addWidget(button)
        root.addLayout(row)

        row2 = QHBoxLayout()
        self.btn_urban = PrimaryPushButton("Install Urban VPN", self)
        self.btn_urban.setToolTip(
            f"Open the Urban VPN Chrome Web Store page in the bridge Chrome profile:\n"
            f"{edge_bridge.URBAN_VPN_STORE_URL}"
        )
        self.btn_refresh = PushButton("Refresh Country", self)
        self.btn_copy = PushButton("Copy Extension Folder", self)
        for button in (self.btn_urban, self.btn_refresh, self.btn_copy):
            row2.addWidget(button)
        root.addLayout(row2)

        root.addWidget(StrongBodyLabel("Workers", self))
        self.txt_workers = PlainTextEdit(self)
        self.txt_workers.setReadOnly(True)
        self.txt_workers.setMinimumHeight(210)
        root.addWidget(self.txt_workers)

        root.addWidget(CaptionLabel("Egress pool / bridge state", self))
        self.txt_pool = PlainTextEdit(self)
        self.txt_pool.setReadOnly(True)
        self.txt_pool.setMaximumHeight(120)
        root.addWidget(self.txt_pool)

        self.btn_start.clicked.connect(self._start_hub)
        self.btn_stop.clicked.connect(self._stop_hub)
        self.btn_launch.clicked.connect(self._launch_chrome)
        self.btn_urban.clicked.connect(self._install_urban_vpn)
        self.btn_refresh.clicked.connect(self._refresh_geo)
        self.btn_copy.clicked.connect(self._copy_ext)
        self._note = ""

        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self.refresh_status)
        self._timer.start()
        self.refresh_status()

    # ------------------------------------------------------------------ actions
    def _start_hub(self) -> None:
        edge_bridge.bridge_server.start(timeout=4.0)
        self.refresh_status()

    def _stop_hub(self) -> None:
        edge_bridge.bridge_server.stop(timeout=4.0)
        self.refresh_status()

    def _launch_chrome(self) -> None:
        if not edge_bridge.bridge_server.running:
            edge_bridge.bridge_server.start(timeout=4.0)
        result = edge_bridge.launch_chrome_bridge()
        self._note = str(result.get("message") or "")
        self.refresh_status()

    def _install_urban_vpn(self) -> None:
        result = edge_bridge.open_urban_vpn_store()
        self._note = str(result.get("message") or "")
        self.refresh_status()

    def _refresh_geo(self) -> None:
        notified = edge_bridge.refresh_worker_geo()
        if notified:
            self._note = (
                f"Country refresh requested for {notified} worker(s) — "
                "the cloudflare trace result appears within a few seconds."
            )
        else:
            self._note = "No connected bridge worker to refresh. Launch Chrome Bridge and wait for it to connect."
        self.refresh_status()

    def _copy_ext(self) -> None:
        path = str(edge_bridge.ensure_extension_dir())
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(path)
        self._note = f"Extension folder copied:\n{path}"
        self.refresh_status()

    # ------------------------------------------------------------------ render
    def refresh_status(self) -> None:
        status = edge_bridge.bridge_status()
        running = bool(status.get("running"))
        port = int(status.get("port") or edge_bridge.bridge_port())
        workers = status.get("workers") or []
        if running:
            self.lbl_hub.setText(
                f"Hub RUNNING on ws://{edge_bridge.BRIDGE_HOST}:{port} — "
                f"{len(workers)} worker(s) connected"
                + (f" | error: {status.get('error')}" if status.get("error") else "")
            )
        else:
            self.lbl_hub.setText(
                f"Hub STOPPED (port {port})"
                + (f" | error: {status.get('error')}" if status.get("error") else "")
            )
            self.lbl_hub.setText(
                f"Hub STOPPED (port {port}) — click Start Hub"
            )
        if not workers:
            self.txt_workers.setPlainText(
                "No bridge worker connected.\nLaunch Chrome Bridge, enable the extension and Urban VPN, "
                "then wait a few seconds."
            )
        else:
            lines = []
            now = time.time()
            for worker in workers:
                geo_at = float(worker.get("geo_updated_at") or 0.0)
                if geo_at > 0:
                    age = max(0, int(now - geo_at))
                    geo_state = f"geo {age}s ago"
                else:
                    geo_state = "geo not refreshed yet"
                geo_err = str(worker.get("geo_error") or "").strip()
                if geo_err:
                    geo_state += f" ({geo_err})"
                lines.append(
                    f"{worker.get('worker_id', '?')} | {worker.get('country', '??')} | "
                    f"IP {worker.get('ip') or '--'} | colo {worker.get('colo') or '--'} | "
                    f"warp={worker.get('warp', 'off')} | {geo_state} | served={worker.get('served', 0)} | "
                    f"avg {worker.get('avg_ms', 0)} ms | in-flight {worker.get('in_flight', 0)}"
                )
            self.txt_workers.setPlainText("\n".join(lines))
        pool = status.get("pool")
        ext_dir = status.get("extension_dir") or ""
        launch = status.get("launch") or {}
        launch_msg = str(launch.get("message") or "").strip()
        if pool:
            pool_text = str(pool)
            if launch.get("ok") is False and launch_msg:
                pool_text = launch_msg + "\n" + pool_text
            self.txt_pool.setPlainText(pool_text)
        else:
            lines = []
            if self._note:
                lines.append(self._note)
            if launch_msg:
                lines.append(launch_msg)
            lines.append(f"Extension folder: {ext_dir}")
            self.txt_pool.setPlainText("\n".join(lines))

    def closeEvent(self, event):  # noqa: N802 - Qt naming
        self._timer.stop()
        super().closeEvent(event)
