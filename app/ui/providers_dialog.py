# app/ui/providers_dialog.py
"""Fluent Design Providers dialog ('Keys & Endpoints', 'Web Accounts (15)', 'Live Monitor') and Web Gemini Assist dialog."""

from __future__ import annotations

import webbrowser
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QStackedWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ListWidget,
    PasswordLineEdit,
    PrimaryPushButton,
    PushButton,
    SimpleCardWidget,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
    TextEdit,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
    isDarkTheme,
)

from app.core.config import AppSettings, StoragePaths
from app.core.key_store import KeyPoolManager, mask_api_key
from app.core.local_server_bridge import LocalServerBridge
from app.core.models import DubSegment
from app.engines.translator import (
    apply_web_gemini_reply,
    build_web_gemini_prompt,
    parse_web_gemini_reply,
)
from app.ui.window_chrome import FluentMessageDialog, apply_dark_titlebar

WEB_GEMINI_URL = "https://gemini.google.com/app"


def _apply_fluent_dialog_surface(dialog: QDialog) -> None:
    """Match dialog window surface to the active Fluent Dark/Light theme without global QSS."""
    pal = dialog.palette()
    bg = QColor("#202020") if isDarkTheme() else QColor("#F3F3F3")
    fg = QColor("#F8FAFC") if isDarkTheme() else QColor("#1E293B")
    pal.setColor(QPalette.ColorRole.Window, bg)
    pal.setColor(QPalette.ColorRole.WindowText, fg)
    dialog.setPalette(pal)
    dialog.setAutoFillBackground(True)
    apply_dark_titlebar(dialog)


class _SlotLoginWorker(QThread):
    """Background worker that launches isolated Chrome/Opera login without blocking Qt's UI thread."""

    finished_login = Signal(str, bool, str)

    def __init__(self, bridge: LocalServerBridge, slot_id: str, browser: str, parent=None) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._slot_id = slot_id
        self._browser = browser

    def run(self) -> None:
        ok, msg, _ = self._bridge.login_slot(self._slot_id, browser=self._browser)
        self.finished_login.emit(self._slot_id, ok, msg)


class ProvidersDialog(QDialog):
    """Fluent Design dialog for API keys, 15-slot Local Web HTTP/2 accounts, and live cooldown monitor."""

    def __init__(
        self,
        settings: AppSettings,
        paths: StoragePaths,
        key_pool: KeyPoolManager,
        parent=None,
        local_server: Optional[LocalServerBridge] = None,
        initial_page: int = 0,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.paths = paths
        self.key_pool = key_pool
        self.local_server = local_server
        self._login_worker: Optional[_SlotLoginWorker] = None

        self.setWindowTitle("Translation Providers — Dub by OP")
        self.setFixedSize(880, 600)
        _apply_fluent_dialog_surface(self)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # Left sidebar card
        side_card = CardWidget(self)
        side_card.setFixedWidth(200)
        side_lay = QVBoxLayout(side_card)
        side_lay.setContentsMargins(12, 14, 12, 12)
        side_lay.setSpacing(10)
        side_lay.addWidget(StrongBodyLabel("Providers", side_card))

        self.sidebar = ListWidget(side_card)
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sidebar.addItems(["Keys & Endpoints", "Web Accounts (15)", "Live Monitor"])
        self.sidebar.currentRowChanged.connect(self._switch_page)
        side_lay.addWidget(self.sidebar, 1)
        root.addWidget(side_card)

        # Right stacked content
        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_keys_page())
        self.stack.addWidget(self._build_web_accounts_page())
        self.stack.addWidget(self._build_monitor_page())
        root.addWidget(self.stack, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        self._load_provider_keys()
        self._refresh_web_accounts()
        self._refresh_monitor()
        start_idx = max(0, min(2, int(initial_page)))
        self.sidebar.setCurrentRow(start_idx)

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1:
            self._refresh_web_accounts()
        elif idx == 2:
            self._refresh_monitor()

    def _on_tick(self) -> None:
        idx = self.stack.currentIndex()
        if idx == 1:
            self._refresh_web_accounts()
        elif idx == 2:
            self._refresh_monitor()

    def _build_keys_page(self) -> QWidget:
        page = SimpleCardWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        lay.addWidget(SubtitleLabel("Keys & Endpoints", page))
        lay.addWidget(CaptionLabel("API keys are encrypted in Windows Credential Manager with automatic multi-key failover.", page))

        form = QFormLayout()
        form.setSpacing(10)
        self.cmb_provider = ComboBox(page)
        self.cmb_provider.addItem("Local Web Gemini (15-Slot HTTP/2)", userData="local_web_api")
        self.cmb_provider.addItem("Google Gemini API", userData="gemini")
        self.cmb_provider.addItem("Web Gemini Chat (Free Copy / Paste)", userData="web_gemini")
        self.cmb_provider.addItem("OpenAI", userData="openai")
        self.cmb_provider.addItem("Custom OpenAI-Compatible", userData="custom_openai")
        self.cmb_provider.addItem("Google Translate (Free / No Key)", userData="google_translate")
        self.cmb_provider.addItem("Offline Qwen3 4B GGUF", userData="offline_qwen3")

        idx = self.cmb_provider.findData(self.settings.active_translation_provider)
        if idx >= 0:
            self.cmb_provider.setCurrentIndex(idx)
        self.cmb_provider.currentIndexChanged.connect(self._load_provider_keys)

        self.ed_model = LineEdit(page)
        self.ed_base_url = LineEdit(page)
        self.ed_base_url.setText(self.settings.custom_openai_base_url)
        form.addRow(BodyLabel("Active Provider:", page), self.cmb_provider)
        form.addRow(BodyLabel("Model Name:", page), self.ed_model)
        form.addRow(BodyLabel("Base URL:", page), self.ed_base_url)
        lay.addLayout(form)

        # Multi-key input row
        add_row = QHBoxLayout()
        add_row.setSpacing(8)
        self.ed_new_key = PasswordLineEdit(page)
        self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")
        btn_add = PushButton(FluentIcon.ADD, "Add Key", page)
        btn_add.clicked.connect(self._add_key)
        add_row.addWidget(self.ed_new_key, 1)
        add_row.addWidget(btn_add)
        lay.addLayout(add_row)

        self.tbl_keys = TableWidget(page)
        self.tbl_keys.setColumnCount(3)
        self.tbl_keys.setRowCount(0)
        self.tbl_keys.setBorderVisible(True)
        self.tbl_keys.setBorderRadius(8)
        self.tbl_keys.setHorizontalHeaderLabels(["#", "Stored Key (Masked)", "Action"])
        self.tbl_keys.verticalHeader().setVisible(False)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_keys.setColumnWidth(0, 44)
        self.tbl_keys.setColumnWidth(2, 96)
        lay.addWidget(self.tbl_keys, 1)

        footer = QHBoxLayout()
        note = CaptionLabel("Multiple keys auto-failover on HTTP 429 / 401 / 402 / 5xx with per-key cooldown.", page)
        btn_save = PrimaryPushButton(FluentIcon.SAVE, "Save Settings", page)
        btn_save.clicked.connect(self._save_settings)
        footer.addWidget(note)
        footer.addStretch(1)
        footer.addWidget(btn_save)
        lay.addLayout(footer)
        return page

    def _build_web_accounts_page(self) -> QWidget:
        page = SimpleCardWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_row.addWidget(SubtitleLabel("Local Web API — 15 Isolated Slots", page))
        hdr_row.addStretch(1)
        self.lbl_server_status = CaptionLabel("Checking...", page)
        hdr_row.addWidget(self.lbl_server_status)
        lay.addLayout(hdr_row)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        ctrl_row.addWidget(BodyLabel("Browser:", page))
        self.cmb_web_browser = ComboBox(page)
        self.cmb_web_browser.addItem("Auto (Chrome / Opera)", userData="auto")
        self.cmb_web_browser.addItem("Google Chrome", userData="chrome")
        self.cmb_web_browser.addItem("Opera", userData="opera")
        b_idx = self.cmb_web_browser.findData(self.settings.local_web_browser)
        if b_idx >= 0:
            self.cmb_web_browser.setCurrentIndex(b_idx)
        ctrl_row.addWidget(self.cmb_web_browser)

        self.btn_start_local_server = PushButton(FluentIcon.PLAY, "Start Server", page)
        self.btn_start_local_server.clicked.connect(self._ensure_local_server_started)
        ctrl_row.addWidget(self.btn_start_local_server)

        btn_use_local = PrimaryPushButton(FluentIcon.CHECKBOX, "Set as Active Provider", page)
        btn_use_local.clicked.connect(self._activate_local_web_provider)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(btn_use_local)
        lay.addLayout(ctrl_row)

        self.tbl_slots = TableWidget(page)
        self.tbl_slots.setColumnCount(5)
        self.tbl_slots.setRowCount(0)
        self.tbl_slots.setBorderVisible(True)
        self.tbl_slots.setBorderRadius(8)
        self.tbl_slots.setHorizontalHeaderLabels(["Slot", "Verified Gmail", "Status", "Rot / Req", "Action"])
        self.tbl_slots.verticalHeader().setVisible(False)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl_slots.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tbl_slots.setColumnWidth(0, 112)
        self.tbl_slots.setColumnWidth(2, 102)
        self.tbl_slots.setColumnWidth(3, 80)
        self.tbl_slots.setColumnWidth(4, 134)
        lay.addWidget(self.tbl_slots, 1)

        self.lbl_slot_hint = CaptionLabel(
            "Each slot uses an isolated temp browser profile (deleted after login), Fernet-encrypted cookies, and duplicate-Gmail rejection.",
            page,
        )
        self.lbl_slot_hint.setWordWrap(True)
        lay.addWidget(self.lbl_slot_hint)
        return page

    def _build_monitor_page(self) -> QWidget:
        page = SimpleCardWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.addWidget(SubtitleLabel("Live Monitor — Slots, Keys & Failover Events", page))
        hdr.addStretch(1)
        btn_clear = PushButton(FluentIcon.DELETE, "Clear Events", page)
        btn_clear.setFixedHeight(28)
        btn_clear.clicked.connect(self._clear_monitor_events)
        hdr.addWidget(btn_clear)
        lay.addLayout(hdr)

        self.lbl_monitor_summary = CaptionLabel("Live refresh every 1.5s...", page)
        lay.addWidget(self.lbl_monitor_summary)

        self.tbl_health = TableWidget(page)
        self.tbl_health.setColumnCount(5)
        self.tbl_health.setRowCount(0)
        self.tbl_health.setBorderVisible(True)
        self.tbl_health.setBorderRadius(8)
        self.tbl_health.setHorizontalHeaderLabels(["Provider", "Slot / Key", "Status", "Cooldown", "OK / Err"])
        self.tbl_health.verticalHeader().setVisible(False)
        self.tbl_health.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_health.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_health.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_health.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.tbl_health.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tbl_health.setColumnWidth(0, 118)
        self.tbl_health.setColumnWidth(2, 110)
        self.tbl_health.setColumnWidth(3, 82)
        self.tbl_health.setColumnWidth(4, 78)
        lay.addWidget(self.tbl_health, 1)

        self.txt_events = TextEdit(page)
        self.txt_events.setReadOnly(True)
        self.txt_events.setFixedHeight(160)
        self.txt_events.setPlaceholderText("Live translation API requests and failover events appear here...")
        self._last_events_text = ""
        lay.addWidget(self.txt_events)
        return page

    def _clear_monitor_events(self) -> None:
        self.key_pool.clear_events()
        self._last_events_text = ""
        self.txt_events.clear()
        self._refresh_monitor()

    def _ensure_local_server_started(self) -> None:
        if self.local_server is None:
            return
        self.local_server.start()
        self._refresh_web_accounts()
        if self.local_server.is_running:
            InfoBar.success(
                "Local Server Running",
                f"Listening on {self.local_server.base_url}",
                duration=2500,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )

    def _activate_local_web_provider(self) -> None:
        self.settings.active_translation_provider = "local_web_api"
        self.settings.local_web_browser = str(self.cmb_web_browser.currentData() or "auto")
        self.settings.save(self.paths.settings_file)
        idx = self.cmb_provider.findData("local_web_api")
        if idx >= 0:
            self.cmb_provider.setCurrentIndex(idx)
        self.lbl_slot_hint.setText("Active translation provider set to Local Web Gemini (15-Slot HTTP/2).")
        InfoBar.success(
            "Provider Activated",
            "Local Web Gemini (15-Slot HTTP/2) is now active.",
            duration=2500,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _refresh_web_accounts(self) -> None:
        if not hasattr(self, "tbl_slots"):
            return
        if self.local_server is None:
            self.lbl_server_status.setText("Server Bridge Unavailable")
            self.tbl_slots.setRowCount(0)
            return

        status: Dict[str, Any] = self.local_server.get_status()
        running = bool(status.get("running"))
        active = int(status.get("active_slots", 0))
        healthy = int(status.get("healthy_slots", 0))
        base_url = str(status.get("base_url", "http://127.0.0.1:8000"))

        if running:
            self.lbl_server_status.setText(f"● {base_url}  |  Active: {active}/15 (Healthy: {healthy})")
            self.btn_start_local_server.setEnabled(False)
            self.btn_start_local_server.setText("Running")
        else:
            self.lbl_server_status.setText(f"○ Offline  |  Stored Active: {active}/15")
            self.btn_start_local_server.setEnabled(True)
            self.btn_start_local_server.setText("Start Server")

        slots = status.get("slots") or []
        login_busy = self._login_worker is not None and self._login_worker.isRunning()
        self.tbl_slots.setRowCount(len(slots))

        for row, info in enumerate(slots):
            self.tbl_slots.setRowHeight(row, 40)
            sid = str(info.get("slot_id", ""))
            email = str(info.get("email") or "—")
            is_active = bool(info.get("active"))
            is_avail = bool(info.get("available"))
            cd = float(info.get("cooldown_remaining_seconds") or 0.0)
            rot = int(info.get("cookie_rotation_count") or 0)
            reqs = int(info.get("request_count") or 0)

            if not is_active:
                state_txt = "Empty"
            elif is_avail:
                state_txt = "Ready"
            elif cd > 0:
                state_txt = f"Cooldown {int(cd)}s"
            else:
                state_txt = "Auth Needed"

            self.tbl_slots.setItem(row, 0, QTableWidgetItem(sid))
            self.tbl_slots.setItem(row, 1, QTableWidgetItem(email))
            self.tbl_slots.setItem(row, 2, QTableWidgetItem(state_txt))
            self.tbl_slots.setItem(row, 3, QTableWidgetItem(f"{rot} / {reqs}"))

            cell = QWidget(self.tbl_slots)
            cell_lay = QHBoxLayout(cell)
            cell_lay.setContentsMargins(2, 2, 2, 2)
            cell_lay.setSpacing(4)

            btn_login = PushButton("Re-Login" if is_active else "Login", cell)
            btn_login.setFixedHeight(28)
            btn_login.setEnabled(not login_busy)
            btn_login.clicked.connect(lambda _=False, s=sid: self._start_slot_login(s))
            cell_lay.addWidget(btn_login)

            if is_active:
                btn_rm = TransparentToolButton(FluentIcon.DELETE, cell)
                btn_rm.setFixedSize(28, 28)
                btn_rm.setToolTip(f"Remove {sid} encrypted session")
                btn_rm.installEventFilter(ToolTipFilter(btn_rm, 300, ToolTipPosition.TOP))
                btn_rm.setEnabled(not login_busy)
                btn_rm.clicked.connect(lambda _=False, s=sid: self._remove_slot(s))
                cell_lay.addWidget(btn_rm)

            self.tbl_slots.setCellWidget(row, 4, cell)

    def _start_slot_login(self, slot_id: str) -> None:
        if self.local_server is None:
            return
        if self._login_worker is not None and self._login_worker.isRunning():
            return
        browser = str(self.cmb_web_browser.currentData() or "auto")
        self.settings.local_web_browser = browser
        self.settings.save(self.paths.settings_file)

        self.lbl_slot_hint.setText(
            f"Launching isolated {browser} browser for {slot_id}... Sign into Google/Gemini in the window that opens."
        )

        self._login_worker = _SlotLoginWorker(self.local_server, slot_id, browser, self)
        self._login_worker.finished_login.connect(self._on_slot_login_done)
        self._login_worker.start()
        self._refresh_web_accounts()

    def _on_slot_login_done(self, slot_id: str, ok: bool, message: str) -> None:
        self._login_worker = None
        self._refresh_web_accounts()
        if ok:
            self.key_pool.record_event("local_web_api", slot_id, message, "ok")
            self.lbl_slot_hint.setText(message)
            InfoBar.success(
                f"Slot Activated — {slot_id}",
                message,
                duration=3000,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
        else:
            self.key_pool.record_event("local_web_api", slot_id, f"Login rejected: {message[:90]}", "error")
            self.lbl_slot_hint.setText(message)
            box = FluentMessageDialog(f"Slot Login Rejected — {slot_id}", message, self, ok_text="OK")
            box.exec()

    def _remove_slot(self, slot_id: str) -> None:
        if self.local_server is None:
            return
        self.local_server.remove_slot(slot_id)
        self.lbl_slot_hint.setText(f"Removed encrypted session for {slot_id}.")
        self._refresh_web_accounts()
        InfoBar.warning(
            "Slot Removed",
            f"Deleted encrypted session for {slot_id}.",
            duration=2500,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _current_provider(self) -> str:
        return str(self.cmb_provider.currentData() or "gemini")

    def _load_provider_keys(self) -> None:
        prov = self._current_provider()
        if prov == "local_web_api":
            self.ed_model.setText(self.settings.local_web_model)
            self.ed_base_url.setText(self.settings.local_web_base_url)
            self.ed_base_url.setEnabled(True)
            self.ed_new_key.setEnabled(False)
            self.ed_new_key.setPlaceholderText("Managed via 'Web Accounts (15)' isolated browser login — no API key needed.")
        elif prov == "gemini":
            self.ed_model.setText(self.settings.gemini_model)
            self.ed_base_url.setEnabled(False)
            self.ed_new_key.setEnabled(True)
            self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")
        elif prov == "openai":
            self.ed_model.setText(self.settings.openai_model)
            self.ed_base_url.setEnabled(False)
            self.ed_new_key.setEnabled(True)
            self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")
        elif prov == "custom_openai":
            self.ed_model.setText(self.settings.custom_openai_model)
            self.ed_base_url.setText(self.settings.custom_openai_base_url)
            self.ed_base_url.setEnabled(True)
            self.ed_new_key.setEnabled(True)
            self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")
        else:
            self.ed_model.setText("n/a")
            self.ed_base_url.setEnabled(False)
            self.ed_new_key.setEnabled(True)
            self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")

        keys = self.key_pool.store.get_keys(prov)
        self.tbl_keys.setRowCount(len(keys))
        for i, key in enumerate(keys):
            self.tbl_keys.setRowHeight(i, 38)
            self.tbl_keys.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.tbl_keys.setItem(i, 1, QTableWidgetItem(mask_api_key(key)))
            btn_rm = PushButton(FluentIcon.DELETE, "Remove", self.tbl_keys)
            btn_rm.setFixedHeight(28)
            btn_rm.clicked.connect(lambda _=False, idx=i: self._remove_key(idx))
            self.tbl_keys.setCellWidget(i, 2, btn_rm)

    def _add_key(self) -> None:
        k = self.ed_new_key.text().strip()
        if not k:
            return
        self.key_pool.store.add_key(self._current_provider(), k)
        self.ed_new_key.clear()
        self._load_provider_keys()
        InfoBar.success("Key Saved", "Added key to Windows Credential Manager.", duration=2000, parent=self)

    def _remove_key(self, idx: int) -> None:
        prov = self._current_provider()
        keys = self.key_pool.store.get_keys(prov)
        removed_key = keys[idx] if 0 <= idx < len(keys) else None
        self.key_pool.store.remove_key(prov, idx)
        if removed_key:
            self.key_pool.purge_key(prov, removed_key)
        self._load_provider_keys()
        self._refresh_monitor()

    def _stop_refresh_timer(self) -> None:
        if hasattr(self, "_timer") and self._timer is not None and self._timer.isActive():
            self._timer.stop()

    def done(self, result: int) -> None:
        self._stop_refresh_timer()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._stop_refresh_timer()
        super().closeEvent(event)

    def _save_settings(self) -> None:
        prov = self._current_provider()
        self.settings.active_translation_provider = prov
        if prov == "local_web_api":
            self.settings.local_web_model = self.ed_model.text().strip() or "gemini-2.5-flash"
            self.settings.local_web_base_url = self.ed_base_url.text().strip() or "http://127.0.0.1:8000"
            if hasattr(self, "cmb_web_browser"):
                self.settings.local_web_browser = str(self.cmb_web_browser.currentData() or "auto")
        elif prov == "gemini":
            self.settings.gemini_model = self.ed_model.text().strip() or "gemini-3.8-flash"
        elif prov == "openai":
            self.settings.openai_model = self.ed_model.text().strip() or "gpt-4o-mini"
        elif prov == "custom_openai":
            self.settings.custom_openai_model = self.ed_model.text().strip() or "gpt-4o-mini"
            self.settings.custom_openai_base_url = self.ed_base_url.text().strip() or "https://api.openai.com/v1"
        self.settings.save(self.paths.settings_file)
        self.accept()

    def _refresh_monitor(self) -> None:
        rows: List[tuple[str, str, str, str, str, str]] = []  # (prov, key, status, cd, ok_err, tone)

        active_web_slots = 0
        server_state = "Offline"
        if self.local_server is not None:
            st = self.local_server.get_status()
            server_state = "Online" if st.get("running") else "Offline"
            for info in st.get("slots") or []:
                if not info.get("active"):
                    continue
                active_web_slots += 1
                sid = str(info.get("slot_id") or "")
                email = str(info.get("email") or "")
                label = f"{sid} ({email})" if email else sid
                busy = bool(info.get("busy"))
                rate_limited = bool(info.get("rate_limited"))
                avail = bool(info.get("available"))
                healthy = bool(info.get("healthy"))
                cd = float(info.get("cooldown_remaining_seconds") or 0.0)
                reqs = int(info.get("request_count") or 0)
                errs = int(info.get("error_count") or 0)

                if busy:
                    status_txt, tone = "Busy", "warn"
                elif rate_limited:
                    status_txt, tone = "Rate-Limited", "err"
                elif not healthy:
                    status_txt, tone = "Auth Needed", "err"
                elif cd > 0:
                    status_txt, tone = "Cooldown", "warn"
                elif avail:
                    status_txt, tone = "Ready", "ok"
                else:
                    status_txt, tone = "Idle", "warn"

                cd_txt = "—" if cd <= 0 else f"{int(cd) if cd >= 1 else round(cd, 1)}s"
                rows.append(("local_web_api", label, status_txt, cd_txt, f"{reqs} / {errs}", tone))

        health = self.key_pool.snapshot_health(include_stored=True)
        for h in health:
            rem = h.remaining_cooldown()
            if rem <= 0:
                status_txt, tone = "Ready", "ok"
            else:
                status_txt, tone = f"HTTP {h.last_status}", "err"
            cd_txt = "—" if rem <= 0 else f"{int(rem)}s"
            rows.append((h.provider, h.masked_key, status_txt, cd_txt, f"{h.success_count} / {h.error_count}", tone))

        self.lbl_monitor_summary.setText(
            f"Active Provider: {self.settings.active_translation_provider}  |  "
            f"Local Server: {server_state}  |  "
            f"Web Slots: {active_web_slots}/15  |  "
            f"API Keys: {len(health)}"
        )

        tone_colors = {
            "ok": QColor("#4ADE80") if isDarkTheme() else QColor("#15803D"),
            "warn": QColor("#FBBF24") if isDarkTheme() else QColor("#B45309"),
            "err": QColor("#F87171") if isDarkTheme() else QColor("#B91C1C"),
        }

        self.tbl_health.setRowCount(len(rows))
        for r, (prov, key_lbl, status_txt, cd_txt, ok_err, tone) in enumerate(rows):
            self.tbl_health.setRowHeight(r, 34)
            self.tbl_health.setItem(r, 0, QTableWidgetItem(prov))
            self.tbl_health.setItem(r, 1, QTableWidgetItem(key_lbl))
            status_item = QTableWidgetItem(status_txt)
            status_item.setForeground(tone_colors.get(tone, QColor("#94A3B8")))
            self.tbl_health.setItem(r, 2, status_item)
            self.tbl_health.setItem(r, 3, QTableWidgetItem(cd_txt))
            self.tbl_health.setItem(r, 4, QTableWidgetItem(ok_err))

        events = self.key_pool.snapshot_events()
        lines = [f"[{e['time']}] {e['provider']} ({e['key']}): {e['detail']}" for e in reversed(events[-40:])]
        text_val = "\n".join(lines)
        if text_val != getattr(self, "_last_events_text", ""):
            self._last_events_text = text_val
            self.txt_events.setPlainText(text_val)


class WebGeminiAssistDialog(QDialog):
    """Guided 2-step Fluent Web Gemini Chat assistant: Copy prompt -> Open gemini.google.com -> Paste reply."""

    def __init__(
        self,
        segments: List[DubSegment],
        target_lang: str = "km",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.segments = segments
        self.target_lang = target_lang
        self.applied_warnings = 0
        self._prompt = build_web_gemini_prompt(segments, target_lang=target_lang)

        self.setWindowTitle("Web Gemini Chat Assist — Dub by OP")
        self.setFixedSize(800, 640)
        _apply_fluent_dialog_surface(self)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        root.addWidget(SubtitleLabel(f"Web Gemini Chat — Free Assisted Translation ({len(segments)} lines)", self))
        sub = CaptionLabel(
            "Step 1: Copy prompt & open gemini.google.com → Paste in Gemini Chat → Step 2: Copy Gemini's reply and paste below.",
            self,
        )
        sub.setWordWrap(True)
        root.addWidget(sub)

        # Step 1 card
        card1 = CardWidget(self)
        c1_lay = QVBoxLayout(card1)
        c1_lay.setContentsMargins(14, 12, 14, 12)
        c1_lay.setSpacing(8)

        s1_bar = QHBoxLayout()
        s1_bar.addWidget(StrongBodyLabel("Step 1 — Prompt Ready for Web Gemini", card1))
        s1_bar.addStretch(1)
        btn_copy_only = PushButton(FluentIcon.COPY, "Copy Prompt", card1)
        btn_copy_only.clicked.connect(self._copy_only)
        btn_copy_open = PrimaryPushButton(FluentIcon.GLOBE, "Copy && Open Gemini Web", card1)
        btn_copy_open.clicked.connect(self._copy_and_open)
        s1_bar.addWidget(btn_copy_only)
        s1_bar.addWidget(btn_copy_open)
        c1_lay.addLayout(s1_bar)

        self.txt_prompt = TextEdit(card1)
        self.txt_prompt.setReadOnly(True)
        self.txt_prompt.setPlainText(self._prompt)
        self.txt_prompt.setFixedHeight(165)
        c1_lay.addWidget(self.txt_prompt)
        root.addWidget(card1)

        # Step 2 card
        card2 = CardWidget(self)
        c2_lay = QVBoxLayout(card2)
        c2_lay.setContentsMargins(14, 12, 14, 12)
        c2_lay.setSpacing(8)

        s2_bar = QHBoxLayout()
        s2_bar.addWidget(StrongBodyLabel("Step 2 — Paste Gemini's Reply Here", card2))
        s2_bar.addStretch(1)
        btn_paste = PushButton(FluentIcon.PASTE, "Paste from Clipboard", card2)
        btn_paste.clicked.connect(self._paste_clipboard)
        s2_bar.addWidget(btn_paste)
        c2_lay.addLayout(s2_bar)

        self.txt_reply = TextEdit(card2)
        self.txt_reply.setPlaceholderText("Paste the JSON array or numbered lines returned by gemini.google.com here...")
        self.txt_reply.textChanged.connect(self._validate_live)
        c2_lay.addWidget(self.txt_reply, 1)
        root.addWidget(card2, 1)

        # Footer
        foot = QHBoxLayout()
        self.lbl_check = CaptionLabel(f"Waiting for {len(segments)} translated lines...", self)
        btn_cancel = PushButton("Cancel", self)
        btn_cancel.clicked.connect(self.reject)
        self.btn_apply = PrimaryPushButton(FluentIcon.CHECKBOX, "Apply to Dubbing Track", self)
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_reply)

        foot.addWidget(self.lbl_check, 1)
        foot.addWidget(btn_cancel)
        foot.addWidget(self.btn_apply)
        root.addLayout(foot)

    def _copy_only(self) -> None:
        QApplication.clipboard().setText(self._prompt)
        self.lbl_check.setText("Prompt copied to clipboard. Paste it into Gemini Web Chat.")
        InfoBar.success("Copied", "Prompt copied to clipboard.", duration=2000, parent=self)

    def _copy_and_open(self) -> None:
        QApplication.clipboard().setText(self._prompt)
        webbrowser.open(WEB_GEMINI_URL)
        self.lbl_check.setText("Prompt copied & opened gemini.google.com — paste there, then copy the reply back here.")

    def _paste_clipboard(self) -> None:
        txt = QApplication.clipboard().text()
        if txt:
            self.txt_reply.setPlainText(txt)

    def _validate_live(self) -> None:
        raw = self.txt_reply.toPlainText().strip()
        if not raw:
            self.btn_apply.setEnabled(False)
            self.lbl_check.setText(f"Waiting for {len(self.segments)} translated lines...")
            return
        try:
            parsed = parse_web_gemini_reply(raw, len(self.segments))
            self.btn_apply.setEnabled(True)
            self.lbl_check.setText(f"Matched {len(parsed)} / {len(self.segments)} lines — ready to apply.")
        except ValueError as exc:
            self.btn_apply.setEnabled(False)
            self.lbl_check.setText(str(exc))

    def _apply_reply(self) -> None:
        try:
            _, warnings = apply_web_gemini_reply(
                self.segments,
                self.txt_reply.toPlainText(),
                target_lang=self.target_lang,
            )
            self.applied_warnings = warnings
            self.accept()
        except Exception as exc:
            box = FluentMessageDialog("Could Not Parse Reply", str(exc), self, ok_text="OK")
            box.exec()
