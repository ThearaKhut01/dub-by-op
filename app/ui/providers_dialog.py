# app/ui/providers_dialog.py
"""Fluent Design Providers dialog ('Keys & Endpoints', 'Web Accounts (15)', 'Live Monitor') and Web Gemini Assist dialog."""

from __future__ import annotations

import webbrowser
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QScrollArea,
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
    EditableComboBox,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    ListWidget,
    PasswordLineEdit,
    PrimaryPushButton,
    PushButton,
    SimpleCardWidget,
    SmoothMode,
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
from app.core.local_gateways import (
    GATEWAY_9ROUTER,
    GATEWAY_GEMINI_WEB2API,
    GatewayConfig,
    GatewayStatus,
    LocalGatewayManager,
)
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


class _GatewayWorkerSignals(QObject):
    """Qt signal carrier for QThreadPool local-gateway runnables."""

    statusesReady = Signal(object)  # Dict[str, GatewayStatus]
    actionProgress = Signal(str, str)  # (gateway_id, message)
    actionFinished = Signal(str, str, bool, str, object)  # (gateway_id, action, ok, message, status_or_None)
    pingFinished = Signal(str, object)  # (gateway_id, dict)


class _GatewayPollRunnable(QRunnable):
    def __init__(self, manager: LocalGatewayManager, signals: _GatewayWorkerSignals) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._manager = manager
        self._signals = signals

    def run(self) -> None:
        try:
            statuses = self._manager.all_statuses()
        except Exception:
            statuses = {}
        try:
            self._signals.statusesReady.emit(statuses)
        except RuntimeError:
            pass


class _GatewayActionRunnable(QRunnable):
    def __init__(
        self,
        manager: LocalGatewayManager,
        gateway_id: str,
        action: str,
        signals: _GatewayWorkerSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._manager = manager
        self._gateway_id = gateway_id
        self._action = action
        self._signals = signals

    def run(self) -> None:
        def _progress(msg: str) -> None:
            try:
                self._signals.actionProgress.emit(self._gateway_id, msg)
            except RuntimeError:
                pass

        try:
            if self._action == "start":
                st = self._manager.start_gateway(self._gateway_id, progress_cb=_progress)
                msg = (
                    f"{self._gateway_id} started (0 accounts — open Dashboard -> Providers to sign in)."
                    if st.needs_login
                    else f"{self._gateway_id} is running on {st.endpoint}."
                )
                self._signals.actionFinished.emit(self._gateway_id, self._action, True, msg, st)
            elif self._action == "stop":
                self._manager.stop_gateway(self._gateway_id)
                st = self._manager.get_status(self._gateway_id)
                self._signals.actionFinished.emit(
                    self._gateway_id, self._action, True, f"{self._gateway_id} stopped.", st
                )
            else:
                st = self._manager.get_status(self._gateway_id)
                self._signals.actionFinished.emit(self._gateway_id, self._action, True, "Refreshed.", st)
        except Exception as exc:
            st_now = None
            try:
                st_now = self._manager.get_status(self._gateway_id)
            except Exception:
                pass
            try:
                self._signals.actionFinished.emit(self._gateway_id, self._action, False, str(exc), st_now)
            except RuntimeError:
                pass


class _GatewayPingRunnable(QRunnable):
    def __init__(
        self,
        manager: LocalGatewayManager,
        gateway_id: str,
        model: str,
        signals: _GatewayWorkerSignals,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._manager = manager
        self._gateway_id = gateway_id
        self._model = model
        self._signals = signals

    def run(self) -> None:
        result = self._manager.test_gateway(self._gateway_id, model=self._model)
        try:
            self._signals.pingFinished.emit(self._gateway_id, result)
        except RuntimeError:
            pass


class ProvidersDialog(QDialog):
    """Fluent Design dialog for API keys, 15-slot Local Web HTTP/2 accounts, Local AI Gateways, and live cooldown monitor."""

    def __init__(
        self,
        settings: AppSettings,
        paths: StoragePaths,
        key_pool: KeyPoolManager,
        parent=None,
        local_server: Optional[LocalServerBridge] = None,
        gateway_manager: Optional[LocalGatewayManager] = None,
        initial_page: int = 0,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.paths = paths
        self.key_pool = key_pool
        self.local_server = local_server
        self.gateway_manager = gateway_manager or LocalGatewayManager(
            gateways_dir=paths.gateways,
            config_getter=lambda gid: GatewayConfig(gateway_id=gid, **settings.get_gateway_settings(gid)),
            custom_ffmpeg=settings.ffmpeg_custom_path,
        )
        self._login_worker: Optional[_SlotLoginWorker] = None
        self._closing: bool = False
        self._gw_poll_in_flight: bool = False
        self._gw_busy: Dict[str, bool] = {}
        self._gw_cards: Dict[str, Dict[str, Any]] = {}
        self._gw_signals = _GatewayWorkerSignals(self)
        self._gw_signals.statusesReady.connect(self._on_gateway_statuses_ready)
        self._gw_signals.actionProgress.connect(self._on_gateway_action_progress)
        self._gw_signals.actionFinished.connect(self._on_gateway_action_finished)
        self._gw_signals.pingFinished.connect(self._on_gateway_ping_finished)

        self.setWindowTitle("Translation Providers — Dub by OP")
        self.setFixedSize(920, 620)
        _apply_fluent_dialog_surface(self)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # Left sidebar card
        side_card = CardWidget(self)
        side_card.setFixedWidth(205)
        side_lay = QVBoxLayout(side_card)
        side_lay.setContentsMargins(12, 14, 12, 12)
        side_lay.setSpacing(10)
        side_lay.addWidget(StrongBodyLabel("Providers", side_card))

        self.sidebar = ListWidget(side_card)
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sidebar.addItems(["Keys & Endpoints", "Web Accounts (15)", "Live Monitor", "Local AI Gateways"])
        self.sidebar.currentRowChanged.connect(self._switch_page)
        side_lay.addWidget(self.sidebar, 1)
        root.addWidget(side_card)

        # Right stacked content
        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_keys_page())
        self.stack.addWidget(self._build_web_accounts_page())
        self.stack.addWidget(self._build_monitor_page())
        self.stack.addWidget(self._build_gateways_page())
        root.addWidget(self.stack, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        # Separate non-blocking poll timer for Local AI Gateways (3.5s visible, 9s hidden) with in-flight guard
        self._gw_poll_timer = QTimer(self)
        self._gw_poll_timer.setInterval(9000)
        self._gw_poll_timer.timeout.connect(self._trigger_gateway_poll)
        self._gw_poll_timer.start()

        self._load_provider_keys()
        self._refresh_web_accounts()
        self._refresh_monitor()
        start_idx = max(0, min(3, int(initial_page)))
        self.sidebar.setCurrentRow(start_idx)
        self._trigger_gateway_poll()

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if hasattr(self, "_gw_poll_timer"):
            self._gw_poll_timer.setInterval(3500 if idx == 3 else 9000)
        if idx == 1:
            self._refresh_web_accounts()
        elif idx == 2:
            self._refresh_monitor()
        elif idx == 3:
            self._trigger_gateway_poll()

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
        self.cmb_provider.addItem("9Router AI Gateway (Port 20128)", userData=GATEWAY_9ROUTER)
        self.cmb_provider.addItem("Gemini Web2API Bridge (Port 8007)", userData=GATEWAY_GEMINI_WEB2API)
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
        self.tbl_keys.scrollDelagate.verticalSmoothScroll.setSmoothMode(SmoothMode.NO_SMOOTH)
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
        self.tbl_slots.scrollDelagate.verticalSmoothScroll.setSmoothMode(SmoothMode.NO_SMOOTH)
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
        self.tbl_health.scrollDelagate.verticalSmoothScroll.setSmoothMode(SmoothMode.NO_SMOOTH)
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

    # ------------------------------------------------------------------ Local AI Gateways Tab
    def _build_gateways_page(self) -> QWidget:
        page = SimpleCardWidget(self)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.addWidget(SubtitleLabel("Local AI Gateways", page))
        hdr.addStretch(1)
        btn_refresh = PushButton(FluentIcon.SYNC, "Refresh", page)
        btn_refresh.setFixedHeight(28)
        btn_refresh.clicked.connect(self._trigger_gateway_poll)
        hdr.addWidget(btn_refresh)
        outer.addLayout(hdr)

        sub = CaptionLabel(
            "Official open-source local gateways managed in your app data folder. "
            "Translation and Transcription (STT) engines remain independently selectable.",
            page,
        )
        sub.setWordWrap(True)
        outer.addWidget(sub)

        scroll = QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        body = QWidget(scroll)
        body.setStyleSheet("background: transparent;")
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(0, 0, 6, 0)
        b_lay.setSpacing(12)

        b_lay.addWidget(
            self._build_gateway_card(
                body,
                gateway_id=GATEWAY_9ROUTER,
                title="9Router · Port 20128",
                subtitle="Official MIT npm package `9router` — multi-provider OAuth/combo router.",
                default_dashboard="http://127.0.0.1:20128/dashboard",
            )
        )
        b_lay.addWidget(
            self._build_gateway_card(
                body,
                gateway_id=GATEWAY_GEMINI_WEB2API,
                title="Gemini Web2API · Port 8007",
                subtitle="Official GitHub release `Mag1cFall/Gemini-Web2API` — OpenAI & Gemini native bridge.",
                default_dashboard="http://127.0.0.1:8007/",
            )
        )
        b_lay.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        return page

    def _build_gateway_card(
        self,
        parent: QWidget,
        gateway_id: str,
        title: str,
        subtitle: str,
        default_dashboard: str,
    ) -> CardWidget:
        card = CardWidget(parent)
        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(16, 14, 16, 14)
        c_lay.setSpacing(10)

        # Top header: title + status badge
        top = QHBoxLayout()
        top.setSpacing(8)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.addWidget(StrongBodyLabel(title, card))
        lbl_desc = CaptionLabel(subtitle, card)
        lbl_desc.setWordWrap(True)
        title_col.addWidget(lbl_desc)
        top.addLayout(title_col, 1)

        lbl_badge = QLabel("Checking...", card)
        lbl_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_badge.setFixedHeight(24)
        lbl_badge.setMinimumWidth(110)
        top.addWidget(lbl_badge, 0, Qt.AlignmentFlag.AlignTop)
        c_lay.addLayout(top)

        # Metrics & live feedback row
        lbl_meta = CaptionLabel("Probing local gateway status...", card)
        lbl_meta.setWordWrap(True)
        c_lay.addWidget(lbl_meta)

        # Primary action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_toggle = PrimaryPushButton(FluentIcon.PLAY, "Start", card)
        btn_toggle.setFixedHeight(32)
        btn_toggle.clicked.connect(lambda _=False, gid=gateway_id: self._on_gateway_start_stop_clicked(gid))

        btn_dash = PushButton(FluentIcon.GLOBE, "Open Dashboard", card)
        btn_dash.setFixedHeight(32)
        btn_dash.clicked.connect(lambda _=False, gid=gateway_id: self._open_gateway_dashboard(gid))

        btn_ping = PushButton(FluentIcon.SPEED_HIGH, "Test Ping", card)
        btn_ping.setFixedHeight(32)
        btn_ping.clicked.connect(lambda _=False, gid=gateway_id: self._on_gateway_test_ping(gid))

        btn_cfg = PushButton(FluentIcon.SETTING, "Config ▾", card)
        btn_cfg.setFixedHeight(32)
        btn_cfg.clicked.connect(lambda _=False, gid=gateway_id: self._toggle_gateway_config(gid))

        btn_row.addWidget(btn_toggle)
        btn_row.addWidget(btn_dash)
        btn_row.addWidget(btn_ping)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cfg)
        c_lay.addLayout(btn_row)

        lbl_ping = CaptionLabel("", card)
        lbl_ping.setWordWrap(True)
        lbl_ping.setVisible(False)
        c_lay.addWidget(lbl_ping)

        # Collapsible Config section
        cfg_box = QWidget(card)
        cfg_box.setVisible(False)
        cfg_lay = QVBoxLayout(cfg_box)
        cfg_lay.setContentsMargins(4, 8, 4, 2)
        cfg_lay.setSpacing(8)

        saved = self.settings.get_gateway_settings(gateway_id)
        form = QFormLayout()
        form.setSpacing(8)

        ed_endpoint = LineEdit(cfg_box)
        ed_endpoint.setText(saved["endpoint"])

        cmb_tr_model = EditableComboBox(cfg_box)
        cmb_tr_model.setPlaceholderText("Auto / select or type model ID...")
        if saved["translate_model"]:
            cmb_tr_model.addItem(saved["translate_model"])
            cmb_tr_model.setCurrentText(saved["translate_model"])

        cmb_asr_model = EditableComboBox(cfg_box)
        cmb_asr_model.setPlaceholderText("Auto / audio-capable model ID...")
        if saved["asr_model"]:
            cmb_asr_model.addItem(saved["asr_model"])
            cmb_asr_model.setCurrentText(saved["asr_model"])

        ed_api_key = PasswordLineEdit(cfg_box)
        ed_api_key.setPlaceholderText("Optional Bearer API key (leave empty if not required)...")
        ed_api_key.setText(saved["api_key"])

        form.addRow(BodyLabel("Endpoint:", cfg_box), ed_endpoint)
        form.addRow(BodyLabel("Translate Model:", cfg_box), cmb_tr_model)
        form.addRow(BodyLabel("ASR Model:", cfg_box), cmb_asr_model)
        form.addRow(BodyLabel("API Key:", cfg_box), ed_api_key)
        cfg_lay.addLayout(form)

        cfg_btns = QHBoxLayout()
        cfg_btns.setSpacing(8)
        btn_save = PushButton(FluentIcon.SAVE, "Save", cfg_box)
        btn_save.clicked.connect(lambda _=False, gid=gateway_id: self._save_gateway_card_config(gid))

        btn_use_tr = PrimaryPushButton(FluentIcon.LANGUAGE, "Use for Translate", cfg_box)
        btn_use_tr.setToolTip("Set this gateway as the active Translation provider (keeps your STT engine unchanged)")
        btn_use_tr.clicked.connect(lambda _=False, gid=gateway_id: self._use_gateway_for_translate(gid))

        btn_use_stt = PushButton(FluentIcon.MICROPHONE, "Use for STT", cfg_box)
        btn_use_stt.setToolTip("Optional: use this gateway for multimodal audio transcription (switch back anytime in Models)")
        btn_use_stt.clicked.connect(lambda _=False, gid=gateway_id: self._use_gateway_for_stt(gid))

        cfg_btns.addWidget(btn_save)
        cfg_btns.addStretch(1)
        cfg_btns.addWidget(btn_use_stt)
        cfg_btns.addWidget(btn_use_tr)
        cfg_lay.addLayout(cfg_btns)

        c_lay.addWidget(cfg_box)

        self._gw_cards[gateway_id] = {
            "card": card,
            "badge": lbl_badge,
            "meta": lbl_meta,
            "ping": lbl_ping,
            "btn_toggle": btn_toggle,
            "btn_dash": btn_dash,
            "btn_ping": btn_ping,
            "btn_cfg": btn_cfg,
            "cfg_box": cfg_box,
            "ed_endpoint": ed_endpoint,
            "cmb_tr_model": cmb_tr_model,
            "cmb_asr_model": cmb_asr_model,
            "ed_api_key": ed_api_key,
            "btn_use_tr": btn_use_tr,
            "btn_use_stt": btn_use_stt,
            "running": False,
            "dashboard_url": default_dashboard,
        }
        self._apply_gateway_badge(lbl_badge, "Checking...", "muted")
        self._refresh_gateway_active_buttons()
        return card

    @staticmethod
    def _apply_gateway_badge(label: QLabel, text: str, tone: str) -> None:
        dark = isDarkTheme()
        styles = {
            "ok": ("#14532D", "#86EFAC", "#22C55E") if dark else ("#DCFCE7", "#166534", "#16A34A"),
            "amber": ("#78350F", "#FDE68A", "#F59E0B") if dark else ("#FEF3C7", "#92400E", "#D97706"),
            "stopped": ("#334155", "#CBD5E1", "#64748B") if dark else ("#E2E8F0", "#334155", "#94A3B8"),
            "muted": ("#1E293B", "#94A3B8", "#475569") if dark else ("#F1F5F9", "#64748B", "#CBD5E1"),
        }
        bg, fg, bd = styles.get(tone, styles["muted"])
        label.setText(text)
        label.setStyleSheet(
            f"QLabel {{ background: {bg}; color: {fg}; border: 1px solid {bd}; "
            "border-radius: 11px; padding: 2px 10px; font-size: 11px; font-weight: 600; }}"
        )

    def _toggle_gateway_config(self, gateway_id: str) -> None:
        w = self._gw_cards.get(gateway_id)
        if not w:
            return
        vis = not w["cfg_box"].isVisible()
        w["cfg_box"].setVisible(vis)
        w["btn_cfg"].setText("Config ▴" if vis else "Config ▾")

    def _open_gateway_dashboard(self, gateway_id: str) -> None:
        w = self._gw_cards.get(gateway_id)
        url = w["dashboard_url"] if w else (
            "http://127.0.0.1:20128/dashboard" if gateway_id == GATEWAY_9ROUTER else "http://127.0.0.1:8007/"
        )
        QDesktopServices.openUrl(QUrl(url))

    def _trigger_gateway_poll(self) -> None:
        if self._closing or self._gw_poll_in_flight:
            return
        self._gw_poll_in_flight = True
        runnable = _GatewayPollRunnable(self.gateway_manager, self._gw_signals)
        QThreadPool.globalInstance().start(runnable)

    def _on_gateway_statuses_ready(self, statuses: object) -> None:
        self._gw_poll_in_flight = False
        if self._closing or not isinstance(statuses, dict):
            return
        for gid, st in statuses.items():
            if isinstance(st, GatewayStatus):
                self._apply_gateway_status_to_card(gid, st)

    def _apply_gateway_status_to_card(self, gateway_id: str, st: GatewayStatus) -> None:
        w = self._gw_cards.get(gateway_id)
        if not w:
            return
        busy = self._gw_busy.get(gateway_id, False)
        w["running"] = st.running
        w["dashboard_url"] = st.dashboard_url or w["dashboard_url"]

        if st.running and st.needs_login:
            self._apply_gateway_badge(w["badge"], "Needs Account Sign-In", "amber")
        elif st.running:
            self._apply_gateway_badge(w["badge"], "Running", "ok")
        elif st.installed:
            self._apply_gateway_badge(w["badge"], "Stopped", "stopped")
        else:
            self._apply_gateway_badge(w["badge"], "Not Installed", "muted")

        parts: List[str] = []
        if st.version:
            parts.append(f"v{st.version}")
        if gateway_id == GATEWAY_9ROUTER:
            parts.append(f"Accounts: {st.accounts_available}/{st.accounts_total}")
            if st.combos:
                parts.append(f"Combos: {len(st.combos)}")
            parts.append(f"Models: {len(st.models)}")
            if st.running and st.needs_login:
                parts.append("Open Dashboard -> Providers to sign in")
        else:
            parts.append(f"Accounts: {st.accounts_available}/{st.accounts_total}")
            if st.guest_state:
                parts.append(f"Guest: {st.guest_state}")
            parts.append(f"Models: {len(st.models)}")
        if not st.installed and not st.running:
            parts.append("Click Start to auto-install from official upstream")
        w["meta"].setText("  |  ".join(parts))

        if not busy:
            w["btn_toggle"].setEnabled(True)
            w["btn_ping"].setEnabled(st.running)
            if st.running:
                w["btn_toggle"].setText("Stop")
                w["btn_toggle"].setIcon(FluentIcon.CLOSE)
            else:
                w["btn_toggle"].setText("Start" if st.installed else "Install && Start")
                w["btn_toggle"].setIcon(FluentIcon.PLAY)

        # Populate model dropdowns without clobbering user edits
        if st.models:
            self._populate_gateway_combo(w["cmb_tr_model"], st.models)
        asr_list = st.audio_models if st.audio_models else st.models
        if asr_list:
            self._populate_gateway_combo(w["cmb_asr_model"], asr_list)
        self._refresh_gateway_active_buttons()

    @staticmethod
    def _populate_gateway_combo(combo: EditableComboBox, items: List[str]) -> None:
        if combo.hasFocus():
            return
        cur = combo.currentText().strip()
        existing = [combo.itemText(i) for i in range(combo.count())]
        if existing == items:
            return
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(items)
        if cur:
            combo.setCurrentText(cur)
        elif items:
            combo.setCurrentIndex(0)
        combo.blockSignals(False)

    def _on_gateway_start_stop_clicked(self, gateway_id: str) -> None:
        w = self._gw_cards.get(gateway_id)
        if not w or self._gw_busy.get(gateway_id, False):
            return
        action = "stop" if w["running"] else "start"
        self._gw_busy[gateway_id] = True
        w["btn_toggle"].setEnabled(False)
        w["btn_ping"].setEnabled(False)
        w["btn_toggle"].setText("Stopping..." if action == "stop" else "Starting...")
        w["ping"].setVisible(True)
        w["ping"].setText("Stopping service..." if action == "stop" else "Starting gateway (auto-installing if missing)...")
        runnable = _GatewayActionRunnable(self.gateway_manager, gateway_id, action, self._gw_signals)
        QThreadPool.globalInstance().start(runnable)

    def _on_gateway_action_progress(self, gateway_id: str, message: str) -> None:
        if self._closing:
            return
        w = self._gw_cards.get(gateway_id)
        if w:
            w["ping"].setVisible(True)
            w["ping"].setText(message)

    def _on_gateway_action_finished(
        self, gateway_id: str, action: str, ok: bool, message: str, status_obj: object
    ) -> None:
        self._gw_busy[gateway_id] = False
        if self._closing:
            return
        w = self._gw_cards.get(gateway_id)
        if isinstance(status_obj, GatewayStatus):
            self._apply_gateway_status_to_card(gateway_id, status_obj)
        elif w:
            w["btn_toggle"].setEnabled(True)
        if w:
            w["ping"].setVisible(True)
            w["ping"].setText(message)
        if ok:
            InfoBar.success(
                "Local AI Gateway",
                message,
                duration=2800,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
        else:
            InfoBar.error(
                "Gateway Error",
                message,
                duration=4500,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )

    def _on_gateway_test_ping(self, gateway_id: str) -> None:
        w = self._gw_cards.get(gateway_id)
        if not w or self._gw_busy.get(gateway_id, False):
            return
        self._save_gateway_card_config(gateway_id, show_toast=False)
        model = w["cmb_tr_model"].currentText().strip()
        w["btn_ping"].setEnabled(False)
        w["btn_ping"].setText("Pinging...")
        w["ping"].setVisible(True)
        w["ping"].setText("Sending test ping...")
        runnable = _GatewayPingRunnable(self.gateway_manager, gateway_id, model, self._gw_signals)
        QThreadPool.globalInstance().start(runnable)

    def _on_gateway_ping_finished(self, gateway_id: str, result: object) -> None:
        if self._closing or not isinstance(result, dict):
            return
        w = self._gw_cards.get(gateway_id)
        if not w:
            return
        w["btn_ping"].setEnabled(bool(w["running"]))
        w["btn_ping"].setText("Test Ping")
        w["ping"].setVisible(True)
        latency = int(result.get("latency_ms") or 0)
        if result.get("ok"):
            model = str(result.get("model") or "")
            reply = str(result.get("reply") or "").replace("\n", " ")[:80]
            txt = f"OK ({latency} ms) [{model}]: {reply}"
            w["ping"].setText(txt)
            InfoBar.success("Test Ping OK", txt, duration=3000, position=InfoBarPosition.TOP_RIGHT, parent=self)
        else:
            err = str(result.get("error") or "Ping failed")
            txt = f"Failed ({latency} ms): {err}"
            w["ping"].setText(txt)
            InfoBar.warning("Test Ping Failed", err, duration=4500, position=InfoBarPosition.TOP_RIGHT, parent=self)

    def _save_gateway_card_config(self, gateway_id: str, show_toast: bool = True) -> None:
        w = self._gw_cards.get(gateway_id)
        if not w:
            return
        self.settings.set_gateway_settings(
            gateway_id,
            endpoint=w["ed_endpoint"].text().strip(),
            translate_model=w["cmb_tr_model"].currentText().strip(),
            asr_model=w["cmb_asr_model"].currentText().strip(),
            api_key=w["ed_api_key"].text().strip(),
        )
        self.settings.save(self.paths.settings_file)
        if show_toast:
            InfoBar.success(
                "Gateway Config Saved",
                f"Saved settings for {gateway_id}.",
                duration=2200,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )

    def _use_gateway_for_translate(self, gateway_id: str) -> None:
        # Strictly sets ONLY active_translation_provider — NEVER alters active_stt_model!
        self._save_gateway_card_config(gateway_id, show_toast=False)
        self.settings.active_translation_provider = gateway_id
        self.settings.save(self.paths.settings_file)
        idx = self.cmb_provider.findData(gateway_id)
        if idx >= 0:
            self.cmb_provider.setCurrentIndex(idx)
        self._refresh_gateway_active_buttons()
        label = "9Router (Port 20128)" if gateway_id == GATEWAY_9ROUTER else "Gemini Web2API (Port 8007)"
        InfoBar.success(
            "Translation Provider Activated",
            f"Translation now uses {label}. Your local STT engine was kept unchanged.",
            duration=3000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _use_gateway_for_stt(self, gateway_id: str) -> None:
        self._save_gateway_card_config(gateway_id, show_toast=False)
        target_stt = f"gateway:{gateway_id}"
        if self.settings.active_stt_model == target_stt:
            # Toggle back to local default SenseVoiceSmall
            self.settings.active_stt_model = "sensevoice-small-int8"
            self.settings.save(self.paths.settings_file)
            self._refresh_gateway_active_buttons()
            InfoBar.info(
                "STT Switched Back",
                "Transcription switched back to local STT (SenseVoiceSmall).",
                duration=2600,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
            return
        self.settings.active_stt_model = target_stt
        self.settings.save(self.paths.settings_file)
        self._refresh_gateway_active_buttons()
        label = "9Router (Port 20128)" if gateway_id == GATEWAY_9ROUTER else "Gemini Web2API (Port 8007)"
        InfoBar.success(
            "STT Engine Activated",
            f"Audio transcription now uses {label}. Switch back anytime in Models -> Transcribe (STT).",
            duration=3000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _refresh_gateway_active_buttons(self) -> None:
        for gid, w in self._gw_cards.items():
            is_tr = self.settings.active_translation_provider == gid
            is_stt = self.settings.active_stt_model == f"gateway:{gid}"
            w["btn_use_tr"].setText("Active for Translate ✓" if is_tr else "Use for Translate")
            w["btn_use_stt"].setText("Active for STT ✓" if is_stt else "Use for STT")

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
        self.tbl_slots.setUpdatesEnabled(False)
        try:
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
        finally:
            self.tbl_slots.setUpdatesEnabled(True)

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
        elif prov in (GATEWAY_9ROUTER, GATEWAY_GEMINI_WEB2API):
            gw = self.settings.get_gateway_settings(prov)
            self.ed_model.setText(gw["translate_model"])
            self.ed_base_url.setText(gw["endpoint"])
            self.ed_base_url.setEnabled(True)
            self.ed_new_key.setEnabled(False)
            self.ed_new_key.setPlaceholderText("Configure optional API key and models in the 'Local AI Gateways' tab.")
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
        self.tbl_keys.setUpdatesEnabled(False)
        try:
            self.tbl_keys.setRowCount(len(keys))
            for i, key in enumerate(keys):
                self.tbl_keys.setRowHeight(i, 38)
                self.tbl_keys.setItem(i, 0, QTableWidgetItem(str(i + 1)))
                self.tbl_keys.setItem(i, 1, QTableWidgetItem(mask_api_key(key)))
                btn_rm = PushButton(FluentIcon.DELETE, "Remove", self.tbl_keys)
                btn_rm.setFixedHeight(28)
                btn_rm.clicked.connect(lambda _=False, idx=i: self._remove_key(idx))
                self.tbl_keys.setCellWidget(i, 2, btn_rm)
        finally:
            self.tbl_keys.setUpdatesEnabled(True)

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
        self._closing = True
        if hasattr(self, "_timer") and self._timer is not None and self._timer.isActive():
            self._timer.stop()
        if hasattr(self, "_gw_poll_timer") and self._gw_poll_timer is not None and self._gw_poll_timer.isActive():
            self._gw_poll_timer.stop()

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
        elif prov in (GATEWAY_9ROUTER, GATEWAY_GEMINI_WEB2API):
            self.settings.set_gateway_settings(
                prov,
                endpoint=self.ed_base_url.text().strip(),
                translate_model=self.ed_model.text().strip(),
            )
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

        self.tbl_health.setUpdatesEnabled(False)
        try:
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
        finally:
            self.tbl_health.setUpdatesEnabled(True)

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
