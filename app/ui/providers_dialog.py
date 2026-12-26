# app/ui/providers_dialog.py
"""Fixed-size modern left-sidebar Providers dialog ('Keys & endpoints', 'Live Monitor') with zero window-size jumping."""

from __future__ import annotations

import webbrowser
from typing import List

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.config import AppSettings, StoragePaths
from app.core.key_store import KeyPoolManager, mask_api_key
from app.core.models import DubSegment
from app.engines.translator import (
    apply_web_gemini_reply,
    build_web_gemini_prompt,
    parse_web_gemini_reply,
)

WEB_GEMINI_URL = "https://gemini.google.com/app"


class ProvidersDialog(QDialog):
    """Fixed-size dialog for Windows Credential Manager API keys, endpoints, and live key cooldown monitor."""

    def __init__(
        self,
        settings: AppSettings,
        paths: StoragePaths,
        key_pool: KeyPoolManager,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.paths = paths
        self.key_pool = key_pool

        self.setWindowTitle("Translation Providers — Dub by OP")
        # Fixed size prevents any window-size jumping when switching sidebar pages
        self.setFixedSize(780, 540)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # Left sidebar
        self.sidebar = QListWidget()
        self.sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sidebar.setFixedWidth(180)
        self.sidebar.addItems(["Keys & endpoints", "Live Monitor"])
        self.sidebar.setCurrentRow(0)
        self.sidebar.currentRowChanged.connect(self._switch_page)
        root.addWidget(self.sidebar)

        # Right stacked content
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_keys_page())
        self.stack.addWidget(self._build_monitor_page())
        root.addWidget(self.stack, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(1500)
        self._timer.timeout.connect(self._refresh_monitor)
        self._timer.start()

        self._load_provider_keys()
        self._refresh_monitor()

    def _switch_page(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 1:
            self._refresh_monitor()

    def _build_keys_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(10)

        title = QLabel("Keys & Endpoints (Windows Credential Manager)")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        lay.addWidget(title)

        form = QFormLayout()
        self.cmb_provider = QComboBox()
        self.cmb_provider.addItem("Google Gemini API", "gemini")
        self.cmb_provider.addItem("Web Gemini Chat (Free Copy / Paste)", "web_gemini")
        self.cmb_provider.addItem("OpenAI", "openai")
        self.cmb_provider.addItem("Custom OpenAI-Compatible", "custom_openai")
        self.cmb_provider.addItem("Google Translate (Free / No Key)", "google_translate")
        self.cmb_provider.addItem("Offline Qwen3 4B GGUF", "offline_qwen3")

        idx = self.cmb_provider.findData(self.settings.active_translation_provider)
        if idx >= 0:
            self.cmb_provider.setCurrentIndex(idx)
        self.cmb_provider.currentIndexChanged.connect(self._load_provider_keys)

        self.ed_model = QLineEdit()
        self.ed_base_url = QLineEdit(self.settings.custom_openai_base_url)
        form.addRow("Active Provider:", self.cmb_provider)
        form.addRow("Model Name:", self.ed_model)
        form.addRow("Custom Base URL:", self.ed_base_url)
        lay.addLayout(form)

        # Multi-key input row
        add_row = QHBoxLayout()
        self.ed_new_key = QLineEdit()
        self.ed_new_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_new_key.setPlaceholderText("Paste API key (stored securely in Windows Credential Manager)...")
        btn_add = QPushButton("Add Key")
        btn_add.clicked.connect(self._add_key)
        add_row.addWidget(self.ed_new_key, 1)
        add_row.addWidget(btn_add)
        lay.addLayout(add_row)

        self.tbl_keys = QTableWidget(0, 3)
        self.tbl_keys.setHorizontalHeaderLabels(["#", "Stored Key (Masked)", "Action"])
        self.tbl_keys.verticalHeader().setVisible(False)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_keys.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tbl_keys.setColumnWidth(0, 40)
        self.tbl_keys.setColumnWidth(2, 90)
        lay.addWidget(self.tbl_keys, 1)

        footer = QHBoxLayout()
        note = QLabel("Multiple keys auto-failover on HTTP 429 / 401 / 402 / 5xx with per-key cooldown.")
        note.setStyleSheet("color: #94A3B8; font-size: 11px;")
        btn_save = QPushButton("Save Settings")
        btn_save.setStyleSheet(
            "QPushButton { background: #0284C7; color: #FFFFFF; border-radius: 6px; padding: 6px 16px; font-weight: 600; }"
        )
        btn_save.clicked.connect(self._save_settings)
        footer.addWidget(note)
        footer.addStretch(1)
        footer.addWidget(btn_save)
        lay.addLayout(footer)
        return page

    def _build_monitor_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(8)

        title = QLabel("Live Monitor — Key Cooldowns & Failover Events")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        lay.addWidget(title)

        self.tbl_health = QTableWidget(0, 5)
        self.tbl_health.setHorizontalHeaderLabels(["Provider", "Key", "Status", "Cooldown", "OK / Err"])
        self.tbl_health.verticalHeader().setVisible(False)
        self.tbl_health.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl_health, 1)

        self.txt_events = QTextEdit()
        self.txt_events.setReadOnly(True)
        self.txt_events.setFixedHeight(160)
        self.txt_events.setPlaceholderText("Live translation API requests and failover events appear here...")
        lay.addWidget(self.txt_events)
        return page

    def _current_provider(self) -> str:
        return str(self.cmb_provider.currentData() or "gemini")

    def _load_provider_keys(self) -> None:
        prov = self._current_provider()
        if prov == "gemini":
            self.ed_model.setText(self.settings.gemini_model)
            self.ed_base_url.setEnabled(False)
        elif prov == "openai":
            self.ed_model.setText(self.settings.openai_model)
            self.ed_base_url.setEnabled(False)
        elif prov == "custom_openai":
            self.ed_model.setText(self.settings.custom_openai_model)
            self.ed_base_url.setText(self.settings.custom_openai_base_url)
            self.ed_base_url.setEnabled(True)
        else:
            self.ed_model.setText("n/a")
            self.ed_base_url.setEnabled(False)

        keys = self.key_pool.store.get_keys(prov)
        self.tbl_keys.setRowCount(len(keys))
        for i, key in enumerate(keys):
            self.tbl_keys.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.tbl_keys.setItem(i, 1, QTableWidgetItem(mask_api_key(key)))
            btn_rm = QPushButton("Remove")
            btn_rm.clicked.connect(lambda _=False, idx=i: self._remove_key(idx))
            self.tbl_keys.setCellWidget(i, 2, btn_rm)

    def _add_key(self) -> None:
        k = self.ed_new_key.text().strip()
        if not k:
            return
        self.key_pool.store.add_key(self._current_provider(), k)
        self.ed_new_key.clear()
        self._load_provider_keys()

    def _remove_key(self, idx: int) -> None:
        self.key_pool.store.remove_key(self._current_provider(), idx)
        self._load_provider_keys()

    def _save_settings(self) -> None:
        prov = self._current_provider()
        self.settings.active_translation_provider = prov
        if prov == "gemini":
            self.settings.gemini_model = self.ed_model.text().strip() or "gemini-3.8-flash"
        elif prov == "openai":
            self.settings.openai_model = self.ed_model.text().strip() or "gpt-4o-mini"
        elif prov == "custom_openai":
            self.settings.custom_openai_model = self.ed_model.text().strip() or "gpt-4o-mini"
            self.settings.custom_openai_base_url = self.ed_base_url.text().strip() or "https://api.openai.com/v1"
        self.settings.save(self.paths.settings_file)
        self.accept()

    def _refresh_monitor(self) -> None:
        health = self.key_pool.snapshot_health()
        self.tbl_health.setRowCount(len(health))
        for r, h in enumerate(health):
            rem = h.remaining_cooldown()
            status = "Ready" if rem <= 0 else f"HTTP {h.last_status}"
            self.tbl_health.setItem(r, 0, QTableWidgetItem(h.provider))
            self.tbl_health.setItem(r, 1, QTableWidgetItem(h.masked_key))
            self.tbl_health.setItem(r, 2, QTableWidgetItem(status))
            self.tbl_health.setItem(r, 3, QTableWidgetItem("—" if rem <= 0 else f"{int(rem)}s"))
            self.tbl_health.setItem(r, 4, QTableWidgetItem(f"{h.success_count} / {h.error_count}"))

        events = self.key_pool.snapshot_events()
        lines = [f"[{e['time']}] {e['provider']} ({e['key']}): {e['detail']}" for e in reversed(events[-40:])]
        self.txt_events.setPlainText("\n".join(lines))


class WebGeminiAssistDialog(QDialog):
    """Guided 2-step Web Gemini Chat assistant: Copy prompt -> Open gemini.google.com -> Paste reply into Dubbing Track."""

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
        self.setFixedSize(780, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        hdr = QLabel(f"Web Gemini Chat — Free Assisted Translation ({len(segments)} lines)")
        hdr.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        sub = QLabel(
            "Step 1: Copy prompt & open gemini.google.com → Paste in Gemini Chat → "
            "Step 2: Copy Gemini's reply and paste below."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet("color: #94A3B8; font-size: 12px;")
        root.addWidget(hdr)
        root.addWidget(sub)

        # Step 1: Generated prompt preview + Copy & Open button
        s1_bar = QHBoxLayout()
        lbl_s1 = QLabel("Step 1 — Prompt Ready for Web Gemini")
        lbl_s1.setStyleSheet("font-weight: 700; color: #38BDF8; font-size: 12px;")
        btn_copy_open = QPushButton("Copy Prompt && Open Gemini Web")
        btn_copy_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy_open.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:1 #0284C7); "
            "color: #FFFFFF; font-weight: 700; border-radius: 6px; padding: 6px 14px; }"
            "QPushButton:hover { background: #0284C7; }"
        )
        btn_copy_open.clicked.connect(self._copy_and_open)

        btn_copy_only = QPushButton("Copy Prompt Only")
        btn_copy_only.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy_only.clicked.connect(self._copy_only)

        s1_bar.addWidget(lbl_s1)
        s1_bar.addStretch(1)
        s1_bar.addWidget(btn_copy_only)
        s1_bar.addWidget(btn_copy_open)
        root.addLayout(s1_bar)

        self.txt_prompt = QTextEdit()
        self.txt_prompt.setReadOnly(True)
        self.txt_prompt.setPlainText(self._prompt)
        self.txt_prompt.setFixedHeight(175)
        root.addWidget(self.txt_prompt)

        # Step 2: Paste Gemini reply + live validation
        s2_bar = QHBoxLayout()
        lbl_s2 = QLabel("Step 2 — Paste Gemini's Reply Here")
        lbl_s2.setStyleSheet("font-weight: 700; color: #34D399; font-size: 12px;")
        btn_paste = QPushButton("Paste from Clipboard")
        btn_paste.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_paste.clicked.connect(self._paste_clipboard)
        s2_bar.addWidget(lbl_s2)
        s2_bar.addStretch(1)
        s2_bar.addWidget(btn_paste)
        root.addLayout(s2_bar)

        self.txt_reply = QTextEdit()
        self.txt_reply.setPlaceholderText(
            "Paste the JSON array or numbered lines returned by gemini.google.com here..."
        )
        self.txt_reply.textChanged.connect(self._validate_live)
        root.addWidget(self.txt_reply, 1)

        # Footer status + Apply button
        foot = QHBoxLayout()
        self.lbl_check = QLabel(f"Waiting for {len(segments)} translated lines...")
        self.lbl_check.setStyleSheet("color: #94A3B8; font-size: 12px;")
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        self.btn_apply = QPushButton("Apply to Dubbing Track")
        self.btn_apply.setEnabled(False)
        self.btn_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply.setStyleSheet(
            "QPushButton { background: #059669; color: #FFFFFF; font-weight: 700; border-radius: 6px; padding: 7px 16px; }"
            "QPushButton:hover { background: #047857; }"
            "QPushButton:disabled { background: #1E293B; color: #475569; }"
        )
        self.btn_apply.clicked.connect(self._apply_reply)

        foot.addWidget(self.lbl_check, 1)
        foot.addWidget(btn_cancel)
        foot.addWidget(self.btn_apply)
        root.addLayout(foot)

    def _copy_only(self) -> None:
        QApplication.clipboard().setText(self._prompt)
        self.lbl_check.setText("Prompt copied to clipboard. Paste it into Gemini Web Chat.")
        self.lbl_check.setStyleSheet("color: #38BDF8; font-size: 12px;")

    def _copy_and_open(self) -> None:
        QApplication.clipboard().setText(self._prompt)
        webbrowser.open(WEB_GEMINI_URL)
        self.lbl_check.setText("Prompt copied & opened gemini.google.com — paste there, then copy the reply back here.")
        self.lbl_check.setStyleSheet("color: #38BDF8; font-size: 12px;")

    def _paste_clipboard(self) -> None:
        txt = QApplication.clipboard().text()
        if txt:
            self.txt_reply.setPlainText(txt)

    def _validate_live(self) -> None:
        raw = self.txt_reply.toPlainText().strip()
        if not raw:
            self.btn_apply.setEnabled(False)
            self.lbl_check.setText(f"Waiting for {len(self.segments)} translated lines...")
            self.lbl_check.setStyleSheet("color: #94A3B8; font-size: 12px;")
            return
        try:
            parsed = parse_web_gemini_reply(raw, len(self.segments))
            self.btn_apply.setEnabled(True)
            self.lbl_check.setText(f"✓ Matched {len(parsed)} / {len(self.segments)} lines — ready to apply.")
            self.lbl_check.setStyleSheet("color: #34D399; font-weight: 600; font-size: 12px;")
        except ValueError as exc:
            self.btn_apply.setEnabled(False)
            self.lbl_check.setText(str(exc))
            self.lbl_check.setStyleSheet("color: #FBBF24; font-size: 12px;")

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
            QMessageBox.warning(self, "Could Not Parse Reply", str(exc))
