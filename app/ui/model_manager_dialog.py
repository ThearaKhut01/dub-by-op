# app/ui/model_manager_dialog.py
"""Fluent Design 5-step AI Model Manager dialog with persistent background downloads, optional-package guards, and storage tools."""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QRectF, QThread, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    ListWidget,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SimpleCardWidget,
    StrongBodyLabel,
    SubtitleLabel,
    ToolTipFilter,
    ToolTipPosition,
    isDarkTheme,
)

from app.core.config import AppSettings, HardwareProfile
from app.core.model_manager import DownloadProgress, ModelManager, ModelSpec
from app.ui.window_chrome import FluentMessageDialog, apply_dark_titlebar


def _apply_fluent_dialog_surface(dialog: QDialog) -> None:
    pal = dialog.palette()
    bg = QColor("#202020") if isDarkTheme() else QColor("#F3F3F3")
    fg = QColor("#F8FAFC") if isDarkTheme() else QColor("#1E293B")
    pal.setColor(QPalette.ColorRole.Window, bg)
    pal.setColor(QPalette.ColorRole.WindowText, fg)
    dialog.setPalette(pal)
    dialog.setAutoFillBackground(True)
    apply_dark_titlebar(dialog)


class _ModelCardWidget(CardWidget):
    """Fluent CardWidget with a crisp antialiased green border when the model is active."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._active_highlight = False

    def is_active_highlight(self) -> bool:
        return self._active_highlight

    def set_active_highlight(self, active: bool) -> None:
        flag = bool(active)
        if self._active_highlight != flag:
            self._active_highlight = flag
            self.update()

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        if not self._active_highlight:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()
        tint = QColor(34, 197, 94, 18) if dark else QColor(22, 163, 74, 16)
        border = QColor("#22C55E") if dark else QColor("#16A34A")
        r = float(self.borderRadius)
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        painter.setBrush(tint)
        painter.setPen(QPen(border, 2.0))
        painter.drawRoundedRect(rect, r, r)


def missing_optional_packages(spec: ModelSpec) -> List[str]:
    """Check whether optional runtime packages required by `spec` are installed (fast find_spec check)."""
    req = (spec.requires_optional_pkg or "").strip()
    if not req:
        return []
    pkg_map = {
        "demucs": ("torch", "demucs"),
        "transformers": ("torch", "transformers"),
        "llama_cpp": ("llama_cpp",),
    }
    needed = pkg_map.get(req, (req,))
    missing: List[str] = []
    for pkg in needed:
        try:
            if importlib.util.find_spec(pkg) is None:
                missing.append(pkg)
        except Exception:
            missing.append(pkg)
    return missing


class _ModelDownloadThread(QThread):
    progress = Signal(object)
    finished_ok = Signal(str)
    failed = Signal(str, str)

    def __init__(self, manager: ModelManager, model_id: str, parent=None) -> None:
        super().__init__(parent)
        self.manager = manager
        self.model_id = model_id
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            self.manager.download_model(
                self.model_id,
                progress_cb=lambda p: self.progress.emit(p),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(self.model_id)
        except InterruptedError:
            self.failed.emit(self.model_id, "Paused / cancelled (partial file preserved for resume).")
        except Exception as exc:
            self.failed.emit(self.model_id, str(exc))


class ModelDownloadCoordinator(QObject):
    """Persistent background coordinator owning model download threads across ModelManagerDialog open/close."""

    progress = Signal(object)
    finished_ok = Signal(str)
    failed = Signal(str, str)
    state_changed = Signal()

    def __init__(self, manager: ModelManager, parent=None) -> None:
        super().__init__(parent)
        self.manager = manager
        self._threads: Dict[str, _ModelDownloadThread] = {}
        self._latest_progress: Dict[str, DownloadProgress] = {}

    def is_downloading(self, model_id: str) -> bool:
        th = self._threads.get(model_id)
        return th is not None and th.isRunning()

    def latest_progress(self, model_id: str) -> Optional[DownloadProgress]:
        return self._latest_progress.get(model_id)

    def active_model_ids(self) -> list[str]:
        return [mid for mid, th in self._threads.items() if th.isRunning()]

    def start_download(self, model_id: str) -> bool:
        if self.is_downloading(model_id):
            return False
        th = _ModelDownloadThread(self.manager, model_id, self)
        th.progress.connect(self._on_progress)
        th.finished_ok.connect(self._on_finished)
        th.failed.connect(self._on_failed)
        self._threads[model_id] = th
        self.state_changed.emit()
        th.start()
        return True

    def cancel_download(self, model_id: str) -> None:
        th = self._threads.get(model_id)
        if th is not None:
            th.cancel()

    def cancel_all(self, wait_ms: int = 3000) -> None:
        for th in list(self._threads.values()):
            if th.isRunning():
                th.cancel()
        for th in list(self._threads.values()):
            if th.isRunning():
                th.wait(wait_ms)

    def _on_progress(self, prog: DownloadProgress) -> None:
        self._latest_progress[prog.model_id] = prog
        self.progress.emit(prog)

    def _on_finished(self, model_id: str) -> None:
        th = self._threads.pop(model_id, None)
        self._latest_progress.pop(model_id, None)
        if th is not None:
            th.deleteLater()
        self.finished_ok.emit(model_id)
        self.state_changed.emit()

    def _on_failed(self, model_id: str, error: str) -> None:
        th = self._threads.pop(model_id, None)
        self._latest_progress.pop(model_id, None)
        if th is not None:
            th.deleteLater()
        self.failed.emit(model_id, error)
        self.state_changed.emit()


class ModelManagerDialog(QDialog):
    """Fluent Design 5-step Model Manager with persistent background downloads, disk checks, active toggle, and delete controls."""

    modelsUpdated = Signal()

    def __init__(
        self,
        manager: ModelManager,
        settings: AppSettings,
        hardware: HardwareProfile,
        parent=None,
        initial_step: int = 1,
        auto_download_model_id: Optional[str] = None,
        download_coordinator: Optional[ModelDownloadCoordinator] = None,
    ) -> None:
        super().__init__(parent)
        self.manager = manager
        self.settings = settings
        self.hardware = hardware
        self.coordinator = download_coordinator or ModelDownloadCoordinator(manager, self)
        self._card_widgets: Dict[str, Dict[str, QWidget]] = {}
        self._coordinator_disconnected = False

        self.coordinator.progress.connect(self._on_download_progress)
        self.coordinator.finished_ok.connect(self._on_download_finished)
        self.coordinator.failed.connect(self._on_download_failed)
        self.coordinator.state_changed.connect(self._refresh_all_cards)

        self.setWindowTitle("Model Manager — Dub by OP")
        self.setFixedSize(940, 640)
        _apply_fluent_dialog_surface(self)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(14)

        # Left navigation card
        left_card = CardWidget(self)
        left_card.setFixedWidth(225)
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(12, 14, 12, 12)
        left_col.setSpacing(8)

        left_col.addWidget(StrongBodyLabel("AI Models & Packs", left_card))
        hw_text = (
            f"GPU: {hardware.gpu_name}"
            if hardware.has_nvidia_gpu
            else f"CPU Mode ({hardware.cpu_count} threads)"
        )
        left_col.addWidget(CaptionLabel(hw_text, left_card))

        self.nav = ListWidget(left_card)
        self.nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nav.addItems(
            [
                "1. Transcribe (STT)",
                "2. Audio & Gender",
                "3. Translation",
                "4. Optional GPU Pack",
                "5. Storage",
            ]
        )
        start_idx = max(0, min(4, int(initial_step) - 1))
        self.nav.setCurrentRow(start_idx)
        self.nav.currentRowChanged.connect(self._on_step_changed)
        left_col.addWidget(self.nav, 1)
        root.addWidget(left_card)

        # Right stacked workflow pages
        self.stack = QStackedWidget(self)
        for step_num in (1, 2, 3, 4):
            self.stack.addWidget(self._build_step_page(step_num))
        self.storage_page = self._build_storage_page()
        self.stack.addWidget(self.storage_page)
        self.stack.setCurrentIndex(start_idx)

        root.addWidget(self.stack, 1)
        self._refresh_all_cards()

        if auto_download_model_id and not self.manager.is_installed(auto_download_model_id):
            self._start_or_cancel_download(auto_download_model_id)

    def _on_step_changed(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        if row == 4:
            self._refresh_storage_page()

    def _build_step_page(self, step_num: int) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(container)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(12)

        headers = {
            1: ("Step 1 — Speech-to-Text (STT)", "Download SenseVoiceSmall (~229 MB) or Faster-Whisper sizes on demand."),
            2: ("Step 2 — Vocal Separation & Voice Gender", "MDX-Net ONNX (~64 MB) + ECAPA-TDNN (~59 MB) or Wav2Vec2-XLSR-53 (~1.2 GB)."),
            3: ("Step 3 — Optional Offline Translation", "Online APIs (Local Web 15-Slot / Gemini / OpenAI / Google) require 0 MB. Download Qwen3 4B GGUF only for offline use."),
            4: ("Step 4 — Optional NVIDIA CUDA Pack", "Not required on CPU-only PCs. Install only on NVIDIA GPUs for CUDA acceleration."),
        }
        h_title, h_sub = headers[step_num]
        lbl_t = SubtitleLabel(h_title, container)
        lbl_t.setWordWrap(True)
        lbl_t.setMinimumWidth(0)
        lbl_t.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(lbl_t)
        lbl_s = CaptionLabel(h_sub, container)
        lbl_s.setWordWrap(True)
        lbl_s.setMinimumWidth(0)
        lbl_s.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(lbl_s)

        specs = self.manager.catalog(step=step_num)
        if step_num == 2:
            sep_specs = [s for s in specs if s.category == "separator"]
            gen_specs = [s for s in specs if s.category == "gender"]

            lay.addWidget(
                self._create_section_group(
                    "Vocal Separation (Vocals / BGM)",
                    "Choose 1 active vocal separator to isolate clean speech from music & SFX.",
                    sep_specs,
                )
            )
            lay.addWidget(
                self._create_section_group(
                    "Voice Gender Classification (Male / Female)",
                    "Choose 1 active gender model for automatic Male / Female voice detection.",
                    gen_specs,
                )
            )
        else:
            for spec in specs:
                lay.addWidget(self._create_model_card(spec))

        lay.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _create_section_group(
        self,
        title: str,
        subtitle: str,
        specs: list[ModelSpec],
    ) -> SimpleCardWidget:
        group = SimpleCardWidget(self)
        g_lay = QVBoxLayout(group)
        g_lay.setContentsMargins(16, 14, 16, 16)
        g_lay.setSpacing(10)

        lbl_gt = StrongBodyLabel(title, group)
        lbl_gt.setWordWrap(True)
        lbl_gt.setMinimumWidth(0)
        lbl_gt.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        g_lay.addWidget(lbl_gt)
        lbl_sub = CaptionLabel(subtitle, group)
        lbl_sub.setWordWrap(True)
        lbl_sub.setMinimumWidth(0)
        lbl_sub.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        g_lay.addWidget(lbl_sub)

        for spec in specs:
            g_lay.addWidget(self._create_model_card(spec))
        return group

    def _create_model_card(self, spec: ModelSpec) -> _ModelCardWidget:
        card = _ModelCardWidget(self)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        badge = " ★ Recommended" if spec.recommended else ""
        lbl_name = StrongBodyLabel(f"{spec.name}{badge}", card)
        lbl_name.setWordWrap(True)
        lbl_name.setMinimumWidth(0)
        lbl_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lbl_meta = CaptionLabel(f"{spec.engine}  •  ~{spec.size_mb} MB", card)
        lbl_meta.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        top.addWidget(lbl_name, 1)
        top.addWidget(lbl_meta)
        lay.addLayout(top)

        lbl_desc = BodyLabel(spec.description, card)
        lbl_desc.setWordWrap(True)
        lbl_desc.setMinimumWidth(0)
        lbl_desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(lbl_desc)

        bar = ProgressBar(card)
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setVisible(False)
        lay.addWidget(bar)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        lbl_status = CaptionLabel("Not installed", card)
        lbl_status.setWordWrap(True)
        lbl_status.setMinimumWidth(0)
        lbl_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        btn_active = PrimaryPushButton(FluentIcon.CHECKBOX, "Set Active", card)
        btn_active.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        btn_active.clicked.connect(lambda _=False, mid=spec.id: self._set_active(mid))

        btn_dl = PushButton(FluentIcon.DOWNLOAD, "Download", card)
        btn_dl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        btn_dl.setToolTip("Download or verify model weights (runs in background if dialog is closed)")
        btn_dl.installEventFilter(ToolTipFilter(btn_dl, 300, ToolTipPosition.TOP))
        btn_dl.clicked.connect(lambda _=False, mid=spec.id: self._start_or_cancel_download(mid))

        btn_del = PushButton(FluentIcon.DELETE, "Delete", card)
        btn_del.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        btn_del.clicked.connect(lambda _=False, mid=spec.id: self._delete_model(mid))

        btn_row.addWidget(lbl_status, 1)
        btn_row.addWidget(btn_active)
        btn_row.addWidget(btn_dl)
        btn_row.addWidget(btn_del)
        lay.addLayout(btn_row)

        self._card_widgets[spec.id] = {
            "card": card,
            "status": lbl_status,
            "bar": bar,
            "dl": btn_dl,
            "active": btn_active,
            "del": btn_del,
        }
        return card

    def _build_storage_page(self) -> QWidget:
        page = SimpleCardWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        lay.addWidget(SubtitleLabel("Step 5 — Storage & Cache", page))
        lbl_root = CaptionLabel(f"Storage Root: {self.manager.paths.root}", page)
        lbl_root.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(lbl_root)

        stats_card = CardWidget(page)
        sc_lay = QVBoxLayout(stats_card)
        sc_lay.setContentsMargins(16, 16, 16, 16)
        self.lbl_storage_stats = BodyLabel("", stats_card)
        sc_lay.addWidget(self.lbl_storage_stats)
        lay.addWidget(stats_card)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        btn_clear_tts = PushButton(FluentIcon.DELETE, "Clear TTS Cache", page)
        btn_clear_tts.clicked.connect(self._clear_tts_cache)
        btn_open_dir = PrimaryPushButton(FluentIcon.FOLDER, "Open Storage Folder", page)
        btn_open_dir.clicked.connect(self._open_storage_folder)
        btns.addWidget(btn_clear_tts)
        btns.addWidget(btn_open_dir)
        btns.addStretch(1)
        lay.addLayout(btns)
        lay.addStretch(1)
        return page

    def _is_active_model(self, spec: ModelSpec) -> bool:
        if spec.category == "stt":
            return self.settings.active_stt_model == spec.id
        if spec.category == "separator":
            return self.settings.active_separator_model == spec.id
        if spec.category == "gender":
            return self.settings.active_gender_model == spec.id
        if spec.category == "translation":
            return self.settings.active_offline_translator_model == spec.id
        return False

    def _refresh_all_cards(self) -> None:
        for spec in self.manager.catalog():
            widgets = self._card_widgets.get(spec.id)
            if not widgets:
                continue
            installed = self.manager.is_installed(spec.id)
            active = self._is_active_model(spec)
            downloading = self.coordinator.is_downloading(spec.id)
            missing_pkgs = missing_optional_packages(spec)

            card: _ModelCardWidget = widgets["card"]  # type: ignore
            lbl_status: CaptionLabel = widgets["status"]  # type: ignore
            bar: ProgressBar = widgets["bar"]  # type: ignore
            btn_dl: PushButton = widgets["dl"]  # type: ignore
            btn_active: PrimaryPushButton = widgets["active"]  # type: ignore
            btn_del: PushButton = widgets["del"]  # type: ignore

            is_active_ready = bool(active and installed and not downloading)
            card.set_active_highlight(is_active_ready)
            if is_active_ready:
                lbl_status.setTextColor(QColor("#15803D"), QColor("#4ADE80"))
            else:
                lbl_status.setTextColor(QColor("#000000"), QColor("#FFFFFF"))

            if downloading:
                bar.setVisible(True)
                last_prog = self.coordinator.latest_progress(spec.id)
                if last_prog is not None:
                    bar.setValue(last_prog.percent)
                    mb_done = last_prog.bytes_downloaded / (1024 * 1024)
                    mb_tot = max(0.01, last_prog.total_bytes / (1024 * 1024))
                    lbl_status.setText(
                        f"Downloading ({last_prog.file_index}/{last_prog.total_files}) — {mb_done:.1f}/{mb_tot:.1f} MB ({last_prog.percent}%)"
                    )
                    lbl_status.setToolTip(last_prog.file_name)
                else:
                    lbl_status.setText("Downloading in background...")
                btn_dl.setIcon(FluentIcon.CLOSE)
                btn_dl.setText("Cancel")
                btn_active.setEnabled(False)
                btn_del.setEnabled(False)
            elif installed:
                bar.setVisible(False)
                size_mb = self.manager.installed_size_bytes(spec.id) / (1024 * 1024)
                if missing_pkgs:
                    req_txt = " + ".join(missing_pkgs)
                    lbl_status.setText(
                        f"{'ACTIVE • ' if active else ''}Installed ({size_mb:.1f} MB) • Requires {req_txt}"
                    )
                else:
                    lbl_status.setText(f"{'ACTIVE • ' if active else ''}Installed ({size_mb:.1f} MB)")
                btn_dl.setIcon(FluentIcon.SYNC)
                btn_dl.setText("Re-verify")
                btn_active.setVisible(spec.category != "cuda_pack")
                btn_active.setEnabled(not active)
                btn_active.setText("Active" if active else "Set Active")
                btn_del.setEnabled(True)
            else:
                bar.setVisible(False)
                if missing_pkgs:
                    req_txt = " + ".join(missing_pkgs)
                    lbl_status.setText(f"Optional • Requires {req_txt} (not in Lite build)")
                else:
                    lbl_status.setText("Not downloaded")
                btn_dl.setIcon(FluentIcon.DOWNLOAD)
                btn_dl.setText("Download")
                btn_active.setVisible(spec.category != "cuda_pack")
                btn_active.setEnabled(False)
                btn_active.setText("Set Active")
                btn_del.setEnabled(False)

        self._refresh_storage_page()

    def _refresh_storage_page(self) -> None:
        stats = self.manager.disk_usage_summary()
        mb = lambda b: b / (1024 * 1024)
        gb = lambda b: b / (1024 * 1024 * 1024)
        self.lbl_storage_stats.setText(
            f"AI Models (models/):          {mb(stats['models_bytes']):.1f} MB\n"
            f"TTS Clip Cache (cache/tts/):  {mb(stats['cache_tts_bytes']):.1f} MB\n"
            f"Brand Overlays (overlays/):   {mb(stats['overlays_bytes']):.1f} MB\n"
            f"Projects (projects/):         {mb(stats['projects_bytes']):.1f} MB\n"
            f"Drive Free Space:             {gb(stats['free_bytes']):.2f} GB"
        )

    def _start_or_cancel_download(self, model_id: str) -> None:
        if self.coordinator.is_downloading(model_id):
            self.coordinator.cancel_download(model_id)
            return

        spec = self.manager.get_spec(model_id)
        if spec is None:
            return
        missing_pkgs = missing_optional_packages(spec)
        if missing_pkgs:
            req_txt = ", ".join(missing_pkgs)
            hint = (
                "Recommended: use an online provider in Providers (Local Web Gemini / Gemini API / OpenAI / Google Translate) "
                "or install 'llama-cpp-python'."
                if "llama_cpp" in missing_pkgs
                else "Recommended: use the ★ Recommended ONNX model instead."
            )
            box = FluentMessageDialog(
                "Optional Runtime Not Installed",
                f"{spec.name} requires optional package(s): {req_txt}, which are not installed in this build.\n\n"
                f"{hint}\n\n"
                "Download the model weights anyway?",
                self,
                ok_text="Download Anyway",
                cancel_text="Cancel",
            )
            if not box.exec():
                return

        ok_space, free_mb = self.manager.check_disk_space(spec.size_mb)
        if not ok_space:
            box = FluentMessageDialog(
                "Low Disk Space",
                f"{spec.name} requires ~{spec.size_mb} MB (+256 MB buffer), but only {free_mb} MB is free.",
                self,
                ok_text="OK",
            )
            box.exec()
            return

        widgets = self._card_widgets[model_id]
        bar: ProgressBar = widgets["bar"]  # type: ignore
        bar.setVisible(True)
        bar.setValue(0)

        self.coordinator.start_download(model_id)
        self._refresh_all_cards()

    def _on_download_progress(self, prog: DownloadProgress) -> None:
        widgets = self._card_widgets.get(prog.model_id)
        if not widgets:
            return
        bar: ProgressBar = widgets["bar"]  # type: ignore
        lbl: CaptionLabel = widgets["status"]  # type: ignore
        bar.setVisible(True)
        bar.setValue(prog.percent)
        mb_done = prog.bytes_downloaded / (1024 * 1024)
        mb_tot = max(0.01, prog.total_bytes / (1024 * 1024))
        lbl.setText(
            f"Downloading ({prog.file_index}/{prog.total_files}) — {mb_done:.1f}/{mb_tot:.1f} MB ({prog.percent}%)"
        )
        lbl.setToolTip(prog.file_name)

    def _on_download_finished(self, model_id: str) -> None:
        widgets = self._card_widgets.get(model_id)
        if widgets:
            widgets["bar"].setVisible(False)
        self._refresh_all_cards()
        self.modelsUpdated.emit()
        InfoBar.success(
            "Download Complete",
            f"Model '{model_id}' is installed and ready.",
            duration=2500,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _on_download_failed(self, model_id: str, error: str) -> None:
        widgets = self._card_widgets.get(model_id)
        if widgets:
            widgets["bar"].setVisible(False)
            widgets["status"].setText(error)  # type: ignore
        self._refresh_all_cards()

    def _disconnect_coordinator(self) -> None:
        if self._coordinator_disconnected:
            return
        self._coordinator_disconnected = True
        for sig, slot in (
            (self.coordinator.progress, self._on_download_progress),
            (self.coordinator.finished_ok, self._on_download_finished),
            (self.coordinator.failed, self._on_download_failed),
            (self.coordinator.state_changed, self._refresh_all_cards),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def done(self, result: int) -> None:
        self._disconnect_coordinator()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._disconnect_coordinator()
        super().closeEvent(event)

    def _set_active(self, model_id: str) -> None:
        spec = self.manager.get_spec(model_id)
        if spec is not None:
            missing_pkgs = missing_optional_packages(spec)
            if missing_pkgs:
                req_txt = " + ".join(missing_pkgs)
                hint = (
                    "Please install 'llama-cpp-python' (CPU wheel), or use an online translator in Providers."
                    if "llama_cpp" in missing_pkgs
                    else "Please click 'Set Active' on the ★ Recommended ONNX model instead, or run the Full PyTorch build."
                )
                box = FluentMessageDialog(
                    "Optional Package Required",
                    f"{spec.name} cannot be activated because optional package(s) ({req_txt}) are not installed in this build.\n\n"
                    f"{hint}",
                    self,
                    ok_text="OK",
                )
                box.exec()
                return
        self.manager.select_active_model(model_id)
        self._refresh_all_cards()
        self.modelsUpdated.emit()
        InfoBar.success(
            "Model Activated",
            f"Active model switched to '{model_id}'.",
            duration=2000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _delete_model(self, model_id: str) -> None:
        self.manager.delete_model(model_id)
        self._refresh_all_cards()
        self.modelsUpdated.emit()
        InfoBar.warning("Model Deleted", f"Removed weights for '{model_id}'.", duration=2000, parent=self)

    def _clear_tts_cache(self) -> None:
        removed = self.manager.clear_tts_cache()
        self._refresh_storage_page()
        InfoBar.success(
            "Cache Cleared",
            f"Freed {removed / (1024 * 1024):.2f} MB from TTS cache.",
            duration=3000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _open_storage_folder(self) -> None:
        if os.name == "nt":
            os.startfile(str(self.manager.paths.root))  # type: ignore[attr-defined]
