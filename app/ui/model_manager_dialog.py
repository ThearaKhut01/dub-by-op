# app/ui/model_manager_dialog.py
"""Numbered workflow AI Model Manager dialog (1. STT -> 2. Audio & Gender -> 3. Translation -> 4. GPU Pack -> 5. Storage)."""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.config import AppSettings, HardwareProfile
from app.core.model_manager import DownloadProgress, ModelManager, ModelSpec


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
    """Numbered 5-step Model Manager with persistent background downloads, disk checks, active toggle, and delete controls."""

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

        self.coordinator.progress.connect(self._on_download_progress)
        self.coordinator.finished_ok.connect(self._on_download_finished)
        self.coordinator.failed.connect(self._on_download_failed)
        self.coordinator.state_changed.connect(self._refresh_all_cards)

        self.setWindowTitle("Model Manager — Dub by OP")
        self.setFixedSize(900, 620)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # Left numbered workflow steps sidebar
        left_col = QVBoxLayout()
        title = QLabel("AI Models & Packs")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        hw_text = (
            f"GPU: {hardware.gpu_name}"
            if hardware.has_nvidia_gpu
            else f"CPU Mode ({hardware.cpu_count} threads)"
        )
        hw_lbl = QLabel(hw_text)
        hw_lbl.setStyleSheet("color: #38BDF8; font-size: 11px;")

        self.nav = QListWidget()
        self.nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nav.setFixedWidth(210)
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

        left_col.addWidget(title)
        left_col.addWidget(hw_lbl)
        left_col.addSpacing(6)
        left_col.addWidget(self.nav, 1)
        root.addLayout(left_col)

        # Right stacked workflow pages
        self.stack = QStackedWidget()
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
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(10)

        headers = {
            1: ("Step 1 — Speech-to-Text (STT)", "Download SenseVoiceSmall (~229 MB) or Faster-Whisper sizes on demand."),
            2: ("Step 2 — Vocal Separation & Voice Gender", "MDX-Net ONNX (~64 MB) + ECAPA-TDNN (~59 MB) or Wav2Vec2-XLSR-53 (~1.2 GB)."),
            3: ("Step 3 — Optional Offline Translation", "Online APIs (Gemini/OpenAI/Google) require 0 MB. Download Qwen3 4B GGUF only for offline use."),
            4: ("Step 4 — Optional NVIDIA CUDA Pack", "Not required on CPU-only PCs. Install only on NVIDIA GPUs for CUDA acceleration."),
        }
        h_title, h_sub = headers[step_num]
        lbl_h = QLabel(h_title)
        lbl_h.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        lbl_s = QLabel(h_sub)
        lbl_s.setStyleSheet("color: #94A3B8; font-size: 12px;")
        lbl_s.setWordWrap(True)
        lay.addWidget(lbl_h)
        lay.addWidget(lbl_s)

        specs = self.manager.catalog(step=step_num)
        if step_num == 2:
            sep_specs = [s for s in specs if s.category == "separator"]
            gen_specs = [s for s in specs if s.category == "gender"]

            lay.addWidget(
                self._create_section_group(
                    "Vocal Separation (Vocals / BGM)",
                    "Choose 1 active vocal separator to isolate clean speech from music & SFX.",
                    "#38BDF8",
                    sep_specs,
                )
            )

            divider = QFrame()
            divider.setFrameShape(QFrame.Shape.HLine)
            divider.setFixedHeight(2)
            divider.setStyleSheet("background-color: #334155; border: none; margin: 6px 0px;")
            lay.addWidget(divider)

            lay.addWidget(
                self._create_section_group(
                    "Voice Gender Classification (Male / Female)",
                    "Choose 1 active gender model for automatic Male / Female voice detection.",
                    "#F472B6",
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
        accent_hex: str,
        specs: list[ModelSpec],
    ) -> QFrame:
        group = QFrame()
        group.setObjectName("modelSectionGroup")
        group.setStyleSheet(
            f"QFrame#modelSectionGroup {{ "
            f"background-color: #0B1324; "
            f"border: 1px solid #334155; "
            f"border-left: 3px solid {accent_hex}; "
            f"border-radius: 10px; "
            f"}}"
        )
        g_lay = QVBoxLayout(group)
        g_lay.setContentsMargins(12, 10, 12, 12)
        g_lay.setSpacing(8)

        lbl_t = QLabel(title)
        lbl_t.setStyleSheet(f"color: {accent_hex}; font-size: 13px; font-weight: 700; border: none; background: transparent;")
        lbl_sub = QLabel(subtitle)
        lbl_sub.setStyleSheet("color: #94A3B8; font-size: 11px; border: none; background: transparent;")
        lbl_sub.setWordWrap(True)
        g_lay.addWidget(lbl_t)
        g_lay.addWidget(lbl_sub)

        for spec in specs:
            g_lay.addWidget(self._create_model_card(spec))
        return group

    def _create_model_card(self, spec: ModelSpec) -> QFrame:
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #111827; border: 1px solid #1F2937; border-radius: 8px; }"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        top = QHBoxLayout()
        badge = " ★ Recommended" if spec.recommended else ""
        lbl_name = QLabel(f"{spec.name}{badge}")
        lbl_name.setStyleSheet("font-weight: 700; color: #F8FAFC; font-size: 13px; border: none;")
        lbl_meta = QLabel(f"{spec.engine}  •  ~{spec.size_mb} MB")
        lbl_meta.setStyleSheet("color: #38BDF8; font-size: 11px; border: none;")
        top.addWidget(lbl_name)
        top.addStretch(1)
        top.addWidget(lbl_meta)
        lay.addLayout(top)

        lbl_desc = QLabel(spec.description)
        lbl_desc.setWordWrap(True)
        lbl_desc.setStyleSheet("color: #94A3B8; font-size: 12px; border: none;")
        lay.addWidget(lbl_desc)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setVisible(False)
        bar.setFixedHeight(14)
        lay.addWidget(bar)

        btn_row = QHBoxLayout()
        lbl_status = QLabel("Not installed")
        lbl_status.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")

        btn_dl = QPushButton("Download")
        btn_dl.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dl.clicked.connect(lambda _=False, mid=spec.id: self._start_or_cancel_download(mid))

        btn_active = QPushButton("Set Active")
        btn_active.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_active.clicked.connect(lambda _=False, mid=spec.id: self._set_active(mid))

        btn_del = QPushButton("Delete")
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.setStyleSheet("QPushButton { background: #3F1D2B; color: #FDA4AF; border: 1px solid #881337; border-radius: 5px; padding: 4px 10px; }")
        btn_del.clicked.connect(lambda _=False, mid=spec.id: self._delete_model(mid))

        btn_row.addWidget(lbl_status)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_active)
        btn_row.addWidget(btn_dl)
        btn_row.addWidget(btn_del)
        lay.addLayout(btn_row)

        self._card_widgets[spec.id] = {
            "status": lbl_status,
            "bar": bar,
            "dl": btn_dl,
            "active": btn_active,
            "del": btn_del,
        }
        return card

    def _build_storage_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(10)

        lbl_h = QLabel("Step 5 — Storage & Cache")
        lbl_h.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        lbl_root = QLabel(f"Storage Root: {self.manager.paths.root}")
        lbl_root.setStyleSheet("color: #38BDF8; font-size: 12px;")
        lbl_root.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.lbl_storage_stats = QLabel("")
        self.lbl_storage_stats.setStyleSheet(
            "background: #111827; border: 1px solid #1F2937; border-radius: 8px; padding: 14px; color: #E2E8F0; font-size: 13px;"
        )

        btns = QHBoxLayout()
        btn_clear_tts = QPushButton("Clear TTS Cache")
        btn_clear_tts.clicked.connect(self._clear_tts_cache)
        btn_open_dir = QPushButton("Open Storage Folder")
        btn_open_dir.clicked.connect(self._open_storage_folder)
        btns.addWidget(btn_clear_tts)
        btns.addWidget(btn_open_dir)
        btns.addStretch(1)

        lay.addWidget(lbl_h)
        lay.addWidget(lbl_root)
        lay.addWidget(self.lbl_storage_stats)
        lay.addLayout(btns)
        lay.addStretch(1)
        return w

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

            lbl_status: QLabel = widgets["status"]  # type: ignore
            bar: QProgressBar = widgets["bar"]  # type: ignore
            btn_dl: QPushButton = widgets["dl"]  # type: ignore
            btn_active: QPushButton = widgets["active"]  # type: ignore
            btn_del: QPushButton = widgets["del"]  # type: ignore

            if downloading:
                bar.setVisible(True)
                last_prog = self.coordinator.latest_progress(spec.id)
                if last_prog is not None:
                    bar.setValue(last_prog.percent)
                    mb_done = last_prog.bytes_downloaded / (1024 * 1024)
                    mb_tot = max(0.01, last_prog.total_bytes / (1024 * 1024))
                    lbl_status.setText(
                        f"Downloading {last_prog.file_name} ({last_prog.file_index}/{last_prog.total_files}) — {mb_done:.1f}/{mb_tot:.1f} MB ({last_prog.percent}%)"
                    )
                    lbl_status.setStyleSheet("color: #38BDF8; font-size: 11px; border: none;")
                else:
                    lbl_status.setText("Downloading in background...")
                    lbl_status.setStyleSheet("color: #38BDF8; font-size: 11px; border: none;")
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
                    lbl_status.setStyleSheet("color: #FBBF24; font-size: 11px; border: none;")
                else:
                    lbl_status.setText(f"{'ACTIVE • ' if active else ''}Installed ({size_mb:.1f} MB)")
                    lbl_status.setStyleSheet(
                        "color: #34D399; font-weight: 700; font-size: 11px; border: none;"
                        if active
                        else "color: #60A5FA; font-size: 11px; border: none;"
                    )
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
                    lbl_status.setStyleSheet("color: #FBBF24; font-size: 11px; border: none;")
                else:
                    lbl_status.setText("Not downloaded")
                    lbl_status.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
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
            ans = QMessageBox.question(
                self,
                "Optional Runtime Not Installed",
                f"{spec.name} requires optional package(s): {req_txt}, which are not installed in this ONNX-First Lite build.\n\n"
                "Recommended: use the ★ Recommended ONNX model instead.\n\n"
                "Download the model weights anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        ok_space, free_mb = self.manager.check_disk_space(spec.size_mb)
        if not ok_space:
            QMessageBox.warning(
                self,
                "Low Disk Space",
                f"{spec.name} requires ~{spec.size_mb} MB (+256 MB buffer), but only {free_mb} MB is free.",
            )
            return

        widgets = self._card_widgets[model_id]
        bar: QProgressBar = widgets["bar"]  # type: ignore
        bar.setVisible(True)
        bar.setValue(0)

        self.coordinator.start_download(model_id)
        self._refresh_all_cards()

    def _on_download_progress(self, prog: DownloadProgress) -> None:
        widgets = self._card_widgets.get(prog.model_id)
        if not widgets:
            return
        bar: QProgressBar = widgets["bar"]  # type: ignore
        lbl: QLabel = widgets["status"]  # type: ignore
        bar.setVisible(True)
        bar.setValue(prog.percent)
        mb_done = prog.bytes_downloaded / (1024 * 1024)
        mb_tot = max(0.01, prog.total_bytes / (1024 * 1024))
        lbl.setText(
            f"Downloading {prog.file_name} ({prog.file_index}/{prog.total_files}) — {mb_done:.1f}/{mb_tot:.1f} MB ({prog.percent}%)"
        )
        lbl.setStyleSheet("color: #38BDF8; font-size: 11px; border: none;")

    def _on_download_finished(self, model_id: str) -> None:
        widgets = self._card_widgets.get(model_id)
        if widgets:
            widgets["bar"].setVisible(False)
        self._refresh_all_cards()
        self.modelsUpdated.emit()

    def _on_download_failed(self, model_id: str, error: str) -> None:
        widgets = self._card_widgets.get(model_id)
        if widgets:
            widgets["bar"].setVisible(False)
            widgets["status"].setText(error)  # type: ignore
        self._refresh_all_cards()

    def _disconnect_coordinator(self) -> None:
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
        # Detach UI slots only -- keep background downloads running inside coordinator!
        self._disconnect_coordinator()
        super().done(result)

    def closeEvent(self, event) -> None:
        # Closing the dialog never stops background model downloads
        self._disconnect_coordinator()
        super().closeEvent(event)

    def _set_active(self, model_id: str) -> None:
        spec = self.manager.get_spec(model_id)
        if spec is not None:
            missing_pkgs = missing_optional_packages(spec)
            if missing_pkgs:
                req_txt = " + ".join(missing_pkgs)
                QMessageBox.warning(
                    self,
                    "Optional Package Required",
                    f"{spec.name} cannot be activated because optional package(s) ({req_txt}) are not installed in this Lite build.\n\n"
                    "Please click 'Set Active' on the ★ Recommended ONNX model instead, or run the Full PyTorch build.",
                )
                return
        self.manager.select_active_model(model_id)
        self._refresh_all_cards()
        self.modelsUpdated.emit()

    def _delete_model(self, model_id: str) -> None:
        self.manager.delete_model(model_id)
        self._refresh_all_cards()
        self.modelsUpdated.emit()

    def _clear_tts_cache(self) -> None:
        removed = self.manager.clear_tts_cache()
        self._refresh_storage_page()
        QMessageBox.information(self, "Cache Cleared", f"Freed {removed / (1024 * 1024):.2f} MB from TTS cache.")

    def _open_storage_folder(self) -> None:
        if os.name == "nt":
            os.startfile(str(self.manager.paths.root))  # type: ignore[attr-defined]
