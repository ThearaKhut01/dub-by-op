# app/ui/main_window.py
"""Dub by OP — Main Studio Window with dual symmetrical previews, Design & Brand bar, Dubbing Track, Batch Queue, and Live Log."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import threading
import traceback
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import QEvent, QRectF, QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPalette
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QColorDialog,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QSizePolicy,
    QStackedWidget,
    QSystemTrayIcon,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon,
    FluentWindow,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    NavigationItemPosition,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    SegmentedWidget,
    SimpleCardWidget,
    Slider,
    SmoothMode,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TableWidget,
    TitleLabel,
    ToolButton,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
    isDarkTheme,
    toggleTheme,
)

from app.core.config import (
    APP_NAME,
    APP_VERSION,
    AppSettings,
    GLOBAL_MEMORY_REGISTRY,
    StoragePaths,
    detect_hardware,
)
from app.core.key_store import KeyPoolManager
from app.core.local_gateways import GatewayConfig, LocalGatewayManager
from app.core.local_server_bridge import LocalServerBridge
from app.core.media_utils import extract_audio_wav, probe_media
from app.core.model_manager import ModelManager
from app.core.models import (
    CAPTION_STYLES,
    BatchJob,
    DesignConfig,
    NormalizedRect,
    ProjectState,
    VoiceCatalog,
)
from app.core.project_store import ProjectStore
from app.engines.edge_tts_engine import EdgeTTSEngine
from app.engines import edge_bridge
from app.engines.edge_warp_tts_engine import egress_reachable as edge_bridge_entry_reachable
from app.engines.edge_warp_tts_engine import proxy_port_open
from app.engines.exporter import VideoExporter
from app.engines.gender import GenderClassifierEngine
from app.engines.separator import VocalSeparator
from app.engines.stt_sensevoice import SenseVoiceSTTEngine
from app.engines.stt_whisper import FasterWhisperSTTEngine
from app.engines.translator import TranslationEngine
from app.engines.tts_registry import (
    create_tts_engine,
    get_tts_engine_spec,
    list_tts_engines,
    normalize_tts_engine_id,
)
from app.ui.dubbing_table import DubbingTableWidget
from app.ui.edge_bridge_dialog import EdgeBridgeDialog
from app.ui.model_manager_dialog import (
    ModelDownloadCoordinator,
    ModelManagerDialog,
    missing_optional_packages,
)
from app.ui.preview_widget import VideoPreviewCanvas
from app.ui.providers_dialog import ProvidersDialog, WebGeminiAssistDialog
from app.ui.timeline_widget import ModernTimelineWidget
from app.ui.window_chrome import (
    FluentMessageDialog,
    apply_dark_titlebar,
    apply_fluent_dialog_surface,
    bring_window_to_front,
    get_available_caption_fonts,
    load_app_icon,
    load_brand_pixmap,
)

logger = logging.getLogger("dub_by_op.ui")


class _StudioWorker(QThread):
    progress = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(str, str)  # (friendly_message, technical_details)

    def __init__(self, fn: Callable[[Callable[[int, str], None]], object], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn(lambda pct, msg: self.progress.emit(pct, msg))
            self.succeeded.emit(res)
        except Exception as exc:
            logger.exception("Worker task failed: %s", exc)
            friendly = str(exc).strip() or "An unexpected error occurred during processing."
            details = traceback.format_exc()
            self.failed.emit(friendly, details)


class _PresetNameDialog(QDialog):
    """Fluent modal input dialog for saving a studio preset."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Preset — Dub by OP")
        self.setFixedSize(400, 168)
        apply_fluent_dialog_surface(self)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)

        self.titleLabel = SubtitleLabel("Save Design / Brand / Voice Preset", self)
        self.nameEdit = LineEdit(self)
        self.nameEdit.setPlaceholderText("Enter preset name...")
        self.nameEdit.setClearButtonEnabled(True)
        lay.addWidget(self.titleLabel)
        lay.addWidget(self.nameEdit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.cancelButton = PushButton("Cancel", self)
        self.yesButton = PrimaryPushButton("Save Preset", self)
        self.cancelButton.clicked.connect(self.reject)
        self.yesButton.clicked.connect(self.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(self.cancelButton)
        btn_row.addWidget(self.yesButton)
        lay.addLayout(btn_row)


class _WorkspaceResizeHandle(QWidget):
    """Subtle Fluent drag handle to resize the Studio preview area up/down without crushing the Dubbing Track."""

    heightChanged = Signal(int)
    resetRequested = Signal()

    def __init__(self, target: QWidget, min_height: int = 380, max_height: int = 1100, parent=None) -> None:
        super().__init__(parent)
        self._target = target
        self._min_h = min_height
        self._max_h = max_height
        self._hovered = False
        self._dragging = False
        self._press_global_y = 0.0
        self._start_h = target.height()

        self.setFixedHeight(14)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setMouseTracking(True)
        self.setToolTip("Drag up or down to resize preview (double-click to reset)")
        self.installEventFilter(ToolTipFilter(self, 400, ToolTipPosition.TOP))

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._press_global_y = float(event.globalPosition().y())
            self._start_h = self._target.height()
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            dy = int(round(float(event.globalPosition().y()) - self._press_global_y))
            new_h = max(self._min_h, min(self._max_h, self._start_h + dy))
            if new_h != self._target.height():
                self.heightChanged.emit(new_h)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.resetRequested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()

        # Subtle hairline divider (replaces harsh default white QSplitter bar)
        line_color = QColor(255, 255, 255, 22) if dark else QColor(0, 0, 0, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(line_color)
        cy = self.height() / 2.0
        painter.drawRoundedRect(QRectF(12.0, cy - 0.5, max(0.0, self.width() - 24.0), 1.0), 0.5, 0.5)

        # Centered pill grip indicator
        if self._dragging or self._hovered:
            pill_color = QColor("#38BDF8") if dark else QColor("#0284C7")
            pill_w = 64.0
        else:
            pill_color = QColor(255, 255, 255, 72) if dark else QColor(0, 0, 0, 64)
            pill_w = 48.0
        px = (self.width() - pill_w) / 2.0
        painter.setBrush(pill_color)
        painter.drawRoundedRect(QRectF(px, cy - 2.0, pill_w, 4.0), 2.0, 2.0)


class MainWindow(FluentWindow):
    """Production Windows 11 Fluent Design desktop studio window for Dub by OP."""

    def __init__(
        self,
        paths: StoragePaths,
        settings: AppSettings,
        project_store: ProjectStore,
        model_manager: ModelManager,
        key_pool: KeyPoolManager,
        local_server: Optional[LocalServerBridge] = None,
        gateway_manager: Optional[LocalGatewayManager] = None,
    ) -> None:
        super().__init__()
        self.paths = paths
        self.settings = settings
        self.project_store = project_store
        self.model_manager = model_manager
        self.key_pool = key_pool
        self.local_server = local_server or LocalServerBridge(
            paths=paths,
            base_url=settings.local_web_base_url,
            default_browser=settings.local_web_browser,
        )
        if gateway_manager is not None:
            self.gateway_manager = gateway_manager
        else:
            self.gateway_manager = LocalGatewayManager(
                gateways_dir=paths.gateways,
                config_getter=lambda gid: GatewayConfig(
                    gateway_id=gid,
                    **settings.get_gateway_settings(gid),
                ),
                custom_ffmpeg=settings.ffmpeg_custom_path,
            )
        self.model_downloads = ModelDownloadCoordinator(self.model_manager, parent=self)
        self.model_downloads.finished_ok.connect(self._on_background_model_downloaded)
        self.model_downloads.failed.connect(self._on_background_model_download_failed)
        self.hardware = detect_hardware(paths.cuda_pack, force_cpu=settings.force_cpu)

        # Engines (lazy-loaded & managed by GLOBAL_MEMORY_REGISTRY)
        prefer_gpu = self.hardware.preferred_device == "cuda"
        self.separator = VocalSeparator(prefer_gpu=prefer_gpu)
        self.stt_sensevoice = SenseVoiceSTTEngine(prefer_gpu=prefer_gpu)
        self.stt_whisper = FasterWhisperSTTEngine(prefer_gpu=prefer_gpu)
        self.gender_engine = GenderClassifierEngine(prefer_gpu=prefer_gpu)
        self.translator = TranslationEngine(
            key_pool=key_pool,
            prefer_gpu=prefer_gpu,
            gateway_manager=self.gateway_manager,
        )
        self._tts_engine_id = normalize_tts_engine_id(settings.active_tts_engine)
        self.tts_engine: EdgeTTSEngine = self._build_tts_engine(self._tts_engine_id)
        self.exporter = VideoExporter(
            preferred_encoder=settings.preferred_encoder,
            custom_ffmpeg=settings.ffmpeg_custom_path,
        )

        # Current project & batch queue
        self.project = ProjectState(
            source_language=settings.source_language,
            target_language=settings.target_language,
            voice_mode=settings.voice_mode,
            male_voice=settings.male_voice,
            female_voice=settings.female_voice,
        )
        self.batch_jobs: List[BatchJob] = []
        self._batch_output_dir: str = ""
        self._batch_running: bool = False
        self._batch_cancel_event = threading.Event()
        self._active_worker: Optional[_StudioWorker] = None
        self._theme_toast: Optional[InfoBar] = None
        self._quitting: bool = False
        self._shutdown_done: bool = False
        self._tray_hint_shown: bool = False
        self._tray_icon: Optional[QSystemTrayIcon] = None
        self._tray_menu: Optional[QMenu] = None
        self._initial_centered: bool = False

        # Audio preview player for single TTS clips
        self._media_devices = QMediaDevices(self)
        self._audio_out = QAudioOutput(QMediaDevices.defaultAudioOutput(), self)
        self._audio_out.setVolume(0.95)
        self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_output)
        self._audio_player = QMediaPlayer(self)
        self._audio_player.setAudioOutput(self._audio_out)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — AI Video Dubbing Studio")
        self.setWindowIcon(load_app_icon())
        # Use opaque Fluent Dark/Light surface instead of transparent Win11 Mica so rapid
        # taskbar minimize/restore never leaves ghosted frames or shifted client rects.
        self.setMicaEffectEnabled(False)
        self.setCustomBackgroundColor(QColor("#F3F3F3"), QColor("#202020"))
        self.setMinimumSize(1024, 680)
        self.resize(1520, 940)
        self.navigationInterface.setExpandWidth(200)
        self.navigationInterface.setCollapsible(True)
        self.navigationInterface.setAcrylicEnabled(False)
        self.navigationInterface.setIndicatorAnimationEnabled(False)
        self._build_ui()
        self._center_and_fit_to_screen()
        self._refresh_preset_dropdowns()
        self._refresh_readiness_badges()
        self._restore_last_project_from_sqlite()
        self._log(
            f"Studio ready | Device: {self.hardware.preferred_device.upper()} "
            f"({self.hardware.gpu_name or f'{self.hardware.cpu_count} CPU threads'}) | Root: {self.paths.root}"
        )

    # ------------------------------------------------------------------ Fluent UI Construction
    def _build_ui(self) -> None:
        # Sub-Interface 1: Main Dubbing Studio
        self.studio_interface = QWidget(self)
        self.studio_interface.setObjectName("studioInterface")
        main_row = QHBoxLayout(self.studio_interface)
        main_row.setContentsMargins(14, 12, 14, 14)
        main_row.setSpacing(12)

        # Left workflow sidebar inside a frameless scroll area (safe on short displays)
        sidebar_scroll = ScrollArea(self.studio_interface)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setSmoothMode(SmoothMode.NO_SMOOTH, Qt.Orientation.Vertical)
        sidebar_scroll.setFixedWidth(292)
        sidebar_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        sidebar_wrap = QWidget(sidebar_scroll)
        sidebar_wrap.setObjectName("sidebarScrollContent")
        sidebar_wrap.setStyleSheet("#sidebarScrollContent { background: transparent; }")
        sidebar_wrap_lay = QVBoxLayout(sidebar_wrap)
        sidebar_wrap_lay.setContentsMargins(0, 0, 4, 0)
        sidebar_wrap_lay.setSpacing(0)
        sidebar = self._build_workflow_sidebar()
        sidebar_wrap_lay.addWidget(sidebar)
        sidebar_scroll.setWidget(sidebar_wrap)
        main_row.addWidget(sidebar_scroll)

        # Center/Right scrollable workspace: Previews + Design Bar on top, drag handle, Dubbing Track below.
        # Resizing the preview area down expands the scrollable page smoothly instead of hiding the Dubbing Track.
        self._studio_scroll = ScrollArea(self.studio_interface)
        self._studio_scroll.setWidgetResizable(True)
        self._studio_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._studio_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._studio_scroll.setSmoothMode(SmoothMode.NO_SMOOTH, Qt.Orientation.Vertical)
        self._studio_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        workspace = QWidget(self._studio_scroll)
        workspace.setObjectName("studioScrollContent")
        workspace.setStyleSheet("#studioScrollContent { background: transparent; }")
        ws_lay = QVBoxLayout(workspace)
        ws_lay.setContentsMargins(0, 0, 6, 0)
        ws_lay.setSpacing(4)

        self._studio_top_area = QWidget(workspace)
        self._studio_top_area.setFixedHeight(540)
        top_lay = QVBoxLayout(self._studio_top_area)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(10)

        # Dual symmetrical video previews (50% / 50%)
        previews_row = QHBoxLayout()
        previews_row.setSpacing(10)
        self.preview_original = VideoPreviewCanvas("Original Video — Design Editor (Drag / Resize)", interactive=True)
        self.preview_design = VideoPreviewCanvas("Dubbed Output Preview", interactive=False)
        self.preview_original.layerRectChanged.connect(self._on_canvas_layer_rect_changed)
        self.preview_original.timeScrubbed.connect(self._sync_preview_time)
        self.preview_design.timeScrubbed.connect(self._sync_dubbed_preview_time)
        self.preview_original.playbackStarted.connect(self._on_original_preview_started)
        self.preview_design.playbackStarted.connect(self._on_dubbed_preview_started)

        card_orig = self._wrap_card(self.preview_original)
        card_dub = self._wrap_card(self.preview_design)
        previews_row.addWidget(card_orig, 1)
        previews_row.addWidget(card_dub, 1)
        top_lay.addLayout(previews_row, 1)

        # Fluent Design & Brand control bar
        top_lay.addWidget(self._build_design_brand_bar())
        ws_lay.addWidget(self._studio_top_area)

        # Subtle Fluent drag handle (up stops cleanly above scrubber bar, down enlarges preview + activates main page scroll)
        self._workspace_resize_handle = _WorkspaceResizeHandle(
            self._studio_top_area, min_height=510, max_height=1100, parent=workspace
        )
        self._workspace_resize_handle.heightChanged.connect(self._on_studio_preview_resized)
        self._workspace_resize_handle.resetRequested.connect(self._reset_studio_preview_height)
        ws_lay.addWidget(self._workspace_resize_handle)

        # Modern Real-Time Multi-Track Timeline (Voice/Dub, Captions, Audio Waveform + Live Mix)
        self.timeline = ModernTimelineWidget(custom_ffmpeg=self.settings.ffmpeg_custom_path, parent=workspace)
        self.timeline.timeScrubbed.connect(self._on_timeline_scrubbed)
        self.timeline.segmentSelected.connect(self._on_timeline_segment_selected)
        self.timeline.segmentTimingChanged.connect(self._on_timeline_segment_timing_changed)
        self.timeline.playSegmentRequested.connect(self._play_segment_audio)
        self.timeline.liveMixStateChanged.connect(self._on_timeline_live_mix_state)
        ws_lay.addWidget(self.timeline)

        # Dubbing Track card inside Studio (always retains full readable height; page scrolls when preview is tall)
        track_card = SimpleCardWidget(workspace)
        track_card.setMinimumHeight(320)
        track_lay = QVBoxLayout(track_card)
        track_lay.setContentsMargins(12, 10, 12, 12)
        track_lay.setSpacing(6)

        self.dubbing_table = DubbingTableWidget(track_card)
        self.dubbing_table.set_voices(self.project.male_voice, self.project.female_voice)
        self.dubbing_table.autoDetectAllRequested.connect(self._run_auto_detect_gender)
        self.dubbing_table.webGeminiAssistRequested.connect(self._open_web_gemini_assist)
        self.dubbing_table.generateSingleTTSRequested.connect(self._run_single_line_tts)
        self.dubbing_table.playSegmentAudioRequested.connect(self._play_segment_audio)
        self.dubbing_table.segmentSelected.connect(self._on_segment_selected)
        self.dubbing_table.segmentsModified.connect(self._on_segments_modified)
        self.dubbing_table.segmentsUpdated.connect(self._sync_timeline_segments)
        track_lay.addWidget(self.dubbing_table, 1)
        ws_lay.addWidget(track_card, 1)

        self._studio_scroll.setWidget(workspace)
        main_row.addWidget(self._studio_scroll, 1)

        # Sub-Interface 2: Batch Queue
        self.batch_interface = self._build_batch_queue_tab()
        self.batch_interface.setObjectName("batchInterface")

        # Sub-Interface 3: Live Log
        self.log_interface = self._build_log_tab()
        self.log_interface.setObjectName("logInterface")

        # Register top-level Fluent Sub-Interfaces
        self.addSubInterface(self.studio_interface, FluentIcon.VIDEO, "Studio")
        self.addSubInterface(self.batch_interface, FluentIcon.TILES, "Batch Queue")
        self.addSubInterface(self.log_interface, FluentIcon.COMMAND_PROMPT, "Live Log")

        # Disable slow slide/pop-out animations on page switches so navigation feels instant
        self.stackedWidget.view.setAnimationEnabled(False)
        for ani_info in self.stackedWidget.view.aniInfos:
            ani_info.deltaY = 0

        # Bottom navigation items: Models, Providers, Dark/Light Theme Toggle
        self.navigationInterface.addItem(
            routeKey="nav_models",
            icon=FluentIcon.DOWNLOAD,
            text="Models",
            onClick=lambda: self._open_model_manager(),
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="Open AI Model Manager",
        )
        self.navigationInterface.addItem(
            routeKey="nav_providers",
            icon=FluentIcon.GLOBE,
            text="Providers",
            onClick=lambda: self._open_providers_dialog(),
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="API Keys & 15-Slot Local Web Accounts",
        )
        self.navigationInterface.addItem(
            routeKey="nav_theme_toggle",
            icon=FluentIcon.BRIGHTNESS,
            text="Theme",
            onClick=self._toggle_theme,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="Toggle Dark / Light theme",
        )
        self.navigationInterface.addItem(
            routeKey="nav_quit_app",
            icon=FluentIcon.POWER_BUTTON,
            text="Quit Dub",
            onClick=self.quit_application,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="Stop background tasks and quit Dub by OP",
        )
        self._setup_system_tray()

    def _setup_system_tray(self) -> None:
        """Create Windows system tray icon so clicking X keeps Dub by OP running in the background."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(load_app_icon(), self)
        tray.setToolTip(f"{APP_NAME} v{APP_VERSION} — Running in background")

        menu = QMenu(self)
        act_open = QAction(f"Open {APP_NAME}", menu)
        act_open.triggered.connect(self._restore_from_tray)
        menu.addAction(act_open)
        menu.addSeparator()
        act_quit = QAction(f"Quit {APP_NAME}", menu)
        act_quit.triggered.connect(self.quit_application)
        menu.addAction(act_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self._tray_menu = menu
        self._tray_icon = tray

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        bring_window_to_front(self)
        if hasattr(self, "preview_original"):
            self.preview_original.restore_preview_frame()
        if hasattr(self, "preview_design"):
            self.preview_design.restore_preview_frame()

    def quit_application(self) -> None:
        """Explicitly stop all background work and terminate Dub by OP."""
        self._quitting = True
        self.shutdown_for_quit()
        self.close()
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.quit()

    def shutdown_for_quit(self) -> None:
        """Idempotent full teardown executed only when actually quitting (not when hiding to tray)."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        if hasattr(self, "_batch_cancel_event"):
            self._batch_cancel_event.set()
        self._auto_save_project()
        if hasattr(self, "preview_original"):
            self.preview_original.stop_playback()
        if hasattr(self, "preview_design"):
            self.preview_design.stop_playback()
        if hasattr(self, "timeline"):
            self.timeline.stop_live_mix()
        if hasattr(self, "_audio_player"):
            self._audio_player.stop()
        if hasattr(self, "model_downloads") and self.model_downloads is not None:
            self.model_downloads.cancel_all()
        if self.local_server is not None:
            self.local_server.stop()
        if hasattr(self, "gateway_manager") and self.gateway_manager is not None:
            self.gateway_manager.stop_all()
        if hasattr(self, "project_store") and self.project_store is not None:
            self.project_store.close()
        GLOBAL_MEMORY_REGISTRY.unload_all()
        if self._tray_icon is not None:
            try:
                self._tray_icon.hide()
            except Exception:
                pass

    def switchTo(self, interface: QWidget) -> None:
        if self.stackedWidget.currentWidget() is interface:
            return
        self.stackedWidget.setCurrentWidget(interface, popOut=False)

    def _on_studio_preview_resized(self, new_height: int) -> None:
        self._studio_top_area.setFixedHeight(max(510, min(1100, int(new_height))))

    def _reset_studio_preview_height(self) -> None:
        vp_h = self._studio_scroll.viewport().height() if hasattr(self, "_studio_scroll") else 880
        default_h = max(510, min(600, int(vp_h * 0.58)))
        self._studio_top_area.setFixedHeight(default_h)

    def _toggle_theme(self) -> None:
        if self._theme_toast is not None:
            try:
                self._theme_toast.hide()
                self._theme_toast.close()
                self._theme_toast.deleteLater()
            except RuntimeError:
                pass
            self._theme_toast = None

        toggleTheme()
        self._refresh_readiness_badges()
        if hasattr(self, "batch_jobs") and self.batch_jobs:
            self._refresh_batch_table()
        if hasattr(self, "_workspace_resize_handle"):
            self._workspace_resize_handle.update()
        if hasattr(self, "timeline"):
            self.timeline.refresh_theme()
        mode_name = "Dark" if isDarkTheme() else "Light"

        def _show_toast() -> None:
            if self._theme_toast is not None:
                try:
                    self._theme_toast.hide()
                    self._theme_toast.close()
                    self._theme_toast.deleteLater()
                except RuntimeError:
                    pass
                self._theme_toast = None
            self._theme_toast = InfoBar.success(
                "Theme Switched",
                f"Switched to {mode_name} mode.",
                duration=1800,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self.stackedWidget,
            )

        QTimer.singleShot(30, _show_toast)

    @staticmethod
    def _wrap_card(widget: QWidget) -> SimpleCardWidget:
        card = SimpleCardWidget()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(widget)
        return card

    def _build_workflow_sidebar(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self.studio_interface)
        card.setFixedWidth(282)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        brand_pm = load_brand_pixmap(38)
        if brand_pm is not None:
            lbl_logo = QLabel(card)
            lbl_logo.setPixmap(brand_pm)
            lbl_logo.setFixedSize(38, 38)
            brand_row.addWidget(lbl_logo)

        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(0)
        brand_text_col.addWidget(SubtitleLabel("Dub by OP", card))
        brand_text_col.addWidget(CaptionLabel("AI Video Dubbing Studio", card))
        brand_row.addLayout(brand_text_col, 1)
        lay.addLayout(brand_row)

        hw_badge = CaptionLabel(
            f"● {self.hardware.preferred_device.upper()} — "
            f"{self.hardware.gpu_name or f'{self.hardware.cpu_count} CPU Threads'}",
            card,
        )
        lay.addWidget(hw_badge)

        # Project actions
        proj_row = QHBoxLayout()
        proj_row.setSpacing(6)
        self.btn_import = PrimaryPushButton(FluentIcon.FOLDER_ADD, "Import", card)
        self.btn_import.setToolTip("Import a source video to dub")
        self.btn_import.installEventFilter(ToolTipFilter(self.btn_import, 300, ToolTipPosition.TOP))
        self.btn_import.clicked.connect(self._import_video)

        self.btn_new_import = PushButton(FluentIcon.ADD, "New", card)
        self.btn_new_import.setToolTip("Save current project, reset workspace, and import a new video")
        self.btn_new_import.installEventFilter(ToolTipFilter(self.btn_new_import, 300, ToolTipPosition.TOP))
        self.btn_new_import.clicked.connect(self._new_import)

        self.btn_save = ToolButton(FluentIcon.SAVE, card)
        self.btn_save.setToolTip("Save project to SQLite3")
        self.btn_save.installEventFilter(ToolTipFilter(self.btn_save, 300, ToolTipPosition.TOP))
        self.btn_save.clicked.connect(self._save_project_explicit)

        proj_row.addWidget(self.btn_import, 2)
        proj_row.addWidget(self.btn_new_import, 1)
        proj_row.addWidget(self.btn_save)
        lay.addLayout(proj_row)

        self.btn_open_proj = PushButton(FluentIcon.HISTORY, "Project History", card)
        self.btn_open_proj.setToolTip("Open or manage previously saved projects from SQLite3")
        self.btn_open_proj.installEventFilter(ToolTipFilter(self.btn_open_proj, 300, ToolTipPosition.TOP))
        self.btn_open_proj.clicked.connect(self._open_saved_project_picker)
        lay.addWidget(self.btn_open_proj)

        self.lbl_video_name = CaptionLabel("No video loaded", card)
        self.lbl_video_name.setWordWrap(True)
        lay.addWidget(self.lbl_video_name)

        # Language & Voice selector
        grid = QGridLayout()
        grid.setSpacing(6)
        self.cmb_src_lang = ComboBox(card)
        self.cmb_src_lang.addItems(["auto", "zh", "en", "ja", "ko", "yue"])
        self.cmb_src_lang.setCurrentText(self.settings.source_language)

        self.cmb_tgt_lang = ComboBox(card)
        self.cmb_tgt_lang.addItem("Khmer (km)", userData="km")
        self.cmb_tgt_lang.addItem("English (en)", userData="en")
        tgt_idx = self.cmb_tgt_lang.findData(self.settings.target_language)
        if tgt_idx >= 0:
            self.cmb_tgt_lang.setCurrentIndex(tgt_idx)
        self.cmb_tgt_lang.currentIndexChanged.connect(self._on_target_language_changed)

        self.cmb_voice_mode = ComboBox(card)
        self.cmb_voice_mode.currentIndexChanged.connect(self._on_voice_mode_changed)

        self.cmb_tts_engine = ComboBox(card)
        for spec in list_tts_engines():
            self.cmb_tts_engine.addItem(spec.display_name, userData=spec.id)
        tts_idx = self.cmb_tts_engine.findData(self._tts_engine_id)
        if tts_idx >= 0:
            self.cmb_tts_engine.setCurrentIndex(tts_idx)
        self.cmb_tts_engine.setToolTip(
            "TTS engine for Step 4 and Auto Dub. Edge TTS (WARP) needs Cloudflare One Client "
            "Connected with Mode = Local proxy."
        )
        self.cmb_tts_engine.currentIndexChanged.connect(self._on_tts_engine_changed)

        grid.addWidget(CaptionLabel("Source:", card), 0, 0)
        grid.addWidget(self.cmb_src_lang, 0, 1)
        grid.addWidget(CaptionLabel("Target:", card), 1, 0)
        grid.addWidget(self.cmb_tgt_lang, 1, 1)
        grid.addWidget(CaptionLabel("Voice:", card), 2, 0)
        grid.addWidget(self.cmb_voice_mode, 2, 1)
        grid.addWidget(CaptionLabel("TTS:", card), 3, 0)
        grid.addWidget(self.cmb_tts_engine, 3, 1)
        lay.addLayout(grid)

        self.btn_warp_bridge = PushButton(FluentIcon.GLOBE, "WARP / Chrome Bridge", card)
        self.btn_warp_bridge.setToolTip(
            "Bridge hub status, connected Chrome workers (country/IP/served/latency), "
            "Launch Chrome Bridge, Start/Stop hub, refresh VPN country."
        )
        self.btn_warp_bridge.clicked.connect(self._open_edge_bridge_dialog)
        lay.addWidget(self.btn_warp_bridge)

        # Fluent SwitchButtons for boolean pipeline settings
        sw1_row = QHBoxLayout()
        sw1_row.addWidget(BodyLabel("Separate Vocals", card), 1)
        self.chk_sep = SwitchButton(card)
        self.chk_sep.setOnText("On")
        self.chk_sep.setOffText("Off")
        self.chk_sep.setChecked(self.settings.use_vocal_separation)
        sw1_row.addWidget(self.chk_sep)
        lay.addLayout(sw1_row)

        sw2_row = QHBoxLayout()
        sw2_row.addWidget(BodyLabel("Auto-detect M/F", card), 1)
        self.chk_auto_gender = SwitchButton(card)
        self.chk_auto_gender.setOnText("On")
        self.chk_auto_gender.setOffText("Off")
        self.chk_auto_gender.setChecked(self.settings.auto_detect_gender)
        sw2_row.addWidget(self.chk_auto_gender)
        lay.addLayout(sw2_row)

        self._populate_voice_options(preserve_mode=self.settings.voice_mode)

        # Pipeline action buttons
        self.btn_step_sep = PushButton(FluentIcon.MUSIC, "1. Separate Vocals / BGM", card)
        self.btn_step_stt = PushButton(FluentIcon.MICROPHONE, "2. Transcribe + Gender", card)
        self.btn_step_tr = PushButton(FluentIcon.LANGUAGE, "3. Translate Track", card)
        self.btn_step_tts = PushButton(FluentIcon.MEDIA, "4. Generate Edge TTS", card)

        self.btn_auto_dub = PrimaryPushButton(FluentIcon.SPEED_HIGH, "Auto Dub (Steps 1 → 4)", card)
        self.btn_auto_dub.setToolTip(
            "Automatically run Vocal Separation, Transcribe, Translate, and Edge TTS — then review before Export"
        )
        self.btn_auto_dub.installEventFilter(ToolTipFilter(self.btn_auto_dub, 300, ToolTipPosition.RIGHT))

        self.btn_step_exp = PrimaryPushButton(FluentIcon.SAVE, "5. Export Dubbed MP4", card)

        self.btn_step_sep.clicked.connect(self._run_separation)
        self.btn_step_stt.clicked.connect(self._run_transcribe_and_gender)
        self.btn_step_tr.clicked.connect(self._run_translate)
        self.btn_step_tts.clicked.connect(self._run_generate_all_tts)
        self.btn_auto_dub.clicked.connect(self._run_auto_dub)
        self.btn_step_exp.clicked.connect(self._run_export_video)

        for btn in (
            self.btn_step_sep,
            self.btn_step_stt,
            self.btn_step_tr,
            self.btn_step_tts,
            self.btn_auto_dub,
            self.btn_step_exp,
        ):
            lay.addWidget(btn)
        self._apply_tts_engine_selection()

        # Live Engine Readiness Card
        readiness_card = CardWidget(card)
        r_lay = QVBoxLayout(readiness_card)
        r_lay.setContentsMargins(10, 8, 10, 8)
        r_lay.setSpacing(3)
        r_lay.addWidget(StrongBodyLabel("Engine Readiness", readiness_card))
        self.lbl_ready_sep = CaptionLabel("", readiness_card)
        self.lbl_ready_stt = CaptionLabel("", readiness_card)
        self.lbl_ready_gen = CaptionLabel("", readiness_card)
        self.lbl_ready_tr = CaptionLabel("", readiness_card)
        self.lbl_ready_tts = CaptionLabel("", readiness_card)
        r_lay.addWidget(self.lbl_ready_sep)
        r_lay.addWidget(self.lbl_ready_stt)
        r_lay.addWidget(self.lbl_ready_gen)
        r_lay.addWidget(self.lbl_ready_tr)
        r_lay.addWidget(self.lbl_ready_tts)
        lay.addWidget(readiness_card)

        lay.addStretch(1)

        # Progress bar & status
        self.lbl_status = CaptionLabel("● Ready", card)
        self.lbl_status.setWordWrap(True)
        self.progress_bar = ProgressBar(card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        lay.addWidget(self.lbl_status)
        lay.addWidget(self.progress_bar)

        # Quick settings shortcuts
        dlg_row = QHBoxLayout()
        dlg_row.setSpacing(6)
        btn_models = PushButton(FluentIcon.DOWNLOAD, "Models", card)
        btn_models.clicked.connect(lambda: self._open_model_manager())
        btn_providers = PushButton(FluentIcon.GLOBE, "Providers", card)
        btn_providers.clicked.connect(lambda: self._open_providers_dialog())
        dlg_row.addWidget(btn_models, 1)
        dlg_row.addWidget(btn_providers, 1)
        lay.addLayout(dlg_row)
        return card

    def _build_design_brand_bar(self) -> CardWidget:
        wrapper = CardWidget(self.studio_interface)
        wrapper.setFixedHeight(162)
        w_lay = QVBoxLayout(wrapper)
        w_lay.setContentsMargins(12, 8, 12, 8)
        w_lay.setSpacing(6)

        pivot = SegmentedWidget(wrapper)
        stack = QStackedWidget(wrapper)

        # Tab 1: Canvas & Background
        t_canvas = QWidget(stack)
        l_can = QHBoxLayout(t_canvas)
        l_can.setContentsMargins(4, 2, 4, 2)
        l_can.setSpacing(8)
        self.cmb_canvas = ComboBox(t_canvas)
        self.cmb_canvas.addItems(["Original", "9:16", "16:9", "1:1"])
        self.cmb_canvas.currentTextChanged.connect(self._sync_design_from_controls)

        self.cmb_bg_mode = ComboBox(t_canvas)
        self.cmb_bg_mode.addItems(["Blur", "Colour", "Gradient"])
        self.cmb_bg_mode.currentTextChanged.connect(self._sync_design_from_controls)

        self.sld_bg_blur = Slider(Qt.Orientation.Horizontal, t_canvas)
        self.sld_bg_blur.setRange(2, 60)
        self.sld_bg_blur.setValue(28)
        self.sld_bg_blur.setFixedWidth(110)
        self.sld_bg_blur.valueChanged.connect(self._sync_design_from_controls)

        btn_bg_col = PushButton(FluentIcon.PALETTE, "BG Color", t_canvas)
        btn_bg_col.clicked.connect(lambda: self._pick_color("bg_color"))
        btn_grad_top = PushButton(FluentIcon.PALETTE, "Grad Top", t_canvas)
        btn_grad_top.clicked.connect(lambda: self._pick_color("grad_top"))
        btn_grad_bot = PushButton(FluentIcon.PALETTE, "Grad Bottom", t_canvas)
        btn_grad_bot.clicked.connect(lambda: self._pick_color("grad_bot"))

        l_can.addWidget(CaptionLabel("Canvas:", t_canvas))
        l_can.addWidget(self.cmb_canvas)
        l_can.addWidget(CaptionLabel("Background:", t_canvas))
        l_can.addWidget(self.cmb_bg_mode)
        l_can.addWidget(CaptionLabel("Blur:", t_canvas))
        l_can.addWidget(self.sld_bg_blur)
        l_can.addWidget(btn_bg_col)
        l_can.addWidget(btn_grad_top)
        l_can.addWidget(btn_grad_bot)
        l_can.addStretch(1)
        stack.addWidget(t_canvas)

        # Tab 2: Transform & Blur Box
        t_tf = QWidget(stack)
        l_tf = QHBoxLayout(t_tf)
        l_tf.setContentsMargins(4, 2, 4, 2)
        l_tf.setSpacing(8)
        self.cmb_rotate = ComboBox(t_tf)
        self.cmb_rotate.addItems(["0", "90", "180", "270"])
        self.cmb_rotate.currentTextChanged.connect(self._sync_design_from_controls)
        self.chk_flip_h = CheckBox("Flip H", t_tf)
        self.chk_flip_v = CheckBox("Flip V", t_tf)
        self.chk_flip_h.toggled.connect(self._sync_design_from_controls)
        self.chk_flip_v.toggled.connect(self._sync_design_from_controls)
        btn_reset_vid = PushButton(FluentIcon.SYNC, "Reset Rect", t_tf)
        btn_reset_vid.clicked.connect(self._reset_video_rect)

        self.chk_blur_box = CheckBox("Blur Box (Hide Subs)", t_tf)
        self.chk_blur_box.toggled.connect(self._sync_design_from_controls)
        self.sld_bb_blur = Slider(Qt.Orientation.Horizontal, t_tf)
        self.sld_bb_blur.setRange(4, 60)
        self.sld_bb_blur.setValue(24)
        self.sld_bb_blur.setFixedWidth(110)
        self.sld_bb_blur.valueChanged.connect(self._sync_design_from_controls)

        l_tf.addWidget(CaptionLabel("Rotate:", t_tf))
        l_tf.addWidget(self.cmb_rotate)
        l_tf.addWidget(self.chk_flip_h)
        l_tf.addWidget(self.chk_flip_v)
        l_tf.addWidget(btn_reset_vid)
        l_tf.addSpacing(12)
        l_tf.addWidget(self.chk_blur_box)
        l_tf.addWidget(CaptionLabel("Blur:", t_tf))
        l_tf.addWidget(self.sld_bb_blur)
        l_tf.addStretch(1)
        stack.addWidget(t_tf)

        # Tab 3: Brand & Sponsor Overlays
        t_brand = QWidget(stack)
        g_br = QGridLayout(t_brand)
        g_br.setContentsMargins(4, 2, 4, 2)
        g_br.setSpacing(6)

        self.chk_text = CheckBox("Text:", t_brand)
        self.chk_text.toggled.connect(self._sync_design_from_controls)
        self.ed_brand_text = LineEdit(t_brand)
        self.ed_brand_text.setPlaceholderText("Khmer / English watermark text...")
        self.ed_brand_text.textChanged.connect(self._sync_design_from_controls)
        self.spn_text_size = SpinBox(t_brand)
        self.spn_text_size.setRange(14, 140)
        self.spn_text_size.setValue(40)
        self.spn_text_size.valueChanged.connect(self._sync_design_from_controls)
        btn_txt_col = PushButton(FluentIcon.PALETTE, "Color", t_brand)
        btn_txt_col.clicked.connect(lambda: self._pick_color("text_color"))
        self.sld_txt_blur = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_txt_blur.setRange(0, 20)
        self.sld_txt_blur.setFixedWidth(80)
        self.sld_txt_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_txt_op = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_txt_op.setRange(10, 100)
        self.sld_txt_op.setValue(100)
        self.sld_txt_op.setFixedWidth(80)
        self.sld_txt_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_text, 0, 0)
        g_br.addWidget(self.ed_brand_text, 0, 1)
        g_br.addWidget(self.spn_text_size, 0, 2)
        g_br.addWidget(btn_txt_col, 0, 3)
        g_br.addWidget(CaptionLabel("Blur:", t_brand), 0, 4)
        g_br.addWidget(self.sld_txt_blur, 0, 5)
        g_br.addWidget(CaptionLabel("Opacity:", t_brand), 0, 6)
        g_br.addWidget(self.sld_txt_op, 0, 7)

        self.chk_logo = CheckBox("Logo:", t_brand)
        self.chk_logo.toggled.connect(self._sync_design_from_controls)
        btn_logo = PushButton(FluentIcon.FOLDER, "Upload Logo (PNG/JPG/WebP)", t_brand)
        btn_logo.clicked.connect(self._upload_logo)
        self.sld_logo_blur = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_logo_blur.setRange(0, 20)
        self.sld_logo_blur.setFixedWidth(80)
        self.sld_logo_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_logo_op = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_logo_op.setRange(10, 100)
        self.sld_logo_op.setValue(100)
        self.sld_logo_op.setFixedWidth(80)
        self.sld_logo_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_logo, 1, 0)
        g_br.addWidget(btn_logo, 1, 1, 1, 3)
        g_br.addWidget(CaptionLabel("Blur:", t_brand), 1, 4)
        g_br.addWidget(self.sld_logo_blur, 1, 5)
        g_br.addWidget(CaptionLabel("Opacity:", t_brand), 1, 6)
        g_br.addWidget(self.sld_logo_op, 1, 7)

        self.chk_sponsor = CheckBox("Sponsor PiP:", t_brand)
        self.chk_sponsor.toggled.connect(self._sync_design_from_controls)
        btn_sponsor = PushButton(FluentIcon.VIDEO, "Upload Sponsor Video", t_brand)
        btn_sponsor.clicked.connect(self._upload_sponsor_video)
        self.chk_sp_loop = CheckBox("Loop", t_brand)
        self.chk_sp_loop.setChecked(True)
        self.chk_sp_loop.toggled.connect(self._sync_design_from_controls)
        self.sld_sp_blur = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_sp_blur.setRange(0, 20)
        self.sld_sp_blur.setFixedWidth(80)
        self.sld_sp_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_sp_op = Slider(Qt.Orientation.Horizontal, t_brand)
        self.sld_sp_op.setRange(10, 100)
        self.sld_sp_op.setValue(100)
        self.sld_sp_op.setFixedWidth(80)
        self.sld_sp_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_sponsor, 2, 0)
        g_br.addWidget(btn_sponsor, 2, 1, 1, 2)
        g_br.addWidget(self.chk_sp_loop, 2, 3)
        g_br.addWidget(CaptionLabel("Blur:", t_brand), 2, 4)
        g_br.addWidget(self.sld_sp_blur, 2, 5)
        g_br.addWidget(CaptionLabel("Opacity:", t_brand), 2, 6)
        g_br.addWidget(self.sld_sp_op, 2, 7)
        stack.addWidget(t_brand)

        # Tab 4: Khmer Animated Captions (9 ASS Presets)
        t_cap = QWidget(stack)
        l_cap = QHBoxLayout(t_cap)
        l_cap.setContentsMargins(4, 2, 4, 2)
        l_cap.setSpacing(8)
        self.chk_captions = CheckBox("Enable Captions", t_cap)
        self.chk_captions.setChecked(True)
        self.chk_captions.toggled.connect(self._sync_design_from_controls)

        self.cmb_cap_style = ComboBox(t_cap)
        self.cmb_cap_style.addItems(list(CAPTION_STYLES))
        self.cmb_cap_style.setCurrentText("Bold Pop")
        self.cmb_cap_style.currentTextChanged.connect(self._sync_design_from_controls)

        self.cmb_cap_font = ComboBox(t_cap)
        self.cmb_cap_font.addItems(get_available_caption_fonts())
        self.cmb_cap_font.setCurrentText("Noto Sans Khmer")
        self.cmb_cap_font.currentTextChanged.connect(self._sync_design_from_controls)

        self.spn_cap_size = SpinBox(t_cap)
        self.spn_cap_size.setRange(20, 140)
        self.spn_cap_size.setValue(52)
        self.spn_cap_size.valueChanged.connect(self._sync_design_from_controls)

        self.spn_words_cue = SpinBox(t_cap)
        self.spn_words_cue.setRange(1, 10)
        self.spn_words_cue.setValue(4)
        self.spn_words_cue.valueChanged.connect(self._sync_design_from_controls)

        btn_cap_prim = PushButton(FluentIcon.PALETTE, "Primary", t_cap)
        btn_cap_prim.clicked.connect(lambda: self._pick_color("cap_primary"))
        btn_cap_hi = PushButton(FluentIcon.PALETTE, "Highlight", t_cap)
        btn_cap_hi.clicked.connect(lambda: self._pick_color("cap_highlight"))

        l_cap.addWidget(self.chk_captions)
        l_cap.addWidget(CaptionLabel("Style:", t_cap))
        l_cap.addWidget(self.cmb_cap_style)
        l_cap.addWidget(CaptionLabel("Font:", t_cap))
        l_cap.addWidget(self.cmb_cap_font)
        l_cap.addWidget(CaptionLabel("Size:", t_cap))
        l_cap.addWidget(self.spn_cap_size)
        l_cap.addWidget(CaptionLabel("Words:", t_cap))
        l_cap.addWidget(self.spn_words_cue)
        l_cap.addWidget(btn_cap_prim)
        l_cap.addWidget(btn_cap_hi)
        l_cap.addStretch(1)
        stack.addWidget(t_cap)

        # Tab 5: Saved Design/Brand/Voice Presets
        t_pre = QWidget(stack)
        l_pre = QHBoxLayout(t_pre)
        l_pre.setContentsMargins(4, 2, 4, 2)
        l_pre.setSpacing(8)
        self.cmb_presets = ComboBox(t_pre)
        btn_apply_pre = PrimaryPushButton(FluentIcon.CHECKBOX, "Load Preset", t_pre)
        btn_apply_pre.clicked.connect(self._load_selected_preset)
        btn_save_pre = PushButton(FluentIcon.SAVE, "Save Current as Preset", t_pre)
        btn_save_pre.clicked.connect(self._save_current_preset)
        btn_del_pre = PushButton(FluentIcon.DELETE, "Delete Preset", t_pre)
        btn_del_pre.clicked.connect(self._delete_selected_preset)
        l_pre.addWidget(CaptionLabel("Saved Preset:", t_pre))
        l_pre.addWidget(self.cmb_presets, 1)
        l_pre.addWidget(btn_apply_pre)
        l_pre.addWidget(btn_save_pre)
        l_pre.addWidget(btn_del_pre)
        stack.addWidget(t_pre)

        design_pages = {
            "canvas": 0,
            "transform": 1,
            "brand": 2,
            "captions": 3,
            "presets": 4,
        }
        for key, title, icon in (
            ("canvas", "Canvas && BG", FluentIcon.BRUSH),
            ("transform", "Transform && Blur", FluentIcon.ALIGNMENT),
            ("brand", "Brand && Sponsor", FluentIcon.TAG),
            ("captions", "Khmer Captions", FluentIcon.FONT),
            ("presets", "Presets", FluentIcon.SAVE),
        ):
            pivot.addItem(routeKey=key, text=title, icon=icon)

        pivot.currentItemChanged.connect(lambda k: stack.setCurrentIndex(design_pages.get(k, 0)))
        pivot.setCurrentItem("canvas")
        stack.setCurrentIndex(0)
        self._design_pivot = pivot
        self._design_stack = stack

        w_lay.addWidget(pivot)
        w_lay.addWidget(stack, 1)
        return wrapper

    def _build_batch_queue_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 16, 20, 20)
        lay.setSpacing(12)

        lay.addWidget(TitleLabel("Batch Video Queue", w))
        lbl_sub = CaptionLabel(
            "Queue multiple videos for automated separation, transcription, translation, Edge TTS, and 48 kHz MP4 export.",
            w,
        )
        lbl_sub.setWordWrap(True)
        lay.addWidget(lbl_sub)

        bar_card = SimpleCardWidget(w)
        bar_col = QVBoxLayout(bar_card)
        bar_col.setContentsMargins(14, 12, 14, 12)
        bar_col.setSpacing(10)

        # Row 1: Primary queue actions (always fits without clipping)
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.btn_add_batch = PushButton(FluentIcon.ADD, "Add Videos", bar_card)
        self.btn_add_batch.clicked.connect(self._add_batch_videos)

        self.btn_clear_batch = PushButton(FluentIcon.DELETE, "Clear Queue", bar_card)
        self.btn_clear_batch.clicked.connect(self._clear_batch_queue)

        self.btn_stop_batch = PushButton(FluentIcon.CLOSE, "Stop", bar_card)
        self.btn_stop_batch.setEnabled(False)
        self.btn_stop_batch.clicked.connect(self._stop_batch_queue)

        self.btn_run_batch = PrimaryPushButton(FluentIcon.PLAY, "Run Batch Queue", bar_card)
        self.btn_run_batch.clicked.connect(self._run_batch_queue)

        row1.addWidget(self.btn_add_batch)
        row1.addWidget(self.btn_clear_batch)
        row1.addStretch(1)
        row1.addWidget(self.btn_stop_batch)
        row1.addWidget(self.btn_run_batch)
        bar_col.addLayout(row1)

        # Row 2: Preset & Output folder controls
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.cmb_batch_preset = ComboBox(bar_card)
        self.cmb_batch_preset.setMinimumWidth(165)

        self.btn_apply_batch_preset = PushButton(FluentIcon.SYNC, "Apply", bar_card)
        self.btn_apply_batch_preset.setToolTip("Apply selected preset to all queued/pending videos")
        self.btn_apply_batch_preset.clicked.connect(self._apply_preset_to_queued_batch)

        self.btn_batch_out_dir = PushButton(FluentIcon.FOLDER, "Output Folder", bar_card)
        self.btn_batch_out_dir.clicked.connect(self._choose_batch_output_dir)
        self.lbl_batch_out_dir = CaptionLabel("Output: Same folder as source (<name>_dubbed.mp4)", bar_card)
        self.lbl_batch_out_dir.setToolTip("Output: Same folder as each source video (<name>_dubbed.mp4)")
        self.lbl_batch_out_dir.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_open_batch_out = PushButton(FluentIcon.FOLDER, "Open Output", bar_card)
        self.btn_open_batch_out.clicked.connect(self._open_batch_output_folder)

        row2.addWidget(BodyLabel("Preset:", bar_card))
        row2.addWidget(self.cmb_batch_preset)
        row2.addWidget(self.btn_apply_batch_preset)
        row2.addSpacing(8)
        row2.addWidget(self.btn_batch_out_dir)
        row2.addWidget(self.lbl_batch_out_dir, 1)
        row2.addWidget(self.btn_open_batch_out)
        bar_col.addLayout(row2)
        lay.addWidget(bar_card)

        # Live Batch Progress Bar right inside Batch Queue tab
        prog_card = SimpleCardWidget(w)
        p_lay = QVBoxLayout(prog_card)
        p_lay.setContentsMargins(14, 10, 14, 10)
        p_lay.setSpacing(6)
        self.lbl_batch_status = CaptionLabel("Ready — add videos and click 'Run Batch Queue'.", prog_card)
        self.batch_progress_bar = ProgressBar(prog_card)
        self.batch_progress_bar.setRange(0, 100)
        self.batch_progress_bar.setValue(0)
        p_lay.addWidget(self.lbl_batch_status)
        p_lay.addWidget(self.batch_progress_bar)
        lay.addWidget(prog_card)

        self.tbl_batch = TableWidget(w)
        self.tbl_batch.setColumnCount(5)
        self.tbl_batch.setRowCount(0)
        self.tbl_batch.setBorderVisible(True)
        self.tbl_batch.setBorderRadius(8)
        self.tbl_batch.scrollDelagate.verticalSmoothScroll.setSmoothMode(SmoothMode.NO_SMOOTH)
        self.tbl_batch.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_batch.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_batch.setHorizontalHeaderLabels(["Video File", "Preset", "Status", "Progress / Detail", "Action"])
        self.tbl_batch.verticalHeader().setVisible(False)
        hdr = self.tbl_batch.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.tbl_batch.setColumnWidth(1, 170)
        self.tbl_batch.setColumnWidth(2, 92)
        self.tbl_batch.setColumnWidth(4, 78)
        lay.addWidget(self.tbl_batch, 1)
        return w

    def _build_log_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)
        lay.setContentsMargins(20, 16, 20, 20)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        hdr.addWidget(TitleLabel("Studio Live Log", w))
        hdr.addStretch(1)
        btn_clr = PushButton(FluentIcon.DELETE, "Clear Log", w)
        hdr.addWidget(btn_clr)
        lay.addLayout(hdr)

        self.txt_log = PlainTextEdit(w)
        self.txt_log.setReadOnly(True)
        btn_clr.clicked.connect(self.txt_log.clear)
        lay.addWidget(self.txt_log, 1)
        return w

    # ------------------------------------------------------------------ TTS Engine Selection
    def _build_tts_engine(self, engine_id: str) -> EdgeTTSEngine:
        return create_tts_engine(
            engine_id,
            cache_dir=self.paths.cache_tts,
            settings=self.settings,
            project_store=self.project_store,
        )

    def _apply_tts_engine_selection(self) -> None:
        spec = get_tts_engine_spec(self._tts_engine_id)
        if hasattr(self, "btn_step_tts"):
            self.btn_step_tts.setText(f"4. Generate {spec.display_name}")
            self.btn_step_tts.setToolTip(
                f"Generate dubbing audio with {spec.display_name} — {spec.description}"
            )
        if hasattr(self, "btn_auto_dub"):
            self.btn_auto_dub.setToolTip(
                "Automatically run Vocal Separation, Transcribe, Translate, and "
                f"{spec.display_name} — then review before Export"
            )

    def _on_tts_engine_changed(self) -> None:
        engine_id = normalize_tts_engine_id(str(self.cmb_tts_engine.currentData() or ""))
        if engine_id == self._tts_engine_id:
            return
        previous_id = self._tts_engine_id
        try:
            engine = self._build_tts_engine(engine_id)
        except Exception as exc:
            logger.exception("Failed to initialize TTS engine %s", engine_id)
            self.cmb_tts_engine.blockSignals(True)
            idx = self.cmb_tts_engine.findData(previous_id)
            if idx >= 0:
                self.cmb_tts_engine.setCurrentIndex(idx)
            self.cmb_tts_engine.blockSignals(False)
            self._show_friendly_error("TTS Engine Error", f"Could not initialize TTS engine '{engine_id}'.", str(exc))
            return
        self._tts_engine_id = engine_id
        self.tts_engine = engine
        self.settings.active_tts_engine = engine_id
        self.settings.save(self.paths.settings_file)
        self._apply_tts_engine_selection()
        self._refresh_readiness_badges()
        self._log(f"TTS engine selected: {get_tts_engine_spec(engine_id).display_name}")

    def _open_edge_bridge_dialog(self) -> None:
        dialog = EdgeBridgeDialog(self)
        try:
            engine = self.tts_engine
            client = getattr(engine, "warp_client", None)
            if client is not None and getattr(client, "pool_mode", False):
                dialog.txt_pool.setPlainText(
                    "Configured egresses:\n"
                    + "\n".join(
                        f"- {entry.label} ({entry.kind})"
                        + (
                            " [reachable]"
                            if edge_bridge_entry_reachable(entry)
                            else " [unreachable]"
                        )
                        for entry in client.entries
                    )
                )
        except Exception:
            pass
        dialog.exec()

    def _is_tts_engine_ready(self) -> tuple[bool, str]:
        spec = get_tts_engine_spec(self._tts_engine_id)
        if self._tts_engine_id == "edge_warp":
            config = getattr(self.tts_engine, "warp_config", None)
            client = getattr(self.tts_engine, "warp_client", None)
            if client is not None and hasattr(client, "refresh_auto_egress"):
                try:
                    client.refresh_auto_egress()
                except Exception:
                    pass
            if client is not None and getattr(client, "pool_mode", False):
                try:
                    reachable = client.reachable_egress_count()
                except Exception:
                    reachable = 0
                has_bridge = bool(getattr(client, "has_bridge", False))
                if reachable <= 0:
                    hint = (
                        "Start WARP / Chrome Bridge or open Cloudflare One Client (Local proxy)"
                        if has_bridge
                        else "Open Cloudflare One Client (Connected, Local proxy)"
                    )
                    return False, hint
                bridge_state = ""
                if has_bridge:
                    bstat = edge_bridge.bridge_status()
                    bridge_state = f", bridge workers={bstat.get('worker_count', 0)}"
                return True, f"{spec.display_name} (pool: {reachable} egress{bridge_state})"
            if config is not None and not config.direct:
                if not proxy_port_open(config.proxy, timeout=0.4):
                    return False, "Open Cloudflare One Client (Connected, Local proxy)"
                return True, f"{spec.display_name} (WARP on)"
            return True, f"{spec.display_name} (Direct)"
        return True, spec.display_name

    # ------------------------------------------------------------------ Design & Preview Sync
    def _current_voice_mode(self) -> str:
        return str(self.cmb_voice_mode.currentData() or "dual")

    def _resolved_voices(self) -> tuple[str, str]:
        lang = str(self.cmb_tgt_lang.currentData() or "km")
        male_v = VoiceCatalog.for_language_and_gender(lang, "male").value
        female_v = VoiceCatalog.for_language_and_gender(lang, "female").value
        return male_v, female_v

    def _populate_voice_options(self, preserve_mode: Optional[str] = None) -> None:
        lang = str(self.cmb_tgt_lang.currentData() or "km")
        mode_to_keep = preserve_mode or self._current_voice_mode()
        self.cmb_voice_mode.blockSignals(True)
        self.cmb_voice_mode.clear()
        if lang == "en":
            self.cmb_voice_mode.addItem("Mix Both (Andrew + Ava)", userData="dual")
            self.cmb_voice_mode.addItem("Male — Andrew", userData="male_only")
            self.cmb_voice_mode.addItem("Female — Ava", userData="female_only")
        else:
            self.cmb_voice_mode.addItem("Mix Both (Piseth + Sreymom)", userData="dual")
            self.cmb_voice_mode.addItem("Male — Piseth", userData="male_only")
            self.cmb_voice_mode.addItem("Female — Sreymom", userData="female_only")
        idx = self.cmb_voice_mode.findData(mode_to_keep)
        self.cmb_voice_mode.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_voice_mode.blockSignals(False)
        self._apply_voice_mode_ui()

    def _apply_voice_mode_ui(self) -> None:
        mode = self._current_voice_mode()
        self.chk_auto_gender.setEnabled(mode == "dual")

    def _apply_voice_mode_to_segments(self, segments) -> None:
        mode = self._current_voice_mode()
        male_v, female_v = self._resolved_voices()
        for seg in segments:
            if mode == "male_only":
                seg.gender = "male"
                seg.voice_id = male_v
                seg.gender_source = "forced"
                seg.gender_confidence = 1.0
            elif mode == "female_only":
                seg.gender = "female"
                seg.voice_id = female_v
                seg.gender_source = "forced"
                seg.gender_confidence = 1.0
            else:
                seg.voice_id = female_v if seg.gender == "female" else male_v

    def _on_voice_mode_changed(self) -> None:
        mode = self._current_voice_mode()
        male_v, female_v = self._resolved_voices()
        self.project.voice_mode = mode
        self.project.male_voice = male_v
        self.project.female_voice = female_v
        self.settings.voice_mode = mode
        self.settings.male_voice = male_v
        self.settings.female_voice = female_v
        self.settings.save(self.paths.settings_file)
        self._apply_voice_mode_ui()
        if hasattr(self, "dubbing_table"):
            self.dubbing_table.set_voices(male_v, female_v)
            if self.project.segments:
                self._apply_voice_mode_to_segments(self.project.segments)
                self.dubbing_table.set_segments(self.project.segments)
                self._auto_save_project()

    def _on_target_language_changed(self) -> None:
        lang = str(self.cmb_tgt_lang.currentData() or "km")
        self.project.target_language = lang
        self.settings.target_language = lang
        self._populate_voice_options()
        self._on_voice_mode_changed()

    def _sync_design_from_controls(self) -> None:
        if getattr(self, "_syncing_design_controls", False):
            return
        d = self.project.design
        d.canvas_preset = self.cmb_canvas.currentText()
        d.background.mode = self.cmb_bg_mode.currentText()
        d.background.blur_sigma = float(self.sld_bg_blur.value())
        d.transform.rotate_deg = int(self.cmb_rotate.currentText())
        d.transform.flip_h = self.chk_flip_h.isChecked()
        d.transform.flip_v = self.chk_flip_v.isChecked()
        d.blur_box.enabled = self.chk_blur_box.isChecked()
        d.blur_box.blur_strength = float(self.sld_bb_blur.value())
        d.text_overlay.enabled = self.chk_text.isChecked()
        d.text_overlay.text = self.ed_brand_text.text()
        d.text_overlay.font_size = int(self.spn_text_size.value())
        d.text_overlay.blur = float(self.sld_txt_blur.value())
        d.text_overlay.opacity = self.sld_txt_op.value() / 100.0
        d.logo_overlay.enabled = self.chk_logo.isChecked()
        d.logo_overlay.blur = float(self.sld_logo_blur.value())
        d.logo_overlay.opacity = self.sld_logo_op.value() / 100.0
        d.sponsor_video.enabled = self.chk_sponsor.isChecked()
        d.sponsor_video.loop = self.chk_sp_loop.isChecked()
        d.sponsor_video.blur = float(self.sld_sp_blur.value())
        d.sponsor_video.opacity = self.sld_sp_op.value() / 100.0
        d.captions.enabled = self.chk_captions.isChecked()
        d.captions.style = self.cmb_cap_style.currentText()
        d.captions.font_family = self.cmb_cap_font.currentText()
        d.captions.font_size = int(self.spn_cap_size.value())
        d.captions.words_per_cue = int(self.spn_words_cue.value())

        self.preview_original.apply_design(d)

    def _apply_design_to_controls(self, d: DesignConfig) -> None:
        """Sync UI Design & Brand controls to match a loaded project or preset without triggering overwrite."""
        self._syncing_design_controls = True
        try:
            for cmb, val in (
                (self.cmb_canvas, d.canvas_preset),
                (self.cmb_bg_mode, d.background.mode),
                (self.cmb_rotate, str(int(d.transform.rotate_deg))),
                (self.cmb_cap_style, d.captions.style),
                (self.cmb_cap_font, d.captions.font_family),
            ):
                idx = cmb.findText(val)
                if idx >= 0:
                    cmb.setCurrentIndex(idx)
            self.sld_bg_blur.setValue(int(round(d.background.blur_sigma)))
            self.chk_flip_h.setChecked(bool(d.transform.flip_h))
            self.chk_flip_v.setChecked(bool(d.transform.flip_v))
            self.chk_blur_box.setChecked(bool(d.blur_box.enabled))
            self.sld_bb_blur.setValue(int(round(d.blur_box.blur_strength)))
            self.chk_text.setChecked(bool(d.text_overlay.enabled))
            self.ed_brand_text.setText(d.text_overlay.text or "")
            self.spn_text_size.setValue(int(d.text_overlay.font_size))
            self.sld_txt_blur.setValue(int(round(d.text_overlay.blur)))
            self.sld_txt_op.setValue(int(round(d.text_overlay.opacity * 100)))
            self.chk_logo.setChecked(bool(d.logo_overlay.enabled))
            self.sld_logo_blur.setValue(int(round(d.logo_overlay.blur)))
            self.sld_logo_op.setValue(int(round(d.logo_overlay.opacity * 100)))
            self.chk_sponsor.setChecked(bool(d.sponsor_video.enabled))
            self.chk_sp_loop.setChecked(bool(d.sponsor_video.loop))
            self.sld_sp_blur.setValue(int(round(d.sponsor_video.blur)))
            self.sld_sp_op.setValue(int(round(d.sponsor_video.opacity * 100)))
            self.chk_captions.setChecked(bool(d.captions.enabled))
            self.spn_cap_size.setValue(int(d.captions.font_size))
            self.spn_words_cue.setValue(int(d.captions.words_per_cue))
        finally:
            self._syncing_design_controls = False

    def _on_canvas_layer_rect_changed(self, layer_id: str, nrect: NormalizedRect) -> None:
        d = self.project.design
        if layer_id == "video":
            d.transform.rect = nrect
            self.preview_original._refresh_background_and_video()
        elif layer_id == "blur_box":
            d.blur_box.rect = nrect
        elif layer_id == "logo":
            d.logo_overlay.rect = nrect
        elif layer_id == "sponsor":
            d.sponsor_video.rect = nrect
        elif layer_id == "text":
            d.text_overlay.rect = nrect
        elif layer_id == "captions":
            d.captions.rect = nrect

    def _reset_video_rect(self) -> None:
        self.project.design.transform.rect = NormalizedRect(0.0, 0.0, 1.0, 1.0)
        self.preview_original.apply_design(self.project.design)

    def _pick_color(self, target: str) -> None:
        col = QColorDialog.getColor(QColor("#FFFFFF"), self, "Choose Color")
        if not col.isValid():
            return
        hex_c = col.name()
        d = self.project.design
        if target == "bg_color":
            d.background.color_hex = hex_c
        elif target == "grad_top":
            d.background.gradient_top_hex = hex_c
        elif target == "grad_bot":
            d.background.gradient_bottom_hex = hex_c
        elif target == "text_color":
            d.text_overlay.color_hex = hex_c
        elif target == "cap_primary":
            d.captions.primary_color_hex = hex_c
        elif target == "cap_highlight":
            d.captions.highlight_color_hex = hex_c
        self.preview_original.apply_design(d)

    def _upload_logo(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Logo Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        dest = self.paths.overlays / Path(path).name
        if Path(path).resolve() != dest.resolve():
            shutil.copy2(path, dest)
        self.project.design.logo_overlay.image_path = str(dest)
        self.chk_logo.setChecked(True)
        self._sync_design_from_controls()
        self._log(f"Uploaded brand logo -> {dest}")

    def _upload_sponsor_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Sponsor PiP Video", "", "Videos (*.mp4 *.mov *.webm *.mkv)")
        if not path:
            return
        dest = self.paths.overlays / Path(path).name
        if Path(path).resolve() != dest.resolve():
            shutil.copy2(path, dest)
        self.project.design.sponsor_video.video_path = str(dest)
        self.chk_sponsor.setChecked(True)
        self._sync_design_from_controls()
        self._log(f"Uploaded sponsor PiP video -> {dest}")

    def _sync_preview_time(self, ts: float) -> None:
        # Keep caption preview & timeline playhead synced to scrubbed/playing timestamp
        if hasattr(self, "timeline") and not self.timeline._live_mix_playing:
            self.timeline.set_playhead(ts, follow=True)
        for seg in self.project.segments:
            if seg.start <= ts <= seg.end:
                self.preview_original.set_sample_caption(
                    seg.translated_text or seg.source_text,
                    seg_start=seg.start,
                    seg_end=seg.end,
                )
                break

    def _sync_dubbed_preview_time(self, ts: float) -> None:
        if hasattr(self, "timeline") and not self.timeline._live_mix_playing:
            self.timeline.set_playhead(ts, follow=True)

    def _sync_timeline_segments(self) -> None:
        if hasattr(self, "timeline"):
            self.timeline.set_segments(self.project.segments)

    def _on_segments_modified(self) -> None:
        self._sync_timeline_segments()
        self._auto_save_project()

    def _on_timeline_scrubbed(self, ts: float) -> None:
        # Update caption preview and seek video previews (skip re-seeking if Live Mix is driving playback)
        for seg in self.project.segments:
            if seg.start <= ts <= seg.end:
                self.preview_original.set_sample_caption(
                    seg.translated_text or seg.source_text,
                    seg_start=seg.start,
                    seg_end=seg.end,
                )
                break
        if not self.timeline._live_mix_playing:
            self.preview_original.seek_to(ts)
            if self.project.dubbed_video and Path(self.project.dubbed_video).exists():
                self.preview_design.seek_to(ts)

    def _on_timeline_segment_selected(self, row: int) -> None:
        self.dubbing_table.select_row(row)
        self._on_segment_selected(row)

    def _on_timeline_segment_timing_changed(self, row: int) -> None:
        self.dubbing_table.refresh_row_time(row)
        self._auto_save_project()

    def _sync_default_audio_output(self) -> None:
        default_dev = QMediaDevices.defaultAudioOutput()
        if not default_dev.isNull() and self._audio_out.device().id() != default_dev.id():
            self._audio_out.setDevice(default_dev)

    def _on_original_preview_started(self) -> None:
        self.preview_design.stop_playback()
        if hasattr(self, "timeline") and self.timeline._live_mix_playing:
            self.timeline.stop_live_mix()
        self._audio_player.stop()

    def _on_dubbed_preview_started(self) -> None:
        self.preview_original.stop_playback()
        if hasattr(self, "timeline") and self.timeline._live_mix_playing:
            self.timeline.stop_live_mix()
        self._audio_player.stop()

    def _on_timeline_live_mix_state(self, playing: bool, start_ts: float) -> None:
        if playing:
            self.preview_design.stop_playback()
            self._audio_player.stop()
            self.preview_original.play_from(start_ts, muted=True)
        else:
            self.preview_original.stop_playback()

    def _on_segment_selected(self, row: int) -> None:
        if 0 <= row < len(self.project.segments):
            seg = self.project.segments[row]
            if hasattr(self, "timeline"):
                self.timeline.set_selected_segment(row)
            self.preview_original.set_sample_caption(
                seg.translated_text or seg.source_text,
                seg_start=seg.start,
                seg_end=seg.end,
            )
            self.preview_original.seek_to(seg.start)
            if self.project.dubbed_video and Path(self.project.dubbed_video).exists():
                self.preview_design.seek_to(seg.start)

    # ------------------------------------------------------------------ Project & Presets
    def _new_import(self) -> None:
        """Save current project, cleanly reset the workspace, and open the file picker for a fresh video."""
        if self._active_worker is not None and self._active_worker.isRunning():
            self._show_friendly_error("Task in Progress", "Please wait for the current task to finish before starting a new import.")
            return
        self._audio_player.stop()
        self._auto_save_project()

        # Reset into a fresh empty project while preserving the user's current Design/Brand configuration
        male_v, female_v = self._resolved_voices()
        self.project = ProjectState(
            source_language=self.cmb_src_lang.currentText(),
            target_language=str(self.cmb_tgt_lang.currentData() or "km"),
            voice_mode=self._current_voice_mode(),
            male_voice=male_v,
            female_voice=female_v,
            design=self.project.design,
        )
        self.lbl_video_name.setText("No video loaded")
        self._set_status("● Ready", "ready")
        self.progress_bar.setValue(0)
        self.preview_original.clear_video()
        self.preview_design.clear_video()
        if hasattr(self, "timeline"):
            self.timeline.clear_media()
        self.dubbing_table.set_segments([])
        self._log("Started new import session.")
        self._import_video()

    def _import_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Source Video", "", "Videos (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        if not path:
            return
        try:
            info = probe_media(path, custom_ffmpeg=self.settings.ffmpeg_custom_path)
            male_v, female_v = self._resolved_voices()
            self.project = ProjectState(
                name=Path(path).stem,
                source_video=path,
                width=info.width,
                height=info.height,
                fps=info.fps,
                duration=info.duration,
                source_language=self.cmb_src_lang.currentText(),
                target_language=str(self.cmb_tgt_lang.currentData() or "km"),
                voice_mode=self._current_voice_mode(),
                male_voice=male_v,
                female_voice=female_v,
                design=self.project.design,
            )
            ws = self.project_store.project_workspace(self.project.id)
            extracted = extract_audio_wav(
                path, str(ws / "audio" / "original.wav"), custom_ffmpeg=self.settings.ffmpeg_custom_path
            )
            self.project.extracted_audio = str(extracted)
            self.project_store.save_project(self.project)

            self.lbl_video_name.setText(f"{Path(path).name} ({info.width}×{info.height}, {info.duration:.1f}s)")
            self.preview_original.load_video(path, info.width, info.height, info.duration)
            self.preview_original.apply_design(self.project.design)
            self.preview_design.clear_video()
            if hasattr(self, "timeline"):
                self.timeline.set_media(
                    duration=info.duration,
                    bgm_path=self.project.bgm_wav or None,
                    fallback_audio_path=self.project.extracted_audio or path,
                )
            self.dubbing_table.set_segments([])
            self._log(f"Imported video: {path} ({info.width}x{info.height}, {info.fps:.2f}fps, {info.duration:.2f}s)")
        except Exception as exc:
            self._show_friendly_error(
                "Could Not Import Video",
                "Failed to read the selected media file. Please verify the file is a valid video format.",
                str(exc),
            )

    def _auto_save_project(self) -> None:
        if self.project.source_video:
            self.project_store.save_project(self.project)
            if self.settings.last_project_id != self.project.id:
                self.settings.last_project_id = self.project.id
                self.settings.save(self.paths.settings_file)

    def _save_project_explicit(self) -> None:
        self.project_store.save_project(self.project)
        self.settings.last_project_id = self.project.id
        self.settings.save(self.paths.settings_file)
        self._log(f"Project saved to SQLite3: {self.project.name} ({self.project.id})")
        InfoBar.success(
            "Project Saved",
            f"Saved '{self.project.name or self.project.id}' to SQLite3.",
            duration=2200,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _apply_loaded_project(self, loaded: ProjectState) -> None:
        self.project = loaded
        self._apply_design_to_controls(loaded.design)
        if loaded.source_video and Path(loaded.source_video).exists():
            self.lbl_video_name.setText(
                f"{Path(loaded.source_video).name} ({loaded.width}×{loaded.height}, {loaded.duration:.1f}s)"
            )
            self.preview_original.load_video(loaded.source_video, loaded.width, loaded.height, loaded.duration)
            self.preview_original.apply_design(loaded.design)
            if hasattr(self, "timeline"):
                self.timeline.set_media(
                    duration=loaded.duration,
                    bgm_path=loaded.bgm_wav or None,
                    fallback_audio_path=loaded.extracted_audio or loaded.source_video,
                )
        else:
            self.lbl_video_name.setText(loaded.name or "No video loaded")
            self.preview_original.clear_video()
            if hasattr(self, "timeline"):
                self.timeline.clear_media()

        if loaded.dubbed_video and Path(loaded.dubbed_video).exists():
            try:
                out_info = probe_media(loaded.dubbed_video, custom_ffmpeg=self.settings.ffmpeg_custom_path)
                self.preview_design.load_video(loaded.dubbed_video, out_info.width, out_info.height, out_info.duration)
            except Exception:
                self.preview_design.clear_video()
        else:
            self.preview_design.clear_video()

        self.dubbing_table.set_voices(loaded.male_voice, loaded.female_voice)
        self.dubbing_table.set_segments(loaded.segments)
        if loaded.segments:
            first = loaded.segments[0]
            self.preview_original.set_sample_caption(first.translated_text or first.source_text)

    def _restore_last_project_from_sqlite(self) -> None:
        try:
            loaded = None
            if self.settings.last_project_id:
                loaded = self.project_store.load_project(self.settings.last_project_id)
            if loaded is None:
                loaded = self.project_store.load_latest_project()
            if loaded is not None and loaded.source_video and Path(loaded.source_video).exists():
                self._apply_loaded_project(loaded)
                ready = sum(1 for s in loaded.segments if s.tts_status == "ok")
                self._log(
                    f"Restored last SQLite3 project: {loaded.name} "
                    f"({len(loaded.segments)} lines, {ready} TTS clips saved)"
                )
        except Exception as exc:
            logger.debug("Could not restore last SQLite project: %s", exc)

    def _reset_empty_workspace(self) -> None:
        self._audio_player.stop()
        male_v, female_v = self._resolved_voices()
        self.project = ProjectState(
            source_language=self.cmb_src_lang.currentText(),
            target_language=str(self.cmb_tgt_lang.currentData() or "km"),
            voice_mode=self._current_voice_mode(),
            male_voice=male_v,
            female_voice=female_v,
            design=self.project.design,
        )
        self.lbl_video_name.setText("No video loaded")
        self._set_status("● Ready", "ready")
        self.progress_bar.setValue(0)
        self.preview_original.clear_video()
        self.preview_design.clear_video()
        if hasattr(self, "timeline"):
            self.timeline.clear_media()
        self.dubbing_table.set_segments([])

    def _open_saved_project_picker(self) -> None:
        """Fluent SQLite3 Project History dialog with Open, Remove Selected, and Clear All History."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Project History (SQLite3) — Dub by OP")
        dlg.setFixedSize(760, 480)
        pal = dlg.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor("#202020") if isDarkTheme() else QColor("#F3F3F3"))
        dlg.setPalette(pal)
        dlg.setAutoFillBackground(True)
        apply_dark_titlebar(dlg)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        lay.addWidget(SubtitleLabel("Saved Projects History", dlg))
        lay.addWidget(CaptionLabel("Double-click a project to open, or remove old project history & cached workspaces.", dlg))

        tbl = TableWidget(dlg)
        tbl.setColumnCount(3)
        tbl.setRowCount(0)
        tbl.setBorderVisible(True)
        tbl.setBorderRadius(8)
        tbl.setHorizontalHeaderLabels(["Project Name", "Last Updated", "Source Video"])
        tbl.verticalHeader().setVisible(False)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        tbl.setColumnWidth(1, 160)
        lay.addWidget(tbl, 1)

        projects_ref: list[dict] = []

        def _reload_table() -> None:
            projects_ref.clear()
            projects_ref.extend(self.project_store.list_projects())
            tbl.setUpdatesEnabled(False)
            try:
                tbl.setRowCount(len(projects_ref))
                for r, p in enumerate(projects_ref):
                    tbl.setItem(r, 0, QTableWidgetItem(p["name"]))
                    tbl.setItem(r, 1, QTableWidgetItem(p["updated_at"]))
                    tbl.setItem(r, 2, QTableWidgetItem(Path(p["source_video"]).name if p["source_video"] else "—"))
            finally:
                tbl.setUpdatesEnabled(True)
            has_rows = len(projects_ref) > 0
            btn_open.setEnabled(has_rows)
            btn_remove.setEnabled(has_rows)
            btn_clear.setEnabled(has_rows)
            if has_rows:
                tbl.selectRow(0)

        def _open_selected() -> None:
            row = tbl.currentRow()
            if not (0 <= row < len(projects_ref)):
                return
            pid = projects_ref[row]["id"]
            loaded = self.project_store.load_project(pid)
            if loaded is not None:
                self._apply_loaded_project(loaded)
                self.settings.last_project_id = loaded.id
                self.settings.save(self.paths.settings_file)
                self._log(f"Loaded project from SQLite3: {loaded.name} ({len(loaded.segments)} segments)")
                dlg.accept()

        def _remove_selected() -> None:
            row = tbl.currentRow()
            if not (0 <= row < len(projects_ref)):
                return
            proj = projects_ref[row]
            pid = proj["id"]
            box = FluentMessageDialog(
                "Remove History",
                f"Delete saved project '{proj['name']}' and its temporary workspace files?",
                dlg,
                ok_text="Delete",
                cancel_text="Cancel",
            )
            if not box.exec():
                return
            if self.project.id == pid:
                self._reset_empty_workspace()
            if self.settings.last_project_id == pid:
                self.settings.last_project_id = ""
                self.settings.save(self.paths.settings_file)
            self.project_store.delete_project(pid, delete_files=True)
            self._log(f"Removed project from history: {proj['name']} ({pid})")
            _reload_table()

        def _clear_all() -> None:
            if not projects_ref:
                return
            box = FluentMessageDialog(
                "Clear All History",
                f"Remove ALL {len(projects_ref)} saved project(s) from SQLite3 history and delete their temporary workspaces?",
                dlg,
                ok_text="Clear All",
                cancel_text="Cancel",
            )
            if not box.exec():
                return
            self._reset_empty_workspace()
            self.settings.last_project_id = ""
            self.settings.save(self.paths.settings_file)
            removed = self.project_store.clear_all_projects(delete_files=True)
            self._log(f"Cleared all project history ({removed} project(s) removed).")
            _reload_table()

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_remove = PushButton(FluentIcon.DELETE, "Remove Selected", dlg)
        btn_remove.clicked.connect(_remove_selected)

        btn_clear = PushButton(FluentIcon.DELETE, "Clear All History", dlg)
        btn_clear.clicked.connect(_clear_all)

        btn_open = PrimaryPushButton(FluentIcon.FOLDER, "Open Project", dlg)
        btn_open.clicked.connect(_open_selected)

        btn_close = PushButton("Close", dlg)
        btn_close.clicked.connect(dlg.reject)

        btn_row.addWidget(btn_remove)
        btn_row.addWidget(btn_clear)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        btn_row.addWidget(btn_open)
        lay.addLayout(btn_row)

        tbl.cellDoubleClicked.connect(lambda _r, _c: _open_selected())
        _reload_table()
        dlg.exec()

    def _refresh_preset_dropdowns(self) -> None:
        names = self.project_store.list_presets()
        self.cmb_presets.clear()
        self.cmb_presets.addItems(names)
        self.cmb_batch_preset.clear()
        self.cmb_batch_preset.addItem("Current Studio Design")
        self.cmb_batch_preset.addItems(names)

    def _save_current_preset(self) -> None:
        dlg = _PresetNameDialog(self)
        if not dlg.exec():
            return
        name = dlg.nameEdit.text().strip()
        if not name:
            return
        male_v, female_v = self._resolved_voices()
        self.project_store.save_preset(
            name=name,
            design=self.project.design,
            male_voice=male_v,
            female_voice=female_v,
            target_language=str(self.cmb_tgt_lang.currentData() or "km"),
        )
        self._refresh_preset_dropdowns()
        self._log(f"Saved studio preset: {name}")
        InfoBar.success("Preset Saved", f"Saved studio preset '{name}'.", duration=2200, parent=self)

    def _load_selected_preset(self) -> None:
        name = self.cmb_presets.currentText()
        if not name:
            return
        data = self.project_store.load_preset(name)
        if not data:
            return
        self.project.design = data["design"]  # type: ignore[assignment]
        self._apply_design_to_controls(self.project.design)
        self.preview_original.apply_design(self.project.design)
        self._log(f"Loaded studio preset: {name}")
        InfoBar.success("Preset Loaded", f"Applied preset '{name}'.", duration=2000, parent=self)

    def _delete_selected_preset(self) -> None:
        name = self.cmb_presets.currentText()
        if name:
            self.project_store.delete_preset(name)
            self._refresh_preset_dropdowns()
            InfoBar.warning("Preset Deleted", f"Deleted preset '{name}'.", duration=2000, parent=self)

    def _set_status(self, text: str, state: str = "ready") -> None:
        self.lbl_status.setText(text)

    # ------------------------------------------------------------------ Background Task Runner
    def _start_worker(self, fn: Callable, on_success: Callable[[object], None]) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            InfoBar.warning("Busy", "Another studio task is currently running.", duration=2500, parent=self)
            return
        self._set_busy(True)
        self._set_status("● Processing...", "busy")
        self.progress_bar.setValue(0)
        worker = _StudioWorker(fn, self)
        worker.progress.connect(self._on_worker_progress)
        worker.succeeded.connect(lambda res: self._on_worker_done(res, on_success))
        worker.failed.connect(self._on_worker_failed)
        self._active_worker = worker
        worker.start()

    def _set_busy(self, busy: bool) -> None:
        for btn in (
            self.btn_import,
            self.btn_new_import,
            self.btn_step_sep,
            self.btn_step_stt,
            self.btn_step_tr,
            self.btn_step_tts,
            self.btn_auto_dub,
            self.btn_step_exp,
            self.btn_add_batch,
            self.btn_clear_batch,
            self.btn_apply_batch_preset,
            self.btn_batch_out_dir,
            self.cmb_batch_preset,
            self.btn_run_batch,
            getattr(self, "cmb_tts_engine", None),
        ):
            if btn is not None:
                btn.setEnabled(not busy)
        if hasattr(self, "btn_stop_batch"):
            self.btn_stop_batch.setEnabled(bool(busy and self._batch_running))

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        clamped = max(0, min(100, pct))
        self.progress_bar.setValue(clamped)
        self._set_status(f"● {msg}", "busy")
        if self._batch_running and hasattr(self, "batch_progress_bar"):
            self.batch_progress_bar.setValue(clamped)
            self.lbl_batch_status.setText(msg)
            self._update_batch_table_live()
        self._log(msg)

    def _on_worker_done(self, result: object, cb: Callable[[object], None]) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(100)
        self._set_status("✓ Completed", "done")
        cb(result)
        self._auto_save_project()

    def _on_worker_failed(self, friendly_msg: str, technical_details: str) -> None:
        was_batch = self._batch_running
        self._batch_running = False
        self._set_busy(False)
        self._set_status("▲ Action required", "warn")
        if was_batch and hasattr(self, "lbl_batch_status"):
            self.lbl_batch_status.setText(f"Batch error: {friendly_msg}")
            self._refresh_batch_table()
        # Preserve and display any partial progress (e.g. 80% completed Edge TTS clips)
        if self.project.segments:
            self.dubbing_table.set_segments(self.project.segments)
            self._auto_save_project()
        self._log(f"ERROR: {friendly_msg}")
        self._show_friendly_error("Unable to Complete Action", friendly_msg, technical_details)

    def _show_friendly_error(self, title: str, message: str, technical_details: str = "") -> None:
        body = message
        if technical_details:
            tail = technical_details.strip().splitlines()[-1] if technical_details.strip() else ""
            if tail and tail not in message:
                body = f"{message}\n\nDetails: {tail}"
        box = FluentMessageDialog(f"{APP_NAME} — {title}", body, self, ok_text="OK")
        box.exec()

    def _is_model_usable(self, model_id: str) -> tuple[bool, str]:
        """Return (usable, hint) checking download state, disk installation, and optional runtime packages."""
        if (model_id or "").startswith("gateway:"):
            gw_id = model_id.split(":", 1)[1]
            label = "9Router" if gw_id == "9router" else "Gemini Web2API"
            st = self.gateway_manager.cached_status(gw_id)
            if st is None:
                return True, f"{label} STT"
            if st.running and st.ready:
                return True, f"{label} Ready"
            if st.running and st.needs_login:
                return False, f"{label}: Sign In"
            return False, f"Start {label}"
        if hasattr(self, "model_downloads") and self.model_downloads.is_downloading(model_id):
            return False, "Downloading..."
        if not self.model_manager.is_installed(model_id):
            return False, "Install in Models"
        spec = self.model_manager.get_spec(model_id)
        if spec is not None:
            missing_pkgs = missing_optional_packages(spec)
            if missing_pkgs:
                return False, f"Needs {' + '.join(missing_pkgs)}"
        return True, "Ready"

    def _is_provider_configured(self, prov: Optional[str] = None) -> tuple[bool, str]:
        """Return (ready, hint) for the active translation provider."""
        p = (prov or self.settings.active_translation_provider or "gemini").strip().lower()
        if p == "google_translate":
            return True, "Ready"
        if p == "web_gemini":
            return True, "Copy/Paste"
        if p in ("9router", "gemini_web2api"):
            label = "9Router" if p == "9router" else "Gemini Web2API"
            st = self.gateway_manager.cached_status(p)
            if st is None:
                return True, f"{label} (Local)"
            if st.running and st.ready:
                return True, f"{label} Ready"
            if st.running and st.needs_login:
                return False, f"{label}: Sign In"
            return False, f"Start {label}"
        if p == "local_web_api":
            if self.local_server is None:
                return False, "Server offline"
            active = self.local_server.active_slot_count()
            healthy = self.local_server.healthy_slot_count()
            if active <= 0:
                return False, "Login Web Slot"
            if healthy <= 0:
                return False, "Re-Login Web Slot"
            return True, f"Ready ({healthy} slot{'s' if healthy != 1 else ''})"
        if p == "offline_qwen3":
            return self._is_model_usable("qwen3-4b-gguf")
        if len(self.key_pool.store.get_keys(p)) > 0:
            return True, "Ready"
        return False, f"Add {p.capitalize()} key"

    def _refresh_readiness_badges(self) -> None:
        if not hasattr(self, "lbl_ready_sep"):
            return
        sep_ok, sep_hint = self._is_model_usable(self.settings.active_separator_model)
        stt_ok, stt_hint = self._is_model_usable(self.settings.active_stt_model)
        gen_ok, gen_hint = self._is_model_usable(self.settings.active_gender_model)
        tr_ok, tr_hint = self._is_provider_configured()
        tts_ok, tts_hint = self._is_tts_engine_ready()

        self.lbl_ready_sep.setText("● Vocals: Ready" if sep_ok else f"○ Vocals: {sep_hint}")
        self.lbl_ready_stt.setText("● STT: Ready" if stt_ok else f"○ STT: {stt_hint}")
        if hasattr(self, "lbl_ready_gen"):
            self.lbl_ready_gen.setText("● Gender: Ready" if gen_ok else f"○ Gender: {gen_hint}")
        self.lbl_ready_tr.setText(f"● Translate: {tr_hint}" if tr_ok else f"○ Translate: {tr_hint}")
        if hasattr(self, "lbl_ready_tts"):
            self.lbl_ready_tts.setText(f"● TTS: {tts_hint}" if tts_ok else f"○ TTS: {tts_hint}")

    def _ensure_model_ready(self, model_id: str, step_num: int, feature_name: str) -> bool:
        """Proactively guide users to install a missing AI model or fix missing optional packages."""
        if (model_id or "").startswith("gateway:"):
            gw_id = model_id.split(":", 1)[1]
            st = self.gateway_manager.cached_status(gw_id)
            if st is not None and not st.running:
                label = "9Router (Port 20128)" if gw_id == "9router" else "Gemini Web2API (Port 8007)"
                box = FluentMessageDialog(
                    f"{APP_NAME} — Gateway Not Running",
                    f"{label} is selected for {feature_name} but is currently stopped.\n\n"
                    "Open Providers → Local AI Gateways to start it (or switch back to a local STT model in Models).",
                    self,
                    ok_text="Open Local Gateways",
                    cancel_text="Cancel",
                )
                if box.exec():
                    self._open_providers_dialog(initial_page=3)
                st2 = self.gateway_manager.cached_status(gw_id)
                return bool(st2 is not None and st2.running)
            return True

        spec = self.model_manager.get_spec(model_id)
        model_label = spec.name if spec else model_id

        # Case 1: Download already running in the background
        if hasattr(self, "model_downloads") and self.model_downloads.is_downloading(model_id):
            prog = self.model_downloads.latest_progress(model_id)
            pct_txt = f" ({prog.percent}%)" if prog is not None else ""
            InfoBar.warning(
                "Model Downloading",
                f"{model_label} is still downloading in the background{pct_txt}. Wait for completion before running {feature_name}.",
                duration=3500,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )
            return False

        # Case 2: Optional runtime package (e.g. torch + demucs / transformers / llama_cpp) missing
        if spec is not None:
            missing_pkgs = missing_optional_packages(spec)
            if missing_pkgs:
                req_txt = " + ".join(missing_pkgs)
                box = FluentMessageDialog(
                    f"{APP_NAME} — Optional Runtime Missing",
                    f"{model_label} requires optional package(s) ({req_txt}) which are not installed in this build.\n\n"
                    f"Open Model Manager and click 'Set Active' on the ★ Recommended ONNX model for {feature_name}.",
                    self,
                    ok_text="Open Models",
                    cancel_text="Cancel",
                )
                if box.exec():
                    self._open_model_manager(initial_step=step_num)
                    # Re-check the currently active model for that category in case user switched to ONNX
                    active_id = (
                        self.settings.active_stt_model
                        if spec.category == "stt"
                        else self.settings.active_separator_model
                        if spec.category == "separator"
                        else self.settings.active_gender_model
                        if spec.category == "gender"
                        else model_id
                    )
                    usable, _ = self._is_model_usable(active_id)
                    return usable
                return False

        # Case 3: Weights already installed and usable
        if self.model_manager.is_installed(model_id):
            return True

        # Case 4: Model not installed yet -> guide user to install in Model Manager
        size_hint = f" (~{spec.size_mb} MB)" if spec else ""
        box = FluentMessageDialog(
            f"{APP_NAME} — Model Not Installed",
            f"{model_label}{size_hint} is required for {feature_name} and is not installed yet.\n\n"
            "Click 'Install Now' to open Model Manager and download it automatically (downloads continue in the background and resume if paused).",
            self,
            ok_text="Install Now",
            cancel_text="Cancel",
        )
        if box.exec():
            self._open_model_manager(initial_step=step_num, auto_download_model_id=model_id)
            usable, _ = self._is_model_usable(model_id)
            return usable
        return False

    def _resolve_translation_params(self, prov: str) -> tuple[str, str]:
        if prov == "local_web_api":
            return self.settings.local_web_model, self.settings.local_web_base_url
        if prov in ("9router", "gemini_web2api"):
            cfg = self.settings.get_gateway_settings(prov)
            return cfg["translate_model"], cfg["endpoint"]
        if prov == "gemini":
            return self.settings.gemini_model, self.settings.custom_openai_base_url
        if prov == "openai":
            return self.settings.openai_model, "https://api.openai.com/v1"
        return self.settings.custom_openai_model, self.settings.custom_openai_base_url

    def _ensure_provider_ready(self) -> bool:
        prov = self.settings.active_translation_provider
        if prov in ("google_translate", "web_gemini"):
            return True

        if prov in ("9router", "gemini_web2api"):
            st = self.gateway_manager.cached_status(prov)
            if st is not None and not st.running:
                label = "9Router (Port 20128)" if prov == "9router" else "Gemini Web2API (Port 8007)"
                box = FluentMessageDialog(
                    f"{APP_NAME} — Gateway Not Running",
                    f"{label} is selected for translation but is not running yet.\n\n"
                    "Click 'Open Local Gateways' to start it and verify account sign-in.",
                    self,
                    ok_text="Open Local Gateways",
                    cancel_text="Cancel",
                )
                if box.exec():
                    self._open_providers_dialog(initial_page=3)
                st2 = self.gateway_manager.cached_status(prov)
                return bool(st2 is not None and st2.running)
            return True

        if prov == "local_web_api":
            if self.local_server is not None and not self.local_server.is_running:
                self.local_server.start()
            ready, hint = self._is_provider_configured("local_web_api")
            if ready:
                return True
            if self.local_server is not None and self.local_server.active_slot_count() > 0:
                msg = (
                    "Your Local Web API account session expired or is unavailable.\n\n"
                    "Open Providers → Web Accounts (15) and click 'Re-Login' on an active slot."
                )
            else:
                msg = (
                    "No account slot is logged into the Local Web API Server yet.\n\n"
                    "Open Providers → Web Accounts (15) to log into at least one slot (gemini_acc_0..gemini_acc_14)."
                )
            box = FluentMessageDialog(
                f"{APP_NAME} — Account Setup Required",
                msg,
                self,
                ok_text="Open Web Accounts",
                cancel_text="Cancel",
            )
            if box.exec():
                self._open_providers_dialog(initial_page=1)
                ok_now, _ = self._is_provider_configured()
                return ok_now
            return False

        if prov == "offline_qwen3":
            return self._ensure_model_ready("qwen3-4b-gguf", step_num=3, feature_name="Offline Translation")

        if self.key_pool.store.get_keys(prov):
            return True

        box = FluentMessageDialog(
            f"{APP_NAME} — API Key Required",
            f"No API key is set up for {prov.upper()}.\n\n"
            "Click 'Set Up Key' to add an API key in Providers (stored securely in Windows Credential Manager), "
            "or switch to Local Web Gemini / Google Translate.",
            self,
            ok_text="Set Up Key",
            cancel_text="Cancel",
        )
        if box.exec():
            self._open_providers_dialog(initial_page=0)
            ok_now, _ = self._is_provider_configured()
            return ok_now
        return False

    # ------------------------------------------------------------------ Pipeline Steps
    def _run_separation(self) -> None:
        if not self.project.extracted_audio:
            self._show_friendly_error("No Video Loaded", "Please click 'Import Video' first before separating vocals.")
            return
        model_id = self.settings.active_separator_model
        if not self._ensure_model_ready(model_id, step_num=2, feature_name="Vocal / BGM Separation"):
            return
        model_id = self.settings.active_separator_model

        ws = self.project_store.project_workspace(self.project.id)
        model_dir = self.model_manager.model_dir(model_id)

        def _work(cb):
            try:
                return self.separator.separate(
                    Path(self.project.extracted_audio),
                    ws / "stems",
                    model_id=model_id,
                    model_dir=model_dir,
                    progress_cb=cb,
                )
            finally:
                GLOBAL_MEMORY_REGISTRY.unload_slot("separator")

        def _done(res):
            self.project.vocals_wav = str(res.vocals_wav)
            self.project.bgm_wav = str(res.bgm_wav)
            self._log(f"Vocal stem ready -> {res.vocals_wav} | BGM -> {res.bgm_wav}")

        self._start_worker(_work, _done)

    def _run_transcribe_and_gender(self) -> None:
        if not self.project.extracted_audio:
            self._show_friendly_error("No Video Loaded", "Please click 'Import Video' first before transcribing.")
            return

        stt_model = self.settings.active_stt_model
        if not self._ensure_model_ready(stt_model, step_num=1, feature_name="Speech-to-Text Transcription"):
            return

        voice_mode = self._current_voice_mode()
        auto_gender = self.chk_auto_gender.isChecked()
        if voice_mode == "dual" and auto_gender:
            if not self._ensure_model_ready(
                self.settings.active_gender_model, step_num=2, feature_name="Voice Gender Detection"
            ):
                return

        stt_model = self.settings.active_stt_model
        speech_audio = self.project.active_speech_audio()
        stt_dir = self.model_manager.model_dir(stt_model)
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        src_lang = self.cmb_src_lang.currentText()
        male_v, female_v = self._resolved_voices()

        def _work(cb):
            GLOBAL_MEMORY_REGISTRY.unload_slot("separator")
            try:
                if stt_model.startswith("gateway:"):
                    gw_id = stt_model.split(":", 1)[1]
                    gw_cfg = self.settings.get_gateway_settings(gw_id)
                    segs = self.gateway_manager.transcribe_audio(
                        gw_id,
                        speech_audio,
                        language=src_lang,
                        model=gw_cfg.get("asr_model", ""),
                        progress_cb=cb,
                    )
                elif stt_model.startswith("whisper-"):
                    segs = self.stt_whisper.transcribe(
                        speech_audio, model_id=stt_model, model_dir=stt_dir, language=src_lang, progress_cb=cb
                    )
                else:
                    segs = self.stt_sensevoice.transcribe(
                        speech_audio, model_dir=stt_dir, language=src_lang, progress_cb=cb
                    )
                GLOBAL_MEMORY_REGISTRY.unload_slot("stt")
                if segs:
                    if voice_mode in ("male_only", "female_only"):
                        forced = "male" if voice_mode == "male_only" else "female"
                        v_id = male_v if forced == "male" else female_v
                        for s in segs:
                            s.gender = forced
                            s.voice_id = v_id
                            s.gender_source = "forced"
                            s.gender_confidence = 1.0
                    elif auto_gender:
                        if stt_model.startswith("gateway:") and all(s.gender_source == "gateway_llm" for s in segs):
                            for s in segs:
                                s.voice_id = female_v if s.gender == "female" else male_v
                        else:
                            # Rule §3.3: Immediately run per-line Male/Female detection after STT completes
                            self.gender_engine.detect_for_segments(
                                speech_audio,
                                segs,
                                model_id=gender_model,
                                model_dir=gender_dir,
                                male_voice=male_v,
                                female_voice=female_v,
                                progress_cb=cb,
                            )
                    else:
                        for s in segs:
                            s.voice_id = female_v if s.gender == "female" else male_v
                return segs
            finally:
                GLOBAL_MEMORY_REGISTRY.unload_slot("stt")
                GLOBAL_MEMORY_REGISTRY.unload_slot("gender")

        def _done(segs):
            self.project.segments = segs  # type: ignore[assignment]
            self.dubbing_table.set_voices(male_v, female_v)
            self.dubbing_table.set_segments(self.project.segments)

        self._start_worker(_work, _done)

    def _run_auto_detect_gender(self) -> None:
        if not self.project.segments or not self.project.active_speech_audio():
            self._show_friendly_error("No Segments Yet", "Transcribe the video first to run Male/Female detection.")
            return
        if not self._ensure_model_ready(
            self.settings.active_gender_model, step_num=2, feature_name="Voice Gender Detection"
        ):
            return
        speech_audio = self.project.active_speech_audio()
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        male_v, female_v = self._resolved_voices()

        def _work(cb):
            try:
                return self.gender_engine.detect_for_segments(
                    speech_audio,
                    self.project.segments,
                    model_id=gender_model,
                    model_dir=gender_dir,
                    male_voice=male_v,
                    female_voice=female_v,
                    progress_cb=cb,
                )
            finally:
                GLOBAL_MEMORY_REGISTRY.unload_slot("gender")

        self._start_worker(_work, lambda segs: self.dubbing_table.set_segments(segs))

    def _open_web_gemini_assist(self) -> None:
        if not self.project.segments:
            self._show_friendly_error("No Segments Yet", "Run Step 2 (Transcribe) first before translating with Web Gemini Chat.")
            return
        target = str(self.cmb_tgt_lang.currentData() or "km")
        dlg = WebGeminiAssistDialog(self.project.segments, target_lang=target, parent=self)
        if dlg.exec():
            self.dubbing_table.set_segments(self.project.segments)
            if self.project.segments:
                self.preview_original.set_sample_caption(
                    self.project.segments[0].translated_text or self.project.segments[0].source_text
                )
            self._auto_save_project()
            self._set_status("✓ Completed", "done")
            warn_txt = f" ({dlg.applied_warnings} mixed-script warning(s))" if dlg.applied_warnings else ""
            self._log(f"Applied Web Gemini Chat translation to {len(self.project.segments)} lines{warn_txt}.")

    def _run_translate(self) -> None:
        if not self.project.segments:
            self._show_friendly_error("No Segments Yet", "Run Step 2 (Transcribe) first before translating.")
            return
        if self.settings.active_translation_provider == "web_gemini":
            self._open_web_gemini_assist()
            return
        if not self._ensure_provider_ready():
            return
        prov = self.settings.active_translation_provider
        target = str(self.cmb_tgt_lang.currentData() or "km")
        model, base_url = self._resolve_translation_params(prov)
        gguf = self.model_manager.model_dir("qwen3-4b-gguf") / "Qwen3-4B-Q4_K_M.gguf"

        def _work(cb):
            try:
                return self.translator.translate_segments(
                    self.project.segments,
                    provider=prov,
                    target_lang=target,
                    model=model,
                    custom_base_url=base_url,
                    offline_gguf_path=gguf,
                    progress_cb=cb,
                )
            finally:
                if prov == "offline_qwen3":
                    GLOBAL_MEMORY_REGISTRY.unload_slot("translation")

        self._start_worker(_work, lambda segs: self.dubbing_table.set_segments(segs))

    def _run_generate_all_tts(self) -> None:
        if not self.project.segments:
            self._show_friendly_error("No Segments Yet", "Transcribe and translate your video before generating dubbing audio.")
            return
        self._apply_voice_mode_to_segments(self.project.segments)
        ws = self.project_store.project_workspace(self.project.id)
        male_v, female_v = self._resolved_voices()
        target = str(self.cmb_tgt_lang.currentData() or "km")
        tts_label = get_tts_engine_spec(self._tts_engine_id).display_name
        tts_engine = self.tts_engine

        def _work(cb):
            return tts_engine.synthesize_segments(
                self.project.segments,
                project_dub_root=ws / "dub",
                male_voice=male_v,
                female_voice=female_v,
                target_language=target,
                progress_cb=cb,
                on_checkpoint=lambda: self.project_store.save_project(self.project),
            )

        def _done(res):
            run_dir, rate = res  # type: ignore[misc]
            self.dubbing_table.set_segments(self.project.segments)
            self._log(f"{tts_label} batch complete ({rate * 100:.1f}% success) -> {run_dir}")

        self._start_worker(_work, _done)

    def _run_auto_dub(self) -> None:
        """One-click Auto Dub: Steps 1 -> 4 (Separation -> Transcribe+Gender -> Translate -> Edge TTS).
        Leaves Step 5 (Export Dubbed MP4) as a normal manual click after review/design tweaks."""
        if not self.project.extracted_audio:
            self._show_friendly_error("No Video Loaded", "Please click 'Import Video' first before running Auto Dub.")
            return

        do_sep = self.chk_sep.isChecked()
        sep_model = self.settings.active_separator_model
        stt_model = self.settings.active_stt_model
        voice_mode = self._current_voice_mode()
        auto_gender = self.chk_auto_gender.isChecked()

        if do_sep and not self._ensure_model_ready(sep_model, step_num=2, feature_name="Vocal / BGM Separation"):
            return
        if not self._ensure_model_ready(stt_model, step_num=1, feature_name="Speech-to-Text Transcription"):
            return
        if voice_mode == "dual" and auto_gender:
            if not self._ensure_model_ready(
                self.settings.active_gender_model, step_num=2, feature_name="Voice Gender Detection"
            ):
                return
        if self.settings.active_translation_provider == "web_gemini":
            self._show_friendly_error(
                "Web Gemini Chat Mode",
                "Web Gemini Chat uses copy/paste in your browser, so run Step 2 (Transcribe), click 'Web Gemini Chat' to translate, then click Step 4 (Generate Edge TTS).",
            )
            return
        if not self._ensure_provider_ready():
            return

        sep_model = self.settings.active_separator_model
        stt_model = self.settings.active_stt_model
        ws = self.project_store.project_workspace(self.project.id)
        sep_dir = self.model_manager.model_dir(sep_model)
        stt_dir = self.model_manager.model_dir(stt_model)
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        src_lang = self.cmb_src_lang.currentText()
        target_lang = str(self.cmb_tgt_lang.currentData() or "km")
        male_v, female_v = self._resolved_voices()
        prov = self.settings.active_translation_provider
        tr_model, tr_base_url = self._resolve_translation_params(prov)
        gguf = self.model_manager.model_dir("qwen3-4b-gguf") / "Qwen3-4B-Q4_K_M.gguf"
        tts_label = get_tts_engine_spec(self._tts_engine_id).display_name
        tts_engine = self.tts_engine

        def _work(cb):
            vocals_path = self.project.vocals_wav
            bgm_path = self.project.bgm_wav

            # If we already have translated segments (e.g. resuming after partial TTS), skip straight to finishing TTS!
            already_translated = (
                bool(self.project.segments)
                and all((s.translated_text or "").strip() for s in self.project.segments)
            )
            if already_translated:
                segs = self.project.segments
                self._apply_voice_mode_to_segments(segs)
                cb(50, f"Auto Dub Resume: keeping {len(segs)} translated lines, finishing {tts_label}...")
                run_dir, rate = tts_engine.synthesize_segments(
                    segs,
                    project_dub_root=ws / "dub",
                    male_voice=male_v,
                    female_voice=female_v,
                    target_language=target_lang,
                    progress_cb=lambda p, m: cb(p, f"[4/4] {m}"),
                    on_checkpoint=lambda: self.project_store.save_project(self.project),
                )
                return {
                    "vocals_wav": vocals_path,
                    "bgm_wav": bgm_path,
                    "segments": segs,
                    "run_dir": run_dir,
                    "rate": rate,
                }

            # Step 1: Vocal Separation (0% -> 22%)
            try:
                if do_sep and not (vocals_path and Path(vocals_path).exists()):
                    cb(2, "Auto Dub [1/4]: Separating Vocals & BGM...")
                    sep_res = self.separator.separate(
                        Path(self.project.extracted_audio),
                        ws / "stems",
                        model_id=sep_model,
                        model_dir=sep_dir,
                        progress_cb=lambda p, m: cb(2 + int(p * 0.20), f"[1/4] {m}"),
                    )
                    vocals_path = str(sep_res.vocals_wav)
                    bgm_path = str(sep_res.bgm_wav)
                    self.project.vocals_wav = vocals_path
                    self.project.bgm_wav = bgm_path
                    GLOBAL_MEMORY_REGISTRY.unload_slot("separator")

                speech_audio = vocals_path or self.project.extracted_audio

                # Step 2: Transcribe + Auto-Gender (22% -> 52%)
                cb(24, "Auto Dub [2/4]: Transcribing speech...")
                if stt_model.startswith("gateway:"):
                    gw_id = stt_model.split(":", 1)[1]
                    gw_cfg = self.settings.get_gateway_settings(gw_id)
                    segs = self.gateway_manager.transcribe_audio(
                        gw_id,
                        speech_audio,
                        language=src_lang,
                        model=gw_cfg.get("asr_model", ""),
                        progress_cb=lambda p, m: cb(24 + int(p * 0.20), f"[2/4] {m}"),
                    )
                elif stt_model.startswith("whisper-"):
                    segs = self.stt_whisper.transcribe(
                        speech_audio,
                        model_id=stt_model,
                        model_dir=stt_dir,
                        language=src_lang,
                        progress_cb=lambda p, m: cb(24 + int(p * 0.20), f"[2/4] {m}"),
                    )
                else:
                    segs = self.stt_sensevoice.transcribe(
                        speech_audio,
                        model_dir=stt_dir,
                        language=src_lang,
                        progress_cb=lambda p, m: cb(24 + int(p * 0.20), f"[2/4] {m}"),
                    )
                GLOBAL_MEMORY_REGISTRY.unload_slot("stt")

                if not segs:
                    raise RuntimeError("No speech segments were detected in the audio track.")

                if voice_mode in ("male_only", "female_only"):
                    forced = "male" if voice_mode == "male_only" else "female"
                    v_id = male_v if forced == "male" else female_v
                    for s in segs:
                        s.gender = forced
                        s.voice_id = v_id
                        s.gender_source = "forced"
                        s.gender_confidence = 1.0
                elif auto_gender:
                    if stt_model.startswith("gateway:") and all(s.gender_source == "gateway_llm" for s in segs):
                        for s in segs:
                            s.voice_id = female_v if s.gender == "female" else male_v
                    else:
                        self.gender_engine.detect_for_segments(
                            speech_audio,
                            segs,
                            model_id=gender_model,
                            model_dir=gender_dir,
                            male_voice=male_v,
                            female_voice=female_v,
                            progress_cb=lambda p, m: cb(44 + int(p * 0.08), f"[2/4] {m}"),
                        )
                        GLOBAL_MEMORY_REGISTRY.unload_slot("gender")
                else:
                    for s in segs:
                        s.voice_id = female_v if s.gender == "female" else male_v

                # Checkpoint segments so Steps 1-3 & partial TTS progress are preserved even if a later step pauses
                self.project.segments = segs

                # Step 3: Translate Track (52% -> 74%)
                cb(54, f"Auto Dub [3/4]: Translating {len(segs)} lines ({prov})...")
                self.translator.translate_segments(
                    segs,
                    provider=prov,
                    target_lang=target_lang,
                    model=tr_model,
                    custom_base_url=tr_base_url,
                    offline_gguf_path=gguf,
                    progress_cb=lambda p, m: cb(54 + int(p * 0.20), f"[3/4] {m}"),
                )
                if prov == "offline_qwen3":
                    GLOBAL_MEMORY_REGISTRY.unload_slot("translation")

                # Step 4: Generate TTS with the selected engine (74% -> 100%)
                cb(75, f"Auto Dub [4/4]: Synthesizing dubbed voice track ({tts_label})...")
                run_dir, rate = tts_engine.synthesize_segments(
                    segs,
                    project_dub_root=ws / "dub",
                    male_voice=male_v,
                    female_voice=female_v,
                    target_language=target_lang,
                    progress_cb=lambda p, m: cb(75 + int(p * 0.24), f"[4/4] {m}"),
                    on_checkpoint=lambda: self.project_store.save_project(self.project),
                )
                return {
                    "vocals_wav": vocals_path,
                    "bgm_wav": bgm_path,
                    "segments": segs,
                    "run_dir": run_dir,
                    "rate": rate,
                }
            finally:
                GLOBAL_MEMORY_REGISTRY.unload_all()

        def _done(res):
            self.project.vocals_wav = res["vocals_wav"]
            self.project.bgm_wav = res["bgm_wav"]
            self.project.segments = res["segments"]
            self.dubbing_table.set_voices(male_v, female_v)
            self.dubbing_table.set_segments(self.project.segments)
            if self.project.segments:
                first = self.project.segments[0]
                self.preview_original.set_sample_caption(first.translated_text or first.source_text)
            self._log(
                f"Auto Dub complete ({len(self.project.segments)} lines, {res['rate'] * 100:.1f}% TTS ready). "
                "Review lines & Design Studio, then click '5. Export Dubbed MP4'."
            )

        self._start_worker(_work, _done)

    def _run_single_line_tts(self, row: int) -> None:
        if not (0 <= row < len(self.project.segments)):
            return
        seg = self.project.segments[row]
        ws = self.project_store.project_workspace(self.project.id)
        male_v, female_v = self._resolved_voices()
        target = str(self.cmb_tgt_lang.currentData() or "km")

        def _work(cb):
            cb(30, f"Generating single-line TTS for #{row + 1} ({seg.gender})...")
            return self.tts_engine.synthesize_single_segment(seg, ws / "dub", male_v, female_v, target)

        self._start_worker(_work, lambda _: self.dubbing_table.set_segments(self.project.segments))

    def _play_segment_audio(self, row: int) -> None:
        if 0 <= row < len(self.project.segments):
            path = self.project.segments[row].audio_path
            if path and Path(path).exists():
                self._sync_default_audio_output()
                self._audio_out.setMuted(False)
                self._audio_out.setVolume(0.95)
                self._audio_player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
                self._audio_player.play()

    def _run_export_video(self) -> None:
        if not self.project.source_video:
            self._show_friendly_error("No Video Loaded", "Please click 'Import Video' first before exporting.")
            return
        default_out = str(Path(self.project.source_video).with_name(f"{Path(self.project.source_video).stem}_dubbed.mp4"))
        out_path, _ = QFileDialog.getSaveFileName(self, "Export Dubbed Video", default_out, "MP4 Video (*.mp4)")
        if not out_path:
            return

        ws = self.project_store.project_workspace(self.project.id)
        bgm = Path(self.project.bgm_wav) if self.project.bgm_wav else None

        def _work(cb):
            return self.exporter.export(
                source_video=Path(self.project.source_video),
                output_mp4=Path(out_path),
                src_w=self.project.width,
                src_h=self.project.height,
                duration=self.project.duration,
                design=self.project.design,
                segments=self.project.segments,
                workspace_dir=ws,
                bgm_wav=bgm,
                ducking_enabled=self.settings.ducking_enabled,
                ducking_threshold_db=self.settings.ducking_threshold_db,
                ducking_ratio=self.settings.ducking_ratio,
                loudnorm_target_lufs=self.settings.loudnorm_target_lufs,
                progress_cb=cb,
            )

        def _done(mp4_path):
            self.project.dubbed_video = str(mp4_path)
            try:
                out_info = probe_media(str(mp4_path), custom_ffmpeg=self.settings.ffmpeg_custom_path)
                self.preview_design.load_video(str(mp4_path), out_info.width, out_info.height, out_info.duration)
            except Exception as exc:
                self._log(f"Exported MP4 loaded warning: {exc}")
            InfoBar.success(
                "Export Complete",
                f"Saved dubbed video: {Path(str(mp4_path)).name}",
                duration=4000,
                position=InfoBarPosition.TOP_RIGHT,
                parent=self,
            )

        self._start_worker(_work, _done)

    # ------------------------------------------------------------------ Batch Queue
    def _resolve_batch_output_path(self, video_path: str) -> str:
        src = Path(video_path)
        out_name = f"{src.stem}_dubbed.mp4"
        if self._batch_output_dir and Path(self._batch_output_dir).is_dir():
            return str(Path(self._batch_output_dir) / out_name)
        return str(src.with_name(out_name))

    def _choose_batch_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Batch Output Folder", self._batch_output_dir or "")
        if not folder:
            return
        self._batch_output_dir = folder
        self.lbl_batch_out_dir.setText(f"Output: {folder}")
        self.lbl_batch_out_dir.setToolTip(f"Output Folder: {folder}")
        for job in self.batch_jobs:
            if job.status != "done":
                job.output_path = self._resolve_batch_output_path(job.video_path)
        self._refresh_batch_table()

    def _open_batch_output_folder(self) -> None:
        target = self._batch_output_dir
        if not target:
            for job in reversed(self.batch_jobs):
                p = Path(job.output_path).parent
                if p.exists():
                    target = str(p)
                    break
        if target and Path(target).exists():
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            InfoBar.warning("No Output Folder", "Add or export at least one batch video first.", duration=2200, parent=self)

    def _apply_preset_to_queued_batch(self) -> None:
        preset = self.cmb_batch_preset.currentText() or "Current Studio Design"
        updated = 0
        for job in self.batch_jobs:
            if job.status in ("queued", "error", "cancelled"):
                job.preset_name = preset
                updated += 1
        self._refresh_batch_table()
        if updated:
            InfoBar.success("Preset Updated", f"Applied '{preset}' to {updated} queued video(s).", duration=2000, parent=self)

    def _add_batch_videos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos for Batch Queue", "", "Videos (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        if not files:
            return
        preset = self.cmb_batch_preset.currentText() or "Current Studio Design"
        existing = {str(Path(j.video_path).resolve()).lower() for j in self.batch_jobs}
        added = 0
        for f in files:
            norm = str(Path(f).resolve()).lower()
            if norm in existing:
                continue
            existing.add(norm)
            out = self._resolve_batch_output_path(f)
            self.batch_jobs.append(BatchJob(video_path=f, output_path=out, preset_name=preset, message="Waiting..."))
            added += 1
        self._refresh_batch_table()
        self.lbl_batch_status.setText(f"Ready — {len(self.batch_jobs)} video(s) in queue ({added} added).")

    def _remove_batch_row(self, row: int) -> None:
        if self._batch_running:
            return
        if 0 <= row < len(self.batch_jobs):
            self.batch_jobs.pop(row)
            self._refresh_batch_table()
            self.lbl_batch_status.setText(f"Ready — {len(self.batch_jobs)} video(s) in queue.")

    def _clear_batch_queue(self) -> None:
        if self._batch_running:
            return
        self.batch_jobs.clear()
        self.batch_progress_bar.setValue(0)
        self.lbl_batch_status.setText("Ready — queue cleared.")
        self._refresh_batch_table()

    def _stop_batch_queue(self) -> None:
        if self._batch_running:
            self._batch_cancel_event.set()
            self.btn_stop_batch.setEnabled(False)
            self.lbl_batch_status.setText("Stopping batch queue cleanly after current step...")

    def _batch_status_style(self, status_key: str) -> tuple[str, QColor]:
        dark = isDarkTheme()
        status_colors = {
            "done": QColor("#4ADE80") if dark else QColor("#15803D"),
            "running": QColor("#38BDF8") if dark else QColor("#0284C7"),
            "error": QColor("#F87171") if dark else QColor("#B91C1C"),
            "cancelled": QColor("#FBBF24") if dark else QColor("#B45309"),
            "queued": QColor("#CBD5E1") if dark else QColor("#475569"),
        }
        status_labels = {
            "done": "Done ✓",
            "running": "Running",
            "error": "Error",
            "cancelled": "Stopped",
            "queued": "Queued",
        }
        key = (status_key or "queued").lower()
        return status_labels.get(key, status_key), status_colors.get(key, status_colors["queued"])

    def _update_batch_table_live(self) -> None:
        """Fast in-place status/detail update during worker progress ticks without rebuilding action buttons."""
        if self.tbl_batch.rowCount() != len(self.batch_jobs):
            self._refresh_batch_table()
            return
        for r, job in enumerate(self.batch_jobs):
            st_key = (job.status or "queued").lower()
            label, color = self._batch_status_style(st_key)
            s_item = self.tbl_batch.item(r, 2)
            if s_item is not None:
                if s_item.text() != label:
                    s_item.setText(label)
                    s_item.setForeground(color)
                    if st_key == "done":
                        self._set_batch_row_action_widget(r, job)
            m_item = self.tbl_batch.item(r, 3)
            detail = job.message or ("Waiting..." if st_key == "queued" else "")
            if m_item is not None and m_item.text() != detail:
                m_item.setText(detail)
                m_item.setToolTip(detail)

    def _set_batch_row_action_widget(self, row: int, job: BatchJob) -> None:
        st_key = (job.status or "queued").lower()
        act_w = QWidget(self.tbl_batch)
        act_l = QHBoxLayout(act_w)
        act_l.setContentsMargins(4, 2, 4, 2)
        act_l.setSpacing(4)
        if st_key == "done" and Path(job.output_path).exists():
            btn_open = TransparentToolButton(FluentIcon.FOLDER, act_w)
            btn_open.setFixedSize(26, 26)
            btn_open.setToolTip("Open output folder")
            btn_open.clicked.connect(
                lambda _=False, p=str(Path(job.output_path).parent): os.startfile(p)  # type: ignore[attr-defined]
            )
            act_l.addWidget(btn_open)
        btn_rm = TransparentToolButton(FluentIcon.DELETE, act_w)
        btn_rm.setFixedSize(26, 26)
        btn_rm.setEnabled(not self._batch_running)
        btn_rm.setToolTip("Remove from queue")
        btn_rm.clicked.connect(lambda _=False, row_idx=row: self._remove_batch_row(row_idx))
        act_l.addWidget(btn_rm)
        self.tbl_batch.setCellWidget(row, 4, act_w)

    def _refresh_batch_table(self) -> None:
        self.tbl_batch.setUpdatesEnabled(False)
        try:
            self.tbl_batch.setRowCount(len(self.batch_jobs))
            for r, job in enumerate(self.batch_jobs):
                self.tbl_batch.setRowHeight(r, 38)
                f_item = QTableWidgetItem(Path(job.video_path).name)
                f_item.setToolTip(f"Source: {job.video_path}\nOutput: {job.output_path}")
                p_item = QTableWidgetItem(job.preset_name)
                st_key = (job.status or "queued").lower()
                label, color = self._batch_status_style(st_key)
                s_item = QTableWidgetItem(label)
                s_item.setForeground(color)
                detail = job.message or ("Waiting..." if st_key == "queued" else "")
                m_item = QTableWidgetItem(detail)
                m_item.setToolTip(detail)

                self.tbl_batch.setItem(r, 0, f_item)
                self.tbl_batch.setItem(r, 1, p_item)
                self.tbl_batch.setItem(r, 2, s_item)
                self.tbl_batch.setItem(r, 3, m_item)
                self._set_batch_row_action_widget(r, job)
        finally:
            self.tbl_batch.setUpdatesEnabled(True)

    def _run_batch_queue(self) -> None:
        if not self.batch_jobs:
            self._show_friendly_error("Empty Queue", "Add one or more videos to the Batch Queue first.")
            return

        pending_indices = [
            i for i, j in enumerate(self.batch_jobs)
            if not (j.status == "done" and Path(j.output_path).exists())
        ]
        if not pending_indices:
            InfoBar.success("Already Complete", "All videos in the queue are already exported.", duration=2500, parent=self)
            return

        if self.chk_sep.isChecked():
            if not self._ensure_model_ready(
                self.settings.active_separator_model, step_num=2, feature_name="Batch Vocal / BGM Separation"
            ):
                return
        if not self._ensure_model_ready(self.settings.active_stt_model, step_num=1, feature_name="Batch Speech-to-Text"):
            return
        if self._current_voice_mode() == "dual" and self.chk_auto_gender.isChecked():
            if not self._ensure_model_ready(
                self.settings.active_gender_model, step_num=2, feature_name="Batch Voice Gender Detection"
            ):
                return
        if self.settings.active_translation_provider == "web_gemini":
            self._show_friendly_error(
                "Manual Provider Selected",
                "Batch Queue requires an automated translation provider. Open Providers and select Local Web Gemini, Gemini API, OpenAI, or Google Translate.",
            )
            return
        if not self._ensure_provider_ready():
            return

        # Snapshot UI widget state on the main thread before spawning the background QThread
        snap_design = DesignConfig.from_dict(self.project.design.to_dict())
        snap_male_v, snap_female_v = self._resolved_voices()
        snap_target_lang = str(self.cmb_tgt_lang.currentData() or "km")
        snap_src_lang = self.cmb_src_lang.currentText()
        snap_use_sep = self.chk_sep.isChecked()
        snap_voice_mode = self._current_voice_mode()
        snap_auto_gender = self.chk_auto_gender.isChecked()
        snap_sep_model = self.settings.active_separator_model
        snap_stt_model = self.settings.active_stt_model
        snap_gen_model = self.settings.active_gender_model
        snap_prov = self.settings.active_translation_provider
        snap_tr_model, snap_tr_base_url = self._resolve_translation_params(snap_prov)
        snap_tts_label = get_tts_engine_spec(self._tts_engine_id).display_name
        snap_tts_engine = self.tts_engine
        snap_ffmpeg = self.settings.ffmpeg_custom_path
        snap_duck_on = self.settings.ducking_enabled
        snap_duck_db = self.settings.ducking_threshold_db
        snap_duck_ratio = self.settings.ducking_ratio
        snap_lufs = self.settings.loudnorm_target_lufs
        snap_jobs = [self.batch_jobs[i] for i in pending_indices]

        for j in snap_jobs:
            j.status = "queued"
            j.message = "Waiting..."
        self._batch_cancel_event.clear()
        self._batch_running = True
        self.batch_progress_bar.setValue(0)
        self.lbl_batch_status.setText(f"Starting batch ({len(snap_jobs)} video(s))...")
        self._refresh_batch_table()

        def _work(cb):
            total = len(snap_jobs)
            done_cnt = 0
            err_cnt = 0
            stopped = False

            def _check_cancel() -> bool:
                return self._batch_cancel_event.is_set()

            for pos, job in enumerate(snap_jobs):
                if _check_cancel():
                    stopped = True
                    job.status = "cancelled"
                    job.message = "Stopped by user"
                    continue

                base_pct = int((pos / float(total)) * 100)
                span_pct = 100.0 / float(total)
                vname = Path(job.video_path).name
                job.status = "running"

                def _emit_step(frac: float, detail: str) -> None:
                    job.message = detail
                    overall = min(99, int(base_pct + max(0.0, min(1.0, frac)) * span_pct))
                    cb(overall, f"[Batch {pos + 1}/{total}] {vname} — {detail}")

                try:
                    design = DesignConfig.from_dict(snap_design.to_dict())
                    male_v, female_v = snap_male_v, snap_female_v
                    target_lang = snap_target_lang
                    if job.preset_name != "Current Studio Design":
                        loaded = self.project_store.load_preset(job.preset_name)
                        if loaded:
                            design = loaded["design"]  # type: ignore[assignment]
                            male_v = str(loaded["male_voice"])
                            female_v = str(loaded["female_voice"])
                            target_lang = str(loaded["target_language"])

                    _emit_step(0.05, "1/6 Probing & extracting audio...")
                    info = probe_media(job.video_path, custom_ffmpeg=snap_ffmpeg)
                    b_proj = ProjectState(
                        name=Path(job.video_path).stem,
                        source_video=job.video_path,
                        width=info.width,
                        height=info.height,
                        fps=info.fps,
                        duration=info.duration,
                        design=design,
                    )
                    ws = self.project_store.project_workspace(b_proj.id)
                    raw_wav = extract_audio_wav(job.video_path, str(ws / "audio" / "original.wav"), custom_ffmpeg=snap_ffmpeg)
                    speech_wav = str(raw_wav)
                    bgm_wav: Optional[Path] = None

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    if snap_use_sep and self.model_manager.is_installed(snap_sep_model):
                        _emit_step(0.15, "1/6 Separating vocals & BGM...")
                        sep_res = self.separator.separate(
                            raw_wav,
                            ws / "stems",
                            snap_sep_model,
                            self.model_manager.model_dir(snap_sep_model),
                            progress_cb=lambda p, m: _emit_step(0.15 + 0.15 * (p / 100.0), f"1/6 {m}"),
                            cancel_cb=_check_cancel,
                        )
                        speech_wav = str(sep_res.vocals_wav)
                        bgm_wav = sep_res.bgm_wav

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    _emit_step(0.32, "2/6 Transcribing speech...")
                    stt_dir = self.model_manager.model_dir(snap_stt_model)
                    if snap_stt_model.startswith("gateway:"):
                        gw_id = snap_stt_model.split(":", 1)[1]
                        gw_cfg = self.settings.get_gateway_settings(gw_id)
                        segs = self.gateway_manager.transcribe_audio(
                            gw_id,
                            speech_wav,
                            language=snap_src_lang,
                            model=gw_cfg.get("asr_model", ""),
                            progress_cb=lambda p, m: _emit_step(0.32 + 0.16 * (p / 100.0), f"2/6 {m}"),
                            cancel_cb=_check_cancel,
                        )
                    elif snap_stt_model.startswith("whisper-"):
                        segs = self.stt_whisper.transcribe(
                            speech_wav,
                            snap_stt_model,
                            stt_dir,
                            snap_src_lang,
                            progress_cb=lambda p, m: _emit_step(0.32 + 0.16 * (p / 100.0), f"2/6 {m}"),
                            cancel_cb=_check_cancel,
                        )
                    else:
                        segs = self.stt_sensevoice.transcribe(
                            speech_wav,
                            stt_dir,
                            snap_src_lang,
                            progress_cb=lambda p, m: _emit_step(0.32 + 0.16 * (p / 100.0), f"2/6 {m}"),
                            cancel_cb=_check_cancel,
                        )

                    if not segs:
                        raise RuntimeError("No speech segments detected in video.")

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    _emit_step(0.50, f"3/6 Assigning voices ({len(segs)} lines)...")
                    if snap_voice_mode in ("male_only", "female_only"):
                        forced = "male" if snap_voice_mode == "male_only" else "female"
                        v_id = male_v if forced == "male" else female_v
                        for s in segs:
                            s.gender = forced
                            s.voice_id = v_id
                            s.gender_source = "forced"
                            s.gender_confidence = 1.0
                    elif snap_auto_gender:
                        self.gender_engine.detect_for_segments(
                            speech_wav,
                            segs,
                            model_id=snap_gen_model,
                            model_dir=self.model_manager.model_dir(snap_gen_model),
                            male_voice=male_v,
                            female_voice=female_v,
                            progress_cb=lambda p, m: _emit_step(0.50 + 0.08 * (p / 100.0), f"3/6 {m}"),
                            cancel_cb=_check_cancel,
                        )
                    else:
                        for s in segs:
                            s.voice_id = female_v if s.gender == "female" else male_v

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    _emit_step(0.58, f"4/6 Translating {len(segs)} lines ({snap_prov})...")
                    self.translator.translate_segments(
                        segs,
                        provider=snap_prov,
                        target_lang=target_lang,
                        model=snap_tr_model,
                        custom_base_url=snap_tr_base_url,
                        offline_gguf_path=self.model_manager.model_dir("qwen3-4b-gguf") / "Qwen3-4B-Q4_K_M.gguf",
                        progress_cb=lambda p, m: _emit_step(0.58 + 0.14 * (p / 100.0), f"4/6 {m}"),
                        cancel_cb=_check_cancel,
                    )

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    _emit_step(0.74, f"5/6 Generating {snap_tts_label} ({len(segs)} lines)...")
                    snap_tts_engine.synthesize_segments(
                        segs,
                        ws / "dub",
                        male_v,
                        female_v,
                        target_lang,
                        progress_cb=lambda p, m: _emit_step(0.74 + 0.14 * (p / 100.0), f"5/6 {m}"),
                        on_checkpoint=lambda: self.project_store.save_project(b_proj),
                        cancel_cb=_check_cancel,
                    )

                    if _check_cancel():
                        raise InterruptedError("Stopped by user")

                    _emit_step(0.90, "6/6 Exporting 48 kHz dubbed MP4...")
                    self.exporter.export(
                        source_video=Path(job.video_path),
                        output_mp4=Path(job.output_path),
                        src_w=info.width,
                        src_h=info.height,
                        duration=info.duration,
                        design=design,
                        segments=segs,
                        workspace_dir=ws,
                        bgm_wav=bgm_wav,
                        ducking_enabled=snap_duck_on,
                        ducking_threshold_db=snap_duck_db,
                        ducking_ratio=snap_duck_ratio,
                        loudnorm_target_lufs=snap_lufs,
                        progress_cb=lambda p, m: _emit_step(0.90 + 0.09 * (p / 100.0), f"6/6 {m}"),
                        cancel_cb=_check_cancel,
                    )
                    job.status = "done"
                    job.message = f"Saved {Path(job.output_path).name}"
                    done_cnt += 1
                    cb(int(((pos + 1) / float(total)) * 100), f"[Batch {pos + 1}/{total}] Done: {Path(job.output_path).name}")
                except InterruptedError:
                    stopped = True
                    job.status = "cancelled"
                    job.message = "Stopped by user"
                except Exception as exc:
                    job.status = "error"
                    job.message = str(exc)[:180]
                    err_cnt += 1
                    logger.warning("Batch job failed for %s: %s", job.video_path, exc, exc_info=True)
                    cb(int(((pos + 1) / float(total)) * 100), f"[Batch {pos + 1}/{total}] Error: {job.message[:80]}")

            # Keep separator / STT / gender / translation models warm across videos in the batch;
            # release them once the whole queue finishes.
            GLOBAL_MEMORY_REGISTRY.unload_all()
            return {"done": done_cnt, "errors": err_cnt, "total": total, "stopped": stopped}

        def _done(summary) -> None:
            self._batch_running = False
            self._set_busy(False)
            self._refresh_batch_table()
            if isinstance(summary, dict):
                d_c = summary.get("done", 0)
                e_c = summary.get("errors", 0)
                tot = summary.get("total", 0)
                was_stopped = bool(summary.get("stopped"))
                self.batch_progress_bar.setValue(100 if not was_stopped else self.batch_progress_bar.value())
                if was_stopped:
                    msg = f"Batch stopped: {d_c}/{tot} completed, {e_c} failed."
                    self.lbl_batch_status.setText(msg)
                    InfoBar.warning("Batch Stopped", msg, duration=3500, position=InfoBarPosition.TOP_RIGHT, parent=self)
                elif e_c > 0:
                    msg = f"Batch finished with errors: {d_c}/{tot} saved, {e_c} failed (click Run again to retry failed)."
                    self.lbl_batch_status.setText(msg)
                    InfoBar.warning("Batch Finished", msg, duration=4500, position=InfoBarPosition.TOP_RIGHT, parent=self)
                else:
                    msg = f"Batch complete: {d_c}/{tot} video(s) exported successfully."
                    self.lbl_batch_status.setText(msg)
                    InfoBar.success("Batch Complete", msg, duration=4000, position=InfoBarPosition.TOP_RIGHT, parent=self)

        self._start_worker(_work, _done)

    # ------------------------------------------------------------------ Dialogs & Logging
    def _on_background_model_downloaded(self, model_id: str) -> None:
        self._log(f"Model download complete: {model_id}")
        self._refresh_readiness_badges()
        InfoBar.success(
            "Model Ready",
            f"Finished downloading '{model_id}' in the background.",
            duration=3000,
            position=InfoBarPosition.TOP_RIGHT,
            parent=self,
        )

    def _on_background_model_download_failed(self, model_id: str, error: str) -> None:
        self._log(f"Model download stopped ({model_id}): {error}")

    def _open_model_manager(
        self,
        initial_step: int = 1,
        auto_download_model_id: Optional[str] = None,
    ) -> None:
        dlg = ModelManagerDialog(
            self.model_manager,
            self.settings,
            self.hardware,
            self,
            initial_step=initial_step,
            auto_download_model_id=auto_download_model_id,
            download_coordinator=self.model_downloads,
        )
        dlg.modelsUpdated.connect(self._refresh_readiness_badges)
        dlg.exec()
        self._refresh_readiness_badges()

    def _open_providers_dialog(self, initial_page: int = 0) -> None:
        if self.local_server is not None and not self.local_server.is_running:
            self.local_server.start()
        dlg = ProvidersDialog(
            self.settings,
            self.paths,
            self.key_pool,
            self,
            local_server=self.local_server,
            gateway_manager=self.gateway_manager,
            initial_page=initial_page,
        )
        dlg.exec()
        self._refresh_readiness_badges()

    def _log(self, text: str) -> None:
        if hasattr(self, "txt_log"):
            self.txt_log.appendPlainText(text)
        logger.info("%s", text)

    def _sync_window_layout_after_restore(self) -> None:
        """Re-align frameless title bar, navigation rail, and Studio layout after taskbar minimize/restore."""
        if self.isMinimized() or not self.isVisible():
            return
        w, h = self.width(), self.height()
        if w < 300 or h < 200:
            return
        # Ensure NavigationPanel stays cleanly docked inside NavigationInterface (never overlapping Studio)
        panel = getattr(self.navigationInterface, "panel", None)
        if panel is not None:
            if panel.parent() is not self.navigationInterface:
                panel.setParent(self.navigationInterface)
                panel.move(0, 0)
                panel.show()
            nav_w = max(48, panel.width())
            self.navigationInterface.setFixedWidth(nav_w)
            panel.setFixedHeight(h)
        self.titleBar.move(46, 0)
        self.titleBar.resize(max(0, w - 46), self.titleBar.height())
        self.titleBar.raise_()
        if self.layout() is not None:
            self.layout().invalidate()
            self.layout().activate()
        self.stackedWidget.updateGeometry()
        if hasattr(self, "studio_interface"):
            self.studio_interface.updateGeometry()
        self.update()
        self.repaint()

    def _center_and_fit_to_screen(self) -> None:
        """Fit initial window size inside the primary monitor's available area (DPI-safe) and center it."""
        screen = QApplication.primaryScreen() or self.screen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        if avail.width() <= 0 or avail.height() <= 0:
            return

        # Ensure minimum size never exceeds small/high-DPI laptop screens (e.g. 1920x1080 @ 150% = 1280x680)
        min_w = min(1024, max(800, avail.width() - 40))
        min_h = min(680, max(540, avail.height() - 40))
        self.setMinimumSize(min_w, min_h)

        target_w = min(1520, max(min_w, int(avail.width() * 0.90)))
        target_h = min(940, max(min_h, int(avail.height() * 0.90)))
        target_w = min(target_w, avail.width())
        target_h = min(target_h, avail.height())

        x = avail.x() + max(0, (avail.width() - target_w) // 2)
        y = avail.y() + max(0, (avail.height() - target_h) // 2)
        self.resize(target_w, target_h)
        self.move(x, y)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._initial_centered:
            self._initial_centered = True
            self._center_and_fit_to_screen()
            QTimer.singleShot(0, self._center_and_fit_to_screen)

    def resizeEvent(self, e) -> None:
        if self.width() < 300 or self.height() < 200:
            return
        super().resizeEvent(e)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and not self.isMinimized():
            QTimer.singleShot(0, self._sync_window_layout_after_restore)
            QTimer.singleShot(50, self._sync_window_layout_after_restore)

    def closeEvent(self, event) -> None:
        # Run in background (system tray) when user clicks the window X button,
        # until they explicitly click "Quit Dub" / tray "Quit Dub by OP" or End Task.
        if not self._quitting and self._tray_icon is not None and self._tray_icon.isVisible():
            self._auto_save_project()
            if hasattr(self, "preview_original"):
                self.preview_original.release_preview_memory()
            if hasattr(self, "preview_design"):
                self.preview_design.release_preview_memory()
            if hasattr(self, "timeline"):
                self.timeline.stop_live_mix()
            if hasattr(self, "_audio_player"):
                self._audio_player.stop()
            if not (self._active_worker is not None and self._active_worker.isRunning()):
                GLOBAL_MEMORY_REGISTRY.unload_all()
                gc.collect()
            event.ignore()
            self.hide()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                try:
                    self._tray_icon.showMessage(
                        APP_NAME,
                        f"{APP_NAME} is still running in the background. Click the tray icon to reopen, or right-click → Quit {APP_NAME} to stop.",
                        QSystemTrayIcon.MessageIcon.Information,
                        3000,
                    )
                except Exception:
                    pass
            self._log("Window hidden to system tray (running in background).")
            return

        self.shutdown_for_quit()
        super().closeEvent(event)
