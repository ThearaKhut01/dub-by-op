# app/ui/main_window.py
"""Dub by OP — Main Studio Window with dual symmetrical previews, Design & Brand bar, Dubbing Track, Batch Queue, and Live Log."""

from __future__ import annotations

import logging
import shutil
import traceback
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QColor
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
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
from app.engines.exporter import VideoExporter
from app.engines.gender import GenderClassifierEngine
from app.engines.separator import VocalSeparator
from app.engines.stt_sensevoice import SenseVoiceSTTEngine
from app.engines.stt_whisper import FasterWhisperSTTEngine
from app.engines.translator import TranslationEngine
from app.ui.dubbing_table import DubbingTableWidget
from app.ui.model_manager_dialog import ModelDownloadCoordinator, ModelManagerDialog
from app.ui.preview_widget import VideoPreviewCanvas
from app.ui.providers_dialog import ProvidersDialog, WebGeminiAssistDialog
from app.ui.window_chrome import apply_dark_titlebar, load_app_icon, load_brand_pixmap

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


class MainWindow(QMainWindow):
    """Production desktop studio window for Dub by OP."""

    def __init__(
        self,
        paths: StoragePaths,
        settings: AppSettings,
        project_store: ProjectStore,
        model_manager: ModelManager,
        key_pool: KeyPoolManager,
        local_server: Optional[LocalServerBridge] = None,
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
        self.translator = TranslationEngine(key_pool=key_pool, prefer_gpu=prefer_gpu)
        self.tts_engine = EdgeTTSEngine(
            cache_dir=paths.cache_tts,
            base_speed=settings.tts_base_speed,
            max_speed=settings.tts_max_speed,
            custom_ffmpeg=settings.ffmpeg_custom_path,
            project_store=project_store,
        )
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
        self._active_worker: Optional[_StudioWorker] = None

        # Audio preview player for single TTS clips
        self._audio_out = QAudioOutput(self)
        self._audio_player = QMediaPlayer(self)
        self._audio_player.setAudioOutput(self._audio_out)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION} — AI Video Dubbing Studio")
        self.setWindowIcon(load_app_icon())
        self.resize(1460, 920)
        self._build_ui()
        apply_dark_titlebar(self)
        self._refresh_preset_dropdowns()
        self._refresh_readiness_badges()
        self._restore_last_project_from_sqlite()
        self._log(
            f"Studio ready | Device: {self.hardware.preferred_device.upper()} "
            f"({self.hardware.gpu_name or f'{self.hardware.cpu_count} CPU threads'}) | Root: {self.paths.root}"
        )

    # ------------------------------------------------------------------ UI Construction
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_row = QHBoxLayout(central)
        main_row.setContentsMargins(10, 10, 10, 10)
        main_row.setSpacing(10)

        # Left workflow sidebar
        sidebar = self._build_workflow_sidebar()
        main_row.addWidget(sidebar)

        # Center/Right vertical splitter: Previews + Design Bar on top, Dubbing/Batch/Log on bottom
        vsplit = QSplitter(Qt.Orientation.Vertical)

        top_area = QWidget()
        top_lay = QVBoxLayout(top_area)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.setSpacing(8)

        # Dual symmetrical video previews (50% / 50%)
        # Left: Original Video + Interactive Design Editor (Drag / Resize)
        # Right: Final Dubbed Output Preview (Clean Playback after Export)
        previews_row = QHBoxLayout()
        previews_row.setSpacing(10)
        self.preview_original = VideoPreviewCanvas("Original Video — Design Editor (Drag / Resize)", interactive=True)
        self.preview_design = VideoPreviewCanvas("Dubbed Output Preview", interactive=False)
        self.preview_original.layerRectChanged.connect(self._on_canvas_layer_rect_changed)
        self.preview_original.timeScrubbed.connect(self._sync_preview_time)

        card_orig = self._wrap_card(self.preview_original)
        card_dub = self._wrap_card(self.preview_design)
        previews_row.addWidget(card_orig, 1)
        previews_row.addWidget(card_dub, 1)
        top_lay.addLayout(previews_row, 1)

        # Design & Brand control bar
        top_lay.addWidget(self._build_design_brand_bar())
        vsplit.addWidget(top_area)

        # Bottom tabs: Dubbing Track | Batch Queue | Live Log
        self.bottom_tabs = QTabWidget()
        self.dubbing_table = DubbingTableWidget()
        self.dubbing_table.set_voices(self.project.male_voice, self.project.female_voice)
        self.dubbing_table.autoDetectAllRequested.connect(self._run_auto_detect_gender)
        self.dubbing_table.webGeminiAssistRequested.connect(self._open_web_gemini_assist)
        self.dubbing_table.generateSingleTTSRequested.connect(self._run_single_line_tts)
        self.dubbing_table.playSegmentAudioRequested.connect(self._play_segment_audio)
        self.dubbing_table.segmentSelected.connect(self._on_segment_selected)
        self.dubbing_table.segmentsModified.connect(self._auto_save_project)

        self.bottom_tabs.addTab(self.dubbing_table, "Dubbing Track")
        self.bottom_tabs.addTab(self._build_batch_queue_tab(), "Batch Queue")
        self.bottom_tabs.addTab(self._build_log_tab(), "Live Log")
        vsplit.addWidget(self.bottom_tabs)

        vsplit.setSizes([540, 340])
        main_row.addWidget(vsplit, 1)

    @staticmethod
    def _wrap_card(widget: QWidget) -> QFrame:
        frame = QFrame()
        frame.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1px solid #1E293B; border-radius: 10px; }"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(widget)
        return frame

    def _build_workflow_sidebar(self) -> QFrame:
        card = QFrame()
        card.setFixedWidth(258)
        card.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1px solid #1E293B; border-radius: 10px; }"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        brand_pm = load_brand_pixmap(38)
        if brand_pm is not None:
            lbl_logo = QLabel()
            lbl_logo.setPixmap(brand_pm)
            lbl_logo.setFixedSize(38, 38)
            lbl_logo.setStyleSheet("border: none; background: transparent;")
            brand_row.addWidget(lbl_logo)

        brand_text_col = QVBoxLayout()
        brand_text_col.setSpacing(1)
        brand = QLabel("Dub by OP")
        brand.setStyleSheet("font-size: 17px; font-weight: 800; color: #38BDF8; border: none; background: transparent;")
        sub = QLabel("AI Video Dubbing Studio")
        sub.setStyleSheet("color: #94A3B8; font-size: 11px; border: none; background: transparent;")
        brand_text_col.addWidget(brand)
        brand_text_col.addWidget(sub)
        brand_row.addLayout(brand_text_col, 1)
        lay.addLayout(brand_row)

        hw_badge = QLabel(
            f"● {self.hardware.preferred_device.upper()} — "
            f"{self.hardware.gpu_name or f'{self.hardware.cpu_count} CPU Threads'}"
        )
        hw_badge.setStyleSheet(
            "background: #111827; color: #34D399; border: 1px solid #1F2937; border-radius: 6px; padding: 5px 8px; font-size: 11px;"
        )
        lay.addWidget(hw_badge)

        # Project actions
        proj_row = QHBoxLayout()
        proj_row.setSpacing(6)
        self.btn_import = QPushButton("Import Video")
        self.btn_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import.setStyleSheet(
            "QPushButton { background: #0284C7; color: #FFF; font-weight: 700; border-radius: 6px; padding: 7px; }"
            "QPushButton:hover { background: #0369A1; }"
        )
        self.btn_import.clicked.connect(self._import_video)

        self.btn_new_import = QPushButton("New Import")
        self.btn_new_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_new_import.setToolTip("Save current project, reset workspace, and import a new video")
        self.btn_new_import.setStyleSheet(
            "QPushButton { background: #2563EB; color: #FFF; font-weight: 700; border-radius: 6px; padding: 7px; }"
            "QPushButton:hover { background: #1D4ED8; }"
        )
        self.btn_new_import.clicked.connect(self._new_import)

        self.btn_save = QPushButton("Save")
        self.btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save.clicked.connect(self._save_project_explicit)

        self.btn_open_proj = QPushButton("History")
        self.btn_open_proj.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_proj.setToolTip("Open a previously saved project from SQLite3")
        self.btn_open_proj.clicked.connect(self._open_saved_project_picker)

        proj_row.addWidget(self.btn_import, 2)
        proj_row.addWidget(self.btn_new_import, 2)
        proj_row.addWidget(self.btn_save, 1)
        lay.addLayout(proj_row)

        proj_row2 = QHBoxLayout()
        proj_row2.addWidget(self.btn_open_proj)
        lay.addLayout(proj_row2)

        self.lbl_video_name = QLabel("No video loaded")
        self.lbl_video_name.setWordWrap(True)
        self.lbl_video_name.setStyleSheet("color: #94A3B8; font-size: 11px; border: none;")
        lay.addWidget(self.lbl_video_name)

        # Clean 3-row Language & Voice selector (Source, Target, Voice)
        grid = QGridLayout()
        grid.setSpacing(6)
        self.cmb_src_lang = QComboBox()
        self.cmb_src_lang.addItems(["auto", "zh", "en", "ja", "ko", "yue"])
        self.cmb_src_lang.setCurrentText(self.settings.source_language)

        self.cmb_tgt_lang = QComboBox()
        self.cmb_tgt_lang.addItem("Khmer (km)", "km")
        self.cmb_tgt_lang.addItem("English (en)", "en")
        tgt_idx = self.cmb_tgt_lang.findData(self.settings.target_language)
        if tgt_idx >= 0:
            self.cmb_tgt_lang.setCurrentIndex(tgt_idx)
        self.cmb_tgt_lang.currentIndexChanged.connect(self._on_target_language_changed)

        self.cmb_voice_mode = QComboBox()
        self.cmb_voice_mode.currentIndexChanged.connect(self._on_voice_mode_changed)

        def _lbl(text: str) -> QLabel:
            lb = QLabel(text)
            lb.setStyleSheet("color: #CBD5E1; font-size: 11px; border: none; background: transparent;")
            return lb

        grid.addWidget(_lbl("Source:"), 0, 0)
        grid.addWidget(self.cmb_src_lang, 0, 1)
        grid.addWidget(_lbl("Target:"), 1, 0)
        grid.addWidget(self.cmb_tgt_lang, 1, 1)
        grid.addWidget(_lbl("Voice:"), 2, 0)
        grid.addWidget(self.cmb_voice_mode, 2, 1)
        lay.addLayout(grid)

        self.chk_sep = QCheckBox("Separate Vocals / BGM first")
        self.chk_sep.setChecked(self.settings.use_vocal_separation)
        self.chk_auto_gender = QCheckBox("Auto-detect M/F after STT")
        self.chk_auto_gender.setChecked(self.settings.auto_detect_gender)
        lay.addWidget(self.chk_sep)
        lay.addWidget(self.chk_auto_gender)
        self._populate_voice_options(preserve_mode=self.settings.voice_mode)

        # Pipeline action buttons
        self.btn_step_sep = QPushButton("1. Separate Vocals / BGM")
        self.btn_step_stt = QPushButton("2. Transcribe + Auto-Gender")
        self.btn_step_tr = QPushButton("3. Translate Track")
        self.btn_step_tts = QPushButton("4. Generate Edge TTS")

        self.btn_auto_dub = QPushButton("⚡ Auto Dub (Steps 1 → 4)")
        self.btn_auto_dub.setToolTip("Automatically run Vocal Separation, Transcribe, Translate, and Edge TTS — then review before Export")
        self.btn_auto_dub.setStyleSheet(
            "QPushButton { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:1 #0284C7); "
            "color: #FFFFFF; font-weight: 700; border: 1px solid #38BDF8; border-radius: 6px; padding: 8px; }"
            "QPushButton:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6D28D9, stop:1 #0369A1); }"
            "QPushButton:disabled { background: #1E293B; color: #475569; border-color: #1E293B; }"
        )

        self.btn_step_exp = QPushButton("5. Export Dubbed MP4")
        self.btn_step_exp.setStyleSheet(
            "QPushButton { background: #059669; color: #FFF; font-weight: 700; border-radius: 6px; padding: 8px; }"
            "QPushButton:hover { background: #047857; }"
        )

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
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            lay.addWidget(btn)

        # Live Engine Readiness Card
        readiness_card = QFrame()
        readiness_card.setStyleSheet(
            "QFrame { background: #111827; border: 1px solid #1F2937; border-radius: 8px; }"
        )
        r_lay = QVBoxLayout(readiness_card)
        r_lay.setContentsMargins(8, 6, 8, 6)
        r_lay.setSpacing(3)
        r_hdr = QLabel("Engine Readiness")
        r_hdr.setStyleSheet("color: #94A3B8; font-size: 10px; font-weight: 700; border: none;")
        self.lbl_ready_sep = QLabel("")
        self.lbl_ready_stt = QLabel("")
        self.lbl_ready_tr = QLabel("")
        for lbl in (self.lbl_ready_sep, self.lbl_ready_stt, self.lbl_ready_tr):
            lbl.setStyleSheet("font-size: 11px; border: none;")
        r_lay.addWidget(r_hdr)
        r_lay.addWidget(self.lbl_ready_sep)
        r_lay.addWidget(self.lbl_ready_stt)
        r_lay.addWidget(self.lbl_ready_tr)
        lay.addWidget(readiness_card)

        lay.addStretch(1)

        # Progress bar & status
        self.lbl_status = QLabel("● Ready")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #34D399; font-size: 11px; font-weight: 600; border: none;")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(14)
        lay.addWidget(self.lbl_status)
        lay.addWidget(self.progress_bar)

        # Settings dialogs
        dlg_row = QHBoxLayout()
        btn_models = QPushButton("Models")
        btn_models.clicked.connect(self._open_model_manager)
        btn_providers = QPushButton("Providers")
        btn_providers.clicked.connect(self._open_providers_dialog)
        dlg_row.addWidget(btn_models)
        dlg_row.addWidget(btn_providers)
        lay.addLayout(dlg_row)
        return card

    def _build_design_brand_bar(self) -> QTabWidget:
        tabs = QTabWidget()
        tabs.setFixedHeight(138)

        # Tab 1: Canvas & Background
        t_canvas = QWidget()
        l_can = QHBoxLayout(t_canvas)
        self.cmb_canvas = QComboBox()
        self.cmb_canvas.addItems(["Original", "9:16", "16:9", "1:1"])
        self.cmb_canvas.currentTextChanged.connect(self._sync_design_from_controls)

        self.cmb_bg_mode = QComboBox()
        self.cmb_bg_mode.addItems(["Blur", "Colour", "Gradient"])
        self.cmb_bg_mode.currentTextChanged.connect(self._sync_design_from_controls)

        self.sld_bg_blur = QSlider(Qt.Orientation.Horizontal)
        self.sld_bg_blur.setRange(2, 60)
        self.sld_bg_blur.setValue(28)
        self.sld_bg_blur.valueChanged.connect(self._sync_design_from_controls)

        btn_bg_col = QPushButton("BG Color")
        btn_bg_col.clicked.connect(lambda: self._pick_color("bg_color"))
        btn_grad_top = QPushButton("Grad Top")
        btn_grad_top.clicked.connect(lambda: self._pick_color("grad_top"))
        btn_grad_bot = QPushButton("Grad Bottom")
        btn_grad_bot.clicked.connect(lambda: self._pick_color("grad_bot"))

        l_can.addWidget(QLabel("Canvas:"))
        l_can.addWidget(self.cmb_canvas)
        l_can.addWidget(QLabel("Background:"))
        l_can.addWidget(self.cmb_bg_mode)
        l_can.addWidget(QLabel("Blur:"))
        l_can.addWidget(self.sld_bg_blur)
        l_can.addWidget(btn_bg_col)
        l_can.addWidget(btn_grad_top)
        l_can.addWidget(btn_grad_bot)
        l_can.addStretch(1)
        tabs.addTab(t_canvas, "Canvas & Background")

        # Tab 2: Transform & Blur Box
        t_tf = QWidget()
        l_tf = QHBoxLayout(t_tf)
        self.cmb_rotate = QComboBox()
        self.cmb_rotate.addItems(["0", "90", "180", "270"])
        self.cmb_rotate.currentTextChanged.connect(self._sync_design_from_controls)
        self.chk_flip_h = QCheckBox("Flip H")
        self.chk_flip_v = QCheckBox("Flip V")
        self.chk_flip_h.toggled.connect(self._sync_design_from_controls)
        self.chk_flip_v.toggled.connect(self._sync_design_from_controls)
        btn_reset_vid = QPushButton("Reset Video Rect")
        btn_reset_vid.clicked.connect(self._reset_video_rect)

        self.chk_blur_box = QCheckBox("Blur Box (Hide Original Subs)")
        self.chk_blur_box.toggled.connect(self._sync_design_from_controls)
        self.sld_bb_blur = QSlider(Qt.Orientation.Horizontal)
        self.sld_bb_blur.setRange(4, 60)
        self.sld_bb_blur.setValue(24)
        self.sld_bb_blur.valueChanged.connect(self._sync_design_from_controls)

        l_tf.addWidget(QLabel("Rotate:"))
        l_tf.addWidget(self.cmb_rotate)
        l_tf.addWidget(self.chk_flip_h)
        l_tf.addWidget(self.chk_flip_v)
        l_tf.addWidget(btn_reset_vid)
        l_tf.addSpacing(16)
        l_tf.addWidget(self.chk_blur_box)
        l_tf.addWidget(QLabel("Blur:"))
        l_tf.addWidget(self.sld_bb_blur)
        l_tf.addStretch(1)
        tabs.addTab(t_tf, "Transform & Blur Box")

        # Tab 3: Brand & Sponsor Overlays (Text, Logo, Sponsor PiP Video)
        t_brand = QWidget()
        g_br = QGridLayout(t_brand)
        g_br.setContentsMargins(6, 4, 6, 4)
        g_br.setSpacing(6)

        # Row 0: Custom Text
        self.chk_text = QCheckBox("Text:")
        self.chk_text.toggled.connect(self._sync_design_from_controls)
        self.ed_brand_text = QLineEdit()
        self.ed_brand_text.setPlaceholderText("Khmer / English watermark text...")
        self.ed_brand_text.textChanged.connect(self._sync_design_from_controls)
        self.spn_text_size = QSpinBox()
        self.spn_text_size.setRange(14, 140)
        self.spn_text_size.setValue(40)
        self.spn_text_size.valueChanged.connect(self._sync_design_from_controls)
        btn_txt_col = QPushButton("Color")
        btn_txt_col.clicked.connect(lambda: self._pick_color("text_color"))
        self.sld_txt_blur = QSlider(Qt.Orientation.Horizontal)
        self.sld_txt_blur.setRange(0, 20)
        self.sld_txt_blur.setToolTip("Clear <-> Blur")
        self.sld_txt_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_txt_op = QSlider(Qt.Orientation.Horizontal)
        self.sld_txt_op.setRange(10, 100)
        self.sld_txt_op.setValue(100)
        self.sld_txt_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_text, 0, 0)
        g_br.addWidget(self.ed_brand_text, 0, 1)
        g_br.addWidget(self.spn_text_size, 0, 2)
        g_br.addWidget(btn_txt_col, 0, 3)
        g_br.addWidget(QLabel("Blur:"), 0, 4)
        g_br.addWidget(self.sld_txt_blur, 0, 5)
        g_br.addWidget(QLabel("Opacity:"), 0, 6)
        g_br.addWidget(self.sld_txt_op, 0, 7)

        # Row 1: Logo Image
        self.chk_logo = QCheckBox("Logo:")
        self.chk_logo.toggled.connect(self._sync_design_from_controls)
        btn_logo = QPushButton("Upload Logo (PNG/JPG/WebP)")
        btn_logo.clicked.connect(self._upload_logo)
        self.sld_logo_blur = QSlider(Qt.Orientation.Horizontal)
        self.sld_logo_blur.setRange(0, 20)
        self.sld_logo_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_logo_op = QSlider(Qt.Orientation.Horizontal)
        self.sld_logo_op.setRange(10, 100)
        self.sld_logo_op.setValue(100)
        self.sld_logo_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_logo, 1, 0)
        g_br.addWidget(btn_logo, 1, 1, 1, 3)
        g_br.addWidget(QLabel("Blur:"), 1, 4)
        g_br.addWidget(self.sld_logo_blur, 1, 5)
        g_br.addWidget(QLabel("Opacity:"), 1, 6)
        g_br.addWidget(self.sld_logo_op, 1, 7)

        # Row 2: Sponsor PiP Video
        self.chk_sponsor = QCheckBox("Sponsor PiP:")
        self.chk_sponsor.toggled.connect(self._sync_design_from_controls)
        btn_sponsor = QPushButton("Upload Sponsor Video")
        btn_sponsor.clicked.connect(self._upload_sponsor_video)
        self.chk_sp_loop = QCheckBox("Loop")
        self.chk_sp_loop.setChecked(True)
        self.chk_sp_loop.toggled.connect(self._sync_design_from_controls)
        self.sld_sp_blur = QSlider(Qt.Orientation.Horizontal)
        self.sld_sp_blur.setRange(0, 20)
        self.sld_sp_blur.valueChanged.connect(self._sync_design_from_controls)
        self.sld_sp_op = QSlider(Qt.Orientation.Horizontal)
        self.sld_sp_op.setRange(10, 100)
        self.sld_sp_op.setValue(100)
        self.sld_sp_op.valueChanged.connect(self._sync_design_from_controls)

        g_br.addWidget(self.chk_sponsor, 2, 0)
        g_br.addWidget(btn_sponsor, 2, 1, 1, 2)
        g_br.addWidget(self.chk_sp_loop, 2, 3)
        g_br.addWidget(QLabel("Blur:"), 2, 4)
        g_br.addWidget(self.sld_sp_blur, 2, 5)
        g_br.addWidget(QLabel("Opacity:"), 2, 6)
        g_br.addWidget(self.sld_sp_op, 2, 7)
        tabs.addTab(t_brand, "Brand & Sponsor Overlays")

        # Tab 4: Khmer Animated Captions (9 ASS Presets)
        t_cap = QWidget()
        l_cap = QHBoxLayout(t_cap)
        self.chk_captions = QCheckBox("Enable Captions")
        self.chk_captions.setChecked(True)
        self.chk_captions.toggled.connect(self._sync_design_from_controls)

        self.cmb_cap_style = QComboBox()
        self.cmb_cap_style.addItems(list(CAPTION_STYLES))
        self.cmb_cap_style.setCurrentText("Bold Pop")
        self.cmb_cap_style.currentTextChanged.connect(self._sync_design_from_controls)

        self.cmb_cap_font = QComboBox()
        self.cmb_cap_font.addItems(["Leelawadee UI", "Arial", "Noto Sans Khmer", "Khmer OS Battambang"])
        self.cmb_cap_font.currentTextChanged.connect(self._sync_design_from_controls)

        self.spn_cap_size = QSpinBox()
        self.spn_cap_size.setRange(20, 140)
        self.spn_cap_size.setValue(52)
        self.spn_cap_size.valueChanged.connect(self._sync_design_from_controls)

        self.spn_words_cue = QSpinBox()
        self.spn_words_cue.setRange(1, 10)
        self.spn_words_cue.setValue(4)
        self.spn_words_cue.valueChanged.connect(self._sync_design_from_controls)

        btn_cap_prim = QPushButton("Primary")
        btn_cap_prim.clicked.connect(lambda: self._pick_color("cap_primary"))
        btn_cap_hi = QPushButton("Highlight")
        btn_cap_hi.clicked.connect(lambda: self._pick_color("cap_highlight"))

        l_cap.addWidget(self.chk_captions)
        l_cap.addWidget(QLabel("Style:"))
        l_cap.addWidget(self.cmb_cap_style)
        l_cap.addWidget(QLabel("Font:"))
        l_cap.addWidget(self.cmb_cap_font)
        l_cap.addWidget(QLabel("Size:"))
        l_cap.addWidget(self.spn_cap_size)
        l_cap.addWidget(QLabel("Words/cue:"))
        l_cap.addWidget(self.spn_words_cue)
        l_cap.addWidget(btn_cap_prim)
        l_cap.addWidget(btn_cap_hi)
        l_cap.addStretch(1)
        tabs.addTab(t_cap, "Khmer Captions (9 Styles)")

        # Tab 5: Saved Design/Brand/Voice Presets
        t_pre = QWidget()
        l_pre = QHBoxLayout(t_pre)
        self.cmb_presets = QComboBox()
        btn_apply_pre = QPushButton("Load Preset")
        btn_apply_pre.clicked.connect(self._load_selected_preset)
        btn_save_pre = QPushButton("Save Current as Preset")
        btn_save_pre.clicked.connect(self._save_current_preset)
        btn_del_pre = QPushButton("Delete Preset")
        btn_del_pre.clicked.connect(self._delete_selected_preset)
        l_pre.addWidget(QLabel("Saved Preset:"))
        l_pre.addWidget(self.cmb_presets, 1)
        l_pre.addWidget(btn_apply_pre)
        l_pre.addWidget(btn_save_pre)
        l_pre.addWidget(btn_del_pre)
        tabs.addTab(t_pre, "Presets")
        return tabs

    def _build_batch_queue_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        bar = QHBoxLayout()
        btn_add = QPushButton("Add Videos to Queue")
        btn_add.clicked.connect(self._add_batch_videos)
        btn_clear = QPushButton("Clear Queue")
        btn_clear.clicked.connect(self._clear_batch_queue)
        self.cmb_batch_preset = QComboBox()
        btn_run_batch = QPushButton("Run Batch Queue")
        btn_run_batch.setStyleSheet("QPushButton { background: #0284C7; color: #FFF; font-weight: 700; padding: 5px 14px; border-radius: 5px; }")
        btn_run_batch.clicked.connect(self._run_batch_queue)

        bar.addWidget(btn_add)
        bar.addWidget(btn_clear)
        bar.addWidget(QLabel("Apply Preset:"))
        bar.addWidget(self.cmb_batch_preset)
        bar.addStretch(1)
        bar.addWidget(btn_run_batch)
        lay.addLayout(bar)

        self.tbl_batch = QTableWidget(0, 4)
        self.tbl_batch.setHorizontalHeaderLabels(["Video File", "Preset", "Status", "Detail"])
        self.tbl_batch.verticalHeader().setVisible(False)
        self.tbl_batch.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_batch.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl_batch, 1)
        return w

    def _build_log_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        btn_clr = QPushButton("Clear Log")
        btn_clr.clicked.connect(self.txt_log.clear)
        lay.addWidget(self.txt_log, 1)
        lay.addWidget(btn_clr, 0, Qt.AlignmentFlag.AlignRight)
        return w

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
            self.cmb_voice_mode.addItem("Mix Both (Andrew + Ava)", "dual")
            self.cmb_voice_mode.addItem("Male — Andrew", "male_only")
            self.cmb_voice_mode.addItem("Female — Ava", "female_only")
        else:
            self.cmb_voice_mode.addItem("Mix Both (Piseth + Sreymom)", "dual")
            self.cmb_voice_mode.addItem("Male — Piseth", "male_only")
            self.cmb_voice_mode.addItem("Female — Sreymom", "female_only")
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

    def _on_canvas_layer_rect_changed(self, layer_id: str, nrect: NormalizedRect) -> None:
        d = self.project.design
        if layer_id == "video":
            d.transform.rect = nrect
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
        shutil.copy2(path, dest)
        self.project.design.sponsor_video.video_path = str(dest)
        self.chk_sponsor.setChecked(True)
        self._sync_design_from_controls()
        self._log(f"Uploaded sponsor PiP video -> {dest}")

    def _sync_preview_time(self, ts: float) -> None:
        # Keep caption preview synced to segment at scrubbed timestamp on the Original Editor
        for seg in self.project.segments:
            if seg.start <= ts <= seg.end:
                self.preview_original.set_sample_caption(seg.translated_text or seg.source_text)
                break

    def _on_segment_selected(self, row: int) -> None:
        if 0 <= row < len(self.project.segments):
            seg = self.project.segments[row]
            self.preview_original.set_sample_caption(seg.translated_text or seg.source_text)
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

    def _apply_loaded_project(self, loaded: ProjectState) -> None:
        self.project = loaded
        if loaded.source_video and Path(loaded.source_video).exists():
            self.lbl_video_name.setText(
                f"{Path(loaded.source_video).name} ({loaded.width}×{loaded.height}, {loaded.duration:.1f}s)"
            )
            self.preview_original.load_video(loaded.source_video, loaded.width, loaded.height, loaded.duration)
            self.preview_original.apply_design(loaded.design)
        else:
            self.lbl_video_name.setText(loaded.name or "No video loaded")
            self.preview_original.clear_video()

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
        self.dubbing_table.set_segments([])

    def _open_saved_project_picker(self) -> None:
        """Modern SQLite3 Project History dialog with Open, Remove Selected, and Clear All History."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Project History (SQLite3) — Dub by OP")
        dlg.setFixedSize(720, 440)

        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hdr = QLabel("Saved Projects History")
        hdr.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        sub = QLabel("Double-click a project to open, or remove old project history & cached workspaces.")
        sub.setStyleSheet("color: #94A3B8; font-size: 12px;")
        lay.addWidget(hdr)
        lay.addWidget(sub)

        tbl = QTableWidget(0, 3, dlg)
        tbl.setHorizontalHeaderLabels(["Project Name", "Last Updated", "Source Video"])
        tbl.verticalHeader().setVisible(False)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setAlternatingRowColors(True)
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        tbl.setColumnWidth(1, 150)
        lay.addWidget(tbl, 1)

        projects_ref: list[dict] = []

        def _reload_table() -> None:
            projects_ref.clear()
            projects_ref.extend(self.project_store.list_projects())
            tbl.setRowCount(len(projects_ref))
            for r, p in enumerate(projects_ref):
                tbl.setItem(r, 0, QTableWidgetItem(p["name"]))
                tbl.setItem(r, 1, QTableWidgetItem(p["updated_at"]))
                tbl.setItem(r, 2, QTableWidgetItem(Path(p["source_video"]).name if p["source_video"] else "—"))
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
            ans = QMessageBox.question(
                dlg,
                "Remove History",
                f"Delete saved project '{proj['name']}' and its temporary workspace files?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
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
            ans = QMessageBox.question(
                dlg,
                "Clear All History",
                f"Remove ALL {len(projects_ref)} saved project(s) from SQLite3 history and delete their temporary workspaces?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            self._reset_empty_workspace()
            self.settings.last_project_id = ""
            self.settings.save(self.paths.settings_file)
            removed = self.project_store.clear_all_projects(delete_files=True)
            self._log(f"Cleared all project history ({removed} project(s) removed).")
            _reload_table()

        btn_row = QHBoxLayout()
        btn_remove = QPushButton("Remove Selected")
        btn_remove.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_remove.setStyleSheet(
            "QPushButton { background: #3F1D2B; color: #FDA4AF; border: 1px solid #881337; border-radius: 6px; padding: 6px 12px; font-weight: 600; }"
            "QPushButton:hover { background: #881337; color: #FFFFFF; }"
        )
        btn_remove.clicked.connect(_remove_selected)

        btn_clear = QPushButton("Clear All History")
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.setStyleSheet(
            "QPushButton { background: #1E293B; color: #FCA5A5; border: 1px solid #7F1D1D; border-radius: 6px; padding: 6px 12px; }"
            "QPushButton:hover { background: #7F1D1D; color: #FFFFFF; }"
        )
        btn_clear.clicked.connect(_clear_all)

        btn_open = QPushButton("Open Project")
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.setStyleSheet(
            "QPushButton { background: #0284C7; color: #FFFFFF; border-radius: 6px; padding: 6px 16px; font-weight: 700; }"
            "QPushButton:hover { background: #0369A1; }"
        )
        btn_open.clicked.connect(_open_selected)

        btn_close = QPushButton("Close")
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
        name, ok = QInputDialog.getText(self, "Save Design/Brand/Voice Preset", "Preset Name:")
        if not ok or not name.strip():
            return
        male_v, female_v = self._resolved_voices()
        self.project_store.save_preset(
            name=name.strip(),
            design=self.project.design,
            male_voice=male_v,
            female_voice=female_v,
            target_language=str(self.cmb_tgt_lang.currentData() or "km"),
        )
        self._refresh_preset_dropdowns()
        self._log(f"Saved studio preset: {name.strip()}")

    def _load_selected_preset(self) -> None:
        name = self.cmb_presets.currentText()
        if not name:
            return
        data = self.project_store.load_preset(name)
        if not data:
            return
        self.project.design = data["design"]  # type: ignore[assignment]
        self.preview_original.apply_design(self.project.design)
        self._log(f"Loaded studio preset: {name}")

    def _delete_selected_preset(self) -> None:
        name = self.cmb_presets.currentText()
        if name:
            self.project_store.delete_preset(name)
            self._refresh_preset_dropdowns()

    def _set_status(self, text: str, state: str = "ready") -> None:
        colors = {
            "ready": "#34D399",
            "busy": "#38BDF8",
            "done": "#34D399",
            "warn": "#FBBF24",
        }
        col = colors.get(state, "#94A3B8")
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {col}; font-size: 11px; font-weight: 600; border: none;")

    # ------------------------------------------------------------------ Background Task Runner
    def _start_worker(self, fn: Callable, on_success: Callable[[object], None]) -> None:
        if self._active_worker is not None and self._active_worker.isRunning():
            QMessageBox.information(self, "Busy", "Another studio task is currently running.")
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
        ):
            btn.setEnabled(not busy)

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(max(0, min(100, pct)))
        self._set_status(f"● {msg}", "busy")
        self._log(msg)

    def _on_worker_done(self, result: object, cb: Callable[[object], None]) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(100)
        self._set_status("✓ Completed", "done")
        cb(result)
        self._auto_save_project()

    def _on_worker_failed(self, friendly_msg: str, technical_details: str) -> None:
        self._set_busy(False)
        self._set_status("▲ Action required", "warn")
        # Preserve and display any partial progress (e.g. 80% completed Edge TTS clips)
        if self.project.segments:
            self.dubbing_table.set_segments(self.project.segments)
            self._auto_save_project()
        self._log(f"ERROR: {friendly_msg}")
        self._show_friendly_error("Unable to Complete Action", friendly_msg, technical_details)

    def _show_friendly_error(self, title: str, message: str, technical_details: str = "") -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(f"{APP_NAME} — {title}")
        box.setText(message)
        if technical_details:
            box.setDetailedText(technical_details)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.exec()

    def _refresh_readiness_badges(self) -> None:
        if not hasattr(self, "lbl_ready_sep"):
            return
        sep_ok = self.model_manager.is_installed(self.settings.active_separator_model)
        stt_ok = self.model_manager.is_installed(self.settings.active_stt_model)
        prov = self.settings.active_translation_provider
        tr_hint = f"Add {prov.capitalize()} key"
        if prov == "google_translate":
            tr_ok = True
        elif prov == "web_gemini":
            tr_ok = True
        elif prov == "local_web_api":
            active_slots = self.local_server.active_slot_count() if self.local_server else 0
            tr_ok = active_slots > 0
            tr_hint = "Login Web Slot"
        elif prov == "offline_qwen3":
            tr_ok = self.model_manager.is_installed("qwen3-4b-gguf")
            tr_hint = "Download Qwen3"
        else:
            tr_ok = len(self.key_pool.store.get_keys(prov)) > 0

        def _fmt(name: str, ok: bool, hint: str) -> tuple[str, str]:
            if ok:
                return f"● {name}: Ready", "color: #34D399; font-size: 11px; border: none;"
            return f"○ {name}: {hint}", "color: #FBBF24; font-size: 11px; border: none;"

        t1, s1 = _fmt("Vocals", sep_ok, "Download in Models")
        t2, s2 = _fmt("STT", stt_ok, "Download in Models")
        t3, s3 = _fmt("Translate", tr_ok, tr_hint)
        self.lbl_ready_sep.setText(t1)
        self.lbl_ready_sep.setStyleSheet(s1)
        self.lbl_ready_stt.setText(t2)
        self.lbl_ready_stt.setStyleSheet(s2)
        self.lbl_ready_tr.setText(t3)
        self.lbl_ready_tr.setStyleSheet(s3)

    def _ensure_model_ready(self, model_id: str, step_num: int, feature_name: str) -> bool:
        """Proactively guide users to download a missing AI model instead of throwing a raw traceback."""
        if self.model_manager.is_installed(model_id):
            return True

        spec = self.model_manager.get_spec(model_id)
        model_label = spec.name if spec else model_id
        size_hint = f" (~{spec.size_mb} MB)" if spec else ""

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(f"{APP_NAME} — Setup Required")
        box.setText(f"<b>{model_label}</b>{size_hint} is required for {feature_name}.")
        box.setInformativeText(
            "This model is downloaded on demand so the base installer stays lightweight. "
            "Click 'Download Now' to install it automatically — progress is resumable anytime."
        )
        btn_dl = box.addButton("Download Now", QMessageBox.ButtonRole.AcceptRole)
        btn_mgr = box.addButton("Open Model Manager", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_dl:
            self._open_model_manager(initial_step=step_num, auto_download_model_id=model_id)
            return self.model_manager.is_installed(model_id)
        if clicked == btn_mgr:
            self._open_model_manager(initial_step=step_num)
            return self.model_manager.is_installed(model_id)
        return False

    def _resolve_translation_params(self, prov: str) -> tuple[str, str]:
        if prov == "local_web_api":
            return self.settings.local_web_model, self.settings.local_web_base_url
        if prov == "gemini":
            return self.settings.gemini_model, self.settings.custom_openai_base_url
        if prov == "openai":
            return self.settings.openai_model, "https://api.openai.com/v1"
        return self.settings.custom_openai_model, self.settings.custom_openai_base_url

    def _ensure_provider_ready(self) -> bool:
        prov = self.settings.active_translation_provider
        if prov in ("google_translate", "web_gemini"):
            return True
        if prov == "local_web_api":
            if self.local_server is not None and not self.local_server.is_running:
                self.local_server.start()
            if self.local_server is not None and self.local_server.active_slot_count() > 0:
                return True
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle(f"{APP_NAME} — Web Account Required")
            box.setText("No active account slot is logged into the Local Web API Server.")
            box.setInformativeText(
                "Open Providers → Web Accounts (15) to log into at least one isolated slot (gemini_acc_0..gemini_acc_14)."
            )
            btn_open = box.addButton("Open Web Accounts", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() == btn_open:
                self._open_providers_dialog(initial_page=1)
                return self.local_server is not None and self.local_server.active_slot_count() > 0
            return False
        if prov == "offline_qwen3":
            return self._ensure_model_ready("qwen3-4b-gguf", step_num=3, feature_name="Offline Translation")
        if self.key_pool.store.get_keys(prov):
            return True

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(f"{APP_NAME} — API Key Required")
        box.setText(f"No API key is configured for <b>{prov.upper()}</b>.")
        box.setInformativeText(
            "Add one or more API keys in Providers (saved securely in Windows Credential Manager), "
            "or switch to Google Translate (Free / No Key)."
        )
        btn_open = box.addButton("Open Providers", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() == btn_open:
            self._open_providers_dialog()
            new_prov = self.settings.active_translation_provider
            if new_prov == "local_web_api":
                return self.local_server is not None and self.local_server.active_slot_count() > 0
            return new_prov == "google_translate" or len(self.key_pool.store.get_keys(new_prov)) > 0
        return False

    # ------------------------------------------------------------------ Pipeline Steps
    def _run_separation(self) -> None:
        if not self.project.extracted_audio:
            self._show_friendly_error("No Video Loaded", "Please click 'Import Video' first before separating vocals.")
            return
        model_id = self.settings.active_separator_model
        if not self._ensure_model_ready(model_id, step_num=2, feature_name="Vocal / BGM Separation"):
            return

        ws = self.project_store.project_workspace(self.project.id)
        model_dir = self.model_manager.model_dir(model_id)

        def _work(cb):
            return self.separator.separate(
                Path(self.project.extracted_audio),
                ws / "stems",
                model_id=model_id,
                model_dir=model_dir,
                progress_cb=cb,
            )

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

        speech_audio = self.project.active_speech_audio()
        stt_dir = self.model_manager.model_dir(stt_model)
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        src_lang = self.cmb_src_lang.currentText()
        voice_mode = self._current_voice_mode()
        auto_gender = self.chk_auto_gender.isChecked()
        male_v, female_v = self._resolved_voices()

        def _work(cb):
            if stt_model.startswith("whisper-"):
                segs = self.stt_whisper.transcribe(
                    speech_audio, model_id=stt_model, model_dir=stt_dir, language=src_lang, progress_cb=cb
                )
            else:
                segs = self.stt_sensevoice.transcribe(
                    speech_audio, model_dir=stt_dir, language=src_lang, progress_cb=cb
                )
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
            return segs

        def _done(segs):
            self.project.segments = segs  # type: ignore[assignment]
            self.dubbing_table.set_voices(male_v, female_v)
            self.dubbing_table.set_segments(self.project.segments)

        self._start_worker(_work, _done)

    def _run_auto_detect_gender(self) -> None:
        if not self.project.segments or not self.project.active_speech_audio():
            self._show_friendly_error("No Segments Yet", "Transcribe the video first to run Male/Female detection.")
            return
        speech_audio = self.project.active_speech_audio()
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        male_v, female_v = self._resolved_voices()

        def _work(cb):
            return self.gender_engine.detect_for_segments(
                speech_audio,
                self.project.segments,
                model_id=gender_model,
                model_dir=gender_dir,
                male_voice=male_v,
                female_voice=female_v,
                progress_cb=cb,
            )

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
            return self.translator.translate_segments(
                self.project.segments,
                provider=prov,
                target_lang=target,
                model=model,
                custom_base_url=base_url,
                offline_gguf_path=gguf,
                progress_cb=cb,
            )

        self._start_worker(_work, lambda segs: self.dubbing_table.set_segments(segs))

    def _run_generate_all_tts(self) -> None:
        if not self.project.segments:
            self._show_friendly_error("No Segments Yet", "Transcribe and translate your video before generating dubbing audio.")
            return
        self._apply_voice_mode_to_segments(self.project.segments)
        ws = self.project_store.project_workspace(self.project.id)
        male_v, female_v = self._resolved_voices()
        target = str(self.cmb_tgt_lang.currentData() or "km")

        def _work(cb):
            return self.tts_engine.synthesize_segments(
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
            self._log(f"Edge TTS batch complete ({rate * 100:.1f}% success) -> {run_dir}")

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

        if do_sep and not self._ensure_model_ready(sep_model, step_num=2, feature_name="Vocal / BGM Separation"):
            return
        if not self._ensure_model_ready(stt_model, step_num=1, feature_name="Speech-to-Text Transcription"):
            return
        if self.settings.active_translation_provider == "web_gemini":
            self._show_friendly_error(
                "Web Gemini Chat Mode",
                "Web Gemini Chat uses copy/paste in your browser, so run Step 2 (Transcribe), click 'Web Gemini Chat' to translate, then click Step 4 (Generate Edge TTS).",
            )
            return
        if not self._ensure_provider_ready():
            return

        ws = self.project_store.project_workspace(self.project.id)
        sep_dir = self.model_manager.model_dir(sep_model)
        stt_dir = self.model_manager.model_dir(stt_model)
        gender_model = self.settings.active_gender_model
        gender_dir = self.model_manager.model_dir(gender_model)
        src_lang = self.cmb_src_lang.currentText()
        target_lang = str(self.cmb_tgt_lang.currentData() or "km")
        voice_mode = self._current_voice_mode()
        auto_gender = self.chk_auto_gender.isChecked()
        male_v, female_v = self._resolved_voices()
        prov = self.settings.active_translation_provider
        tr_model, tr_base_url = self._resolve_translation_params(prov)
        gguf = self.model_manager.model_dir("qwen3-4b-gguf") / "Qwen3-4B-Q4_K_M.gguf"

        def _work(cb):
            vocals_path = self.project.vocals_wav
            bgm_path = self.project.bgm_wav

            # If we already have translated segments (e.g. resuming after partial Edge TTS), skip straight to finishing TTS!
            already_translated = (
                bool(self.project.segments)
                and all((s.translated_text or "").strip() for s in self.project.segments)
            )
            if already_translated:
                segs = self.project.segments
                self._apply_voice_mode_to_segments(segs)
                cb(50, f"Auto Dub Resume: keeping {len(segs)} translated lines, finishing Edge TTS...")
                run_dir, rate = self.tts_engine.synthesize_segments(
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

            speech_audio = vocals_path or self.project.extracted_audio

            # Step 2: Transcribe + Auto-Gender (22% -> 52%)
            cb(24, "Auto Dub [2/4]: Transcribing speech...")
            if stt_model.startswith("whisper-"):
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
                self.gender_engine.detect_for_segments(
                    speech_audio,
                    segs,
                    model_id=gender_model,
                    model_dir=gender_dir,
                    male_voice=male_v,
                    female_voice=female_v,
                    progress_cb=lambda p, m: cb(44 + int(p * 0.08), f"[2/4] {m}"),
                )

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

            # Step 4: Generate Edge TTS (74% -> 100%)
            cb(75, "Auto Dub [4/4]: Synthesizing dubbed voice track...")
            run_dir, rate = self.tts_engine.synthesize_segments(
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
                self._audio_player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
                self._audio_out.setVolume(0.95)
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
            QMessageBox.information(self, "Export Complete", f"Saved dubbed video:\n{mp4_path}")

        self._start_worker(_work, _done)

    # ------------------------------------------------------------------ Batch Queue
    def _add_batch_videos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Videos for Batch Queue", "", "Videos (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        preset = self.cmb_batch_preset.currentText() or "Current Studio Design"
        for f in files:
            out = str(Path(f).with_name(f"{Path(f).stem}_dubbed.mp4"))
            self.batch_jobs.append(BatchJob(video_path=f, output_path=out, preset_name=preset))
        self._refresh_batch_table()

    def _clear_batch_queue(self) -> None:
        self.batch_jobs.clear()
        self._refresh_batch_table()

    def _refresh_batch_table(self) -> None:
        self.tbl_batch.setRowCount(len(self.batch_jobs))
        for r, job in enumerate(self.batch_jobs):
            self.tbl_batch.setItem(r, 0, QTableWidgetItem(Path(job.video_path).name))
            self.tbl_batch.setItem(r, 1, QTableWidgetItem(job.preset_name))
            self.tbl_batch.setItem(r, 2, QTableWidgetItem(job.status))
            self.tbl_batch.setItem(r, 3, QTableWidgetItem(job.message))

    def _run_batch_queue(self) -> None:
        if not self.batch_jobs:
            self._show_friendly_error("Empty Queue", "Add one or more videos to the Batch Queue first.")
            return
        if not self._ensure_model_ready(self.settings.active_stt_model, step_num=1, feature_name="Batch Speech-to-Text"):
            return
        if not self._ensure_provider_ready():
            return

        def _work(cb):
            total = len(self.batch_jobs)
            for idx, job in enumerate(self.batch_jobs):
                job.status = "running"
                cb(int(idx / total * 100), f"[Batch {idx + 1}/{total}] Processing {Path(job.video_path).name}...")
                try:
                    design = self.project.design
                    male_v, female_v = self._resolved_voices()
                    target_lang = str(self.cmb_tgt_lang.currentData() or "km")
                    if job.preset_name != "Current Studio Design":
                        loaded = self.project_store.load_preset(job.preset_name)
                        if loaded:
                            design = loaded["design"]  # type: ignore[assignment]
                            male_v = str(loaded["male_voice"])
                            female_v = str(loaded["female_voice"])
                            target_lang = str(loaded["target_language"])

                    info = probe_media(job.video_path, custom_ffmpeg=self.settings.ffmpeg_custom_path)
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
                    raw_wav = extract_audio_wav(job.video_path, str(ws / "audio" / "original.wav"))
                    speech_wav = str(raw_wav)
                    bgm_wav: Optional[Path] = None

                    if self.chk_sep.isChecked() and self.model_manager.is_installed(self.settings.active_separator_model):
                        sep_res = self.separator.separate(
                            raw_wav,
                            ws / "stems",
                            self.settings.active_separator_model,
                            self.model_manager.model_dir(self.settings.active_separator_model),
                        )
                        speech_wav = str(sep_res.vocals_wav)
                        bgm_wav = sep_res.bgm_wav

                    stt_id = self.settings.active_stt_model
                    stt_dir = self.model_manager.model_dir(stt_id)
                    if stt_id.startswith("whisper-"):
                        segs = self.stt_whisper.transcribe(speech_wav, stt_id, stt_dir, self.cmb_src_lang.currentText())
                    else:
                        segs = self.stt_sensevoice.transcribe(speech_wav, stt_dir, self.cmb_src_lang.currentText())

                    voice_mode = self._current_voice_mode()
                    if voice_mode in ("male_only", "female_only"):
                        forced = "male" if voice_mode == "male_only" else "female"
                        v_id = male_v if forced == "male" else female_v
                        for s in segs:
                            s.gender = forced
                            s.voice_id = v_id
                            s.gender_source = "forced"
                            s.gender_confidence = 1.0
                    else:
                        self.gender_engine.detect_for_segments(
                            speech_wav,
                            segs,
                            model_id=self.settings.active_gender_model,
                            model_dir=self.model_manager.model_dir(self.settings.active_gender_model),
                            male_voice=male_v,
                            female_voice=female_v,
                        )
                    prov = self.settings.active_translation_provider
                    tr_model, tr_base_url = self._resolve_translation_params(prov)
                    self.translator.translate_segments(
                        segs,
                        provider=prov,
                        target_lang=target_lang,
                        model=tr_model,
                        custom_base_url=tr_base_url,
                        offline_gguf_path=self.model_manager.model_dir("qwen3-4b-gguf") / "Qwen3-4B-Q4_K_M.gguf",
                    )
                    self.tts_engine.synthesize_segments(segs, ws / "dub", male_v, female_v, target_lang)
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
                    )
                    job.status = "done"
                    job.message = f"Saved {Path(job.output_path).name}"
                except Exception as exc:
                    job.status = "error"
                    job.message = str(exc)[:180]
            cb(100, "Batch queue complete.")
            return True

        self._start_worker(_work, lambda _: self._refresh_batch_table())

    # ------------------------------------------------------------------ Dialogs & Logging
    def _on_background_model_downloaded(self, model_id: str) -> None:
        self._log(f"Model download complete: {model_id}")
        self._refresh_readiness_badges()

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
        dlg = ProvidersDialog(
            self.settings,
            self.paths,
            self.key_pool,
            self,
            local_server=self.local_server,
            initial_page=initial_page,
        )
        dlg.exec()
        self._refresh_readiness_badges()

    def _log(self, text: str) -> None:
        if hasattr(self, "txt_log"):
            self.txt_log.append(text)
        logger.info("%s", text)

    def closeEvent(self, event) -> None:
        self._auto_save_project()
        if hasattr(self, "model_downloads") and self.model_downloads is not None:
            self.model_downloads.cancel_all()
        if self.local_server is not None:
            self.local_server.stop()
        GLOBAL_MEMORY_REGISTRY.unload_all()
        super().closeEvent(event)
