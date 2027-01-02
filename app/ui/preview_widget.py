# app/ui/preview_widget.py
"""Interactive QGraphicsView video canvas with normalized 0..1 drag/corner-resize handles and zero pillarbox/letterbox bars."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Dict, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsBlurEffect,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    FluentIcon,
    PushButton,
    Slider,
    StrongBodyLabel,
    ToolButton,
    ToolTipFilter,
    ToolTipPosition,
)

from app.core.media_utils import extract_video_frame_rgb
from app.core.models import CANVAS_PRESETS, DesignConfig, NormalizedRect
from app.engines.exporter import chunk_caption_cues, wrap_caption_cue_to_width

HANDLE_SIZE = 14.0


def rgb_array_to_pixmap(rgb: np.ndarray) -> QPixmap:
    h, w, ch = rgb.shape
    img = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(img)


class InteractiveLayerItem(QGraphicsObject):
    """Draggable, 4-corner-resizable overlay box synced to normalized 0..1 coordinates."""

    rectChanged = Signal(str, object)  # (layer_id, NormalizedRect)

    def __init__(
        self,
        layer_id: str,
        label: str,
        accent_color: str,
        canvas_w: float,
        canvas_h: float,
        interactive: bool = True,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.label = label
        self.accent = QColor(accent_color)
        self.canvas_w = max(1.0, canvas_w)
        self.canvas_h = max(1.0, canvas_h)
        self.interactive = interactive
        self._rect = QRectF(0, 0, 200, 120)
        self._active_handle: Optional[str] = None
        self._drag_start_scene: Optional[QPointF] = None
        self._drag_start_rect: Optional[QRectF] = None
        self._pixmap: Optional[QPixmap] = None
        self._text: str = ""
        self._text_color: QColor = QColor("#FFFFFF")
        self._outline_color: QColor = QColor("#000000")
        self._font_family: str = "Leelawadee UI"
        self._font_size: int = 44
        self._is_blur_box: bool = False
        self._rotate_deg: int = 0
        self._flip_h: bool = False
        self._flip_v: bool = False
        self._fast_mode: bool = False
        self._blur_effect: Optional[QGraphicsBlurEffect] = None

        self.setAcceptHoverEvents(interactive)
        if interactive:
            self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setCursor(Qt.CursorShape.OpenHandCursor if interactive else Qt.CursorShape.ArrowCursor)

    def set_canvas_size(self, w: float, h: float) -> None:
        self.canvas_w = max(1.0, w)
        self.canvas_h = max(1.0, h)

    def set_normalized_rect(self, nrect: NormalizedRect) -> None:
        c = nrect.clamped()
        self.prepareGeometryChange()
        self._rect = QRectF(
            c.x * self.canvas_w,
            c.y * self.canvas_h,
            c.w * self.canvas_w,
            c.h * self.canvas_h,
        )
        self.update()

    def normalized_rect(self) -> NormalizedRect:
        return NormalizedRect(
            x=self._rect.x() / self.canvas_w,
            y=self._rect.y() / self.canvas_h,
            w=self._rect.width() / self.canvas_w,
            h=self._rect.height() / self.canvas_h,
        ).clamped()

    def set_pixmap(
        self,
        pixmap: Optional[QPixmap],
        rotate_deg: int = 0,
        flip_h: bool = False,
        flip_v: bool = False,
        fast_mode: bool = False,
    ) -> None:
        self._pixmap = pixmap
        self._rotate_deg = rotate_deg
        self._flip_h = flip_h
        self._flip_v = flip_v
        self._fast_mode = fast_mode
        self.update()

    def set_text_style(
        self,
        text: str,
        font_family: str,
        font_size: int,
        color_hex: str,
        outline_hex: str = "#000000",
    ) -> None:
        self._text = text
        self._font_family = font_family or "Leelawadee UI"
        self._font_size = max(12, int(font_size))
        self._text_color = QColor(color_hex or "#FFFFFF")
        self._outline_color = QColor(outline_hex or "#000000")
        self.update()

    def set_blur_box_mode(self, enabled: bool) -> None:
        self._is_blur_box = enabled
        self.update()

    def set_visual_blur(self, radius: float) -> None:
        if radius > 0.1:
            if self._blur_effect is None:
                self._blur_effect = QGraphicsBlurEffect()
                self.setGraphicsEffect(self._blur_effect)
            self._blur_effect.setBlurRadius(float(radius) * 1.4)
        else:
            if self._blur_effect is not None:
                self.setGraphicsEffect(None)
                self._blur_effect = None

    def _pill_height(self) -> float:
        return max(26.0, self.canvas_h * 0.028)

    def _handle_size(self) -> float:
        """Proportional visual handle size (~10-13 screen px across 720p/1080p/vertical canvases)."""
        return max(28.0, min(self.canvas_w, self.canvas_h) * 0.042)

    def _hit_margin(self) -> float:
        """Generous invisible grab radius around corners & edges so handles are effortless to drag."""
        return self._handle_size() * 0.95

    def boundingRect(self) -> QRectF:
        m = max(self._hit_margin() + 6.0, 24.0)
        top_pad = max(m, self._pill_height() + 12.0)
        return self._rect.adjusted(-m, -top_pad, m, m)

    def _corner_rects(self, scale: float = 1.0) -> Dict[str, QRectF]:
        r = self._rect
        hs = self._handle_size() * scale
        half = hs * 0.5
        return {
            "tl": QRectF(r.left() - half, r.top() - half, hs, hs),
            "tr": QRectF(r.right() - half, r.top() - half, hs, hs),
            "bl": QRectF(r.left() - half, r.bottom() - half, hs, hs),
            "br": QRectF(r.right() - half, r.bottom() - half, hs, hs),
        }

    def _edge_rects(self, scale: float = 1.0) -> Dict[str, QRectF]:
        r = self._rect
        hs = self._handle_size()
        long_len = min(hs * 1.45, max(hs * 0.7, r.width() * 0.25)) * scale
        long_v = min(hs * 1.45, max(hs * 0.7, r.height() * 0.25)) * scale
        thick = hs * 0.45 * scale
        cx = r.center().x()
        cy = r.center().y()
        out: Dict[str, QRectF] = {}
        if r.width() >= hs * 2.4:
            out["t"] = QRectF(cx - long_len * 0.5, r.top() - thick * 0.5, long_len, thick)
            out["b"] = QRectF(cx - long_len * 0.5, r.bottom() - thick * 0.5, long_len, thick)
        if r.height() >= hs * 2.4:
            out["l"] = QRectF(r.left() - thick * 0.5, cy - long_v * 0.5, thick, long_v)
            out["r"] = QRectF(r.right() - thick * 0.5, cy - long_v * 0.5, thick, long_v)
        return out

    def _hit_test_handle(self, pos: QPointF) -> Optional[str]:
        # Corners have top priority with generous 1.85x invisible grab zone
        for name, hr in self._corner_rects(scale=1.85).items():
            if hr.contains(pos):
                return name
        for name, hr in self._edge_rects(scale=1.9).items():
            if hr.contains(pos):
                return name
        return None

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, not self._fast_mode)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._fast_mode)
        r = self._rect

        if self._is_blur_box:
            painter.fillRect(r, QColor(15, 23, 42, 165))
            pen = QPen(QColor("#38BDF8"), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(r)
        elif self._pixmap is not None and not self._pixmap.isNull():
            pm = self._pixmap
            if self._rotate_deg or self._flip_h or self._flip_v:
                tf = QTransform()
                if self._flip_h:
                    tf.scale(-1.0, 1.0)
                if self._flip_v:
                    tf.scale(1.0, -1.0)
                if self._rotate_deg:
                    tf.rotate(self._rotate_deg)
                xform_mode = (
                    Qt.TransformationMode.FastTransformation
                    if self._fast_mode
                    else Qt.TransformationMode.SmoothTransformation
                )
                pm = pm.transformed(tf, xform_mode)
            pw = max(1.0, float(pm.width()))
            ph = max(1.0, float(pm.height()))
            rw = max(2.0, r.width())
            rh = max(2.0, r.height())
            scale = min(rw / pw, rh / ph)
            draw_w = pw * scale
            draw_h = ph * scale
            px = r.x() + (rw - draw_w) * 0.5
            py = r.y() + (rh - draw_h) * 0.5
            painter.drawPixmap(QRectF(px, py, draw_w, draw_h), pm, QRectF(0.0, 0.0, pw, ph))
        elif self._text:
            font = QFont(self._font_family)
            font.setPixelSize(max(14, int(self._font_size)))
            font.setBold(True)
            painter.setFont(font)
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            # Crisp proportional outline matching export calibration
            off = max(2, int(round(self._font_size * 0.05)))
            painter.setPen(self._outline_color)
            for dx, dy in ((-off, -off), (off, -off), (-off, off), (off, off), (0, off)):
                painter.drawText(r.translated(dx, dy), flags, self._text)
            painter.setPen(self._text_color)
            painter.drawText(r, flags, self._text)
        else:
            painter.fillRect(r, QColor(self.accent.red(), self.accent.green(), self.accent.blue(), 40))

        # Interactive selection border & large 8-point resize handles (4 corners + 4 edges)
        if self.interactive and (self.isSelected() or self._active_handle is not None):
            hs = self._handle_size()
            stroke_w = max(2.5, hs * 0.11)
            pen = QPen(self.accent, stroke_w)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(r)

            # Proportional tag pill
            pill_h = self._pill_height()
            pill_w = min(r.width(), max(130.0, self.canvas_w * 0.24))
            tag_rect = QRectF(r.left(), max(0.0, r.top() - pill_h - 4.0), pill_w, pill_h)
            painter.fillRect(tag_rect, self.accent)
            painter.setPen(QColor("#0B1120"))
            tf_font = QFont("Segoe UI")
            tf_font.setPixelSize(max(12, int(pill_h * 0.56)))
            tf_font.setBold(True)
            painter.setFont(tf_font)
            painter.drawText(tag_rect.adjusted(8, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter, self.label)

            # Edge pill handles (top, bottom, left, right)
            hovered_h = getattr(self, "_hover_handle", None)
            for name, e_rect in self._edge_rects().items():
                is_hot = (name == hovered_h) or (name == self._active_handle)
                painter.setBrush(QBrush(self.accent if is_hot else QColor("#FFFFFF")))
                painter.setPen(QPen(QColor("#0B1120") if is_hot else self.accent, max(2.0, stroke_w * 0.85)))
                rad = min(e_rect.width(), e_rect.height()) * 0.45
                painter.drawRoundedRect(e_rect, rad, rad)

            # Large corner handles (white fill + bold accent outline + highlight on hover/drag)
            for name, h_rect in self._corner_rects().items():
                is_hot = (name == hovered_h) or (name == self._active_handle)
                draw_rect = h_rect.adjusted(-3.0, -3.0, 3.0, 3.0) if is_hot else h_rect
                painter.setBrush(QBrush(self.accent if is_hot else QColor("#FFFFFF")))
                painter.setPen(QPen(QColor("#FFFFFF") if is_hot else self.accent, max(2.5, stroke_w)))
                painter.drawRoundedRect(draw_rect, hs * 0.28, hs * 0.28)

    def hoverMoveEvent(self, event) -> None:
        if not self.interactive:
            return
        hit = self._hit_test_handle(event.pos())
        if getattr(self, "_hover_handle", None) != hit:
            self._hover_handle = hit
            self.update()
        if hit in ("tl", "br"):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif hit in ("tr", "bl"):
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif hit in ("t", "b"):
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        elif hit in ("l", "r"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def hoverLeaveEvent(self, event) -> None:
        if getattr(self, "_hover_handle", None) is not None:
            self._hover_handle = None
            self.update()
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if not self.interactive or event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self.setSelected(True)
        hit = self._hit_test_handle(event.pos())
        self._active_handle = hit if hit is not None else "move"
        self._drag_start_scene = event.scenePos()
        self._drag_start_rect = QRectF(self._rect)
        if self._active_handle == "move":
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self.interactive or self._drag_start_scene is None or self._drag_start_rect is None:
            return
        delta = event.scenePos() - self._drag_start_scene
        r = QRectF(self._drag_start_rect)
        min_w = max(24.0, self.canvas_w * 0.04)
        min_h = max(24.0, self.canvas_h * 0.04)

        h = self._active_handle
        if h == "move":
            nx = max(0.0, min(self.canvas_w - r.width(), r.x() + delta.x()))
            ny = max(0.0, min(self.canvas_h - r.height(), r.y() + delta.y()))
            r.moveTopLeft(QPointF(nx, ny))
        else:
            if h in ("tl", "bl", "l"):
                r.setLeft(max(0.0, min(r.right() - min_w, r.left() + delta.x())))
            if h in ("tr", "br", "r"):
                r.setRight(min(self.canvas_w, max(r.left() + min_w, r.right() + delta.x())))
            if h in ("tl", "tr", "t"):
                r.setTop(max(0.0, min(r.bottom() - min_h, r.top() + delta.y())))
            if h in ("bl", "br", "b"):
                r.setBottom(min(self.canvas_h, max(r.top() + min_h, r.bottom() + delta.y())))

        self.prepareGeometryChange()
        self._rect = r
        self.update()
        self.rectChanged.emit(self.layer_id, self.normalized_rect())
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._active_handle = None
        self._drag_start_scene = None
        self._drag_start_rect = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.interactive else Qt.CursorShape.ArrowCursor)
        self.update()
        event.accept()


class _FitGraphicsView(QGraphicsView):
    """QGraphicsView that fits the exact aspect-ratio scene edge-to-edge with zero black bars."""

    def __init__(self, scene: QGraphicsScene, parent=None) -> None:
        super().__init__(scene, parent)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontSavePainterState, True)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("background: transparent; border: none;")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.scene() is not None:
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        # Let mouse-wheel scrolling bubble up to the parent Studio ScrollArea
        event.ignore()


class VideoPreviewCanvas(QWidget):
    """Studio video preview card with interactive canvas overlays, aspect-ratio auto-fit, and scrubber."""

    layerRectChanged = Signal(str, object)  # (layer_id, NormalizedRect)
    timeScrubbed = Signal(float)
    playbackStarted = Signal()

    def __init__(self, title: str, interactive: bool = True, empty_hint: str = "Import a video to begin", parent=None) -> None:
        super().__init__(parent)
        self.title = title
        self.interactive = interactive
        self._empty_hint = empty_hint
        self._video_path: str = ""
        self._src_w: int = 1280
        self._src_h: int = 720
        self._duration: float = 0.0
        self._current_ts: float = 0.0
        self._playing: bool = False
        self._canvas_w: float = 1280.0
        self._canvas_h: float = 720.0
        self._current_pixmap: Optional[QPixmap] = None
        self._last_frame_ts: float = 0.0
        self._blur_frame_counter: int = 0
        self._logo_pixmap: Optional[QPixmap] = None
        self._logo_path_loaded: str = ""
        self._sponsor_pixmap: Optional[QPixmap] = None
        self._sponsor_path_loaded: str = ""
        self._design = DesignConfig()
        self._sample_caption = "សួស្តី! Dub by OP Studio Preview"
        self._sample_caption_span: Optional[tuple[float, float]] = None

        # Native Qt6 real-time video + audio playback (full 30/60 FPS via QVideoSink)
        self._dragging_slider = False
        self._user_muted = False
        self._media_devices = QMediaDevices(self)
        self._media_audio = QAudioOutput(QMediaDevices.defaultAudioOutput(), self)
        self._media_audio.setVolume(0.95)
        self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_output)
        self._video_sink = QVideoSink(self)
        self._media_player = QMediaPlayer(self)
        self._media_player.setAudioOutput(self._media_audio)
        self._media_player.setVideoSink(self._video_sink)
        self._video_sink.videoFrameChanged.connect(self._on_video_frame)
        self._media_player.positionChanged.connect(self._on_media_position_changed)
        self._media_player.playbackStateChanged.connect(self._on_playback_state_changed)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        header = QHBoxLayout()
        self.lbl_title = StrongBodyLabel(title, self)
        self.lbl_dim = CaptionLabel("1280×720", self)
        header.addWidget(self.lbl_title)
        header.addStretch(1)
        header.addWidget(self.lbl_dim)
        root.addLayout(header)

        self.scene = QGraphicsScene(0, 0, self._canvas_w, self._canvas_h, self)
        self.view = _FitGraphicsView(self.scene, self)
        self.view.setMinimumHeight(240)
        root.addWidget(self.view, 1)

        # Background items (full-bleed canvas -> ZERO black pillarbox/letterbox bars)
        self.bg_rect = QGraphicsRectItem(0, 0, self._canvas_w, self._canvas_h)
        self.bg_rect.setZValue(0)
        self.scene.addItem(self.bg_rect)

        self.bg_blur_pix = QGraphicsPixmapItem()
        self.bg_blur_pix.setZValue(1)
        self._bg_blur_effect = QGraphicsBlurEffect()
        self._bg_blur_effect.setBlurRadius(28.0)
        self.bg_blur_pix.setGraphicsEffect(self._bg_blur_effect)
        self.scene.addItem(self.bg_blur_pix)

        # Interactive overlay items
        self.layers: Dict[str, InteractiveLayerItem] = {
            "video": InteractiveLayerItem("video", "Video", "#38BDF8", self._canvas_w, self._canvas_h, interactive),
            "blur_box": InteractiveLayerItem("blur_box", "Blur Box", "#A78BFA", self._canvas_w, self._canvas_h, interactive),
            "logo": InteractiveLayerItem("logo", "Logo", "#34D399", self._canvas_w, self._canvas_h, interactive),
            "sponsor": InteractiveLayerItem("sponsor", "Sponsor PiP", "#FB923C", self._canvas_w, self._canvas_h, interactive),
            "text": InteractiveLayerItem("text", "Brand Text", "#F472B6", self._canvas_w, self._canvas_h, interactive),
            "captions": InteractiveLayerItem("captions", "Khmer Captions", "#FACC15", self._canvas_w, self._canvas_h, interactive),
        }
        z_order = {"video": 10, "blur_box": 20, "logo": 30, "sponsor": 35, "text": 40, "captions": 50}
        for lid, item in self.layers.items():
            item.setZValue(z_order[lid])
            item.rectChanged.connect(self.layerRectChanged)
            self.scene.addItem(item)

        self.layers["blur_box"].set_blur_box_mode(True)

        # Fluent scrubber bar
        scrub = QHBoxLayout()
        scrub.setSpacing(6)
        self.btn_play = ToolButton(FluentIcon.PLAY, self)
        self.btn_play.setFixedSize(32, 30)
        self.btn_play.setToolTip("Play / Pause")
        self.btn_play.installEventFilter(ToolTipFilter(self.btn_play, 300, ToolTipPosition.TOP))

        self.btn_mute = ToolButton(FluentIcon.VOLUME, self)
        self.btn_mute.setFixedSize(32, 30)
        self.btn_mute.setToolTip("Mute / Unmute Preview Audio")
        self.btn_mute.installEventFilter(ToolTipFilter(self.btn_mute, 300, ToolTipPosition.TOP))

        self.btn_step_back = PushButton("-1s", self)
        self.btn_step_back.setFixedSize(56, 30)
        self.btn_step_back.setToolTip("Step backward 1 second")
        self.btn_step_back.installEventFilter(ToolTipFilter(self.btn_step_back, 300, ToolTipPosition.TOP))

        self.btn_step_fwd = PushButton("+1s", self)
        self.btn_step_fwd.setFixedSize(56, 30)
        self.btn_step_fwd.setToolTip("Step forward 1 second")
        self.btn_step_fwd.installEventFilter(ToolTipFilter(self.btn_step_fwd, 300, ToolTipPosition.TOP))

        self.slider = Slider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, 1000)

        self.lbl_time = CaptionLabel("00:00 / 00:00", self)
        self.lbl_time.setMinimumWidth(84)

        scrub.addWidget(self.btn_play)
        scrub.addWidget(self.btn_mute)
        scrub.addWidget(self.btn_step_back)
        scrub.addWidget(self.slider, 1)
        scrub.addWidget(self.btn_step_fwd)
        scrub.addWidget(self.lbl_time)
        root.addLayout(scrub)

        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_mute.clicked.connect(self.toggle_mute)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.slider.clicked.connect(self._on_slider_clicked)
        self.btn_step_back.clicked.connect(lambda: self.seek_relative(-1.0))
        self.btn_step_fwd.clicked.connect(lambda: self.seek_relative(1.0))

        self.apply_design(self._design)

    def _sync_default_audio_output(self) -> None:
        """Keep QAudioOutput routed to the active Windows default audio device (handles Bluetooth reconnects)."""
        default_dev = QMediaDevices.defaultAudioOutput()
        if not default_dev.isNull() and self._media_audio.device().id() != default_dev.id():
            self._media_audio.setDevice(default_dev)

    def _ensure_audio_ready(self, muted: bool = False) -> None:
        self._sync_default_audio_output()
        if self._media_audio.volume() <= 0.01:
            self._media_audio.setVolume(0.95)
        self._media_audio.setMuted(bool(muted))
        if self._media_player.audioTracks() and self._media_player.activeAudioTrack() < 0:
            self._media_player.setActiveAudioTrack(0)

    def toggle_mute(self) -> None:
        self._user_muted = not self._user_muted
        self._media_audio.setMuted(self._user_muted)
        self.btn_mute.setIcon(FluentIcon.MUTE if self._user_muted else FluentIcon.VOLUME)

    def load_video(self, video_path: str, width: int, height: int, duration: float) -> None:
        self.stop_playback()
        self._video_path = video_path
        self._src_w = max(2, width)
        self._src_h = max(2, height)
        self._duration = max(0.0, duration)
        self._sync_default_audio_output()
        self._media_player.setSource(QUrl.fromLocalFile(str(Path(video_path).resolve())))
        self._media_audio.setVolume(0.95)
        self._media_audio.setMuted(self._user_muted)
        self.seek_to(0.0)
        self.apply_design(self._design)

    def clear_video(self) -> None:
        self.stop_playback()
        self._video_path = ""
        self._duration = 0.0
        self._current_ts = 0.0
        self._current_pixmap = None
        self._media_player.setSource(QUrl())
        self._sample_caption = "សួស្តី! Dub by OP Studio Preview"
        self._set_slider_value(0)
        self.lbl_time.setText("00:00 / 00:00")
        self._refresh_background_and_video()
        self._refresh_overlays()

    def toggle_play(self) -> None:
        if not self._video_path or self._duration <= 0:
            return
        if self._playing:
            self.stop_playback()
        else:
            self.playbackStarted.emit()
            self._ensure_audio_ready(muted=self._user_muted)
            self._playing = True
            self.btn_play.setIcon(FluentIcon.PAUSE)
            if self._current_ts >= max(0.0, self._duration - 0.1):
                self._current_ts = 0.0
                self._media_player.setPosition(0)
            else:
                self._media_player.setPosition(int(self._current_ts * 1000))
            self._media_player.play()

    def stop_playback(self) -> None:
        was_playing = self._playing
        self._playing = False
        self._last_frame_ts = 0.0
        if hasattr(self, "btn_play"):
            self.btn_play.setIcon(FluentIcon.PLAY)
        self._media_audio.setMuted(self._user_muted)
        self._media_player.pause()
        if was_playing and self._current_pixmap is not None:
            self._refresh_background_and_video()

    def release_preview_memory(self) -> None:
        """Drop decoded preview pixmap buffers when hidden to tray to minimize idle RAM."""
        self.stop_playback()
        self._current_pixmap = None
        self.bg_blur_pix.setPixmap(QPixmap())
        self.bg_blur_pix.setVisible(False)
        self.layers["video"].set_pixmap(None)

    def restore_preview_frame(self) -> None:
        """Reload the paused preview frame when reopening the window from system tray."""
        if self._video_path and Path(self._video_path).exists() and self._current_pixmap is None:
            self.seek_to(self._current_ts, sync_player=False)

    def play_from(self, timestamp_s: float, muted: bool = False) -> None:
        if not self._video_path or self._duration <= 0:
            return
        self._ensure_audio_ready(muted=bool(muted or self._user_muted))
        self._playing = True
        self.btn_play.setIcon(FluentIcon.PAUSE)
        ts = max(0.0, min(self._duration, float(timestamp_s)))
        self._current_ts = ts
        self._media_player.setPosition(int(ts * 1000))
        self._media_player.play()

    def _on_playback_state_changed(self, state) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState and self._playing:
            self._playing = False
            self._media_audio.setMuted(self._user_muted)
            self.btn_play.setIcon(FluentIcon.PLAY)

    def _on_video_frame(self, frame: QVideoFrame) -> None:
        if not frame.isValid():
            return
        if self._playing:
            now = time.monotonic()
            if (now - self._last_frame_ts) < 0.032:
                return
            self._last_frame_ts = now
        img = frame.toImage()
        if img.isNull():
            return
        # Cap live-playback preview frames to 720px on the long edge to cut CPU/RAM on 1080p/4K videos
        if self._playing and max(img.width(), img.height()) > 720:
            img = img.scaled(
                720,
                720,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        self._current_pixmap = QPixmap.fromImage(img)
        self._refresh_background_and_video()

    def _set_slider_value(self, value: int) -> None:
        """Update Fluent Slider value without blocking its internal handle-reposition signal."""
        clamped = max(self.slider.minimum(), min(self.slider.maximum(), int(value)))
        self.slider.setValue(clamped)
        if hasattr(self.slider, "_adjustHandlePos"):
            self.slider._adjustHandlePos()

    def _on_media_position_changed(self, pos_ms: int) -> None:
        if self._duration <= 0 or self._dragging_slider:
            return
        ts = max(0.0, min(self._duration, pos_ms / 1000.0))
        self._current_ts = ts
        self._set_slider_value(int((ts / self._duration) * 1000))
        self.lbl_time.setText(f"{self._fmt(ts)} / {self._fmt(self._duration)}")
        self.timeScrubbed.emit(ts)

    def _on_slider_pressed(self) -> None:
        self._dragging_slider = True

    def _on_slider_clicked(self, value: int) -> None:
        if self._duration <= 0:
            return
        ts = (value / 1000.0) * self._duration
        self.seek_to(ts)

    def set_sample_caption(
        self,
        text: str,
        seg_start: Optional[float] = None,
        seg_end: Optional[float] = None,
    ) -> None:
        self._sample_caption = text or "សួស្តី! Dub by OP Studio Preview"
        if seg_start is not None and seg_end is not None and seg_end > seg_start:
            self._sample_caption_span = (float(seg_start), float(seg_end))
        else:
            self._sample_caption_span = None
        self._refresh_overlays()

    def seek_relative(self, delta_s: float) -> None:
        if self._duration <= 0:
            return
        cur = (self.slider.value() / 1000.0) * self._duration
        self.seek_to(max(0.0, min(self._duration, cur + delta_s)))

    def seek_to(self, timestamp_s: float, sync_player: bool = True) -> None:
        ts = max(0.0, min(self._duration, timestamp_s)) if self._duration > 0 else 0.0
        self._current_ts = ts
        if self._duration > 0:
            self._set_slider_value(int((ts / self._duration) * 1000))
        self.lbl_time.setText(f"{self._fmt(ts)} / {self._fmt(self._duration)}")
        if sync_player and self._video_path:
            self._media_player.setPosition(int(ts * 1000))
        # When paused, also decode an exact frame immediately so scrubbing shows crisp visual feedback
        if not self._playing and self._video_path and Path(self._video_path).exists():
            res = extract_video_frame_rgb(self._video_path, ts)
            if res is not None:
                rgb, _, _ = res
                self._current_pixmap = rgb_array_to_pixmap(rgb)
                self._refresh_background_and_video()
        self.timeScrubbed.emit(ts)

    def _on_slider_released(self) -> None:
        self._dragging_slider = False
        if self._duration <= 0:
            return
        ts = (self.slider.value() / 1000.0) * self._duration
        self.seek_to(ts)

    @staticmethod
    def _fmt(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def apply_design(self, design: DesignConfig) -> None:
        self._design = design
        dims = CANVAS_PRESETS.get(design.canvas_preset)
        if dims is None:
            cw, ch = float(self._src_w), float(self._src_h)
        else:
            cw, ch = float(dims[0]), float(dims[1])
        self._canvas_w, self._canvas_h = max(2.0, cw), max(2.0, ch)
        self.lbl_dim.setText(f"{int(self._canvas_w)}×{int(self._canvas_h)} ({design.canvas_preset})")

        self.scene.setSceneRect(0, 0, self._canvas_w, self._canvas_h)
        self.bg_rect.setRect(0, 0, self._canvas_w, self._canvas_h)
        for item in self.layers.values():
            item.set_canvas_size(self._canvas_w, self._canvas_h)

        self._refresh_background_and_video()
        self._refresh_overlays()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _refresh_background_and_video(self) -> None:
        bg = self._design.background
        if bg.mode == "Colour":
            self.bg_blur_pix.setVisible(False)
            self.bg_rect.setBrush(QBrush(QColor(bg.color_hex or "#0F172A")))
            self.bg_rect.setPen(Qt.PenStyle.NoPen)
        elif bg.mode == "Gradient":
            self.bg_blur_pix.setVisible(False)
            grad = QLinearGradient(0, 0, 0, self._canvas_h)
            grad.setColorAt(0.0, QColor(bg.gradient_top_hex or "#0F172A"))
            grad.setColorAt(1.0, QColor(bg.gradient_bottom_hex or "#1E293B"))
            self.bg_rect.setBrush(QBrush(grad))
            self.bg_rect.setPen(Qt.PenStyle.NoPen)
        else:
            # Blur mode fills full canvas with aspect-fill cover crop (skip when Original fills 100% cleanly for max FPS)
            self.bg_rect.setBrush(QBrush(QColor("#0F172A")))
            self.bg_rect.setPen(Qt.PenStyle.NoPen)
            needs_blur_bg = (
                self._current_pixmap is not None
                and self.interactive
                and (
                    self._design.canvas_preset != "Original"
                    or self._design.transform.rect.w < 0.99
                    or self._design.transform.rect.h < 0.99
                )
            )
            if needs_blur_bg and self._current_pixmap is not None:
                # Render blur background at 1/4 resolution (~16x less CPU/RAM, visually identical once blurred)
                self._blur_frame_counter += 1
                should_update_blur = (not self._playing) or (self._blur_frame_counter % 3 == 1) or self.bg_blur_pix.pixmap().isNull()
                if should_update_blur:
                    bw = max(64, int(round(self._canvas_w * 0.25)))
                    bh = max(64, int(round(self._canvas_h * 0.25)))
                    cover = self._current_pixmap.scaled(
                        bw,
                        bh,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.FastTransformation,
                    )
                    cx = max(0, (cover.width() - bw) // 2)
                    cy = max(0, (cover.height() - bh) // 2)
                    cropped = cover.copy(cx, cy, bw, bh)
                    self.bg_blur_pix.setPixmap(cropped)
                    self.bg_blur_pix.setTransform(
                        QTransform.fromScale(self._canvas_w / float(bw), self._canvas_h / float(bh))
                    )
                    self._bg_blur_effect.setBlurRadius(max(1.5, float(bg.blur_sigma) * 0.25))
                self.bg_blur_pix.setVisible(True)
            else:
                self.bg_blur_pix.setVisible(False)

        tf = self._design.transform
        vid_item = self.layers["video"]
        vid_item.set_normalized_rect(tf.rect if self.interactive else NormalizedRect(0, 0, 1, 1))
        vid_item.set_pixmap(
            self._current_pixmap,
            rotate_deg=tf.rotate_deg if self.interactive else 0,
            flip_h=tf.flip_h if self.interactive else False,
            flip_v=tf.flip_v if self.interactive else False,
            fast_mode=self._playing,
        )

    def _refresh_overlays(self) -> None:
        # Only show design overlays when this canvas is the interactive editor AND a video is loaded
        if not self.interactive or not self._video_path:
            for lid in ("blur_box", "logo", "sponsor", "text", "captions"):
                self.layers[lid].setVisible(False)
            return

        # Blur Box
        bb = self._design.blur_box
        bb_item = self.layers["blur_box"]
        bb_item.setVisible(bb.enabled)
        bb_item.set_normalized_rect(bb.rect)

        # Logo
        logo = self._design.logo_overlay
        logo_item = self.layers["logo"]
        logo_item.setVisible(logo.enabled and bool(logo.image_path))
        logo_item.set_normalized_rect(logo.rect)
        logo_item.setOpacity(max(0.0, min(1.0, logo.opacity)))
        logo_item.set_visual_blur(logo.blur)
        if logo.image_path and logo.image_path != self._logo_path_loaded and Path(logo.image_path).exists():
            self._logo_pixmap = QPixmap(logo.image_path)
            self._logo_path_loaded = logo.image_path
        logo_item.set_pixmap(self._logo_pixmap)

        # Sponsor PiP Video
        sp = self._design.sponsor_video
        sp_item = self.layers["sponsor"]
        sp_item.setVisible(sp.enabled and bool(sp.video_path))
        sp_item.set_normalized_rect(sp.rect)
        sp_item.setOpacity(max(0.0, min(1.0, sp.opacity)))
        sp_item.set_visual_blur(sp.blur)
        if sp.video_path and sp.video_path != self._sponsor_path_loaded and Path(sp.video_path).exists():
            frame = extract_video_frame_rgb(sp.video_path, 0.2)
            self._sponsor_pixmap = rgb_array_to_pixmap(frame[0]) if frame else None
            self._sponsor_path_loaded = sp.video_path
        sp_item.set_pixmap(self._sponsor_pixmap)

        # Custom Brand Text
        txt = self._design.text_overlay
        txt_item = self.layers["text"]
        txt_item.setVisible(txt.enabled and bool(txt.text.strip()))
        txt_item.set_normalized_rect(txt.rect)
        txt_item.setOpacity(max(0.0, min(1.0, txt.opacity)))
        txt_item.set_visual_blur(txt.blur)
        txt_item.set_text_style(txt.text, txt.font_family, txt.font_size, txt.color_hex, txt.outline_color_hex)

        # Animated Khmer Captions preview (applies the same Words-per-cue split & box wrap as export)
        cap = self._design.captions
        cap_item = self.layers["captions"]
        cap_item.setVisible(cap.enabled)
        cap_item.set_normalized_rect(cap.rect)
        cap_item.setOpacity(max(0.0, min(1.0, cap.opacity)))
        accent_color = cap.highlight_color_hex if cap.style in ("Beast", "Neon", "One Word") else cap.primary_color_hex
        cues = chunk_caption_cues(self._sample_caption, words_per_cue=cap.words_per_cue)
        preview_cue = self._sample_caption
        if cues:
            if self._sample_caption_span is not None:
                s0, s1 = self._sample_caption_span
                frac = max(0.0, min(0.9999, (self._current_ts - s0) / max(0.05, s1 - s0)))
                preview_cue = cues[min(len(cues) - 1, int(frac * len(cues)))]
            else:
                preview_cue = cues[0]
        _, _, box_w_px, _ = cap.rect.to_pixels(int(self._canvas_w), int(self._canvas_h))
        safe_box_w = max(140, min(box_w_px, int(self._canvas_w) - 48))
        preview_cue = wrap_caption_cue_to_width(preview_cue, safe_box_w, cap.font_size)
        cap_item.set_text_style(
            preview_cue,
            cap.font_family or "Leelawadee UI",
            cap.font_size,
            accent_color,
            cap.outline_color_hex,
        )
