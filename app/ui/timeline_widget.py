# app/ui/timeline_widget.py
"""Modern real-time multi-track Timeline widget (Voice/Dub, Captions, Audio Waveform)
with drag/trim clips, snapping, zoom/scroll, live playhead sync, and pre-export live audio mix."""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
from PySide6.QtCore import QPointF, QRectF, QSize, QThread, Qt, QUrl, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    FluentIcon,
    PushButton,
    SimpleCardWidget,
    Slider,
    StrongBodyLabel,
    TogglePushButton,
    ToolButton,
    ToolTipFilter,
    ToolTipPosition,
    isDarkTheme,
)

from app.core.media_utils import CREATE_NO_WINDOW, decode_audio_16k_mono_f32, find_ffmpeg
from app.core.models import DubSegment
from app.ui.window_chrome import get_preferred_khmer_font

logger = logging.getLogger("dub_by_op.timeline")

RULER_H = 26
TRACK_VOICE_Y = RULER_H + 6
TRACK_VOICE_H = 54
TRACK_CAP_Y = TRACK_VOICE_Y + TRACK_VOICE_H + 6
TRACK_CAP_H = 28
TRACK_WAVE_Y = TRACK_CAP_Y + TRACK_CAP_H + 6
TRACK_WAVE_H = 44
CANVAS_TOTAL_H = TRACK_WAVE_Y + TRACK_WAVE_H + 8
LEFT_HEADER_W = 82
EDGE_GRAB_PX = 8.0
MIN_CLIP_SEC = 0.20
SNAP_TOLERANCE_PX = 16.0
PLAYHEAD_SNAP_PX = 10.0


class _WaveformLoaderThread(QThread):
    """Computes downsampled min/max peak envelope off the UI thread so video import never stutters."""

    loaded = Signal(str, object)  # (audio_path, np.ndarray peaks shape (N,))

    def __init__(self, audio_path: str, custom_ffmpeg: str = "", bins: int = 1600, parent=None) -> None:
        super().__init__(parent)
        self._audio_path = audio_path
        self._custom_ffmpeg = custom_ffmpeg
        self._bins = max(200, int(bins))

    def run(self) -> None:
        try:
            p = Path(self._audio_path)
            if not p.exists():
                self.loaded.emit(self._audio_path, np.zeros(0, dtype=np.float32))
                return
            pcm = decode_audio_16k_mono_f32(str(p), custom_ffmpeg=self._custom_ffmpeg)
            if pcm.size == 0:
                self.loaded.emit(self._audio_path, np.zeros(0, dtype=np.float32))
                return
            n_bins = min(self._bins, max(64, pcm.size // 32))
            step = max(1, pcm.size // n_bins)
            usable = pcm[: n_bins * step].reshape(n_bins, step)
            peaks = np.max(np.abs(usable), axis=1).astype(np.float32)
            mx = float(np.max(peaks)) if peaks.size else 0.0
            if mx > 1e-6:
                peaks = np.clip(peaks / mx, 0.0, 1.0)
            self.loaded.emit(self._audio_path, peaks)
        except Exception as exc:
            logger.debug("Waveform extraction skipped (%s): %s", self._audio_path, exc)
            self.loaded.emit(self._audio_path, np.zeros(0, dtype=np.float32))


def build_live_mix_preview_wav(
    duration_s: float,
    segments: List[DubSegment],
    out_wav: Path,
    bgm_path: Optional[str] = None,
    fallback_audio_path: Optional[str] = None,
    custom_ffmpeg: str = "",
    sample_rate: int = 24000,
) -> Path:
    """Fast in-memory NumPy mixer that places all ready TTS clips at their exact timeline timestamps
    over BGM (or softly ducked original audio) for instant pre-export playback."""
    max_end = max([float(duration_s)] + [float(s.end) for s in segments] + [1.0])
    total_samples = max(sample_rate, int(round(max_end * sample_rate)))
    mix = np.zeros(total_samples, dtype=np.float32)

    ffmpeg = find_ffmpeg(custom_ffmpeg)

    def _decode_mono(path_str: str) -> np.ndarray:
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                path_str,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()

    # 1. Background bed (prefer separated BGM; fallback to quiet original audio bed)
    bg_src = bgm_path if (bgm_path and Path(bgm_path).exists()) else fallback_audio_path
    bg_gain = 0.55 if (bgm_path and Path(bgm_path).exists()) else 0.22
    if bg_src and Path(bg_src).exists():
        bg_pcm = _decode_mono(bg_src)
        n = min(len(bg_pcm), total_samples)
        if n > 0:
            mix[:n] += bg_pcm[:n] * bg_gain

    # 2. Build voice mask for subtle sidechain ducking + overlay every ready TTS clip at seg.start
    voice_buf = np.zeros(total_samples, dtype=np.float32)
    voice_mask = np.zeros(total_samples, dtype=np.float32)

    for seg in segments:
        if not seg.audio_path or not Path(seg.audio_path).exists():
            continue
        clip = _decode_mono(seg.audio_path)
        if clip.size == 0:
            continue
        start_idx = max(0, int(round(max(0.0, seg.start) * sample_rate)))
        if start_idx >= total_samples:
            continue
        end_idx = min(total_samples, start_idx + clip.size)
        n = end_idx - start_idx
        voice_buf[start_idx:end_idx] += clip[:n]
        voice_mask[start_idx:end_idx] = 1.0

    # Duck BGM smoothly where voice is present
    if np.any(voice_mask > 0.0):
        mix = mix * (1.0 - 0.55 * voice_mask) + voice_buf
    else:
        mix += voice_buf

    # Soft limiter to prevent clipping
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.96:
        mix = mix * (0.96 / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix, sample_rate, subtype="PCM_16")
    return out_wav


class _TrackHeaderRail(QWidget):
    """Fixed left track-label column aligned pixel-for-pixel with the scrollable timeline canvas."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(LEFT_HEADER_W)
        self.setFixedHeight(CANVAS_TOTAL_H)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()

        bg = QColor("#232323") if dark else QColor("#F1F5F9")
        border = QColor(255, 255, 255, 18) if dark else QColor(15, 23, 42, 22)
        txt_col = QColor("#CBD5E1") if dark else QColor("#334155")
        sub_col = QColor("#64748B") if dark else QColor("#64748B")

        p.fillRect(self.rect(), bg)
        p.setPen(QPen(border, 1.0))
        p.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
        p.drawLine(0, RULER_H, self.width(), RULER_H)

        font = QFont("Segoe UI", 8)
        font.setBold(True)
        p.setFont(font)

        # Ruler label
        p.setPen(sub_col)
        p.drawText(QRectF(8, 0, self.width() - 12, RULER_H), Qt.AlignmentFlag.AlignVCenter, "TIME")

        lanes = [
            (TRACK_VOICE_Y, TRACK_VOICE_H, "Voice", QColor("#38BDF8")),
            (TRACK_CAP_Y, TRACK_CAP_H, "Captions", QColor("#FACC15")),
            (TRACK_WAVE_Y, TRACK_WAVE_H, "Audio", QColor("#34D399")),
        ]
        for y, h, title, dot in lanes:
            # Subtle accent bar
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot)
            p.drawRoundedRect(QRectF(6, y + 6, 3, h - 12), 1.5, 1.5)
            p.setPen(txt_col)
            p.drawText(QRectF(15, y, self.width() - 18, h), Qt.AlignmentFlag.AlignVCenter, title)
            p.setPen(QPen(border, 1.0))
            p.drawLine(0, y + h + 3, self.width(), y + h + 3)


class _TimelineCanvas(QWidget):
    """Interactive multi-track timeline canvas with ruler scrubbing, draggable/trimmable voice clips,
    synced caption track, waveform visualization, snapping, and live playhead."""

    timeScrubbed = Signal(float)
    segmentSelected = Signal(int)
    segmentTimingChanged = Signal(int)
    playSegmentRequested = Signal(int)
    zoomWheelRequested = Signal(int)  # +1 zoom in, -1 zoom out

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._duration: float = 0.0
        self._playhead: float = 0.0
        self._px_per_sec: float = 64.0
        self._min_canvas_w: int = 680
        self._segments: List[DubSegment] = []
        self._waveform: np.ndarray = np.zeros(0, dtype=np.float32)
        self._selected_idx: int = -1
        self._snap_enabled: bool = True

        # Drag state
        self._drag_mode: Optional[str] = None  # "scrub" | "move" | "trim_l" | "trim_r"
        self._drag_seg_idx: int = -1
        self._drag_start_global_x: float = 0.0
        self._drag_orig_start: float = 0.0
        self._drag_orig_end: float = 0.0
        self._drag_moved: bool = False
        self._active_snap_t: Optional[float] = None
        self._hover_seg_idx: int = -1

        self.setFixedHeight(CANVAS_TOTAL_H)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._update_canvas_width()

    def set_duration(self, duration: float) -> None:
        self._duration = max(0.0, float(duration))
        self._playhead = min(self._playhead, self._duration) if self._duration > 0 else 0.0
        self._update_canvas_width()
        self.update()

    def set_segments(self, segments: List[DubSegment]) -> None:
        self._segments = segments
        if self._selected_idx >= len(segments):
            self._selected_idx = -1
        self._update_canvas_width()
        self.update()

    def set_waveform(self, peaks: np.ndarray) -> None:
        self._waveform = peaks if peaks is not None else np.zeros(0, dtype=np.float32)
        self.update()

    def set_playhead(self, ts: float) -> None:
        clamped = max(0.0, min(self._effective_duration(), float(ts)))
        if abs(clamped - self._playhead) >= 0.005:
            self._playhead = clamped
            self.update()

    def set_selected_index(self, idx: int) -> None:
        if self._selected_idx != idx:
            self._selected_idx = idx
            self.update()

    def set_px_per_sec(self, pps: float) -> None:
        self._px_per_sec = max(18.0, min(260.0, float(pps)))
        self._update_canvas_width()
        self.update()

    def set_snap_enabled(self, enabled: bool) -> None:
        self._snap_enabled = bool(enabled)
        if not self._snap_enabled:
            self._active_snap_t = None
            self.update()

    def _effective_duration(self) -> float:
        max_seg = max((float(s.end) for s in self._segments), default=0.0)
        return max(self._duration, max_seg, 10.0)

    def _t_to_x(self, t: float) -> float:
        return 12.0 + max(0.0, float(t)) * self._px_per_sec

    def _x_to_t(self, x: float) -> float:
        return max(0.0, (float(x) - 12.0) / max(1.0, self._px_per_sec))

    def playhead_x(self) -> float:
        return self._t_to_x(self._playhead)

    def set_min_canvas_width(self, min_w: int) -> None:
        mw = max(320, int(min_w))
        if self._min_canvas_w != mw:
            self._min_canvas_w = mw
            self._update_canvas_width()
            self.update()

    def _update_canvas_width(self) -> None:
        dur = self._effective_duration()
        content_w = int(round(24.0 + dur * self._px_per_sec + 24.0))
        w = max(self._min_canvas_w, content_w)
        self.setFixedWidth(w)

    def _clip_rect(self, seg: DubSegment, y: float = TRACK_VOICE_Y, h: float = TRACK_VOICE_H) -> QRectF:
        x1 = self._t_to_x(seg.start)
        x2 = self._t_to_x(max(seg.start + 0.08, seg.end))
        return QRectF(x1, y, max(12.0, x2 - x1), h)

    def _hit_test_voice_clip(self, pos: QPointF) -> Tuple[int, Optional[str]]:
        if not (TRACK_VOICE_Y <= pos.y() <= TRACK_VOICE_Y + TRACK_VOICE_H):
            return -1, None
        for idx, seg in enumerate(self._segments):
            r = self._clip_rect(seg)
            if r.adjusted(-4, 0, 4, 0).contains(pos):
                if abs(pos.x() - r.left()) <= EDGE_GRAB_PX and r.width() >= 20.0:
                    return idx, "trim_l"
                if abs(pos.x() - r.right()) <= EDGE_GRAB_PX and r.width() >= 20.0:
                    return idx, "trim_r"
                return idx, "move"
        return -1, None

    def _snap_candidates(self, ignore_idx: int) -> List[float]:
        candidates = [0.0, self._playhead]
        if self._duration > 0:
            candidates.append(self._duration)
        for i, s in enumerate(self._segments):
            if i == ignore_idx:
                continue
            candidates.append(float(s.start))
            candidates.append(float(s.end))
        return candidates

    def _snap_edge(self, t: float, ignore_idx: int) -> Tuple[float, Optional[float]]:
        """Snap a single timestamp to nearest edge/playhead (16px screen radius) ONLY when Snap is enabled."""
        if not self._snap_enabled:
            return t, None
        best = t
        snapped_to: Optional[float] = None
        best_dist = SNAP_TOLERANCE_PX / max(1.0, self._px_per_sec)
        for c in self._snap_candidates(ignore_idx):
            d = abs(t - c)
            if d < best_dist:
                best_dist = d
                best = c
                snapped_to = c
        return best, snapped_to

    def _snap_move_span(self, start_t: float, clip_len: float, ignore_idx: int) -> Tuple[float, Optional[float]]:
        """Snap EITHER the left edge or right edge of a moving clip (16px screen radius) ONLY when Snap is enabled."""
        if not self._snap_enabled:
            return start_t, None
        candidates = self._snap_candidates(ignore_idx)
        best_start = start_t
        snapped_to: Optional[float] = None
        best_dist = SNAP_TOLERANCE_PX / max(1.0, self._px_per_sec)
        end_t = start_t + clip_len
        for c in candidates:
            d_left = abs(start_t - c)
            if d_left < best_dist:
                best_dist = d_left
                best_start = c
                snapped_to = c
            d_right = abs(end_t - c)
            if d_right < best_dist:
                best_dist = d_right
                best_start = max(0.0, c - clip_len)
                snapped_to = c
        return best_start, snapped_to

    def _snap_playhead(self, t: float) -> Tuple[float, Optional[float]]:
        """Snap scrubbed playhead to clip start/end edges (10px screen radius) ONLY when Snap is enabled."""
        if not self._snap_enabled:
            return t, None
        best = t
        snapped_to: Optional[float] = None
        best_dist = PLAYHEAD_SNAP_PX / max(1.0, self._px_per_sec)
        for s in self._segments:
            for edge in (float(s.start), float(s.end)):
                d = abs(t - edge)
                if d < best_dist:
                    best_dist = d
                    best = edge
                    snapped_to = edge
        return best, snapped_to

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta != 0:
                self.zoomWheelRequested.emit(1 if delta > 0 else -1)
                event.accept()
                return
        event.ignore()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag_mode == "scrub":
            raw_t = min(self._effective_duration(), self._x_to_t(pos.x()))
            t, snap_guide = self._snap_playhead(raw_t)
            self._playhead = t
            self._active_snap_t = snap_guide if self._snap_enabled else None
            self.update()
            self.timeScrubbed.emit(t)
            event.accept()
            return

        if self._drag_mode in ("move", "trim_l", "trim_r") and 0 <= self._drag_seg_idx < len(self._segments):
            seg = self._segments[self._drag_seg_idx]
            dx_px = float(event.globalPosition().x()) - self._drag_start_global_x
            if abs(dx_px) >= 2.0:
                self._drag_moved = True
            dt = dx_px / max(1.0, self._px_per_sec)
            max_dur = self._effective_duration()
            snap_guide: Optional[float] = None

            if self._drag_mode == "move":
                clip_len = max(MIN_CLIP_SEC, self._drag_orig_end - self._drag_orig_start)
                raw_ns = max(0.0, min(max(0.0, max_dur - clip_len), self._drag_orig_start + dt))
                ns, snap_guide = self._snap_move_span(raw_ns, clip_len, self._drag_seg_idx)
                ns = max(0.0, min(max(0.0, max_dur - clip_len), ns))
                seg.start = round(ns, 2)
                seg.end = round(seg.start + clip_len, 2)
            elif self._drag_mode == "trim_l":
                raw_ns = max(0.0, min(self._drag_orig_end - MIN_CLIP_SEC, self._drag_orig_start + dt))
                ns, snap_guide = self._snap_edge(raw_ns, self._drag_seg_idx)
                seg.start = round(max(0.0, min(self._drag_orig_end - MIN_CLIP_SEC, ns)), 2)
            elif self._drag_mode == "trim_r":
                raw_ne = max(self._drag_orig_start + MIN_CLIP_SEC, min(max_dur, self._drag_orig_end + dt))
                ne, snap_guide = self._snap_edge(raw_ne, self._drag_seg_idx)
                seg.end = round(max(self._drag_orig_start + MIN_CLIP_SEC, min(max_dur, ne)), 2)

            self._active_snap_t = snap_guide if self._snap_enabled else None
            self.update()
            event.accept()
            return

        # Hover cursor feedback
        idx, hit_mode = self._hit_test_voice_clip(pos)
        if idx != self._hover_seg_idx:
            self._hover_seg_idx = idx
            self.update()
        if hit_mode in ("trim_l", "trim_r"):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif hit_mode == "move":
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif pos.y() <= RULER_H:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        pos = event.position()

        # Check Voice clip click/drag first (use global X so scroll shifts never cause clip jumps!)
        idx, hit_mode = self._hit_test_voice_clip(pos)
        if idx >= 0 and hit_mode is not None:
            seg = self._segments[idx]
            self._selected_idx = idx
            self._drag_mode = hit_mode
            self._drag_seg_idx = idx
            self._drag_start_global_x = float(event.globalPosition().x())
            self._drag_orig_start = float(seg.start)
            self._drag_orig_end = float(seg.end)
            self._drag_moved = False
            self._active_snap_t = None
            if hit_mode == "move":
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return

        # Clicking anywhere on the ruler or empty track area scrubs playhead immediately
        self._drag_mode = "scrub"
        self._active_snap_t = None
        t = min(self._effective_duration(), self._x_to_t(pos.x()))
        self._playhead = t
        self.update()
        self.timeScrubbed.emit(t)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_mode in ("move", "trim_l", "trim_r") and 0 <= self._drag_seg_idx < len(self._segments):
            seg = self._segments[self._drag_seg_idx]
            changed = (abs(seg.start - self._drag_orig_start) > 0.005) or (abs(seg.end - self._drag_orig_end) > 0.005)
            was_click_only = not self._drag_moved
            idx = self._drag_seg_idx
            self._drag_mode = None
            self._drag_seg_idx = -1
            self._active_snap_t = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            if changed:
                self.segmentTimingChanged.emit(idx)
            if was_click_only:
                self.segmentSelected.emit(idx)
            self.update()
            event.accept()
            return
        self._drag_mode = None
        self._drag_seg_idx = -1
        self._active_snap_t = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx, _ = self._hit_test_voice_clip(event.position())
            if idx >= 0:
                self.playSegmentRequested.emit(idx)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()

        bg = QColor("#1B1B1B") if dark else QColor("#FFFFFF")
        lane_alt = QColor("#222222") if dark else QColor("#F8FAFC")
        ruler_bg = QColor("#252525") if dark else QColor("#F1F5F9")
        grid_col = QColor(255, 255, 255, 16) if dark else QColor(15, 23, 42, 18)
        tick_txt = QColor("#94A3B8") if dark else QColor("#475569")

        p.fillRect(self.rect(), bg)
        # Lane zebra shading
        p.fillRect(QRectF(0, 0, self.width(), RULER_H), ruler_bg)
        p.fillRect(QRectF(0, TRACK_VOICE_Y, self.width(), TRACK_VOICE_H), lane_alt)
        p.fillRect(QRectF(0, TRACK_WAVE_Y, self.width(), TRACK_WAVE_H), lane_alt)

        dur = self._effective_duration()

        # Choose crisp ruler step based on zoom level
        if self._px_per_sec >= 140:
            major_s, minor_s = 1.0, 0.25
        elif self._px_per_sec >= 60:
            major_s, minor_s = 2.0, 0.5
        elif self._px_per_sec >= 30:
            major_s, minor_s = 5.0, 1.0
        else:
            major_s, minor_s = 10.0, 2.0

        # Grid & Time Ruler
        ruler_font = QFont("Segoe UI", 8)
        p.setFont(ruler_font)
        t = 0.0
        while t <= dur + 0.01:
            x = self._t_to_x(t)
            is_major = abs((t / major_s) - round(t / major_s)) < 1e-3
            p.setPen(QPen(grid_col, 1.0))
            if is_major:
                p.drawLine(QPointF(x, RULER_H), QPointF(x, self.height()))
                p.setPen(tick_txt)
                p.drawLine(QPointF(x, RULER_H - 9), QPointF(x, RULER_H))
                mins = int(t) // 60
                secs = int(t) % 60
                p.drawText(QPointF(x + 4, RULER_H - 9), f"{mins:02d}:{secs:02d}")
            else:
                p.setPen(QPen(grid_col, 1.0))
                p.drawLine(QPointF(x, RULER_H - 5), QPointF(x, RULER_H))
            t += minor_s

        # Lane separator lines
        p.setPen(QPen(grid_col, 1.0))
        p.drawLine(0, RULER_H, self.width(), RULER_H)
        p.drawLine(0, TRACK_VOICE_Y + TRACK_VOICE_H + 3, self.width(), TRACK_VOICE_Y + TRACK_VOICE_H + 3)
        p.drawLine(0, TRACK_CAP_Y + TRACK_CAP_H + 3, self.width(), TRACK_CAP_Y + TRACK_CAP_H + 3)

        # --- Track 3: Audio Waveform ---
        if self._waveform.size > 0 and self._duration > 0:
            wf_x0 = self._t_to_x(0.0)
            wf_w = self._duration * self._px_per_sec
            mid_y = TRACK_WAVE_Y + TRACK_WAVE_H * 0.5
            max_amp = (TRACK_WAVE_H * 0.44)
            bar_col = QColor(52, 211, 153, 150) if dark else QColor(16, 185, 129, 170)
            p.setPen(QPen(bar_col, 1.4))
            n = len(self._waveform)
            step = max(1, int(n / max(1.0, wf_w / 2.2)))
            for i in range(0, n, step):
                frac = i / float(max(1, n - 1))
                bx = wf_x0 + frac * wf_w
                amp = max(1.5, float(self._waveform[i]) * max_amp)
                p.drawLine(QPointF(bx, mid_y - amp), QPointF(bx, mid_y + amp))
        else:
            p.setPen(tick_txt)
            p.drawText(
                QRectF(16, TRACK_WAVE_Y, 340, TRACK_WAVE_H),
                Qt.AlignmentFlag.AlignVCenter,
                "Import a video to render audio waveform",
            )

        # --- Track 1 & 2: Dubbed Voice Clips + Synced Caption Blocks ---
        kh_font = QFont(get_preferred_khmer_font(), 9)
        cap_font = QFont(get_preferred_khmer_font(), 8)
        meta_font = QFont("Segoe UI", 8)

        for idx, seg in enumerate(self._segments):
            is_sel = idx == self._selected_idx
            is_hov = idx == self._hover_seg_idx
            is_female = (seg.gender or "male").lower() == "female"

            # Voice block colors
            if is_female:
                fill = QColor(190, 24, 93, 195 if is_sel else 145) if dark else QColor(219, 39, 119, 200 if is_sel else 155)
                border = QColor("#F9A8D4") if is_sel else QColor("#F472B6")
            else:
                fill = QColor(2, 132, 199, 205 if is_sel else 150) if dark else QColor(14, 165, 233, 210 if is_sel else 160)
                border = QColor("#BAE6FD") if is_sel else QColor("#38BDF8")

            vr = self._clip_rect(seg, TRACK_VOICE_Y, TRACK_VOICE_H)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(border, 2.0 if (is_sel or is_hov) else 1.0))
            p.drawRoundedRect(vr, 6.0, 6.0)

            # Status dot (green=TTS ok, red=error, amber=pending)
            dot_col = (
                QColor("#4ADE80")
                if seg.tts_status == "ok"
                else (QColor("#F87171") if seg.tts_status == "error" else QColor("#FBBF24"))
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot_col)
            p.drawEllipse(QPointF(vr.left() + 9.0, vr.top() + 12.0), 3.5, 3.5)

            # Clip header (#index + duration) & Khmer text
            if vr.width() >= 38:
                p.setPen(QColor("#FFFFFF"))
                p.setFont(meta_font)
                hdr_txt = f"#{idx + 1} · {max(0.0, seg.end - seg.start):.1f}s"
                avail_hdr = int(max(12, vr.width() - 22))
                elided_hdr = p.fontMetrics().elidedText(hdr_txt, Qt.TextElideMode.ElideRight, avail_hdr)
                p.drawText(
                    QRectF(vr.left() + 17, vr.top() + 2, avail_hdr, 18),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    elided_hdr,
                )
                label_txt = (seg.translated_text or seg.source_text or "").strip()
                if label_txt:
                    p.setFont(kh_font)
                    elided = p.fontMetrics().elidedText(label_txt, Qt.TextElideMode.ElideRight, int(max(10, vr.width() - 16)))
                    p.drawText(
                        QRectF(vr.left() + 8, vr.top() + 22, vr.width() - 16, vr.height() - 24),
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                        elided,
                    )

            # Subtle edge trim grips on selected/hovered clip
            if (is_sel or is_hov) and vr.width() >= 24:
                p.setBrush(QColor(255, 255, 255, 210))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(QRectF(vr.left() + 2, vr.top() + 14, 3, vr.height() - 28), 1.5, 1.5)
                p.drawRoundedRect(QRectF(vr.right() - 5, vr.top() + 14, 3, vr.height() - 28), 1.5, 1.5)

            # Track 2: Synced Caption Block
            cr = self._clip_rect(seg, TRACK_CAP_Y, TRACK_CAP_H)
            cap_fill = QColor(202, 138, 4, 150 if is_sel else 95) if dark else QColor(234, 179, 8, 170 if is_sel else 110)
            cap_border = QColor("#FDE047") if is_sel else QColor("#EAB308")
            p.setBrush(cap_fill)
            p.setPen(QPen(cap_border, 1.4 if is_sel else 0.9))
            p.drawRoundedRect(cr, 4.0, 4.0)
            if cr.width() >= 28:
                cap_txt = (seg.translated_text or seg.source_text or "").strip()
                p.setPen(QColor("#FEFCE8") if dark else QColor("#422006"))
                p.setFont(cap_font)
                elided_c = p.fontMetrics().elidedText(cap_txt, Qt.TextElideMode.ElideRight, int(max(8, cr.width() - 10)))
                p.drawText(
                    QRectF(cr.left() + 5, cr.top(), cr.width() - 10, cr.height()),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    elided_c,
                )

        # --- Active Magnetic Snap Guide Line (visible ONLY when Snap is ON and snapped) ---
        if self._snap_enabled and self._active_snap_t is not None:
            sx = self._t_to_x(self._active_snap_t)
            p.setPen(QPen(QColor("#FACC15"), 2.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(sx, RULER_H), QPointF(sx, self.height()))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#FACC15"))
            p.drawEllipse(QPointF(sx, RULER_H + 1.0), 4.0, 4.0)

        # --- Real-Time Playhead ---
        px = self.playhead_x()
        ph_col = QColor("#EF4444")
        p.setPen(QPen(ph_col, 2.0))
        p.drawLine(QPointF(px, RULER_H - 2), QPointF(px, self.height()))
        head = QPolygonF(
            [
                QPointF(px - 6.0, 3.0),
                QPointF(px + 6.0, 3.0),
                QPointF(px + 6.0, 12.0),
                QPointF(px, RULER_H - 2.0),
                QPointF(px - 6.0, 12.0),
            ]
        )
        p.setBrush(QBrush(ph_col))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(head)


class ModernTimelineWidget(SimpleCardWidget):
    """Complete Modern Real-Time Timeline card with zoom, snap, live pre-export mix playback,
    and bidirectional sync with Studio Video Previews and Dubbing Track."""

    timeScrubbed = Signal(float)
    segmentSelected = Signal(int)
    segmentTimingChanged = Signal(int)
    playSegmentRequested = Signal(int)
    liveMixStateChanged = Signal(bool, float)  # (playing, current_timestamp_s)

    def __init__(self, custom_ffmpeg: str = "", parent=None) -> None:
        super().__init__(parent)
        self._custom_ffmpeg = custom_ffmpeg
        self._duration: float = 0.0
        self._segments: List[DubSegment] = []
        self._bgm_path: Optional[str] = None
        self._fallback_audio_path: Optional[str] = None
        self._waveform_thread: Optional[_WaveformLoaderThread] = None
        self._mix_dirty: bool = True
        self._mix_wav_path: Path = Path(tempfile.gettempdir()) / "dub_by_op_live_timeline_mix.wav"
        self._live_mix_playing: bool = False
        self._collapsed: bool = False

        # Dedicated media player for real-time pre-export mixed audio playback
        self._media_devices = QMediaDevices(self)
        self._mix_audio_out = QAudioOutput(QMediaDevices.defaultAudioOutput(), self)
        self._mix_audio_out.setVolume(0.95)
        self._media_devices.audioOutputsChanged.connect(self._sync_default_audio_output)
        self._mix_player = QMediaPlayer(self)
        self._mix_player.setAudioOutput(self._mix_audio_out)
        self._mix_player.positionChanged.connect(self._on_mix_position_changed)
        self._mix_player.playbackStateChanged.connect(self._on_mix_playback_state_changed)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 10)
        root.setSpacing(6)

        # Compact modern timeline toolbar
        bar = QHBoxLayout()
        bar.setSpacing(8)

        self.lbl_title = StrongBodyLabel("Timeline", self)
        self.lbl_time = CaptionLabel("00:00.00 / 00:00.00", self)
        self.lbl_time.setMinimumWidth(116)

        self.btn_live_mix = PushButton(FluentIcon.PLAY, "Play Live Mix", self)
        self.btn_live_mix.setFixedHeight(28)
        self.btn_live_mix.setToolTip("Hear BGM + all ready TTS clips mixed at their timeline positions before exporting")
        self.btn_live_mix.installEventFilter(ToolTipFilter(self.btn_live_mix, 300, ToolTipPosition.TOP))
        self.btn_live_mix.clicked.connect(self.toggle_live_mix)

        self.btn_snap = TogglePushButton(FluentIcon.ALIGNMENT, "Snap: On", self)
        self.btn_snap.setFixedHeight(28)
        self.btn_snap.setChecked(True)
        self.btn_snap.setToolTip("Toggle magnetic edge/playhead snapping (On = snap, Off = 100% free drag)")
        self.btn_snap.installEventFilter(ToolTipFilter(self.btn_snap, 300, ToolTipPosition.TOP))
        self.btn_snap.toggled.connect(self._on_snap_toggled)

        btn_zoom_out = ToolButton(FluentIcon.ZOOM_OUT, self)
        btn_zoom_out.setFixedSize(26, 26)
        btn_zoom_out.setToolTip("Zoom out timeline (Ctrl + Wheel)")
        btn_zoom_out.clicked.connect(lambda: self._step_zoom(-1))

        self.sld_zoom = Slider(Qt.Orientation.Horizontal, self)
        self.sld_zoom.setRange(28, 240)
        self.sld_zoom.setValue(64)
        self.sld_zoom.setFixedWidth(100)
        self.sld_zoom.valueChanged.connect(self._on_zoom_changed)

        btn_zoom_in = ToolButton(FluentIcon.ZOOM_IN, self)
        btn_zoom_in.setFixedSize(26, 26)
        btn_zoom_in.setToolTip("Zoom in timeline (Ctrl + Wheel)")
        btn_zoom_in.clicked.connect(lambda: self._step_zoom(1))

        self.btn_collapse = ToolButton(FluentIcon.CHEVRON_DOWN_MED, self)
        self.btn_collapse.setFixedSize(26, 26)
        self.btn_collapse.setToolTip("Collapse / expand timeline tracks")
        self.btn_collapse.clicked.connect(self._toggle_collapse)

        bar.addWidget(self.lbl_title)
        bar.addWidget(self.lbl_time)
        bar.addSpacing(4)
        bar.addWidget(self.btn_live_mix)
        bar.addWidget(self.btn_snap)
        bar.addStretch(1)
        bar.addWidget(CaptionLabel("Zoom:", self))
        bar.addWidget(btn_zoom_out)
        bar.addWidget(self.sld_zoom)
        bar.addWidget(btn_zoom_in)
        bar.addWidget(self.btn_collapse)
        root.addLayout(bar)

        # Body: fixed left track header + horizontally scrollable multi-track canvas
        self._body = QWidget(self)
        body_lay = QHBoxLayout(self._body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)

        self._header_rail = _TrackHeaderRail(self._body)
        body_lay.addWidget(self._header_rail)

        self._scroll = QScrollArea(self._body)
        self._scroll.setWidgetResizable(False)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setFixedHeight(CANVAS_TOTAL_H + 14)
        self._scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self.canvas = _TimelineCanvas(self._scroll)
        self.canvas.timeScrubbed.connect(self._on_canvas_scrubbed)
        self.canvas.segmentSelected.connect(self.segmentSelected)
        self.canvas.segmentTimingChanged.connect(self._on_canvas_timing_changed)
        self.canvas.playSegmentRequested.connect(self.playSegmentRequested)
        self.canvas.zoomWheelRequested.connect(self._step_zoom)
        self._scroll.setWidget(self.canvas)

        body_lay.addWidget(self._scroll, 1)
        root.addWidget(self._body)

    def _toggle_collapse(self) -> None:
        self._collapsed = not self._collapsed
        self._body.setVisible(not self._collapsed)
        self.btn_collapse.setIcon(FluentIcon.CHEVRON_RIGHT if self._collapsed else FluentIcon.CHEVRON_DOWN_MED)

    def _on_snap_toggled(self, checked: bool) -> None:
        self.btn_snap.setText("Snap: On" if checked else "Snap: Off")
        self.canvas.set_snap_enabled(checked)

    def _update_zoom_bounds(self) -> None:
        """Keep zoom-out cleanly limited to 'fit full timeline width' (min 28 px/s) with zero right-side empty gap."""
        vp_w = max(400, self._scroll.viewport().width())
        self.canvas.set_min_canvas_width(vp_w)
        dur = self.canvas._effective_duration()
        # Fit duration across viewport cleanly (clamped to [28, 120] px/s)
        fit_min = int(math.ceil(max(28.0, (vp_w - 48.0) / max(1.0, dur))))
        min_zoom = max(28, min(120, fit_min))
        max_zoom = max(240, min_zoom + 120)
        cur_val = self.sld_zoom.value()
        self.sld_zoom.setRange(min_zoom, max_zoom)
        clamped = max(min_zoom, min(max_zoom, cur_val))
        self.sld_zoom.setValue(clamped)
        if hasattr(self.sld_zoom, "_adjustHandlePos"):
            self.sld_zoom._adjustHandlePos()
        self.canvas.set_px_per_sec(float(clamped))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_zoom_bounds()

    def _on_zoom_changed(self, value: int) -> None:
        self.canvas.set_px_per_sec(float(value))

    def _step_zoom(self, direction: int) -> None:
        step = 18 if direction > 0 else -18
        self.sld_zoom.setValue(max(self.sld_zoom.minimum(), min(self.sld_zoom.maximum(), self.sld_zoom.value() + step)))

    def _on_canvas_scrubbed(self, ts: float) -> None:
        self._update_time_label(ts)
        if self._live_mix_playing:
            self._mix_player.setPosition(int(ts * 1000))
        self.timeScrubbed.emit(ts)

    def _on_canvas_timing_changed(self, idx: int) -> None:
        self._mix_dirty = True
        self.segmentTimingChanged.emit(idx)

    def set_media(
        self,
        duration: float,
        bgm_path: Optional[str] = None,
        fallback_audio_path: Optional[str] = None,
    ) -> None:
        self.stop_live_mix()
        self._duration = max(0.0, float(duration))
        self._bgm_path = bgm_path
        self._fallback_audio_path = fallback_audio_path
        self._mix_dirty = True
        self.canvas.set_duration(self._duration)
        self._update_zoom_bounds()
        self._update_time_label(self.canvas._playhead)

        wave_src = bgm_path if (bgm_path and Path(bgm_path).exists()) else fallback_audio_path
        if wave_src and Path(wave_src).exists():
            self._start_waveform_load(wave_src)
        else:
            self.canvas.set_waveform(np.zeros(0, dtype=np.float32))

    def clear_media(self) -> None:
        self.stop_live_mix()
        self._duration = 0.0
        self._bgm_path = None
        self._fallback_audio_path = None
        self._segments = []
        self._mix_dirty = True
        self.canvas.set_duration(0.0)
        self.canvas.set_segments([])
        self.canvas.set_waveform(np.zeros(0, dtype=np.float32))
        self._update_zoom_bounds()
        self._update_time_label(0.0)

    def set_segments(self, segments: List[DubSegment]) -> None:
        self._segments = segments
        self._mix_dirty = True
        self.canvas.set_segments(segments)
        self._update_zoom_bounds()

    def set_selected_segment(self, idx: int) -> None:
        self.canvas.set_selected_index(idx)
        if 0 <= idx < len(self._segments):
            x = int(self.canvas._t_to_x(self._segments[idx].start))
            self._scroll.ensureVisible(x, 0, 80, 0)

    def set_playhead(self, ts: float, follow: bool = True) -> None:
        self.canvas.set_playhead(ts)
        self._update_time_label(ts)
        if follow and not self._collapsed:
            px = int(self.canvas.playhead_x())
            sb = self._scroll.horizontalScrollBar()
            vp_w = self._scroll.viewport().width()
            if px < sb.value() + 20 or px > sb.value() + vp_w - 40:
                sb.setValue(max(0, px - vp_w // 4))

    def _start_waveform_load(self, audio_path: str) -> None:
        if self._waveform_thread is not None and self._waveform_thread.isRunning():
            self._waveform_thread.requestInterruption()
            self._waveform_thread.quit()
            self._waveform_thread.wait(500)
        th = _WaveformLoaderThread(audio_path, custom_ffmpeg=self._custom_ffmpeg, parent=self)
        th.loaded.connect(self._on_waveform_loaded)
        self._waveform_thread = th
        th.start()

    def _on_waveform_loaded(self, _path: str, peaks: object) -> None:
        if isinstance(peaks, np.ndarray):
            self.canvas.set_waveform(peaks)

    def _sync_default_audio_output(self) -> None:
        default_dev = QMediaDevices.defaultAudioOutput()
        if not default_dev.isNull() and self._mix_audio_out.device().id() != default_dev.id():
            self._mix_audio_out.setDevice(default_dev)

    def toggle_live_mix(self) -> None:
        if self._live_mix_playing:
            self.stop_live_mix()
            return
        if self._duration <= 0 and not self._segments:
            return
        try:
            self._sync_default_audio_output()
            self._mix_audio_out.setMuted(False)
            self._mix_audio_out.setVolume(0.95)
            if self._mix_dirty or not self._mix_wav_path.exists():
                self._mix_player.setSource(QUrl())
                build_live_mix_preview_wav(
                    duration_s=self._duration,
                    segments=self._segments,
                    out_wav=self._mix_wav_path,
                    bgm_path=self._bgm_path,
                    fallback_audio_path=self._fallback_audio_path,
                    custom_ffmpeg=self._custom_ffmpeg,
                )
                self._mix_dirty = False
            self._mix_player.setSource(QUrl.fromLocalFile(str(self._mix_wav_path.resolve())))
            start_ts = self.canvas._playhead
            if self._duration > 0 and start_ts >= max(0.0, self._duration - 0.15):
                start_ts = 0.0
                self.canvas.set_playhead(0.0)
            self._mix_player.setPosition(int(start_ts * 1000))
            self._live_mix_playing = True
            self.btn_live_mix.setIcon(FluentIcon.PAUSE)
            self.btn_live_mix.setText("Stop Live Mix")
            self._mix_player.play()
            self.liveMixStateChanged.emit(True, start_ts)
        except Exception as exc:
            logger.warning("Live timeline mix preview failed: %s", exc)
            self.stop_live_mix()

    def stop_live_mix(self) -> None:
        was_playing = self._live_mix_playing
        self._live_mix_playing = False
        self._mix_player.stop()
        self.btn_live_mix.setIcon(FluentIcon.PLAY)
        self.btn_live_mix.setText("Play Live Mix")
        if was_playing:
            self.liveMixStateChanged.emit(False, self.canvas._playhead)

    def _on_mix_position_changed(self, pos_ms: int) -> None:
        if not self._live_mix_playing:
            return
        ts = pos_ms / 1000.0
        self.set_playhead(ts, follow=True)
        self.timeScrubbed.emit(ts)

    def _on_mix_playback_state_changed(self, state) -> None:
        if state == QMediaPlayer.PlaybackState.StoppedState and self._live_mix_playing:
            self.stop_live_mix()

    def refresh_theme(self) -> None:
        self._header_rail.update()
        self.canvas.update()
        self.update()

    def _update_time_label(self, ts: float) -> None:
        dur = max(self._duration, max((s.end for s in self._segments), default=0.0))
        self.lbl_time.setText(f"{self._fmt(ts)} / {self._fmt(dur)}")

    @staticmethod
    def _fmt(sec: float) -> str:
        s = max(0.0, float(sec))
        mins = int(s) // 60
        rem = s - mins * 60
        return f"{mins:02d}:{rem:05.2f}"
