# app/ui/dubbing_table.py
"""Dubbing Track segment editor using PySide6-Fluent-Widgets (TableWidget, TogglePushButton, FluentIcon, ToolTipFilter)."""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    FluentIcon,
    PrimaryPushButton,
    PushButton,
    SmoothMode,
    StrongBodyLabel,
    TableWidget,
    TogglePushButton,
    ToolButton,
    ToolTipFilter,
    ToolTipPosition,
    TransparentToolButton,
)

from app.core.models import DubSegment, VoiceCatalog
from app.ui.window_chrome import get_preferred_khmer_font


class GenderToggleWidget(QWidget):
    """Clean 2-button Male | Female Fluent toggle per segment row."""

    genderChanged = Signal(str)

    def __init__(self, gender: str = "male", parent=None) -> None:
        super().__init__(parent)
        self._gender = "female" if (gender or "male").lower() == "female" else "male"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)

        self.btn_male = TogglePushButton("Male", self)
        self.btn_female = TogglePushButton("Female", self)
        self.btn_male.setFixedHeight(28)
        self.btn_female.setFixedHeight(28)

        lay.addWidget(self.btn_male)
        lay.addWidget(self.btn_female)

        self.btn_male.clicked.connect(lambda: self._select("male"))
        self.btn_female.clicked.connect(lambda: self._select("female"))
        self._apply_state()

    def _select(self, g: str) -> None:
        if g != self._gender:
            self._gender = g
            self._apply_state()
            self.genderChanged.emit(g)
        else:
            self._apply_state()

    def _apply_state(self) -> None:
        self.btn_male.blockSignals(True)
        self.btn_female.blockSignals(True)
        self.btn_male.setChecked(self._gender == "male")
        self.btn_female.setChecked(self._gender == "female")
        self.btn_male.blockSignals(False)
        self.btn_female.blockSignals(False)


class DubbingTableWidget(QWidget):
    """Editable Dubbing Track with Fluent TableWidget, Male/Female toggles, Auto-detect all,
    inline text editing, single-line TTS, play, and delete."""

    autoDetectAllRequested = Signal()
    webGeminiAssistRequested = Signal()
    generateSingleTTSRequested = Signal(int)
    playSegmentAudioRequested = Signal(int)
    segmentDeleted = Signal(int)
    segmentsModified = Signal()
    segmentsUpdated = Signal()
    segmentSelected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._segments: List[DubSegment] = []
        self._male_voice = VoiceCatalog.KM_MALE.value
        self._female_voice = VoiceCatalog.KM_FEMALE.value
        self._populating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Header bar
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.lbl_summary = StrongBodyLabel("Dubbing Track — 0 segments", self)
        self.lbl_tally = CaptionLabel("Male: 0  |  Female: 0", self)

        self.btn_web_gemini = PushButton(FluentIcon.CHAT, "Web Gemini Chat", self)
        self.btn_web_gemini.setToolTip("Free assisted translation via gemini.google.com (Copy prompt & paste reply)")
        self.btn_web_gemini.installEventFilter(ToolTipFilter(self.btn_web_gemini, 300, ToolTipPosition.TOP))
        self.btn_web_gemini.clicked.connect(self.webGeminiAssistRequested)

        self.btn_auto_detect = PrimaryPushButton(FluentIcon.PEOPLE, "Auto-detect all", self)
        self.btn_auto_detect.setToolTip("Run voice gender detection across all subtitle segments")
        self.btn_auto_detect.installEventFilter(ToolTipFilter(self.btn_auto_detect, 300, ToolTipPosition.TOP))
        self.btn_auto_detect.clicked.connect(self.autoDetectAllRequested)

        bar.addWidget(self.lbl_summary)
        bar.addSpacing(8)
        bar.addWidget(self.lbl_tally)
        bar.addStretch(1)
        bar.addWidget(self.btn_web_gemini)
        bar.addWidget(self.btn_auto_detect)
        root.addLayout(bar)

        # Fluent TableWidget
        self.table = TableWidget(self)
        self.table.setColumnCount(6)
        self.table.setRowCount(0)
        self.table.setBorderVisible(True)
        self.table.setBorderRadius(8)
        self.table.scrollDelagate.verticalSmoothScroll.setSmoothMode(SmoothMode.NO_SMOOTH)
        self.table.setHorizontalHeaderLabels(["#", "Time", "Voice (M / F)", "Source", "Dubbed Text", "Actions"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setWordWrap(True)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 42)
        self.table.setColumnWidth(1, 122)
        self.table.setColumnWidth(2, 146)
        self.table.setColumnWidth(5, 168)

        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellClicked.connect(lambda r, _c: self.segmentSelected.emit(r))
        root.addWidget(self.table, 1)

    def set_voices(self, male_voice: str, female_voice: str) -> None:
        self._male_voice = male_voice
        self._female_voice = female_voice

    def set_segments(self, segments: List[DubSegment]) -> None:
        self._segments = segments
        self._rebuild_table()
        self.segmentsUpdated.emit()

    def refresh_row_time(self, row: int) -> None:
        if not (0 <= row < len(self._segments)) or row >= self.table.rowCount():
            return
        seg = self._segments[row]
        item = self.table.item(row, 1)
        if item is not None:
            self._populating = True
            try:
                item.setText(f"{seg.start:.2f}s → {seg.end:.2f}s")
                item.setToolTip(
                    f"Duration: {seg.duration:.2f}s | Gender source: {seg.gender_source} ({seg.gender_confidence:.0%})"
                )
            finally:
                self._populating = False

    def select_row(self, row: int) -> None:
        if 0 <= row < self.table.rowCount():
            self.table.selectRow(row)
            item = self.table.item(row, 0)
            if item is not None:
                self.table.scrollToItem(item)

    def _rebuild_table(self) -> None:
        self._populating = True
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self._segments))
            khmer_font = QFont(get_preferred_khmer_font(), 11)
            source_font = QFont("Segoe UI", 10)
            for row, seg in enumerate(self._segments):
                seg.index = row
                self.table.setRowHeight(row, 54)

                # Col 0: #
                idx_item = QTableWidgetItem(str(row + 1))
                idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 0, idx_item)

                # Col 1: Time
                t_item = QTableWidgetItem(f"{seg.start:.2f}s → {seg.end:.2f}s")
                t_item.setFlags(t_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                t_item.setToolTip(
                    f"Duration: {seg.duration:.2f}s | Gender source: {seg.gender_source} ({seg.gender_confidence:.0%})"
                )
                self.table.setItem(row, 1, t_item)

                # Col 2: Fluent Male | Female toggle
                toggle = GenderToggleWidget(seg.gender, self.table)
                toggle.genderChanged.connect(lambda g, r=row: self._on_gender_toggled(r, g))
                self.table.setCellWidget(row, 2, toggle)

                # Col 3: Source Text
                src_item = QTableWidgetItem(seg.source_text)
                src_item.setFont(source_font)
                self.table.setItem(row, 3, src_item)

                # Col 4: Dubbed / Translated Text (crisp Khmer font sizing)
                tr_item = QTableWidgetItem(seg.translated_text)
                tr_item.setFont(khmer_font)
                if seg.leak_warning:
                    tr_item.setBackground(QColor(180, 83, 9, 95))
                    tr_item.setToolTip(seg.leak_warning)
                elif seg.tts_status == "ok":
                    tr_item.setToolTip(f"TTS Ready ({seg.audio_duration:.2f}s) — {seg.voice_id}")
                elif seg.tts_status == "error":
                    tr_item.setBackground(QColor(185, 28, 28, 95))
                    tr_item.setToolTip(seg.error_message)
                self.table.setItem(row, 4, tr_item)

                # Col 5: Fluent Actions (Generate TTS, Play, Delete)
                act_w = QWidget(self.table)
                act_l = QHBoxLayout(act_w)
                act_l.setContentsMargins(2, 2, 2, 2)
                act_l.setSpacing(4)

                btn_tts = PushButton(FluentIcon.MICROPHONE, "TTS", act_w)
                btn_tts.setFixedHeight(28)
                btn_tts.setToolTip("Generate Edge TTS for this line")
                btn_tts.installEventFilter(ToolTipFilter(btn_tts, 300, ToolTipPosition.TOP))
                btn_tts.clicked.connect(lambda _=False, r=row: self.generateSingleTTSRequested.emit(r))

                btn_play = ToolButton(FluentIcon.PLAY, act_w)
                btn_play.setFixedSize(28, 28)
                btn_play.setEnabled(bool(seg.audio_path))
                btn_play.setToolTip("Play dubbed clip")
                btn_play.installEventFilter(ToolTipFilter(btn_play, 300, ToolTipPosition.TOP))
                btn_play.clicked.connect(lambda _=False, r=row: self.playSegmentAudioRequested.emit(r))

                btn_del = TransparentToolButton(FluentIcon.DELETE, act_w)
                btn_del.setFixedSize(28, 28)
                btn_del.setToolTip("Delete segment")
                btn_del.installEventFilter(ToolTipFilter(btn_del, 300, ToolTipPosition.TOP))
                btn_del.clicked.connect(lambda _=False, r=row: self._delete_row(r))

                act_l.addWidget(btn_tts)
                act_l.addWidget(btn_play)
                act_l.addWidget(btn_del)
                self.table.setCellWidget(row, 5, act_w)
        finally:
            self.table.setUpdatesEnabled(True)
            self._populating = False
        self._update_summary()

    def _on_gender_toggled(self, row: int, gender: str) -> None:
        if 0 <= row < len(self._segments):
            seg = self._segments[row]
            seg.gender = gender
            seg.gender_source = "manual"
            seg.gender_confidence = 1.0
            seg.voice_id = self._female_voice if gender == "female" else self._male_voice
            self._update_summary()
            self.segmentsModified.emit()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._populating:
            return
        row, col = item.row(), item.column()
        if not (0 <= row < len(self._segments)):
            return
        seg = self._segments[row]
        if col == 3:
            seg.source_text = item.text().strip()
            self.segmentsModified.emit()
        elif col == 4:
            seg.translated_text = item.text().strip()
            seg.leak_warning = ""
            self._populating = True
            try:
                item.setBackground(QBrush())
                item.setToolTip("")
            finally:
                self._populating = False
            self.segmentsModified.emit()

    def _delete_row(self, row: int) -> None:
        if 0 <= row < len(self._segments):
            self._segments.pop(row)
            self._rebuild_table()
            self.segmentDeleted.emit(row)
            self.segmentsModified.emit()

    def _update_summary(self) -> None:
        total = len(self._segments)
        males = sum(1 for s in self._segments if s.gender == "male")
        females = total - males
        ready = sum(1 for s in self._segments if s.tts_status == "ok")
        self.lbl_summary.setText(f"Dubbing Track — {total} segments ({ready} TTS ready)")
        self.lbl_tally.setText(f"Male: {males}  |  Female: {females}")
