# app/ui/dubbing_table.py
"""Dubbing Track segment editor with clean 2-button Male (sky blue) | Female (pink) toggle, Auto-detect all, inline edit, single-line TTS, and Delete."""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import DubSegment, VoiceCatalog

MALE_ACTIVE_STYLE = (
    "QPushButton { background-color: #0284C7; color: #FFFFFF; border: 1px solid #38BDF8; "
    "border-radius: 4px; font-weight: 700; padding: 3px 8px; }"
)
FEMALE_ACTIVE_STYLE = (
    "QPushButton { background-color: #DB2777; color: #FFFFFF; border: 1px solid #F472B6; "
    "border-radius: 4px; font-weight: 700; padding: 3px 8px; }"
)
INACTIVE_TOGGLE_STYLE = (
    "QPushButton { background-color: #1E293B; color: #94A3B8; border: 1px solid #334155; "
    "border-radius: 4px; padding: 3px 8px; } "
    "QPushButton:hover { background-color: #334155; color: #E2E8F0; }"
)


class GenderToggleWidget(QWidget):
    """Clean 2-button Male (sky blue) | Female (pink) toggle per segment row."""

    genderChanged = Signal(str)

    def __init__(self, gender: str = "male", parent=None) -> None:
        super().__init__(parent)
        self._gender = "female" if (gender or "male").lower() == "female" else "male"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(4)

        self.btn_male = QPushButton("Male")
        self.btn_female = QPushButton("Female")
        self.btn_male.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_female.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_male.setFixedHeight(26)
        self.btn_female.setFixedHeight(26)

        lay.addWidget(self.btn_male)
        lay.addWidget(self.btn_female)

        self.btn_male.clicked.connect(lambda: self._select("male"))
        self.btn_female.clicked.connect(lambda: self._select("female"))
        self._apply_styles()

    def _select(self, g: str) -> None:
        if g != self._gender:
            self._gender = g
            self._apply_styles()
            self.genderChanged.emit(g)

    def _apply_styles(self) -> None:
        if self._gender == "male":
            self.btn_male.setStyleSheet(MALE_ACTIVE_STYLE)
            self.btn_female.setStyleSheet(INACTIVE_TOGGLE_STYLE)
        else:
            self.btn_male.setStyleSheet(INACTIVE_TOGGLE_STYLE)
            self.btn_female.setStyleSheet(FEMALE_ACTIVE_STYLE)


class DubbingTableWidget(QWidget):
    """Editable Dubbing Track with Male/Female toggles, Auto-detect all, inline text editing, single-line TTS, play, and delete."""

    autoDetectAllRequested = Signal()
    webGeminiAssistRequested = Signal()
    generateSingleTTSRequested = Signal(int)
    playSegmentAudioRequested = Signal(int)
    segmentDeleted = Signal(int)
    segmentsModified = Signal()
    segmentSelected = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._segments: List[DubSegment] = []
        self._male_voice = VoiceCatalog.KM_MALE.value
        self._female_voice = VoiceCatalog.KM_FEMALE.value
        self._populating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Header bar
        bar = QHBoxLayout()
        self.lbl_summary = QLabel("Dubbing Track — 0 segments")
        self.lbl_summary.setStyleSheet("font-weight: 700; color: #E2E8F0; font-size: 13px;")
        self.lbl_tally = QLabel("Male: 0  |  Female: 0")
        self.lbl_tally.setStyleSheet("color: #94A3B8; font-size: 12px;")

        self.btn_web_gemini = QPushButton("Web Gemini Chat")
        self.btn_web_gemini.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_web_gemini.setToolTip("Free assisted translation via gemini.google.com (Copy prompt & paste reply)")
        self.btn_web_gemini.setStyleSheet(
            "QPushButton { background-color: #4C1D95; color: #F8FAFC; border: 1px solid #8B5CF6; "
            "border-radius: 6px; padding: 5px 12px; font-weight: 600; }"
            "QPushButton:hover { background-color: #5B21B6; }"
        )
        self.btn_web_gemini.clicked.connect(self.webGeminiAssistRequested)

        self.btn_auto_detect = QPushButton("Auto-detect all")
        self.btn_auto_detect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_detect.setStyleSheet(
            "QPushButton { background-color: #0369A1; color: #F8FAFC; border: 1px solid #38BDF8; "
            "border-radius: 6px; padding: 5px 12px; font-weight: 600; }"
            "QPushButton:hover { background-color: #0284C7; }"
        )
        self.btn_auto_detect.clicked.connect(self.autoDetectAllRequested)

        bar.addWidget(self.lbl_summary)
        bar.addSpacing(12)
        bar.addWidget(self.lbl_tally)
        bar.addStretch(1)
        bar.addWidget(self.btn_web_gemini)
        bar.addWidget(self.btn_auto_detect)
        root.addLayout(bar)

        # Table
        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(["#", "Time", "Voice (M / F)", "Source", "Dubbed Text", "Actions"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(True)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 38)
        self.table.setColumnWidth(1, 118)
        self.table.setColumnWidth(2, 134)
        self.table.setColumnWidth(5, 192)

        self.table.itemChanged.connect(self._on_item_changed)
        self.table.cellClicked.connect(lambda r, _c: self.segmentSelected.emit(r))
        root.addWidget(self.table, 1)

    def set_voices(self, male_voice: str, female_voice: str) -> None:
        self._male_voice = male_voice
        self._female_voice = female_voice

    def set_segments(self, segments: List[DubSegment]) -> None:
        self._segments = segments
        self._rebuild_table()

    def _rebuild_table(self) -> None:
        self._populating = True
        try:
            self.table.setRowCount(len(self._segments))
            for row, seg in enumerate(self._segments):
                seg.index = row
                self.table.setRowHeight(row, 44)

                # Col 0: #
                idx_item = QTableWidgetItem(str(row + 1))
                idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                idx_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, 0, idx_item)

                # Col 1: Time
                t_item = QTableWidgetItem(f"{seg.start:.2f}s → {seg.end:.2f}s")
                t_item.setFlags(t_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                t_item.setToolTip(f"Duration: {seg.duration:.2f}s | Gender source: {seg.gender_source} ({seg.gender_confidence:.0%})")
                self.table.setItem(row, 1, t_item)

                # Col 2: Clean 2-button Male | Female toggle
                toggle = GenderToggleWidget(seg.gender, self.table)
                toggle.genderChanged.connect(lambda g, r=row: self._on_gender_toggled(r, g))
                self.table.setCellWidget(row, 2, toggle)

                # Col 3: Source Text
                src_item = QTableWidgetItem(seg.source_text)
                self.table.setItem(row, 3, src_item)

                # Col 4: Dubbed / Translated Text
                tr_item = QTableWidgetItem(seg.translated_text)
                if seg.leak_warning:
                    tr_item.setBackground(QColor("#78350F"))
                    tr_item.setToolTip(seg.leak_warning)
                elif seg.tts_status == "ok":
                    tr_item.setForeground(QColor("#E2E8F0"))
                    tr_item.setToolTip(f"TTS Ready ({seg.audio_duration:.2f}s) — {seg.voice_id}")
                elif seg.tts_status == "error":
                    tr_item.setBackground(QColor("#7F1D1D"))
                    tr_item.setToolTip(seg.error_message)
                self.table.setItem(row, 4, tr_item)

                # Col 5: Actions (Generate TTS, Play, Delete)
                act_w = QWidget(self.table)
                act_l = QHBoxLayout(act_w)
                act_l.setContentsMargins(2, 2, 2, 2)
                act_l.setSpacing(4)

                btn_tts = QPushButton("Generate TTS")
                btn_tts.setFixedHeight(26)
                btn_tts.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_tts.setStyleSheet(
                    "QPushButton { background: #1E293B; color: #38BDF8; border: 1px solid #334155; border-radius: 4px; padding: 2px 6px; font-size: 11px; }"
                    "QPushButton:hover { background: #334155; }"
                )
                btn_tts.clicked.connect(lambda _=False, r=row: self.generateSingleTTSRequested.emit(r))

                btn_play = QPushButton("▶")
                btn_play.setFixedSize(26, 26)
                btn_play.setEnabled(bool(seg.audio_path))
                btn_play.setToolTip("Play dubbed clip")
                btn_play.clicked.connect(lambda _=False, r=row: self.playSegmentAudioRequested.emit(r))

                btn_del = QPushButton("Delete")
                btn_del.setFixedHeight(26)
                btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_del.setStyleSheet(
                    "QPushButton { background: #3F1D2B; color: #FDA4AF; border: 1px solid #881337; border-radius: 4px; padding: 2px 6px; font-size: 11px; }"
                    "QPushButton:hover { background: #881337; color: #FFFFFF; }"
                )
                btn_del.clicked.connect(lambda _=False, r=row: self._delete_row(r))

                act_l.addWidget(btn_tts)
                act_l.addWidget(btn_play)
                act_l.addWidget(btn_del)
                self.table.setCellWidget(row, 5, act_w)
        finally:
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
