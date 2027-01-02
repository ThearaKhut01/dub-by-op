# app/engines/exporter.py
"""FFmpeg single-pass video composer & Khmer-safe 9-style animated ASS/libass caption engine."""

from __future__ import annotations

import logging
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg, select_video_encoder
from app.core.models import (
    CANVAS_PRESETS,
    CAPTION_STYLES,
    CaptionConfig,
    DesignConfig,
    DubSegment,
)

logger = logging.getLogger("dub_by_op.exporter")

KHMER_COENG = "\u17D2"
KHMER_RANGE_RE = re.compile(r"[\u1780-\u17FF]")
# Khmer dependent vowels, register shifters, signs, and diacritics that attach to their base consonant
KHMER_COMBINING_RE = re.compile(r"[\u17B6-\u17D1\u17D3\u17DD\u200B\u200C\u200D]")
# Atomic Khmer grapheme cluster: base consonant/indep-vowel + optional shifter (៉/៊)
# + optional (coeng + subscript consonant + optional shifter)* + dependent vowels + signs/diacritics
KHMER_CLUSTER_RE = re.compile(
    r"[\u1780-\u17B3][\u17C9\u17CA]?(?:\u17D2[\u1780-\u17B3][\u17C9\u17CA]?)*[\u17B6-\u17D1\u17D3\u17DD]*|[^\s]"
)
KHMER_VOWEL_RE = re.compile(r"[\u17A3-\u17B3\u17B6-\u17C5]")
KHMER_PUNCT_CHARS = set("។៕៖ៗ?!,.;:…")
KHMER_CLAUSE_BREAK_PUNCT = set("។៕៖?!,")
KHMER_NASALS = set("ងញណនម")

_KHMERNLTK_TOKENIZE = None
_KHMERNLTK_CHECKED = False


def _get_optional_khmernltk():
    global _KHMERNLTK_TOKENIZE, _KHMERNLTK_CHECKED
    if not _KHMERNLTK_CHECKED:
        _KHMERNLTK_CHECKED = True
        try:
            from khmernltk import word_tokenize as _wt  # type: ignore

            _KHMERNLTK_TOKENIZE = _wt
        except Exception:
            _KHMERNLTK_TOKENIZE = None
    return _KHMERNLTK_TOKENIZE


def is_khmer_text(text: str) -> bool:
    return bool(KHMER_RANGE_RE.search(text or ""))


def split_khmer_graphemes(text: str) -> List[str]:
    """Split text into atomic grapheme clusters so Khmer coeng subscripts (U+17D2), dependent vowels,
    register shifters, and diacritics always stay attached to their base consonant."""
    return KHMER_CLUSTER_RE.findall(text or "")


def split_khmer_syllables(token: str) -> List[str]:
    """Segment a Khmer token into complete orthographic syllables/words without ever splitting inside
    a grapheme cluster, subscript (coeng), dependent vowel, diacritic, or CVC coda consonant.

    Example: 'ខ្ញុំចង់ទៅដែរតើបង។' -> ['ខ្ញុំ', 'ចង់', 'ទៅ', 'ដែរ', 'តើ', 'បង។']
    """
    raw = (token or "").strip()
    if not raw:
        return []
    if not is_khmer_text(raw):
        return [raw]

    # Prefer khmernltk word segmentation when available, validating no grapheme/coeng breaks
    wt = _get_optional_khmernltk()
    if wt is not None:
        try:
            parts = [p for p in wt(raw, return_tokens=True) if p and not p.isspace()]
            if parts and "".join(parts) == raw and all(
                not p.startswith(KHMER_COENG) and not p.endswith(KHMER_COENG) for p in parts
            ):
                # Re-attach any standalone punctuation to the preceding word
                merged: List[str] = []
                for p in parts:
                    if merged and all(ch in KHMER_PUNCT_CHARS for ch in p):
                        merged[-1] += p
                    else:
                        merged.append(p)
                return merged
        except Exception:
            pass

    clusters = split_khmer_graphemes(raw)
    if not clusters:
        return []
    n = len(clusters)

    def _is_kh_cons_base(c: str) -> bool:
        return bool(c) and "\u1780" <= c[0] <= "\u17A2"

    def _has_vowel(c: str) -> bool:
        return bool(KHMER_VOWEL_RE.search(c))

    def _has_sub(c: str) -> bool:
        return KHMER_COENG in c

    def _has_samyok(c: str) -> bool:
        return "\u17D0" in c

    def _is_final_mark_coda(c: str) -> bool:
        # Single consonant + bantoc (់) / robat (៌) / toandakhiat (៍) with no vowel or subscript -> always coda
        return (
            _is_kh_cons_base(c)
            and not _has_vowel(c)
            and not _has_sub(c)
            and any(m in c for m in ("\u17CB", "\u17CC", "\u17CD"))
        )

    def _is_bare_cons(c: str) -> bool:
        return len(c) == 1 and "\u1780" <= c <= "\u17A2"

    def _is_closed_onset(c: str) -> bool:
        # Clusters ending in visarga (ះ), yuukaleapintu (ៈ), ahsda (៏), ៅ, ៃ, or non-ាំ nikahit (ុំ/ឹំ) close the syllable
        if any(m in c for m in ("\u17C7", "\u17C8", "\u17CF", "\u17C5", "\u17C3")):
            return True
        if "\u17C6" in c and "\u17B6" not in c:
            return True
        return False

    def _is_bvn_prefix(prev_c: str, next_c: str) -> bool:
        # Khmer causative bVN- prefix (បញ្ជា, បណ្តេញ, បង្ហាញ, បន្តិច, បន្ថែម, បញ្ចប់...)
        return prev_c == "ប" and bool(next_c) and next_c[0] in KHMER_NASALS and _has_sub(next_c)

    def _starts_robos(idx: int) -> bool:
        # High-frequency 2-syllable preposition 'របស់' (រ + ប + ស់)
        return idx + 2 < n and clusters[idx] == "រ" and clusters[idx + 1] == "ប" and clusters[idx + 2] == "ស់"

    syllables: List[str] = []
    i = 0
    while i < n:
        cur = clusters[i]
        if cur in KHMER_PUNCT_CHARS:
            if syllables:
                syllables[-1] += cur
            else:
                syllables.append(cur)
            i += 1
            continue

        if not (cur and "\u1780" <= cur[0] <= "\u17B3"):
            syllables.append(cur)
            i += 1
            continue

        if _starts_robos(i):
            cur = "របស់"
            i += 3
            while i < n and clusters[i] in KHMER_PUNCT_CHARS:
                cur += clusters[i]
                i += 1
            syllables.append(cur)
            continue

        if i + 1 < n and _is_bvn_prefix(cur, clusters[i + 1]):
            cur = cur + clusters[i + 1]
            i += 1

        if i + 1 < n:
            nxt = clusters[i + 1]
            if _is_final_mark_coda(nxt) and not _is_closed_onset(cur):
                cur += nxt
                i += 2
            elif _has_samyok(cur) and _is_kh_cons_base(nxt) and not _has_vowel(nxt):
                cur += nxt
                i += 2
            elif _is_bare_cons(nxt) and not _is_closed_onset(cur) and not _starts_robos(i + 1):
                if "\u17C6" in cur and nxt != "ង":
                    i += 1
                else:
                    # Count consecutive bare consonants starting at i + 1 (stopping before 'របស់')
                    j = i + 1
                    while j < n and _is_bare_cons(clusters[j]) and not _starts_robos(j):
                        j += 1
                    run_len = j - (i + 1)
                    after = clusters[j] if j < n else ""
                    eff_len = run_len
                    if after and (
                        _is_final_mark_coda(after)
                        or _is_bvn_prefix(clusters[j - 1], after)
                    ):
                        eff_len = max(0, run_len - 1)

                    if not _has_vowel(cur):
                        take_coda = eff_len >= 1
                    else:
                        take_coda = (eff_len % 2 == 1)

                    if take_coda:
                        cur += nxt
                        i += 2
                    else:
                        i += 1
            else:
                i += 1
        else:
            i += 1

        while i < n and clusters[i] in KHMER_PUNCT_CHARS:
            cur += clusters[i]
            i += 1
        syllables.append(cur)

    return syllables


def chunk_caption_cues(text: str, words_per_cue: int = 4) -> List[str]:
    """Rule §3.6: Split caption lines on real word/syllable boundaries with ZERO mid-syllable splits
    (e.g. 'ដែរ' is never broken into 'ដែ' + 'រ') and ZERO 1-letter orphans.

    Strategy:
    1. Split on explicit spaces and zero-width spaces (\\u200B).
    2. For Khmer tokens, segment into complete orthographic syllables/words (keeping dependent vowels,
       coeng subscripts, diacritics, and CVC coda consonants intact) and attach punctuation to its word.
    3. Group syllables/words into cues of `words_per_cue` while preferring clause breaks after
       Khmer/sentence punctuation (។, ៕, ៖, ?, !, ,).
    """
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return []

    wpc = max(1, int(words_per_cue))
    spaced_tokens = [t for t in re.split(r"[\s\u200B]+", raw) if t]

    if is_khmer_text(raw):
        # Build syllable/word units as (text, had_leading_space_before_this_unit)
        units: List[Tuple[str, bool]] = []
        for tok_idx, tok in enumerate(spaced_tokens):
            sub_units = split_khmer_syllables(tok) if is_khmer_text(tok) else [tok]
            for sub_idx, sw in enumerate(sub_units):
                units.append((sw, tok_idx > 0 and sub_idx == 0))

        if len(units) <= wpc:
            return [raw]

        def _join_units(group: List[Tuple[str, bool]]) -> str:
            out: List[str] = []
            for gi, (u_txt, lead_sp) in enumerate(group):
                if gi > 0 and lead_sp:
                    out.append(" ")
                out.append(u_txt)
            return "".join(out).strip()

        grouped: List[List[Tuple[str, bool]]] = []
        cur_group: List[Tuple[str, bool]] = []
        for unit in units:
            cur_group.append(unit)
            ends_clause = bool(unit[0]) and unit[0][-1] in KHMER_CLAUSE_BREAK_PUNCT
            if len(cur_group) >= wpc or (ends_clause and len(cur_group) >= max(2, wpc - 1)):
                grouped.append(cur_group)
                cur_group = []
        if cur_group:
            grouped.append(cur_group)

        # Merge trailing 1-cluster orphan cleanly into previous cue
        if len(grouped) >= 2:
            tail_txt = _join_units(grouped[-1])
            if len(split_khmer_graphemes(tail_txt)) <= 1:
                grouped[-2].extend(grouped[-1])
                grouped.pop()
        return [_join_units(g) for g in grouped if _join_units(g)]

    if len(spaced_tokens) > 1:
        return _group_tokens_no_orphan(spaced_tokens, wpc)

    return [raw]


def _estimate_line_width_px(line: str, preview_font_px: int) -> float:
    """Conservative pixel-width estimate at Qt/calibrated ASS size so cues never overflow the video frame."""
    if not line:
        return 0.0
    total = 0.0
    for cluster in split_khmer_graphemes(line):
        if is_khmer_text(cluster):
            total += preview_font_px * 0.80
        else:
            total += preview_font_px * 0.58
    total += line.count(" ") * preview_font_px * 0.30
    return total


def wrap_caption_cue_to_width(cue_text: str, max_width_px: int, preview_font_px: int) -> str:
    """Insert explicit line breaks (`\\n`) if a cue exceeds the caption box width, never breaking
    inside a Khmer syllable, grapheme cluster, or coeng subscript."""
    text = (cue_text or "").strip()
    if not text or max_width_px <= 0:
        return text
    if _estimate_line_width_px(text, preview_font_px) <= max_width_px:
        return text

    # Prefer wrapping at existing spaces first
    words = [w for w in text.split(" ") if w]
    if len(words) > 1:
        lines: List[str] = []
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            if _estimate_line_width_px(cand, preview_font_px) <= max_width_px:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
        final_lines: List[str] = []
        for ln in lines:
            if _estimate_line_width_px(ln, preview_font_px) > max_width_px:
                final_lines.extend(_wrap_single_token_balanced(ln, max_width_px, preview_font_px))
            else:
                final_lines.append(ln)
        return "\n".join(final_lines)

    return "\n".join(_wrap_single_token_balanced(text, max_width_px, preview_font_px))


def _wrap_single_token_balanced(token: str, max_width_px: int, preview_font_px: int) -> List[str]:
    """Wrap a long space-less Khmer token strictly on syllable boundaries (never mid-syllable)."""
    units = split_khmer_syllables(token) if is_khmer_text(token) else split_khmer_graphemes(token)
    if len(units) <= 1:
        return [token]

    lines: List[str] = []
    cur = units[0]
    for unit in units[1:]:
        cand = cur + unit
        if _estimate_line_width_px(cand, preview_font_px) <= max_width_px:
            cur = cand
        else:
            lines.append(cur)
            cur = unit
    lines.append(cur)

    # Guard against a 1-cluster trailing orphan line
    if len(lines) >= 2 and len(split_khmer_graphemes(lines[-1])) <= 1:
        lines[-2] = lines[-2] + lines[-1]
        lines.pop()
    return lines


def _group_tokens_no_orphan(tokens: List[str], words_per_cue: int) -> List[str]:
    if len(tokens) <= words_per_cue:
        return [" ".join(tokens)]

    chunks: List[str] = []
    for i in range(0, len(tokens), words_per_cue):
        chunks.append(" ".join(tokens[i : i + words_per_cue]))

    # Prevent a 1-letter or 1-cluster dangling orphan in the final chunk
    if len(chunks) >= 2:
        last_clusters = split_khmer_graphemes(chunks[-1])
        if len(last_clusters) <= 1 or len(chunks[-1].strip()) <= 1:
            chunks[-2] = chunks[-2] + " " + chunks[-1]
            chunks.pop()
    return chunks


def calibrate_ass_fontsize(preview_font_px: int, font_family: str) -> int:
    """Calibrate libass ASS Fontsize to match Qt QFont.setPixelSize() visually pixel-for-pixel.

    Qt's setPixelSize() scales the em-square (UPM), whereas libass/VSFilter scales Fontsize
    by (usWinAscent + usWinDescent). Ratios below are directly measured Qt vs FFmpeg/libass
    glyph bounding boxes on Windows.
    """
    fam = (font_family or "").strip().lower()
    if "noto sans khmer" in fam or ("noto" in fam and "khmer" in fam):
        factor = 1.92
    elif "battambang" in fam:
        factor = 1.60
    elif "kantumruy" in fam:
        factor = 1.52
    elif "leelawadee" in fam:
        factor = 1.32
    elif "khmer ui" in fam:
        factor = 1.12
    elif fam == "arial":
        factor = 1.12
    elif any(k in fam for k in ("khmer", "hanuman", "siemreap", "moul", "bokor", "daunpenh", "preahvihear", "suwannaphum")):
        factor = 1.25
    else:
        factor = 1.0
    return max(12, int(round(float(preview_font_px) * factor)))


def compute_proportional_outline_shadow(ass_fontsize: int) -> Tuple[float, float]:
    """Rule §3.6: Scale Outline and Shadow proportionally with calibrated font size."""
    outline = round(max(1.5, ass_fontsize * 0.065), 2)
    shadow = round(max(1.0, ass_fontsize * 0.045), 2)
    return outline, shadow


def hex_to_ass_color(hex_color: str, opacity: float = 1.0) -> str:
    """Convert #RRGGBB + opacity (0..1) into ASS &HAABBGGRR format (AA=00 opaque, FF transparent)."""
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    alpha = int(round((1.0 - max(0.0, min(1.0, opacity))) * 255))
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _format_ass_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    hrs = int(s // 3600)
    mins = int((s % 3600) // 60)
    secs = int(s % 60)
    cs = int(round((s - int(s)) * 100))
    if cs >= 100:
        cs = 99
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return (text or "").replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def _build_style_animation_events(
    cue_text: str,
    start: float,
    end: float,
    style: str,
    pos_x: int,
    pos_y: int,
    primary_ass: str,
    highlight_ass: str,
    outline_ass: str,
) -> List[Tuple[float, float, str]]:
    """Generate ASS Dialogue override payloads for all 9 animated caption styles."""
    dur_ms = max(100, int(round((end - start) * 1000)))
    safe = _escape_ass_text(cue_text)
    pos = f"\\an5\\pos({pos_x},{pos_y})"

    if style == "Classic":
        return [(start, end, f"{{{pos}\\fad(80,80)}}{safe}")]

    if style == "Bold Pop":
        return [(start, end, f"{{{pos}\\fscx85\\fscy85\\t(0,120,\\fscx108\\fscy108)\\t(120,220,\\fscx100\\fscy100)}}{safe}")]

    if style == "Karaoke":
        # Progressive karaoke highlight using \kf across lines and syllable/word units
        raw_lines = cue_text.split("\n")
        line_parts: List[List[str]] = []
        total_units = 0
        for ln in raw_lines:
            toks = [t for t in ln.split(" ") if t]
            if len(toks) <= 1:
                toks = (split_khmer_syllables(ln) if is_khmer_text(ln) else split_khmer_graphemes(ln)) or ([ln] if ln else [])
                line_parts.append(toks)
            else:
                expanded_ln: List[str] = []
                for i, t in enumerate(toks):
                    subs = split_khmer_syllables(t) if is_khmer_text(t) else [t]
                    for j, s_tok in enumerate(subs):
                        expanded_ln.append((" " + s_tok) if (i > 0 and j == 0) else s_tok)
                line_parts.append(expanded_ln)
            total_units += len(line_parts[-1])
        cs_per = max(5, int(round((dur_ms / 10.0) / max(1, total_units))))
        rendered_lines = [
            "".join(f"{{\\kf{cs_per}}}{_escape_ass_text(tok)}" for tok in parts)
            for parts in line_parts
        ]
        body = "\\N".join(rendered_lines)
        return [(start, end, f"{{{pos}\\1c{highlight_ass}\\2c{primary_ass}}}{body}")]

    if style == "Typewriter":
        # Reveal grapheme clusters progressively without breaking Khmer coeng subscripts
        clusters = split_khmer_graphemes(cue_text)
        if len(clusters) <= 1:
            return [(start, end, f"{{{pos}}}{safe}")]
        events: List[Tuple[float, float, str]] = []
        step = (end - start) / float(len(clusters))
        for i in range(1, len(clusters) + 1):
            t0 = start + (i - 1) * step
            t1 = end if i == len(clusters) else (start + i * step)
            partial = _escape_ass_text("".join(clusters[:i]))
            events.append((t0, t1, f"{{{pos}}}{partial}"))
        return events

    if style == "One Word":
        raw_tokens = [t for t in cue_text.replace("\n", " ").split(" ") if t]
        tokens: List[str] = []
        for t in raw_tokens:
            tokens.extend(split_khmer_syllables(t) if is_khmer_text(t) else [t])
        if len(tokens) <= 1:
            return [(start, end, f"{{{pos}\\1c{highlight_ass}\\fscx90\\fscy90\\t(0,90,\\fscx112\\fscy112)\\t(90,180,\\fscx100\\fscy100)}}{safe}")]
        events = []
        step = (end - start) / float(len(tokens))
        for i, tok in enumerate(tokens):
            t0 = start + i * step
            t1 = start + (i + 1) * step
            events.append(
                (
                    t0,
                    t1,
                    f"{{{pos}\\1c{highlight_ass}\\fscx90\\fscy90\\t(0,90,\\fscx112\\fscy112)\\t(90,180,\\fscx100\\fscy100)}}{_escape_ass_text(tok)}",
                )
            )
        return events

    if style == "Neon":
        return [(start, end, f"{{{pos}\\1c{highlight_ass}\\3c{highlight_ass}\\blur6\\bord4\\shad0\\fad(60,60)}}{safe}")]

    if style == "3D Pop":
        return [(start, end, f"{{{pos}\\shad5\\3c{outline_ass}\\4c{outline_ass}\\fscx92\\fscy92\\t(0,110,\\fscx105\\fscy105)\\t(110,210,\\fscx100\\fscy100)}}{safe}")]

    if style == "Gradient":
        # Two-tone accent fade animation between primary and highlight colors
        mid_ms = max(120, dur_ms // 2)
        return [(start, end, f"{{{pos}\\1c{primary_ass}\\t(0,{mid_ms},\\1c{highlight_ass})\\t({mid_ms},{dur_ms},\\1c{primary_ass})}}{safe}")]

    if style == "Beast":
        # High-impact punchy bold yellow/white pop with thick outline and fast bounce
        return [(start, end, f"{{{pos}\\b1\\1c{highlight_ass}\\3c{outline_ass}\\bord6\\shad3\\fscx80\\fscy80\\t(0,95,\\fscx114\\fscy114)\\t(95,180,\\fscx100\\fscy100)}}{safe}")]

    return [(start, end, f"{{{pos}}}{safe}")]


def generate_ass_subtitles(
    segments: Sequence[DubSegment],
    caption_cfg: CaptionConfig,
    canvas_w: int,
    canvas_h: int,
    out_ass_path: Path,
    text_overlay_cfg=None,
    video_duration: float = 0.0,
) -> Path:
    """Write Khmer-safe ASS subtitle file using Leelawadee UI, Spacing=0, calibrated Fontsize, and proportional Outline/Shadow."""
    out_ass_path.parent.mkdir(parents=True, exist_ok=True)
    font_family = caption_cfg.font_family or "Leelawadee UI"
    # Force Leelawadee UI only if Khmer text is present and current font isn't Khmer-safe
    any_khmer = any(is_khmer_text(s.translated_text or s.source_text) for s in segments)
    khmer_safe_tokens = (
        "leelawadee", "khmer", "noto", "kantumruy", "battambang",
        "hanuman", "siemreap", "moul", "bokor", "daunpenh", "preahvihear", "suwannaphum",
    )
    if any_khmer and not any(tok in font_family.lower() for tok in khmer_safe_tokens):
        font_family = "Leelawadee UI"

    cal_size = calibrate_ass_fontsize(caption_cfg.font_size, font_family)
    # Outline/shadow scale with visual preview font size (not inflated by tall Khmer TTF ascender ratios)
    outline, shadow = compute_proportional_outline_shadow(int(round(caption_cfg.font_size * 1.25)))
    primary_ass = hex_to_ass_color(caption_cfg.primary_color_hex, caption_cfg.opacity)
    highlight_ass = hex_to_ass_color(caption_cfg.highlight_color_hex, caption_cfg.opacity)
    outline_ass = hex_to_ass_color(caption_cfg.outline_color_hex, caption_cfg.opacity)
    back_ass = hex_to_ass_color("#000000", 0.55 * caption_cfg.opacity)

    # Center anchor and safe horizontal wrap width inside the user's caption box
    cx, cy, cw, ch = caption_cfg.rect.to_pixels(canvas_w, canvas_h)
    pos_x = cx + cw // 2
    pos_y = cy + ch // 2
    safe_box_w = max(140, min(cw, canvas_w - 48))
    margin_l = max(24, cx)
    margin_r = max(24, canvas_w - (cx + cw))

    lines: List[str] = [
        "[Script Info]",
        "Title: Dub by OP Captions",
        "ScriptType: v4.00+",
        f"PlayResX: {canvas_w}",
        f"PlayResY: {canvas_h}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # Rule §3.6: Spacing=0 for Khmer coeng subscript shaping integrity
        f"Style: Default,{font_family},{cal_size},{primary_ass},{highlight_ass},{outline_ass},{back_ass},-1,0,0,0,100,100,0,0,1,{outline},{shadow},5,{margin_l},{margin_r},24,1",
    ]

    # Optional Brand Custom Text overlay rendered via libass complex shaping (100% Khmer-safe!)
    if text_overlay_cfg is not None and text_overlay_cfg.enabled and text_overlay_cfg.text.strip():
        t_font = text_overlay_cfg.font_family or "Leelawadee UI"
        t_size = calibrate_ass_fontsize(text_overlay_cfg.font_size, t_font)
        t_out, t_shad = compute_proportional_outline_shadow(int(round(text_overlay_cfg.font_size * 1.25)))
        t_prim = hex_to_ass_color(text_overlay_cfg.color_hex, text_overlay_cfg.opacity)
        t_ol = hex_to_ass_color(text_overlay_cfg.outline_color_hex, text_overlay_cfg.opacity)
        lines.append(
            f"Style: BrandText,{t_font},{t_size},{t_prim},{t_prim},{t_ol},{back_ass},-1,0,0,0,100,100,0,0,1,{t_out},{t_shad},5,16,16,16,1"
        )

    lines.extend(
        [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    if text_overlay_cfg is not None and text_overlay_cfg.enabled and text_overlay_cfg.text.strip():
        tx, ty, tw, th = text_overlay_cfg.rect.to_pixels(canvas_w, canvas_h)
        t_pos_x = tx + tw // 2
        t_pos_y = ty + th // 2
        blur_tag = f"\\blur{text_overlay_cfg.blur:.1f}" if text_overlay_cfg.blur > 0.05 else ""
        t_end = max(video_duration, max((s.end for s in segments), default=10.0)) + 1.0
        lines.append(
            f"Dialogue: 2,{_format_ass_time(0.0)},{_format_ass_time(t_end)},BrandText,,0,0,0,,{{\\an5\\pos({t_pos_x},{t_pos_y}){blur_tag}}}{_escape_ass_text(text_overlay_cfg.text)}"
        )

    if caption_cfg.enabled:
        style_name = caption_cfg.style if caption_cfg.style in CAPTION_STYLES else "Classic"
        for seg in segments:
            text = (seg.translated_text or seg.source_text or "").strip()
            if not text or seg.end <= seg.start:
                continue
            cues = chunk_caption_cues(text, words_per_cue=caption_cfg.words_per_cue)
            if not cues:
                continue
            step = (seg.end - seg.start) / float(len(cues))
            for idx, cue in enumerate(cues):
                c_start = seg.start + idx * step
                c_end = seg.end if idx == len(cues) - 1 else (seg.start + (idx + 1) * step)
                wrapped_cue = wrap_caption_cue_to_width(cue, safe_box_w, caption_cfg.font_size)
                evts = _build_style_animation_events(
                    cue_text=wrapped_cue,
                    start=c_start,
                    end=c_end,
                    style=style_name,
                    pos_x=pos_x,
                    pos_y=pos_y,
                    primary_ass=primary_ass,
                    highlight_ass=highlight_ass,
                    outline_ass=outline_ass,
                )
                for e_start, e_end, payload in evts:
                    lines.append(
                        f"Dialogue: 1,{_format_ass_time(e_start)},{_format_ass_time(e_end)},Default,,0,0,0,,{payload}"
                    )

    out_ass_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return out_ass_path


def resolve_canvas_dimensions(preset: str, src_w: int, src_h: int) -> Tuple[int, int]:
    dims = CANVAS_PRESETS.get(preset)
    if dims is None:
        w = src_w if src_w % 2 == 0 else src_w - 1
        h = src_h if src_h % 2 == 0 else src_h - 1
        return max(2, w), max(2, h)
    return dims


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows path for FFmpeg libass filter argument (e.g. C\\:/dir/file.ass)."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


@dataclass
class ExportFilterPlan:
    input_args: List[str]
    filter_complex: str
    video_map: str
    audio_map: str
    canvas_w: int
    canvas_h: int


def build_export_filter_graph(
    source_video: Path,
    src_w: int,
    src_h: int,
    duration: float,
    design: DesignConfig,
    segments: Sequence[DubSegment],
    bgm_wav: Optional[Path] = None,
    ass_path: Optional[Path] = None,
    ducking_enabled: bool = True,
    ducking_threshold_db: float = -24.0,
    ducking_ratio: float = 6.0,
    loudnorm_target_lufs: float = -16.0,
) -> ExportFilterPlan:
    """Build single-pass FFmpeg filter_complex covering Canvas, Background, Transform, Blur Box, Logo,
    Sponsor PiP Video, Custom Text / Khmer ASS Captions (shaping=complex), sidechaincompress ducking, and -16 LUFS loudnorm."""
    cw, ch = resolve_canvas_dimensions(design.canvas_preset, src_w, src_h)
    input_args: List[str] = ["-i", str(source_video)]
    next_idx = 1
    filters: List[str] = []

    # --- 1. Background layer ---
    bg = design.background
    if bg.mode == "Colour":
        col = (bg.color_hex or "#0F172A").lstrip("#")
        filters.append(f"color=c=0x{col}:s={cw}x{ch}:d={max(1.0, duration):.3f}[bg]")
    elif bg.mode == "Gradient":
        top = (bg.gradient_top_hex or "#0F172A").lstrip("#")
        bot = (bg.gradient_bottom_hex or "#1E293B").lstrip("#")
        tr, tg, tb = int(top[0:2], 16), int(top[2:4], 16), int(top[4:6], 16)
        br, bg_g, bb = int(bot[0:2], 16), int(bot[2:4], 16), int(bot[4:6], 16)
        filters.append(
            f"color=c=black:s={cw}x{ch}:d={max(1.0, duration):.3f},format=rgb24,"
            f"geq=r='{tr}+({br}-{tr})*Y/H':g='{tg}+({bg_g}-{tg})*Y/H':b='{tb}+({bb}-{tb})*Y/H',"
            f"format=yuv420p[bg]"
        )
    else:
        # Blurred full-bleed background from source video (ZERO black pillarbox/letterbox bars!)
        sigma = max(1.0, min(60.0, float(bg.blur_sigma)))
        filters.append(
            f"[0:v]scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch},gblur=sigma={sigma:.1f}[bg]"
        )

    # --- 2. Foreground Video with Transform (Rotate, Flip H, Flip V, Normalized Rect) ---
    tf = design.transform
    vx, vy, vw, vh = tf.rect.to_pixels(cw, ch)
    tf_chain: List[str] = []
    if tf.rotate_deg == 90:
        tf_chain.append("transpose=1")
    elif tf.rotate_deg == 180:
        tf_chain.append("hflip,vflip")
    elif tf.rotate_deg == 270:
        tf_chain.append("transpose=2")
    if tf.flip_h:
        tf_chain.append("hflip")
    if tf.flip_v:
        tf_chain.append("vflip")
    tf_chain.append(f"scale={vw}:{vh}:force_original_aspect_ratio=decrease")
    tf_chain.append("setsar=1")
    filters.append(f"[0:v]{','.join(tf_chain)}[fg]")
    filters.append(f"[bg][fg]overlay=x={vx}+({vw}-w)/2:y={vy}+({vh}-h)/2:shortest=1[v_base]")
    current_v = "v_base"

    # --- 3. Blur Box (hides burned-in original subtitles) ---
    if design.blur_box.enabled:
        bx, by, bw, bh = design.blur_box.rect.to_pixels(cw, ch)
        b_sigma = max(2.0, min(60.0, float(design.blur_box.blur_strength)))
        filters.append(f"[{current_v}]split=2[v_pre_bb][v_for_bb]")
        filters.append(f"[v_for_bb]crop={bw}:{bh}:{bx}:{by},gblur=sigma={b_sigma:.1f}[bb_patch]")
        filters.append(f"[v_pre_bb][bb_patch]overlay={bx}:{by}[v_bb]")
        current_v = "v_bb"

    # --- 4. Logo Overlay (PNG/JPG/WebP, size, gblur, opacity) ---
    logo = design.logo_overlay
    if logo.enabled and logo.image_path:
        logo_idx = next_idx
        next_idx += 1
        input_args.extend(["-i", str(logo.image_path)])
        lx, ly, lw, lh = logo.rect.to_pixels(cw, ch)
        l_chain = [f"scale={lw}:{lh}:force_original_aspect_ratio=decrease", "format=rgba"]
        if logo.blur > 0.05:
            l_chain.append(f"gblur=sigma={float(logo.blur):.1f}")
        if logo.opacity < 0.999:
            l_chain.append(f"colorchannelmixer=aa={max(0.0, min(1.0, float(logo.opacity))):.3f}")
        filters.append(f"[{logo_idx}:v]{','.join(l_chain)}[logo_img]")
        filters.append(f"[{current_v}][logo_img]overlay=x={lx}+({lw}-w)/2:y={ly}+({lh}-h)/2[v_logo]")
        current_v = "v_logo"

    # --- 5. Sponsor PiP Video (MP4/MOV/WebM, loop toggle, muted PiP, size, gblur, opacity) ---
    sp = design.sponsor_video
    if sp.enabled and sp.video_path:
        sp_idx = next_idx
        next_idx += 1
        if sp.loop:
            input_args.extend(["-stream_loop", "-1"])
        input_args.extend(["-i", str(sp.video_path)])
        sx, sy, sw, sh = sp.rect.to_pixels(cw, ch)
        sp_chain = [f"scale={sw}:{sh}:force_original_aspect_ratio=decrease", "format=rgba"]
        if sp.blur > 0.05:
            sp_chain.append(f"gblur=sigma={float(sp.blur):.1f}")
        if sp.opacity < 0.999:
            sp_chain.append(f"colorchannelmixer=aa={max(0.0, min(1.0, float(sp.opacity))):.3f}")
        filters.append(f"[{sp_idx}:v]{','.join(sp_chain)}[sp_vid]")
        filters.append(f"[{current_v}][sp_vid]overlay=x={sx}+({sw}-w)/2:y={sy}+({sh}-h)/2:shortest=1[v_sponsor]")
        current_v = "v_sponsor"

    # --- 6. Khmer-Safe ASS Captions & Brand Custom Text (libass shaping=complex + bundled Khmer fontsdir) ---
    if ass_path is not None and (design.captions.enabled or (design.text_overlay.enabled and design.text_overlay.text.strip())):
        esc_ass = escape_ffmpeg_filter_path(ass_path)
        import sys as _sys
        if getattr(_sys, "frozen", False):
            _base = Path(getattr(_sys, "_MEIPASS", Path(_sys.executable).parent))
            fonts_dir = _base / "app" / "assets" / "fonts"
        else:
            fonts_dir = Path(__file__).resolve().parents[1] / "assets" / "fonts"
        if fonts_dir.is_dir() and any(fonts_dir.glob("*.ttf")):
            esc_fonts = escape_ffmpeg_filter_path(fonts_dir)
            filters.append(f"[{current_v}]ass='{esc_ass}':fontsdir='{esc_fonts}':shaping=complex[v_out]")
        else:
            filters.append(f"[{current_v}]ass='{esc_ass}':shaping=complex[v_out]")
        current_v = "v_out"

    # --- 7. Audio Composition: Dubbed Clips + BGM Sidechain Ducking + -16 LUFS Loudnorm ---
    ready_segs = [s for s in segments if s.audio_path]
    voice_labels: List[str] = []
    for seg in ready_segs:
        seg_idx = next_idx
        next_idx += 1
        input_args.extend(["-i", str(seg.audio_path)])
        delay_ms = max(0, int(round(seg.start * 1000)))
        lbl = f"dub_{seg_idx}"
        filters.append(
            f"[{seg_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,adelay={delay_ms}|{delay_ms}[{lbl}]"
        )
        voice_labels.append(f"[{lbl}]")

    if voice_labels:
        if len(voice_labels) == 1:
            filters.append(f"{voice_labels[0]}anull[dub_voice]")
        else:
            filters.append(
                f"{''.join(voice_labels)}amix=inputs={len(voice_labels)}:duration=longest:normalize=0[dub_voice]"
            )
    else:
        filters.append(f"anullsrc=r=44100:cl=stereo:d={max(1.0, duration):.3f}[dub_voice]")

    # Optional BGM stem with FFmpeg sidechaincompress ducking
    if bgm_wav is not None:
        bgm_idx = next_idx
        next_idx += 1
        input_args.extend(["-i", str(bgm_wav)])
        if ducking_enabled and voice_labels:
            thresh_lin = max(0.001, min(1.0, 10.0 ** (ducking_threshold_db / 20.0)))
            ratio = max(1.5, min(20.0, float(ducking_ratio)))
            filters.append("[dub_voice]asplit=2[voice_sc][voice_mix]")
            filters.append(f"[{bgm_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo[bgm_fmt]")
            filters.append(
                f"[bgm_fmt][voice_sc]sidechaincompress=threshold={thresh_lin:.4f}:ratio={ratio:.1f}:attack=20:release=250[bgm_ducked]"
            )
            filters.append("[bgm_ducked][voice_mix]amix=inputs=2:duration=longest:normalize=0[a_pre_norm]")
        else:
            filters.append(
                f"[{bgm_idx}:a][dub_voice]amix=inputs=2:duration=longest:normalize=0[a_pre_norm]"
            )
    else:
        filters.append("[dub_voice]anull[a_pre_norm]")

    filters.append(f"[a_pre_norm]loudnorm=I={loudnorm_target_lufs:.1f}:TP=-1.5:LRA=11,aresample=48000[a_out]")

    return ExportFilterPlan(
        input_args=input_args,
        filter_complex=";".join(filters),
        video_map=f"[{current_v}]",
        audio_map="[a_out]",
        canvas_w=cw,
        canvas_h=ch,
    )


class VideoExporter:
    """Single-pass FFmpeg composer with NVENC -> QSV -> AMF -> libx264 encoder cascade."""

    def __init__(self, preferred_encoder: str = "auto", custom_ffmpeg: str = "") -> None:
        self.preferred_encoder = preferred_encoder
        self.custom_ffmpeg = custom_ffmpeg

    @staticmethod
    def _encoder_flags(encoder: str) -> List[str]:
        if encoder == "h264_nvenc":
            return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-pix_fmt", "yuv420p"]
        if encoder == "h264_qsv":
            return ["-c:v", "h264_qsv", "-global_quality", "21", "-pix_fmt", "yuv420p"]
        if encoder == "h264_amf":
            return ["-c:v", "h264_amf", "-quality", "balanced", "-pix_fmt", "yuv420p"]
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p"]

    def export(
        self,
        source_video: Path,
        output_mp4: Path,
        src_w: int,
        src_h: int,
        duration: float,
        design: DesignConfig,
        segments: Sequence[DubSegment],
        workspace_dir: Path,
        bgm_wav: Optional[Path] = None,
        ducking_enabled: bool = True,
        ducking_threshold_db: float = -24.0,
        ducking_ratio: float = 6.0,
        loudnorm_target_lufs: float = -16.0,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Path:
        ffmpeg = find_ffmpeg(self.custom_ffmpeg)
        cw, ch = resolve_canvas_dimensions(design.canvas_preset, src_w, src_h)

        ass_path: Optional[Path] = None
        if design.captions.enabled or (design.text_overlay.enabled and design.text_overlay.text.strip()):
            if progress_cb:
                progress_cb(5, "Generating Khmer-safe ASS captions...")
            ass_path = generate_ass_subtitles(
                segments=segments,
                caption_cfg=design.captions,
                canvas_w=cw,
                canvas_h=ch,
                out_ass_path=workspace_dir / "captions" / "dub_captions.ass",
                text_overlay_cfg=design.text_overlay,
                video_duration=duration,
            )

        plan = build_export_filter_graph(
            source_video=source_video,
            src_w=src_w,
            src_h=src_h,
            duration=duration,
            design=design,
            segments=segments,
            bgm_wav=bgm_wav if (bgm_wav and bgm_wav.exists()) else None,
            ass_path=ass_path,
            ducking_enabled=ducking_enabled,
            ducking_threshold_db=ducking_threshold_db,
            ducking_ratio=ducking_ratio,
            loudnorm_target_lufs=loudnorm_target_lufs,
        )

        encoder = select_video_encoder(self.preferred_encoder, custom_ffmpeg=self.custom_ffmpeg)
        encoders_to_try = [encoder] if encoder == "libx264" else [encoder, "libx264"]
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        last_err = ""
        err_log = Path(workspace_dir) / "_ffmpeg_export.err.log"
        for enc in encoders_to_try:
            if cancel_cb is not None and cancel_cb():
                raise InterruptedError("Stopped by user")
            if progress_cb:
                progress_cb(15, f"Exporting {cw}x{ch} MP4 using {enc}...")
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-progress",
                "pipe:1",
                "-nostats",
                *plan.input_args,
                "-filter_complex",
                plan.filter_complex,
                "-map",
                plan.video_map,
                "-map",
                plan.audio_map,
                *self._encoder_flags(enc),
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_mp4),
            ]
            err_fh = None
            try:
                err_fh = open(err_log, "w", encoding="utf-8", errors="replace")
                stderr_target: object = err_fh
            except OSError:
                stderr_target = subprocess.PIPE
            proc: Optional[subprocess.Popen] = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=stderr_target,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=CREATE_NO_WINDOW,
                )
                last_emit = -1
                last_emit_t = 0.0
                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        if cancel_cb is not None and cancel_cb():
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=5)
                            output_mp4.unlink(missing_ok=True)
                            raise InterruptedError("Stopped by user")
                        line = raw_line.strip()
                        if line.startswith("out_time_us=") and duration > 0 and progress_cb:
                            try:
                                t_sec = float(line.split("=", 1)[1]) / 1_000_000.0
                            except (ValueError, IndexError):
                                continue
                            frac = max(0.0, min(1.0, t_sec / duration))
                            pct = 15 + int(84 * frac)
                            now = time.monotonic()
                            if pct > last_emit and (pct - last_emit >= 1 or now - last_emit_t >= 0.5):
                                last_emit = pct
                                last_emit_t = now
                                progress_cb(pct, f"Exporting {cw}x{ch} MP4 using {enc}... {pct}%")
                    rc = proc.wait()
                except InterruptedError:
                    raise
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    raise
            finally:
                if err_fh is not None:
                    try:
                        err_fh.close()
                    except Exception:
                        pass
            if rc == 0:
                if progress_cb:
                    progress_cb(100, f"Export complete ({enc}): {output_mp4.name}")
                err_log.unlink(missing_ok=True)
                return output_mp4
            err_text = ""
            if err_fh is not None:
                try:
                    err_text = err_log.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    err_text = ""
            elif proc is not None and proc.stderr is not None:
                try:
                    err_text = proc.stderr.read().strip()
                except Exception:
                    err_text = ""
            last_err = err_text or f"ffmpeg exited with code {rc}"
            logger.warning("FFmpeg export failed with %s (%s); trying fallback encoder.", enc, last_err[:240])

        raise RuntimeError(f"FFmpeg export failed: {last_err}")
