# tests/test_captions_and_exporter.py
"""Unit tests for Khmer ASS shaping/calibration, 9 caption presets, grapheme orphan prevention, and FFmpeg export filter graphs."""

from __future__ import annotations

import subprocess
from pathlib import Path

from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg
from app.core.models import (
    CAPTION_STYLES,
    CaptionConfig,
    DesignConfig,
    DubSegment,
)
from app.engines.exporter import (
    VideoExporter,
    build_export_filter_graph,
    calibrate_ass_fontsize,
    chunk_caption_cues,
    compute_proportional_outline_shadow,
    generate_ass_subtitles,
    split_khmer_graphemes,
)


def test_khmer_font_calibration_and_outline_shadow():
    assert calibrate_ass_fontsize(50, "Leelawadee UI") == 66 or calibrate_ass_fontsize(50, "Leelawadee UI") == 67
    assert calibrate_ass_fontsize(50, "Arial") == 56

    out_small, shad_small = compute_proportional_outline_shadow(30)
    out_large, shad_large = compute_proportional_outline_shadow(90)
    assert out_large > out_small
    assert shad_large > shad_small


def test_khmer_grapheme_clustering_and_no_one_letter_orphans():
    # Word with coeng subscript (ប្រទេស = ប + ្រ + ទ + េ + ស -> 3 grapheme clusters: ប្រ, ទេ, ស)
    clusters = split_khmer_graphemes("ប្រទេស")
    assert clusters[0] == "ប្រ"
    assert "\u17D2" in clusters[0]  # Coeng never split from base+subscript

    # Test cue chunking never leaves a 1-letter orphan like 'យ' or 'ទ'
    spaced = "សួស្តី អ្នក ទាំង អស់ គ្នា យ"
    cues = chunk_caption_cues(spaced, words_per_cue=5)
    assert all(len(split_khmer_graphemes(c)) > 1 for c in cues)

    continuous_kh = "សួស្តីអ្នកទាំងអស់គ្នាថ្ងៃនេះយើងនឹងបង្ហាញពីការបកប្រែវីដេអូដោយស្វ័យប្រវត្តិយ"
    cues_cont = chunk_caption_cues(continuous_kh, words_per_cue=3)
    assert len(cues_cont) >= 2
    assert all(len(split_khmer_graphemes(c)) > 1 for c in cues_cont)


def test_all_9_ass_caption_styles_and_khmer_shaping(tmp_path: Path):
    segs = [
        DubSegment(id="s1", index=0, start=0.2, end=2.4, translated_text="សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះល្អណាស់"),
    ]
    assert len(CAPTION_STYLES) == 9
    for style in CAPTION_STYLES:
        cfg = CaptionConfig(enabled=True, style=style, font_family="Leelawadee UI", font_size=52, words_per_cue=3)
        ass_file = generate_ass_subtitles(segs, cfg, 1080, 1920, tmp_path / f"{style}.ass")
        content = ass_file.read_text(encoding="utf-8-sig")
        assert "Leelawadee UI" in content
        # Spacing=0 check in V4+ Style line (field index 13)
        style_line = [ln for ln in content.splitlines() if ln.startswith("Style: Default,")][0]
        fields = style_line.split(",")
        assert fields[13] == "0"
        assert "Dialogue:" in content


def test_ffmpeg_filter_graph_all_features(tmp_path: Path):
    design = DesignConfig(canvas_preset="9:16")
    design.background.mode = "Blur"
    design.transform.rotate_deg = 90
    design.transform.flip_h = True
    design.blur_box.enabled = True
    design.logo_overlay.enabled = True
    design.logo_overlay.image_path = str(tmp_path / "logo.png")
    design.logo_overlay.blur = 4.0
    design.logo_overlay.opacity = 0.8
    design.sponsor_video.enabled = True
    design.sponsor_video.video_path = str(tmp_path / "sponsor.mp4")
    design.sponsor_video.loop = True
    design.sponsor_video.blur = 2.0
    design.sponsor_video.opacity = 0.9
    design.text_overlay.enabled = True
    design.text_overlay.text = "OP Studio"
    design.captions.enabled = True

    segs = [
        DubSegment(id="s1", index=0, start=0.5, end=2.0, translated_text="សួស្តី", audio_path=str(tmp_path / "c1.mp3"))
    ]
    ass_path = tmp_path / "caps.ass"
    ass_path.write_text("[Script Info]\n", encoding="utf-8")

    plan = build_export_filter_graph(
        source_video=tmp_path / "src.mp4",
        src_w=1920,
        src_h=1080,
        duration=5.0,
        design=design,
        segments=segs,
        bgm_wav=tmp_path / "music_sfx.wav",
        ass_path=ass_path,
        ducking_enabled=True,
        loudnorm_target_lufs=-16.0,
    )

    fg = plan.filter_complex
    assert plan.canvas_w == 1080 and plan.canvas_h == 1920
    assert "gblur=sigma=" in fg
    assert "transpose=1,hflip" in fg
    assert "crop=" in fg and "[bb_patch]" in fg
    assert "colorchannelmixer=aa=0.800" in fg
    assert "-stream_loop" in plan.input_args
    assert "shaping=complex" in fg
    assert "sidechaincompress=" in fg
    assert "loudnorm=I=-16.0" in fg


def test_real_ffmpeg_single_pass_export_smoke(tmp_path: Path):
    """End-to-end verification: generate a 1s test video + 1s dubbed clip + BGM and export real MP4 via VideoExporter."""
    ffmpeg = find_ffmpeg()
    src_mp4 = tmp_path / "input.mp4"
    bgm_wav = tmp_path / "music_sfx.wav"
    dub_mp3 = tmp_path / "seg_0001_male.mp3"

    subprocess.run(
        [
            ffmpeg, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=duration=1.2:size=640x360:rate=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1.2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src_mp4),
        ],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=1.2", str(bgm_wav)],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=520:duration=0.6", "-c:a", "libmp3lame", str(dub_mp3)],
        check=True,
        creationflags=CREATE_NO_WINDOW,
    )

    design = DesignConfig(canvas_preset="9:16")
    design.blur_box.enabled = True
    design.captions.enabled = True
    design.captions.style = "Bold Pop"
    segs = [DubSegment(id="s1", index=0, start=0.2, end=1.0, translated_text="សួស្តី Dub by OP", audio_path=str(dub_mp3))]

    out_mp4 = tmp_path / "exported.mp4"
    exporter = VideoExporter(preferred_encoder="libx264")
    result = exporter.export(
        source_video=src_mp4,
        output_mp4=out_mp4,
        src_w=640,
        src_h=360,
        duration=1.2,
        design=design,
        segments=segs,
        workspace_dir=tmp_path / "ws",
        bgm_wav=bgm_wav,
    )
    assert result.exists()
    assert result.stat().st_size > 10_000
