# app/core/models.py
"""Domain dataclasses, VoiceCatalog, StrictVoiceLock, Design/Brand studio configs, and Project models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import uuid


class VoiceCatalog(str, Enum):
    """Canonical Edge TTS voice identifiers (Khmer-first dual voice + English)."""

    KM_MALE = "km-KH-PisethNeural"
    KM_FEMALE = "km-KH-SreymomNeural"
    EN_MALE = "en-US-AndrewNeural"
    EN_FEMALE = "en-US-AvaNeural"

    @classmethod
    def for_language_and_gender(cls, language: str, gender: str) -> "VoiceCatalog":
        lang = (language or "km").lower().split("-")[0]
        gen = (gender or "male").lower()
        if lang == "en":
            return cls.EN_FEMALE if gen == "female" else cls.EN_MALE
        return cls.KM_FEMALE if gen == "female" else cls.KM_MALE

    @classmethod
    def gender_of(cls, voice_id: str) -> Optional[str]:
        if voice_id in (cls.KM_MALE.value, cls.EN_MALE.value):
            return "male"
        if voice_id in (cls.KM_FEMALE.value, cls.EN_FEMALE.value):
            return "female"
        return None


@dataclass(frozen=True)
class StrictVoiceLock:
    """Immutable voice lock bound to a segment prior to synthesis.

    Prevents any retry, failover, or batch fallback from silently swapping Male <-> Female.
    """

    segment_id: str
    gender: str  # "male" | "female"
    voice_id: str
    language: str = "km"

    def __post_init__(self) -> None:
        norm_gender = (self.gender or "").strip().lower()
        if norm_gender not in ("male", "female"):
            raise ValueError(f"StrictVoiceLock requires gender 'male' or 'female', got {self.gender!r}")
        object.__setattr__(self, "gender", norm_gender)

        if not self.voice_id or not isinstance(self.voice_id, str):
            raise ValueError("StrictVoiceLock requires a non-empty voice_id")

        catalog_gender = VoiceCatalog.gender_of(self.voice_id)
        if catalog_gender is not None and catalog_gender != norm_gender:
            raise ValueError(
                f"StrictVoiceLock mismatch: gender={norm_gender!r} conflicts with voice_id={self.voice_id!r}"
            )

    @classmethod
    def bind(
        cls,
        segment: "DubSegment",
        male_voice: str = VoiceCatalog.KM_MALE.value,
        female_voice: str = VoiceCatalog.KM_FEMALE.value,
        language: str = "km",
    ) -> "StrictVoiceLock":
        gender = "female" if (segment.gender or "male").lower() == "female" else "male"
        chosen = female_voice if gender == "female" else male_voice
        return cls(segment_id=segment.id, gender=gender, voice_id=chosen, language=language)

    def assert_matches(self, other_voice_id: str, other_gender: Optional[str] = None) -> None:
        if other_voice_id != self.voice_id:
            raise RuntimeError(
                f"StrictVoiceLock violation on {self.segment_id}: "
                f"locked={self.voice_id}, attempted={other_voice_id}"
            )
        if other_gender is not None and other_gender.lower() != self.gender:
            raise RuntimeError(
                f"StrictVoiceLock gender violation on {self.segment_id}: "
                f"locked={self.gender}, attempted={other_gender}"
            )


CAPTION_STYLES: Tuple[str, ...] = (
    "Classic",
    "Bold Pop",
    "Karaoke",
    "Typewriter",
    "One Word",
    "Neon",
    "3D Pop",
    "Gradient",
    "Beast",
)

CANVAS_PRESETS: Dict[str, Optional[Tuple[int, int]]] = {
    "Original": None,
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


@dataclass
class NormalizedRect:
    """Normalized 0..1 coordinates shared identically between Preview Canvas and FFmpeg Export."""

    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0

    def clamped(self) -> "NormalizedRect":
        w = max(0.02, min(1.0, float(self.w)))
        h = max(0.02, min(1.0, float(self.h)))
        x = max(0.0, min(1.0 - w, float(self.x)))
        y = max(0.0, min(1.0 - h, float(self.y)))
        return NormalizedRect(x=x, y=y, w=w, h=h)

    def to_pixels(self, canvas_w: int, canvas_h: int) -> Tuple[int, int, int, int]:
        c = self.clamped()
        px = int(round(c.x * canvas_w))
        py = int(round(c.y * canvas_h))
        pw = max(2, int(round(c.w * canvas_w)))
        ph = max(2, int(round(c.h * canvas_h)))
        # Ensure even dimensions for YUV420P compatibility
        pw = pw if pw % 2 == 0 else max(2, pw - 1)
        ph = ph if ph % 2 == 0 else max(2, ph - 1)
        return px, py, pw, ph

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NormalizedRect":
        return cls(
            x=float(data.get("x", 0.0)),
            y=float(data.get("y", 0.0)),
            w=float(data.get("w", 1.0)),
            h=float(data.get("h", 1.0)),
        )


@dataclass
class BackgroundConfig:
    mode: str = "Blur"  # "Blur" | "Colour" | "Gradient"
    blur_sigma: float = 28.0
    color_hex: str = "#0F172A"
    gradient_top_hex: str = "#0F172A"
    gradient_bottom_hex: str = "#1E293B"


@dataclass
class TransformConfig:
    rotate_deg: int = 0  # 0 | 90 | 180 | 270
    flip_h: bool = False
    flip_v: bool = False
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.0, 0.0, 1.0, 1.0))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransformConfig":
        return cls(
            rotate_deg=int(data.get("rotate_deg", 0)),
            flip_h=bool(data.get("flip_h", False)),
            flip_v=bool(data.get("flip_v", False)),
            rect=NormalizedRect.from_dict(data.get("rect", {})),
        )


@dataclass
class BlurBoxConfig:
    enabled: bool = False
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.08, 0.78, 0.84, 0.14))
    blur_strength: float = 24.0  # 0..60

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BlurBoxConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            rect=NormalizedRect.from_dict(data.get("rect", {"x": 0.08, "y": 0.78, "w": 0.84, "h": 0.14})),
            blur_strength=float(data.get("blur_strength", 24.0)),
        )


@dataclass
class TextOverlayConfig:
    enabled: bool = False
    text: str = ""
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.06, 0.05, 0.88, 0.10))
    font_family: str = "Leelawadee UI"
    font_size: int = 40
    color_hex: str = "#FFFFFF"
    outline_color_hex: str = "#000000"
    blur: float = 0.0  # 0..20 Clear <-> Blur
    opacity: float = 1.0  # 0..1

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextOverlayConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            text=str(data.get("text", "")),
            rect=NormalizedRect.from_dict(data.get("rect", {"x": 0.06, "y": 0.05, "w": 0.88, "h": 0.10})),
            font_family=str(data.get("font_family", "Leelawadee UI")),
            font_size=int(data.get("font_size", 40)),
            color_hex=str(data.get("color_hex", "#FFFFFF")),
            outline_color_hex=str(data.get("outline_color_hex", "#000000")),
            blur=float(data.get("blur", 0.0)),
            opacity=float(data.get("opacity", 1.0)),
        )


@dataclass
class LogoOverlayConfig:
    enabled: bool = False
    image_path: str = ""
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.76, 0.04, 0.18, 0.12))
    blur: float = 0.0  # 0..20 Clear <-> Blur
    opacity: float = 1.0  # 0..1

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogoOverlayConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            image_path=str(data.get("image_path", "")),
            rect=NormalizedRect.from_dict(data.get("rect", {"x": 0.76, "y": 0.04, "w": 0.18, "h": 0.12})),
            blur=float(data.get("blur", 0.0)),
            opacity=float(data.get("opacity", 1.0)),
        )


@dataclass
class SponsorVideoConfig:
    enabled: bool = False
    video_path: str = ""
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.66, 0.68, 0.30, 0.22))
    blur: float = 0.0  # 0..20 Clear <-> Blur
    opacity: float = 1.0  # 0..1
    loop: bool = True
    muted: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SponsorVideoConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            video_path=str(data.get("video_path", "")),
            rect=NormalizedRect.from_dict(data.get("rect", {"x": 0.66, "y": 0.68, "w": 0.30, "h": 0.22})),
            blur=float(data.get("blur", 0.0)),
            opacity=float(data.get("opacity", 1.0)),
            loop=bool(data.get("loop", True)),
            muted=bool(data.get("muted", True)),
        )


@dataclass
class CaptionConfig:
    enabled: bool = True
    style: str = "Bold Pop"  # One of CAPTION_STYLES
    font_family: str = "Leelawadee UI"
    font_size: int = 52
    primary_color_hex: str = "#FFFFFF"
    highlight_color_hex: str = "#FACC15"
    outline_color_hex: str = "#000000"
    words_per_cue: int = 4
    rect: NormalizedRect = field(default_factory=lambda: NormalizedRect(0.06, 0.76, 0.88, 0.16))
    opacity: float = 1.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaptionConfig":
        style = str(data.get("style", "Bold Pop"))
        if style not in CAPTION_STYLES:
            style = "Classic"
        return cls(
            enabled=bool(data.get("enabled", True)),
            style=style,
            font_family=str(data.get("font_family", "Leelawadee UI")),
            font_size=int(data.get("font_size", 52)),
            primary_color_hex=str(data.get("primary_color_hex", "#FFFFFF")),
            highlight_color_hex=str(data.get("highlight_color_hex", "#FACC15")),
            outline_color_hex=str(data.get("outline_color_hex", "#000000")),
            words_per_cue=max(1, int(data.get("words_per_cue", 4))),
            rect=NormalizedRect.from_dict(data.get("rect", {"x": 0.06, "y": 0.76, "w": 0.88, "h": 0.16})),
            opacity=float(data.get("opacity", 1.0)),
        )


@dataclass
class DesignConfig:
    canvas_preset: str = "Original"  # Original | 9:16 | 16:9 | 1:1
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    transform: TransformConfig = field(default_factory=TransformConfig)
    blur_box: BlurBoxConfig = field(default_factory=BlurBoxConfig)
    text_overlay: TextOverlayConfig = field(default_factory=TextOverlayConfig)
    logo_overlay: LogoOverlayConfig = field(default_factory=LogoOverlayConfig)
    sponsor_video: SponsorVideoConfig = field(default_factory=SponsorVideoConfig)
    captions: CaptionConfig = field(default_factory=CaptionConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DesignConfig":
        if not data:
            return cls()
        bg_raw = data.get("background", {})
        return cls(
            canvas_preset=str(data.get("canvas_preset", "Original")),
            background=BackgroundConfig(
                mode=str(bg_raw.get("mode", "Blur")),
                blur_sigma=float(bg_raw.get("blur_sigma", 28.0)),
                color_hex=str(bg_raw.get("color_hex", "#0F172A")),
                gradient_top_hex=str(bg_raw.get("gradient_top_hex", "#0F172A")),
                gradient_bottom_hex=str(bg_raw.get("gradient_bottom_hex", "#1E293B")),
            ),
            transform=TransformConfig.from_dict(data.get("transform", {})),
            blur_box=BlurBoxConfig.from_dict(data.get("blur_box", {})),
            text_overlay=TextOverlayConfig.from_dict(data.get("text_overlay", {})),
            logo_overlay=LogoOverlayConfig.from_dict(data.get("logo_overlay", {})),
            sponsor_video=SponsorVideoConfig.from_dict(data.get("sponsor_video", {})),
            captions=CaptionConfig.from_dict(data.get("captions", {})),
        )


@dataclass
class DubSegment:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    index: int = 0
    start: float = 0.0
    end: float = 0.0
    source_text: str = ""
    translated_text: str = ""
    language: str = ""
    gender: str = "male"  # "male" | "female"
    gender_confidence: float = 0.0
    gender_source: str = "default"  # "model" | "neighbor" | "pitch" | "manual" | "default"
    voice_id: str = VoiceCatalog.KM_MALE.value
    audio_path: str = ""
    audio_duration: float = 0.0
    tts_status: str = "pending"  # pending | ok | error
    tts_hash: str = ""
    leak_warning: str = ""
    error_message: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DubSegment":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


@dataclass
class BatchJob:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    video_path: str = ""
    output_path: str = ""
    preset_name: str = "Current Studio Design"
    status: str = "queued"  # queued | running | done | error | cancelled
    progress: int = 0
    message: str = ""


@dataclass
class ProjectState:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = "Untitled Project"
    source_video: str = ""
    width: int = 1920
    height: int = 1080
    fps: float = 30.0
    duration: float = 0.0
    extracted_audio: str = ""
    vocals_wav: str = ""
    bgm_wav: str = ""
    dubbed_video: str = ""
    source_language: str = "auto"
    target_language: str = "km"
    voice_mode: str = "dual"  # "dual" | "male_only" | "female_only"
    male_voice: str = VoiceCatalog.KM_MALE.value
    female_voice: str = VoiceCatalog.KM_FEMALE.value
    segments: List[DubSegment] = field(default_factory=list)
    design: DesignConfig = field(default_factory=DesignConfig)
    created_at: str = ""
    updated_at: str = ""

    def active_speech_audio(self) -> str:
        """Rule §3.1: Always prefer clean voices.wav stem when vocal separation was run."""
        return self.vocals_wav or self.extracted_audio

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "source_video": self.source_video,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "duration": self.duration,
            "extracted_audio": self.extracted_audio,
            "vocals_wav": self.vocals_wav,
            "bgm_wav": self.bgm_wav,
            "dubbed_video": self.dubbed_video,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "voice_mode": self.voice_mode,
            "male_voice": self.male_voice,
            "female_voice": self.female_voice,
            "segments": [s.to_dict() for s in self.segments],
            "design": self.design.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectState":
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
            name=str(data.get("name") or "Untitled Project"),
            source_video=str(data.get("source_video") or ""),
            width=int(data.get("width") or 1920),
            height=int(data.get("height") or 1080),
            fps=float(data.get("fps") or 30.0),
            duration=float(data.get("duration") or 0.0),
            extracted_audio=str(data.get("extracted_audio") or ""),
            vocals_wav=str(data.get("vocals_wav") or ""),
            bgm_wav=str(data.get("bgm_wav") or ""),
            dubbed_video=str(data.get("dubbed_video") or ""),
            source_language=str(data.get("source_language") or "auto"),
            target_language=str(data.get("target_language") or "km"),
            voice_mode=str(data.get("voice_mode") or "dual"),
            male_voice=str(data.get("male_voice") or VoiceCatalog.KM_MALE.value),
            female_voice=str(data.get("female_voice") or VoiceCatalog.KM_FEMALE.value),
            segments=[DubSegment.from_dict(s) for s in data.get("segments", [])],
            design=DesignConfig.from_dict(data.get("design", {})),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )
