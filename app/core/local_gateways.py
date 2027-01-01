# app/core/local_gateways.py
"""Official local AI gateway manager & multimodal STT/translation client for:
1. 9Router AI Gateway (MIT, npm `9router`, default port 20128)
2. Gemini Web2API Bridge (GitHub `Mag1cFall/Gemini-Web2API`, default port 8007)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.media_utils import CREATE_NO_WINDOW, find_ffmpeg, probe_media
from app.core.models import DubSegment

logger = logging.getLogger("dub_by_op.local_gateways")

GATEWAY_9ROUTER = "9router"
GATEWAY_GEMINI_WEB2API = "gemini_web2api"
GATEWAY_IDS: Tuple[str, ...] = (GATEWAY_9ROUTER, GATEWAY_GEMINI_WEB2API)

DEFAULT_PORTS: Dict[str, int] = {
    GATEWAY_9ROUTER: 20128,
    GATEWAY_GEMINI_WEB2API: 8007,
}

DEFAULT_ENDPOINTS: Dict[str, str] = {
    GATEWAY_9ROUTER: "http://127.0.0.1:20128/v1",
    GATEWAY_GEMINI_WEB2API: "http://127.0.0.1:8007/v1",
}

DASHBOARD_URLS: Dict[str, str] = {
    GATEWAY_9ROUTER: "http://127.0.0.1:20128/dashboard",
    GATEWAY_GEMINI_WEB2API: "http://127.0.0.1:8007/",
}

GEMINI_WEB2API_RELEASES_API = "https://api.github.com/repos/Mag1cFall/Gemini-Web2API/releases/latest"

GEMINI_WEB2API_EXCLUDED_MODELS = {
    "gemini-video",
    "gemini-music",
    "gemini-canvas",
    "gemini-3.1-flash-image",
}

# Common 9Router model-ID prefix -> provider canonical name(s)
NINE_ROUTER_PREFIX_MAP: Dict[str, Tuple[str, ...]] = {
    "ag": ("antigravity", "ag"),
    "gc": ("gemini-cli", "geminicli", "gemini_cli", "gc"),
    "gh": ("github", "github-copilot", "copilot", "gh"),
    "cc": ("claude", "claude-code", "anthropic", "cc"),
    "cx": ("codex", "openai-codex", "openai", "cx"),
    "kr": ("kiro", "aws-kiro", "kr"),
    "qw": ("qwen", "qwen-code", "qw"),
    "if": ("iflow", "if"),
    "cu": ("cursor", "cu"),
    "or": ("openrouter", "or"),
    "gm": ("gemini", "google", "gm"),
    "oa": ("openai", "oa"),
    "an": ("anthropic", "an"),
    "ds": ("deepseek", "ds"),
    "gr": ("groq", "gr"),
}

_CJK_CHAR_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\u1780-\u17FF]")
_CLAUSE_PUNCT_CHARS = set("。！？!?;；，,、")
_SENTENCE_PUNCT_CHARS = set("。！？!?")


class GatewayError(RuntimeError):
    """Base error for local gateway lifecycle or API failures."""

    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class GatewayConfig:
    gateway_id: str
    endpoint: str
    translate_model: str = ""
    asr_model: str = ""
    api_key: str = ""

    def normalized_base_root(self) -> str:
        """Return scheme://host:port without trailing /v1."""
        ep = (self.endpoint or DEFAULT_ENDPOINTS.get(self.gateway_id, "")).strip().rstrip("/")
        if ep.lower().endswith("/v1"):
            return ep[:-3].rstrip("/")
        return ep

    def normalized_v1_endpoint(self) -> str:
        ep = (self.endpoint or DEFAULT_ENDPOINTS.get(self.gateway_id, "")).strip().rstrip("/")
        if not ep:
            return DEFAULT_ENDPOINTS.get(self.gateway_id, "")
        if not ep.lower().endswith("/v1"):
            return ep + "/v1"
        return ep

    def port(self) -> int:
        parsed = urllib.parse.urlparse(self.normalized_base_root())
        if parsed.port:
            return int(parsed.port)
        return DEFAULT_PORTS.get(self.gateway_id, 20128)


@dataclass
class GatewayStatus:
    gateway_id: str
    installed: bool = False
    install_path: str = ""
    running: bool = False
    ready: bool = False
    needs_login: bool = False
    endpoint: str = ""
    dashboard_url: str = ""
    version: str = ""
    models: List[str] = field(default_factory=list)
    audio_models: List[str] = field(default_factory=list)
    combos: List[str] = field(default_factory=list)
    active_providers: List[str] = field(default_factory=list)
    accounts_total: int = 0
    accounts_available: int = 0
    guest_state: str = ""
    error: str = ""
    checked_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gateway_id": self.gateway_id,
            "installed": self.installed,
            "install_path": self.install_path,
            "running": self.running,
            "ready": self.ready,
            "needs_login": self.needs_login,
            "endpoint": self.endpoint,
            "dashboard_url": self.dashboard_url,
            "version": self.version,
            "models": list(self.models),
            "audio_models": list(self.audio_models),
            "combos": list(self.combos),
            "active_providers": list(self.active_providers),
            "accounts_total": self.accounts_total,
            "accounts_available": self.accounts_available,
            "guest_state": self.guest_state,
            "error": self.error,
            "checked_at": self.checked_at,
        }


# ======================================================================
# Pure JSON & Text Parsing Utilities
# ======================================================================


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Extract the first balanced JSON object from raw LLM output (tolerant of fences/prose)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response; expected JSON object.")

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = [fence_match.group(1).strip(), text] if fence_match else [text]

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # Balanced brace scanner respecting strings & escapes
        in_str = False
        esc = False
        depth = 0
        start_idx = -1
        for i, ch in enumerate(cand):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    snippet = cand[start_idx : i + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        start_idx = -1

    raise ValueError(f"Could not extract valid JSON object from response: {text[:160]}")


def _normalize_provider_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")


def _model_matches_active_provider(model_id: str, active_providers: Sequence[str]) -> bool:
    if not active_providers:
        return False
    norm_active = {_normalize_provider_token(p) for p in active_providers if p}
    if not norm_active:
        return False
    low = (model_id or "").strip().lower()
    if "/" not in low:
        return False
    prefix = low.split("/", 1)[0]
    norm_pref = _normalize_provider_token(prefix)
    if norm_pref in norm_active:
        return True
    aliases = NINE_ROUTER_PREFIX_MAP.get(prefix, ())
    for alias in aliases:
        if _normalize_provider_token(alias) in norm_active:
            return True
    # Also check prefix substring match (e.g. "gemini" matching "gemini-cli" or vice-versa)
    for act in norm_active:
        if norm_pref and (act.startswith(norm_pref) or norm_pref.startswith(act)):
            return True
    return False


def sort_9router_models(
    models: Sequence[str],
    combos: Sequence[str],
    active_providers: Sequence[str],
) -> List[str]:
    """Place combos first, then active-provider models, then remaining models (preserving order)."""
    combo_set = {c.strip() for c in combos if c and c.strip()}
    seen: set[str] = set()
    tier_combos: List[str] = []
    tier_active: List[str] = []
    tier_other: List[str] = []

    for c in combos:
        cs = (c or "").strip()
        if cs and cs not in seen:
            seen.add(cs)
            tier_combos.append(cs)

    for m in models:
        ms = (m or "").strip()
        if not ms or ms in seen:
            continue
        seen.add(ms)
        if ms in combo_set:
            tier_combos.append(ms)
        elif _model_matches_active_provider(ms, active_providers):
            tier_active.append(ms)
        else:
            tier_other.append(ms)

    return tier_combos + tier_active + tier_other


def filter_gemini_web2api_models(models: Sequence[str]) -> List[str]:
    """Filter out non-chat media generation models and ensure gemini-auto is prioritized."""
    out: List[str] = []
    seen: set[str] = set()
    for m in models:
        ms = (m or "").strip()
        if not ms:
            continue
        low = ms.lower()
        if low in GEMINI_WEB2API_EXCLUDED_MODELS:
            continue
        if any(low.startswith(ex) for ex in GEMINI_WEB2API_EXCLUDED_MODELS):
            continue
        if ms not in seen:
            seen.add(ms)
            out.append(ms)
    if "gemini-auto" in out:
        out.remove("gemini-auto")
        out.insert(0, "gemini-auto")
    elif not out:
        out.append("gemini-auto")
    return out


# ======================================================================
# Waveform-Guided Multi-Clause Cue Splitting & Silence Snapping
# ======================================================================


def compute_rms_envelope_20ms(audio_16k: np.ndarray, sample_rate: int = 16000) -> Tuple[np.ndarray, float]:
    """Compute 20 ms frame RMS envelope from 1-D float32 audio. Returns (rms_frames, frame_sec)."""
    frame_sec = 0.020
    hop = max(1, int(round(sample_rate * frame_sec)))
    if audio_16k.size == 0:
        return np.zeros(0, dtype=np.float32), frame_sec
    n_frames = max(1, int(np.ceil(audio_16k.size / float(hop))))
    padded = np.pad(audio_16k.astype(np.float32, copy=False), (0, n_frames * hop - audio_16k.size))
    framed = padded.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(framed * framed, axis=1)).astype(np.float32)
    return rms, frame_sec


def _is_cjk_heavy(text: str) -> bool:
    if not text:
        return False
    cjk_cnt = len(_CJK_CHAR_RE.findall(text))
    return cjk_cnt >= max(2, int(len(text.strip()) * 0.25))


def _segment_needs_split(text: str, duration: float) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    if duration > 3.2:
        return True
    if _is_cjk_heavy(stripped):
        non_space = re.sub(r"\s+", "", stripped)
        return len(non_space) > 16
    return len(stripped) > 56


def _split_clauses_by_punctuation(text: str) -> List[str]:
    """Split multi-clause subtitle text along sentence/clause punctuation, merging tiny fragments."""
    raw = (text or "").strip()
    if not raw:
        return []

    # First try splitting on sentence-ending punctuation, then clause punctuation if pieces remain large
    def _split_on_charset(src: str, charset: set[str]) -> List[str]:
        parts: List[str] = []
        buf: List[str] = []
        for ch in src:
            buf.append(ch)
            if ch in charset:
                piece = "".join(buf).strip()
                if piece:
                    parts.append(piece)
                buf = []
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
        return parts

    clauses = _split_on_charset(raw, _CLAUSE_PUNCT_CHARS)
    if len(clauses) <= 1:
        # Fallback: split long Latin/spaced line near midpoint word boundary
        words = raw.split()
        if len(words) >= 8:
            mid = len(words) // 2
            clauses = [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]
        else:
            return [raw]

    # Merge tiny trailing/leading orphan clauses (<= 2 CJK chars or <= 4 Latin chars)
    merged: List[str] = []
    for piece in clauses:
        clean_len = len(re.sub(r"[\s。！？!?；;，,、]+", "", piece))
        is_tiny = clean_len <= 2 if _is_cjk_heavy(piece) else clean_len <= 5
        if merged and is_tiny:
            sep = "" if _is_cjk_heavy(merged[-1]) else " "
            merged[-1] = (merged[-1] + sep + piece).strip()
        else:
            merged.append(piece)

    if len(merged) >= 2:
        first_clean = len(re.sub(r"[\s。！？!?；;，,、]+", "", merged[0]))
        first_tiny = first_clean <= 2 if _is_cjk_heavy(merged[0]) else first_clean <= 5
        if first_tiny:
            sep = "" if _is_cjk_heavy(merged[0]) else " "
            merged[1] = (merged[0] + sep + merged[1]).strip()
            merged.pop(0)

    return merged


def _find_pause_valley_midpoint(
    rms: Optional[np.ndarray],
    frame_sec: float,
    target_t: float,
    min_t: float,
    max_t: float,
    search_radius_s: float = 0.45,
) -> float:
    """Locate the midpoint of the quietest pause valley near `target_t` within `[min_t, max_t]`."""
    lo = max(min_t, target_t - search_radius_s)
    hi = min(max_t, target_t + search_radius_s)
    if lo >= hi:
        return max(min_t, min(max_t, target_t))
    if rms is None or rms.size == 0 or frame_sec <= 0:
        return max(min_t, min(max_t, target_t))

    i0 = max(0, int(round(lo / frame_sec)))
    i1 = min(rms.size - 1, int(round(hi / frame_sec)))
    if i1 <= i0:
        return max(min_t, min(max_t, target_t))

    window = rms[i0 : i1 + 1]
    min_val = float(np.min(window))
    med_val = float(np.median(window))
    # Valley threshold: frames near the local floor
    valley_thresh = max(min_val * 1.45, min_val + 0.12 * max(0.0, med_val - min_val))
    low_mask = window <= valley_thresh

    # Find contiguous runs of low-energy frames; pick the run with lowest mean energy (tie-break closest to target)
    best_score: Optional[Tuple[float, float]] = None
    best_mid_idx = int(np.argmin(window))
    target_local = (target_t / frame_sec) - i0

    idx = 0
    n = len(low_mask)
    while idx < n:
        if not low_mask[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n and low_mask[end + 1]:
            end += 1
        mid_local = 0.5 * (idx + end)
        mean_e = float(np.mean(window[idx : end + 1]))
        dist = abs(mid_local - target_local) * frame_sec
        # Prefer quieter valleys, slightly favoring proximity to proportional text boundary
        score = (round(mean_e, 5), dist)
        if best_score is None or score < best_score:
            best_score = score
            best_mid_idx = mid_local  # type: ignore[assignment]
        idx = end + 1

    cut_t = (i0 + float(best_mid_idx)) * frame_sec
    return round(max(min_t, min(max_t, cut_t)), 3)


def _snap_segment_silence(
    start: float,
    end: float,
    rms: Optional[np.ndarray],
    frame_sec: float,
    prev_end: float,
    next_start: float,
) -> Tuple[float, float]:
    """Trim dead leading/trailing silence to real voice activity without overlapping neighbors."""
    s = max(prev_end, float(start))
    e = min(next_start, float(end)) if next_start > 0 else float(end)
    if e - s <= 0.25 or rms is None or rms.size == 0 or frame_sec <= 0:
        return round(s, 3), round(max(s + 0.15, e), 3)

    i0 = max(0, int(round(s / frame_sec)))
    i1 = min(rms.size, int(round(e / frame_sec)))
    if i1 - i0 < 4:
        return round(s, 3), round(e, 3)

    seg_rms = rms[i0:i1]
    peak = float(np.max(seg_rms))
    if peak < 1e-4:
        return round(s, 3), round(e, 3)

    # Voice activity threshold: 10% of segment peak (or -24 dB relative), floored at 0.004
    vad_thresh = max(0.004, peak * 0.10)
    active = np.where(seg_rms >= vad_thresh)[0]
    if active.size == 0:
        return round(s, 3), round(e, 3)

    # Keep 2 frames (40 ms) of natural breathing/onset/release pad
    first_idx = max(0, int(active[0]) - 2)
    last_idx = min(seg_rms.size - 1, int(active[-1]) + 2)

    snapped_s = max(prev_end, (i0 + first_idx) * frame_sec)
    snapped_e = min(e, (i0 + last_idx + 1) * frame_sec)
    if next_start > 0:
        snapped_e = min(next_start, snapped_e)

    if snapped_e - snapped_s < 0.20:
        return round(s, 3), round(max(s + 0.20, e), 3)
    return round(snapped_s, 3), round(snapped_e, 3)


def postprocess_gateway_segments(
    raw_segments: Sequence[Dict[str, Any]],
    rms: Optional[np.ndarray] = None,
    frame_sec: float = 0.020,
    audio_duration: float = 0.0,
    default_language: str = "",
) -> List[DubSegment]:
    """Split oversized multi-clause cues on pause valleys and snap start/end to real voice activity."""
    normalized: List[Dict[str, Any]] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        try:
            st = max(0.0, float(item.get("start", 0.0)))
            en = max(st + 0.15, float(item.get("end", st + 1.0)))
        except (TypeError, ValueError):
            continue
        if audio_duration > 0:
            st = min(st, max(0.0, audio_duration - 0.15))
            en = min(en, audio_duration)
            if en <= st:
                en = min(audio_duration, st + 0.15)
        raw_gender = str(item.get("gender") or "").strip().lower()
        gender = "female" if raw_gender in ("f", "female", "woman", "girl") else (
            "male" if raw_gender in ("m", "male", "man", "boy") else ""
        )
        normalized.append(
            {
                "start": st,
                "end": en,
                "text": text,
                "gender": gender,
                "language": str(item.get("language") or default_language or "").strip().lower(),
            }
        )

    normalized.sort(key=lambda x: (x["start"], x["end"]))

    # 1. Split oversized multi-clause segments on punctuation at waveform pause valleys
    expanded: List[Dict[str, Any]] = []
    for seg in normalized:
        st, en, text = seg["start"], seg["end"], seg["text"]
        dur = en - st
        if _segment_needs_split(text, dur):
            clauses = _split_clauses_by_punctuation(text)
            if len(clauses) > 1:
                weights = [max(1, len(re.sub(r"\s+", "", c))) for c in clauses]
                total_w = float(sum(weights))
                cur_s = st
                cum_w = 0.0
                for idx_c, clause in enumerate(clauses):
                    cum_w += weights[idx_c]
                    if idx_c == len(clauses) - 1:
                        cur_e = en
                    else:
                        prop_t = st + dur * (cum_w / total_w)
                        remaining = len(clauses) - 1 - idx_c
                        min_cut = cur_s + 0.35
                        max_cut = en - 0.35 * remaining
                        if max_cut <= min_cut:
                            cur_e = round(min(en, prop_t), 3)
                        else:
                            cur_e = _find_pause_valley_midpoint(
                                rms,
                                frame_sec,
                                target_t=prop_t,
                                min_t=min_cut,
                                max_t=max_cut,
                            )
                    expanded.append(
                        {
                            "start": round(cur_s, 3),
                            "end": round(max(cur_s + 0.15, cur_e), 3),
                            "text": clause,
                            "gender": seg["gender"],
                            "language": seg["language"],
                        }
                    )
                    cur_s = cur_e
                continue
        expanded.append(seg)

    # 2. Prevent overlaps and snap leading/trailing silence to real voice activity
    result: List[DubSegment] = []
    prev_end = 0.0
    n_exp = len(expanded)
    for idx, seg in enumerate(expanded):
        next_start = expanded[idx + 1]["start"] if idx + 1 < n_exp else (audio_duration if audio_duration > 0 else 0.0)
        snapped_s, snapped_e = _snap_segment_silence(
            seg["start"],
            seg["end"],
            rms=rms,
            frame_sec=frame_sec,
            prev_end=prev_end,
            next_start=next_start,
        )
        prev_end = snapped_e
        g_val = seg["gender"] or "male"
        g_src = "gateway_llm" if seg["gender"] else "default"
        result.append(
            DubSegment(
                index=idx,
                start=snapped_s,
                end=snapped_e,
                source_text=seg["text"],
                gender=g_val,
                gender_confidence=0.82 if seg["gender"] else 0.50,
                gender_source=g_src,
                language=seg["language"],
            )
        )
    return result


# ======================================================================
# Local Gateway Lifecycle, Status, Smart Routing & Inference Manager
# ======================================================================


class LocalGatewayManager:
    """Manages official upstream 9Router (20128) and Gemini Web2API (8007) services."""

    def __init__(
        self,
        gateways_dir: Path,
        config_getter: Optional[Callable[[str], GatewayConfig]] = None,
        http_request_fn: Optional[Callable[..., Tuple[int, bytes]]] = None,
        custom_ffmpeg: str = "",
    ) -> None:
        self.gateways_dir = Path(gateways_dir)
        self.gateways_dir.mkdir(parents=True, exist_ok=True)
        self._config_getter = config_getter
        self._http_request_fn = http_request_fn or self._default_http_request
        self.custom_ffmpeg = custom_ffmpeg

        self._lock = threading.RLock()
        self._procs: Dict[str, subprocess.Popen] = {}
        self._cached_status: Dict[str, GatewayStatus] = {}

    # ------------------------------------------------------------------ Config Helpers
    def get_config(self, gateway_id: str) -> GatewayConfig:
        gid = self._normalize_id(gateway_id)
        if self._config_getter is not None:
            return self._config_getter(gid)
        default_model = "gemini-auto" if gid == GATEWAY_GEMINI_WEB2API else ""
        return GatewayConfig(
            gateway_id=gid,
            endpoint=DEFAULT_ENDPOINTS[gid],
            translate_model=default_model,
            asr_model=default_model,
            api_key="",
        )

    @staticmethod
    def _normalize_id(gateway_id: str) -> str:
        gid = (gateway_id or "").strip().lower()
        if gid in ("9router", "ninerouter", "gateway:9router"):
            return GATEWAY_9ROUTER
        if gid in ("gemini_web2api", "gemini-web2api", "gateway:gemini_web2api"):
            return GATEWAY_GEMINI_WEB2API
        raise ValueError(f"Unknown local gateway id: {gateway_id}")

    @staticmethod
    def _repo_root() -> Path:
        if getattr(sys, "frozen", False):
            return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        return Path(__file__).resolve().parents[2]

    def _app_gateway_dir(self, gateway_id: str) -> Path:
        gid = self._normalize_id(gateway_id)
        sub = "9router" if gid == GATEWAY_9ROUTER else "gemini-web2api"
        return self.gateways_dir / sub

    # ------------------------------------------------------------------ Discovery
    def discover_binary(self, gateway_id: str) -> Optional[Path]:
        gid = self._normalize_id(gateway_id)
        if gid == GATEWAY_9ROUTER:
            for env_key in ("NINE_ROUTER_CLI", "GATEWAY_9ROUTER_CLI", "NINE_ROUTER_BIN"):
                val = os.environ.get(env_key, "").strip()
                if val and Path(val).is_file():
                    return Path(val)
            managed = self._app_gateway_dir(gid) / "node_modules" / "9router" / "cli.js"
            if managed.is_file():
                return managed
            repo = self._repo_root()
            for bundled in (
                repo / "tools" / "9router" / "node_modules" / "9router" / "cli.js",
                repo / "tools" / "9router" / "cli.js",
            ):
                if bundled.is_file():
                    return bundled
            which_bin = shutil.which("9router")
            if which_bin and Path(which_bin).is_file():
                return Path(which_bin)
            return None

        # gemini_web2api
        for env_key in ("GEMINI_WEB2API_BIN", "GATEWAY_GEMINI_WEB2API_BIN"):
            val = os.environ.get(env_key, "").strip()
            if val and Path(val).is_file():
                return Path(val)
        managed_exe = self._app_gateway_dir(gid) / "gemini-web2api.exe"
        if managed_exe.is_file():
            return managed_exe
        repo = self._repo_root()
        bundled_exe = repo / "tools" / "gemini-web2api" / "gemini-web2api.exe"
        if bundled_exe.is_file():
            return bundled_exe
        which_exe = shutil.which("gemini-web2api")
        if which_exe and Path(which_exe).is_file():
            return Path(which_exe)
        return None

    # ------------------------------------------------------------------ Official Installers
    def install_gateway(
        self,
        gateway_id: str,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Path:
        gid = self._normalize_id(gateway_id)
        dest = self._app_gateway_dir(gid)
        dest.mkdir(parents=True, exist_ok=True)

        if gid == GATEWAY_9ROUTER:
            node_bin = shutil.which("node")
            npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
            if not node_bin or not npm_bin:
                raise GatewayError(
                    "Node.js and npm are required to install 9Router. Install Node.js LTS from https://nodejs.org and retry."
                )
            if progress_cb:
                progress_cb("Installing official 9router@latest via npm...")
            cmd = [npm_bin, "--prefix", str(dest), "install", "--no-audit", "--no-fund", "9router@latest"]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise GatewayError(f"npm install 9router@latest failed (exit {proc.returncode}): {err_tail}")
            cli_js = dest / "node_modules" / "9router" / "cli.js"
            if not cli_js.is_file():
                raise GatewayError(f"9router installed but cli.js not found at {cli_js}")
            return cli_js

        # gemini_web2api from official GitHub release
        if progress_cb:
            progress_cb("Checking official Mag1cFall/Gemini-Web2API latest release...")
        status, body = self._http_request_fn(
            "GET",
            GEMINI_WEB2API_RELEASES_API,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "DubByOP-GatewayInstaller/1.0"},
            body=None,
            timeout=25.0,
        )
        if status != 200:
            raise GatewayError(f"GitHub release lookup failed (HTTP {status}).", status_code=status)
        rel = json.loads(body.decode("utf-8", errors="replace"))
        assets = rel.get("assets") or []
        download_url = ""
        asset_name = ""
        for asset in assets:
            name = str(asset.get("name") or "")
            low = name.lower()
            if "windows" in low and "amd64" in low and low.endswith(".zip"):
                download_url = str(asset.get("browser_download_url") or "")
                asset_name = name
                break
        if not download_url:
            raise GatewayError("Could not find windows-amd64.zip asset in Mag1cFall/Gemini-Web2API latest release.")

        if progress_cb:
            progress_cb(f"Downloading {asset_name}...")
        dl_status, zip_bytes = self._http_request_fn(
            "GET",
            download_url,
            headers={"User-Agent": "DubByOP-GatewayInstaller/1.0"},
            body=None,
            timeout=180.0,
        )
        if dl_status != 200 or not zip_bytes:
            raise GatewayError(f"Failed downloading {asset_name} (HTTP {dl_status}).", status_code=dl_status)

        zip_tmp = dest / f"{asset_name}.tmp"
        exe_target = dest / "gemini-web2api.exe"
        exe_tmp = dest / "gemini-web2api.exe.tmp"
        try:
            zip_tmp.write_bytes(zip_bytes)
            with zipfile.ZipFile(zip_tmp, "r") as zf:
                exe_member = None
                for info in zf.infolist():
                    if info.filename.lower().endswith("gemini-web2api.exe"):
                        exe_member = info
                        break
                if exe_member is None:
                    for info in zf.infolist():
                        if info.filename.lower().endswith(".exe"):
                            exe_member = info
                            break
                if exe_member is None:
                    raise GatewayError(f"Archive {asset_name} did not contain gemini-web2api.exe.")
                if progress_cb:
                    progress_cb("Extracting gemini-web2api.exe...")
                with zf.open(exe_member, "r") as src_fh, open(exe_tmp, "wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh)
            exe_tmp.replace(exe_target)
        finally:
            zip_tmp.unlink(missing_ok=True)
            exe_tmp.unlink(missing_ok=True)

        if not exe_target.is_file():
            raise GatewayError("Atomic extraction failed: gemini-web2api.exe missing.")
        return exe_target

    # ------------------------------------------------------------------ Process Lifecycle
    def _is_models_ready(self, cfg: GatewayConfig, timeout: float = 2.0) -> bool:
        url = cfg.normalized_v1_endpoint() + "/models"
        headers: Dict[str, str] = {"Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        try:
            status, _ = self._http_request_fn("GET", url, headers=headers, body=None, timeout=timeout)
            return status == 200
        except Exception:
            return False

    def start_gateway(
        self,
        gateway_id: str,
        wait_timeout: float = 35.0,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> GatewayStatus:
        gid = self._normalize_id(gateway_id)
        cfg = self.get_config(gid)

        # Already running? Return live status immediately.
        if self._is_models_ready(cfg, timeout=1.5):
            return self.get_status(gid)

        binary = self.discover_binary(gid)
        if binary is None:
            binary = self.install_gateway(gid, progress_cb=progress_cb)

        port = cfg.port()
        if gid == GATEWAY_9ROUTER:
            if binary.suffix.lower() == ".js":
                node_bin = shutil.which("node")
                if not node_bin:
                    raise GatewayError("Node.js ('node') was not found on PATH. Install Node.js LTS to run 9Router.")
                cmd = [node_bin, str(binary), "--port", str(port), "--no-browser", "--skip-update"]
            else:
                cmd = [str(binary), "--port", str(port), "--no-browser", "--skip-update"]
            cwd = str(self._app_gateway_dir(gid))
        else:
            cmd = [str(binary), "--open-ui=false", "--hidden"]
            cwd = str(binary.parent)

        Path(cwd).mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(f"Starting {gid} on port {port}...")

        with self._lock:
            old_proc = self._procs.get(gid)
            if old_proc is not None and old_proc.poll() is None:
                # Already spawned by us; wait for readiness below
                proc = old_proc
            else:
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=CREATE_NO_WINDOW,
                )
                self._procs[gid] = proc

        deadline = time.monotonic() + max(3.0, float(wait_timeout))
        while time.monotonic() < deadline:
            if self._is_models_ready(cfg, timeout=1.5):
                return self.get_status(gid)
            if proc.poll() is not None:
                err_txt = ""
                try:
                    if proc.stderr is not None:
                        err_txt = proc.stderr.read().decode("utf-8", errors="replace").strip()[-400:]
                except Exception:
                    pass
                with self._lock:
                    self._procs.pop(gid, None)
                raise GatewayError(
                    f"{gid} exited unexpectedly (code {proc.returncode}). {err_txt}".strip()
                )
            time.sleep(0.35)

        raise GatewayError(f"Timed out waiting for {gid} to respond on {cfg.normalized_v1_endpoint()}/models.")

    def stop_gateway(self, gateway_id: str) -> bool:
        gid = self._normalize_id(gateway_id)
        cfg = self.get_config(gid)
        stopped_any = False

        with self._lock:
            proc = self._procs.pop(gid, None)
        if proc is not None and proc.poll() is None:
            stopped_any = True
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

        # Also terminate any local external listener bound to this gateway's port
        port = cfg.port()
        if self._port_open("127.0.0.1", port):
            killed = self._kill_local_port_listeners(port)
            stopped_any = stopped_any or killed

        self.get_status(gid)
        return stopped_any

    def stop_all(self) -> None:
        """Stop all child gateway processes managed by this app instance (called on shutdown)."""
        with self._lock:
            items = list(self._procs.items())
            self._procs.clear()
        for gid, proc in items:
            if proc.poll() is None:
                logger.info("Stopping managed local gateway '%s' (PID %s)...", gid, proc.pid)
                try:
                    proc.terminate()
                    proc.wait(timeout=2.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    @staticmethod
    def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    @staticmethod
    def _kill_local_port_listeners(port: int) -> bool:
        """Kill local PIDs listening on `port` (Windows netstat + taskkill fallback)."""
        if os.name != "nt":
            return False
        killed = False
        try:
            proc = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode != 0:
                return False
            pids: set[int] = set()
            my_pid = os.getpid()
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[3].upper() == "LISTENING":
                    local_addr = parts[1]
                    if local_addr.endswith(f":{port}"):
                        try:
                            pid = int(parts[4])
                            if pid > 0 and pid != my_pid:
                                pids.add(pid)
                        except ValueError:
                            pass
            for pid in pids:
                tk = subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    capture_output=True,
                    text=True,
                    timeout=4.0,
                    creationflags=CREATE_NO_WINDOW,
                )
                if tk.returncode == 0:
                    killed = True
        except Exception as exc:
            logger.debug("Could not kill listener on port %d: %s", port, exc)
        return killed

    # ------------------------------------------------------------------ HTTP Helper
    @staticmethod
    def _ssl_context() -> ssl.SSLContext:
        try:
            import certifi  # type: ignore

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()

    @staticmethod
    def _default_http_request(
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, bytes]:
        req = urllib.request.Request(url, data=body, headers=headers or {}, method=method.upper())
        ctx = LocalGatewayManager._ssl_context() if url.lower().startswith("https://") else None
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as exc:
            err_bytes = b""
            try:
                err_bytes = exc.read()
            except Exception:
                pass
            return int(exc.code), err_bytes

    def _get_json(self, url: str, api_key: str = "", timeout: float = 3.5) -> Tuple[int, Any]:
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            status, raw = self._http_request_fn("GET", url, headers=headers, body=None, timeout=timeout)
        except Exception:
            return 0, None
        if not raw:
            return status, None
        try:
            return status, json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return status, None

    # ------------------------------------------------------------------ Live Status & Credential Awareness
    def cached_status(self, gateway_id: str) -> Optional[GatewayStatus]:
        gid = self._normalize_id(gateway_id)
        with self._lock:
            return self._cached_status.get(gid)

    def get_status(self, gateway_id: str) -> GatewayStatus:
        gid = self._normalize_id(gateway_id)
        cfg = self.get_config(gid)
        binary = self.discover_binary(gid)
        root = cfg.normalized_base_root()
        v1 = cfg.normalized_v1_endpoint()
        dashboard = f"{root}/dashboard" if gid == GATEWAY_9ROUTER else f"{root}/"

        st = GatewayStatus(
            gateway_id=gid,
            installed=binary is not None,
            install_path=str(binary) if binary is not None else "",
            endpoint=v1,
            dashboard_url=dashboard,
            checked_at=time.time(),
        )

        # 1. Query GET /v1/models
        m_code, m_data = self._get_json(f"{v1}/models", api_key=cfg.api_key, timeout=3.0)
        if m_code == 200 and isinstance(m_data, dict):
            st.running = True
            raw_models = m_data.get("data") or m_data.get("models") or []
            all_ids: List[str] = []
            audio_ids: List[str] = []
            for item in raw_models:
                if isinstance(item, str):
                    all_ids.append(item)
                elif isinstance(item, dict):
                    mid = str(item.get("id") or item.get("name") or "").strip()
                    if not mid:
                        continue
                    all_ids.append(mid)
                    caps = item.get("capabilities") or {}
                    if isinstance(caps, dict) and caps.get("audioInput"):
                        audio_ids.append(mid)
            st.models = all_ids
            st.audio_models = audio_ids

        if gid == GATEWAY_9ROUTER:
            if st.running:
                # Query GET /api/providers -> connections[]
                p_code, p_data = self._get_json(f"{root}/api/providers", api_key=cfg.api_key, timeout=3.0)
                if p_code == 200 and isinstance(p_data, dict):
                    conns = p_data.get("connections") or p_data.get("providers") or []
                    active_provs: List[str] = []
                    total = 0
                    avail = 0
                    if isinstance(conns, list):
                        for conn in conns:
                            if not isinstance(conn, dict):
                                continue
                            total += 1
                            is_active = self._is_9router_connection_available(conn)
                            if is_active:
                                avail += 1
                                prov_name = str(
                                    conn.get("provider")
                                    or conn.get("providerId")
                                    or conn.get("id")
                                    or ""
                                ).strip()
                                if prov_name and prov_name not in active_provs:
                                    active_provs.append(prov_name)
                    st.accounts_total = total
                    st.accounts_available = avail
                    st.active_providers = active_provs

                # Query GET /api/combos -> combos[]
                c_code, c_data = self._get_json(f"{root}/api/combos", api_key=cfg.api_key, timeout=3.0)
                if c_code == 200 and isinstance(c_data, dict):
                    raw_combos = c_data.get("combos") or []
                    combo_names: List[str] = []
                    if isinstance(raw_combos, list):
                        for cb in raw_combos:
                            if isinstance(cb, str) and cb.strip():
                                combo_names.append(cb.strip())
                            elif isinstance(cb, dict):
                                cname = str(cb.get("name") or cb.get("id") or "").strip()
                                if cname:
                                    combo_names.append(cname)
                    st.combos = combo_names

                st.models = sort_9router_models(st.models, st.combos, st.active_providers)
                if st.audio_models:
                    st.audio_models = sort_9router_models(st.audio_models, st.combos, st.active_providers)
                st.needs_login = st.running and st.accounts_available == 0
                st.ready = st.running and st.accounts_available > 0
        else:
            # Gemini Web2API: filter non-chat models + query GET /api/status
            if st.running:
                st.models = filter_gemini_web2api_models(st.models)
                if not st.audio_models:
                    st.audio_models = list(st.models)
                else:
                    st.audio_models = filter_gemini_web2api_models(st.audio_models)

            s_code, s_data = self._get_json(f"{root}/api/status", api_key=cfg.api_key, timeout=3.0)
            if s_code == 200 and isinstance(s_data, dict):
                st.running = True
                st.version = str(s_data.get("version") or "").strip()
                accounts = s_data.get("accounts") or {}
                if isinstance(accounts, dict):
                    st.accounts_total = int(accounts.get("total") or 0)
                    st.accounts_available = int(accounts.get("available") or 0)
                guest = s_data.get("guest") or {}
                if isinstance(guest, dict):
                    st.guest_state = str(guest.get("state") or "").strip()
                ready_flag = s_data.get("ready")
                if ready_flag is None:
                    st.ready = st.accounts_available > 0 or st.guest_state.lower() in ("ready", "active", "ok")
                else:
                    st.ready = bool(ready_flag)
                if not st.models:
                    st.models = ["gemini-auto"]
                    st.audio_models = ["gemini-auto"]
            elif st.running:
                st.ready = True

        with self._lock:
            self._cached_status[gid] = st
        return st

    def all_statuses(self) -> Dict[str, GatewayStatus]:
        return {gid: self.get_status(gid) for gid in GATEWAY_IDS}

    @staticmethod
    def _is_9router_connection_available(conn: Dict[str, Any]) -> bool:
        if conn.get("isActive") is False or conn.get("enabled") is False or conn.get("disabled") is True:
            return False
        status = str(conn.get("status") or conn.get("testStatus") or "").strip().lower()
        if status in ("error", "expired", "revoked", "disconnected", "inactive", "invalid", "unauthorized"):
            return False
        # Explicitly connected / active / has token or email
        if status in ("active", "connected", "ready", "valid", "ok", "healthy"):
            return True
        if conn.get("isActive") is True or conn.get("hasCredentials") is True or conn.get("connected") is True:
            return True
        if conn.get("email") or conn.get("accessToken") or conn.get("apiKey"):
            return True
        return False

    # ------------------------------------------------------------------ Smart Routing
    def resolve_execution_target(
        self,
        gateway_id: str,
        requested_model: str = "",
        allow_fallback: bool = True,
        require_audio: bool = False,
    ) -> Tuple[str, GatewayConfig, str, Optional[str]]:
        """Resolve `(effective_gateway_id, config, effective_model, warning_message)` with
        9Router credential awareness, active-provider auto-selection, and Gemini Web2API fallback."""
        gid = self._normalize_id(gateway_id)
        st = self.get_status(gid)
        cfg = self.get_config(gid)

        if not st.running:
            raise GatewayError(
                f"Local gateway '{gid}' is not running at {cfg.normalized_v1_endpoint()}. "
                "Start it from Providers → Local AI Gateways first."
            )

        if gid == GATEWAY_9ROUTER:
            if st.accounts_available == 0:
                if allow_fallback:
                    gw_web = self.get_status(GATEWAY_GEMINI_WEB2API)
                    if gw_web.running and gw_web.ready:
                        web_cfg = self.get_config(GATEWAY_GEMINI_WEB2API)
                        web_model = (
                            (web_cfg.asr_model if require_audio else web_cfg.translate_model)
                            or (gw_web.models[0] if gw_web.models else "gemini-auto")
                        )
                        warn = (
                            "9Router has 0 connected accounts; automatically falling back to "
                            f"Gemini Web2API ({web_model} on {web_cfg.normalized_v1_endpoint()})."
                        )
                        logger.warning("%s", warn)
                        return GATEWAY_GEMINI_WEB2API, web_cfg, web_model, warn
                raise GatewayError(
                    f"0 connected accounts — open {st.dashboard_url} -> Providers to sign in"
                )

            # Accounts available (>0): ensure selected model's provider has active credentials
            chosen = (requested_model or "").strip()
            combo_set = set(st.combos)
            pool = st.audio_models if (require_audio and st.audio_models) else st.models

            def _is_valid_active(mid: str) -> bool:
                if not mid:
                    return False
                if mid in combo_set:
                    return True
                return _model_matches_active_provider(mid, st.active_providers)

            if chosen and _is_valid_active(chosen):
                return gid, cfg, chosen, None

            # Auto-select an active provider's compatible model instead of failing with HTTP 404
            for cand in pool:
                if _is_valid_active(cand):
                    warn = None
                    if chosen and cand != chosen:
                        warn = (
                            f"9Router model '{chosen}' has no active provider credentials; "
                            f"auto-selected active model '{cand}'."
                        )
                        logger.warning("%s", warn)
                    return gid, cfg, cand, warn

            # Fallback to first combo or first listed model if provider metadata was minimal
            fallback_model = chosen or (st.combos[0] if st.combos else (pool[0] if pool else ""))
            if not fallback_model:
                raise GatewayError("9Router reported no usable models.")
            return gid, cfg, fallback_model, None

        # Gemini Web2API
        chosen = (requested_model or "").strip() or (
            cfg.asr_model if require_audio else cfg.translate_model
        ) or "gemini-auto"
        return gid, cfg, chosen, None

    # ------------------------------------------------------------------ Chat Completions & Test Ping
    def chat_completions(
        self,
        gateway_id: str,
        messages: List[Dict[str, Any]],
        model: str = "",
        temperature: float = 0.2,
        timeout: float = 120.0,
        allow_fallback: bool = True,
        require_audio: bool = False,
    ) -> Tuple[str, str, str]:
        """Execute OpenAI-compatible POST {endpoint}/chat/completions.
        Returns `(reply_text, effective_model, effective_gateway_id)`."""
        eff_gid, cfg, eff_model, _ = self.resolve_execution_target(
            gateway_id,
            requested_model=model,
            allow_fallback=allow_fallback,
            require_audio=require_audio,
        )
        url = cfg.normalized_v1_endpoint() + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": eff_model,
            "temperature": temperature,
            "messages": messages,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        status, raw = self._http_request_fn(
            "POST",
            url,
            headers=headers,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        body_text = raw.decode("utf-8", errors="replace") if raw else ""
        if status >= 400 or status == 0:
            raise GatewayError(
                f"{eff_gid} HTTP {status} ({eff_model}): {body_text[:280]}",
                status_code=status,
            )
        try:
            data = json.loads(body_text)
        except json.JSONDecodeError as exc:
            raise GatewayError(f"{eff_gid} returned non-JSON response: {body_text[:200]}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise GatewayError(f"{eff_gid} returned empty choices: {body_text[:200]}")
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = [str(p.get("text") or "") for p in content if isinstance(p, dict)]
            reply = "".join(parts).strip()
        else:
            reply = str(content or "").strip()
        return reply, eff_model, eff_gid

    def test_gateway(self, gateway_id: str, model: str = "") -> Dict[str, Any]:
        """Explicit Test Ping — NEVER falls back across gateways so errors are reported truthfully."""
        gid = self._normalize_id(gateway_id)
        t0 = time.monotonic()
        try:
            cfg = self.get_config(gid)
            req_model = (model or cfg.translate_model or "").strip()
            reply, used_model, _ = self.chat_completions(
                gid,
                messages=[{"role": "user", "content": "Reply with exactly the word OK."}],
                model=req_model,
                temperature=0.0,
                timeout=30.0,
                allow_fallback=False,
            )
            latency_ms = int(round((time.monotonic() - t0) * 1000.0))
            return {
                "ok": True,
                "gateway_id": gid,
                "model": used_model,
                "latency_ms": latency_ms,
                "reply": reply,
                "error": "",
            }
        except Exception as exc:
            latency_ms = int(round((time.monotonic() - t0) * 1000.0))
            return {
                "ok": False,
                "gateway_id": gid,
                "model": model or "",
                "latency_ms": latency_ms,
                "reply": "",
                "error": str(exc),
            }

    # ------------------------------------------------------------------ Multimodal Audio STT (45s Chunks)
    def _encode_audio_chunk_mp3(self, audio_path: str, start_s: float, dur_s: float, out_mp3: Path) -> bytes:
        ffmpeg = find_ffmpeg(self.custom_ffmpeg)
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur_s:.3f}",
            "-i",
            str(audio_path),
            "-vn",
            "-af",
            "highpass=f=85,lowpass=f=7500",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(out_mp3),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
        if proc.returncode != 0 or not out_mp3.exists():
            raise GatewayError(f"FFmpeg STT chunk encoding failed: {proc.stderr.strip()[:240]}")
        return out_mp3.read_bytes()

    @staticmethod
    def _build_stt_prompt(chunk_dur_s: float, language: str = "auto") -> str:
        lang_hint = (
            "Detect the spoken language automatically."
            if (not language or language.lower() == "auto")
            else f"Primary spoken language hint: {language}."
        )
        return (
            f"Transcribe this {chunk_dur_s:.2f}-second audio clip into short, lip-synced drama subtitle cues.\n"
            f"{lang_hint}\n"
            "STRICT RULES:\n"
            "- Keep each cue short: 1.0 to 3.0 seconds, max ~14 CJK characters or ~10 words.\n"
            "- Split at EVERY speaker change, natural pause, and sentence/clause punctuation break.\n"
            "- Timestamps `start` and `end` are in seconds relative to THIS clip (0.00 to "
            f"{chunk_dur_s:.2f}), tightly aligned to actual speech.\n"
            "- Estimate speaker label (e.g. S1, S2) and gender (`male` or `female`).\n"
            "- Skip pure background music, noise, or silence.\n"
            "- Return ONLY strict JSON (no markdown fences, no commentary) with this exact schema:\n"
            '{"language": "zh", "segments": [{"start": 0.10, "end": 1.85, "speaker": "S1", "gender": "female", "text": "..."}]}'
        )

    def _call_gemini_native_audio(
        self,
        cfg: GatewayConfig,
        model: str,
        audio_b64: str,
        prompt: str,
        timeout: float = 120.0,
    ) -> str:
        """Call Gemini Web2API native POST /v1beta/models/{model}:generateContent with inlineData audio/mp3."""
        root = cfg.normalized_base_root()
        safe_model = urllib.parse.quote(model or "gemini-auto", safe="-._:")
        url = f"{root}/v1beta/models/{safe_model}:generateContent"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "audio/mp3", "data": audio_b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1},
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
            headers["x-goog-api-key"] = cfg.api_key

        status, raw = self._http_request_fn(
            "POST",
            url,
            headers=headers,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=timeout,
        )
        body_text = raw.decode("utf-8", errors="replace") if raw else ""
        if status != 200:
            raise GatewayError(f"Native generateContent HTTP {status}: {body_text[:200]}", status_code=status)
        data = json.loads(body_text)
        cands = data.get("candidates") or []
        if not cands:
            raise GatewayError("Native generateContent returned no candidates.")
        parts = (cands[0].get("content") or {}).get("parts") or []
        out = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        if not out:
            raise GatewayError("Native generateContent returned empty text.")
        return out

    def _call_openai_audio(
        self,
        eff_gid: str,
        model: str,
        audio_b64: str,
        prompt: str,
        timeout: float = 120.0,
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "mp3"}},
                ],
            }
        ]
        reply, _, _ = self.chat_completions(
            eff_gid,
            messages=messages,
            model=model,
            temperature=0.1,
            timeout=timeout,
            allow_fallback=False,
            require_audio=True,
        )
        return reply

    def _load_rms_envelope(self, audio_path: str) -> Tuple[Optional[np.ndarray], float, float]:
        """Load 16 kHz mono audio and compute 20 ms RMS envelope via soundfile/FFmpeg if available."""
        try:
            import soundfile as sf  # type: ignore

            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                mono = np.mean(data, axis=1).astype(np.float32)
            else:
                mono = data.astype(np.float32)
            dur = mono.size / float(sr) if sr > 0 else 0.0
            rms, frame_sec = compute_rms_envelope_20ms(mono, sample_rate=int(sr))
            return rms, frame_sec, dur
        except Exception:
            try:
                from app.core.media_utils import decode_audio_16k_mono_f32

                mono = decode_audio_16k_mono_f32(audio_path, custom_ffmpeg=self.custom_ffmpeg)
                dur = mono.size / 16000.0
                rms, frame_sec = compute_rms_envelope_20ms(mono, sample_rate=16000)
                return rms, frame_sec, dur
            except Exception as exc:
                logger.debug("Waveform RMS unavailable for STT post-processing: %s", exc)
                return None, 0.020, 0.0

    def transcribe_audio(
        self,
        gateway_id: str,
        audio_path: str,
        language: str = "auto",
        model: str = "",
        chunk_sec: float = 45.0,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> List[DubSegment]:
        """Transcribe audio in 45-second MP3 chunks using a local AI gateway with RMS cue splitting."""
        eff_gid, eff_cfg, eff_model, warn = self.resolve_execution_target(
            gateway_id,
            requested_model=model,
            allow_fallback=True,
            require_audio=True,
        )
        if warn and progress_cb:
            progress_cb(3, warn)

        if progress_cb:
            progress_cb(5, f"Analyzing audio waveform for {eff_gid} ({eff_model})...")
        rms, frame_sec, audio_dur = self._load_rms_envelope(audio_path)
        if audio_dur <= 0:
            info = probe_media(audio_path, custom_ffmpeg=self.custom_ffmpeg)
            audio_dur = max(0.0, float(info.duration))
        if audio_dur <= 0.05:
            return []

        chunk_len = max(10.0, float(chunk_sec))
        starts: List[Tuple[float, float]] = []
        pos = 0.0
        while pos < audio_dur - 0.05:
            dur = min(chunk_len, audio_dur - pos)
            starts.append((pos, dur))
            pos += chunk_len

        raw_segments: List[Dict[str, Any]] = []
        detected_lang = ""

        with tempfile.TemporaryDirectory(prefix="dub_gw_stt_") as td:
            td_path = Path(td)
            total = len(starts)
            for idx, (st_s, dur_s) in enumerate(starts):
                if cancel_cb is not None and cancel_cb():
                    raise InterruptedError("Stopped by user")
                if progress_cb:
                    pct = 10 + int(78 * idx / max(1, total))
                    progress_cb(pct, f"Transcribing chunk {idx + 1}/{total} via {eff_gid} ({eff_model})...")

                mp3_path = td_path / f"chunk_{idx:04d}.mp3"
                mp3_bytes = self._encode_audio_chunk_mp3(audio_path, st_s, dur_s, mp3_path)
                audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                prompt = self._build_stt_prompt(dur_s, language=language)

                reply_text = ""
                if eff_gid == GATEWAY_GEMINI_WEB2API:
                    try:
                        reply_text = self._call_gemini_native_audio(eff_cfg, eff_model, audio_b64, prompt)
                    except Exception as exc:
                        logger.warning(
                            "Gemini Web2API native generateContent audio failed (%s); falling back to OpenAI input_audio.",
                            exc,
                        )
                        reply_text = self._call_openai_audio(eff_gid, eff_model, audio_b64, prompt)
                else:
                    reply_text = self._call_openai_audio(eff_gid, eff_model, audio_b64, prompt)

                parsed = extract_json_object(reply_text)
                if not detected_lang and parsed.get("language"):
                    detected_lang = str(parsed.get("language") or "").strip().lower()
                for item in parsed.get("segments") or []:
                    if not isinstance(item, dict):
                        continue
                    try:
                        rel_s = max(0.0, min(dur_s, float(item.get("start", 0.0))))
                        rel_e = max(rel_s + 0.15, min(dur_s, float(item.get("end", rel_s + 1.0))))
                    except (TypeError, ValueError):
                        continue
                    txt = str(item.get("text") or "").strip()
                    if not txt:
                        continue
                    raw_segments.append(
                        {
                            "start": round(st_s + rel_s, 3),
                            "end": round(st_s + rel_e, 3),
                            "speaker": str(item.get("speaker") or ""),
                            "gender": str(item.get("gender") or ""),
                            "text": txt,
                            "language": str(item.get("language") or detected_lang),
                        }
                    )

        if progress_cb:
            progress_cb(92, "Refining cue splits & snapping timestamps to waveform...")
        final_segs = postprocess_gateway_segments(
            raw_segments,
            rms=rms,
            frame_sec=frame_sec,
            audio_duration=audio_dur,
            default_language=detected_lang or ("" if language == "auto" else language),
        )
        if progress_cb:
            progress_cb(100, f"{eff_gid} STT complete: {len(final_segs)} cue(s).")
        return final_segs
