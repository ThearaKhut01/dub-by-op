# tests/test_local_gateways.py
"""Unit tests for 9Router (20128) & Gemini Web2API (8007) local gateways:
config persistence, credential-aware routing, 0-account detection & fallback,
JSON extraction, multimodal STT fallback, and RMS waveform cue splitting/snapping.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from app.core.config import AppSettings, StoragePaths
from app.core.key_store import CredentialKeyStore, KeyPoolManager
from app.core.local_gateways import (
    GATEWAY_9ROUTER,
    GATEWAY_GEMINI_WEB2API,
    GatewayConfig,
    LocalGatewayManager,
    compute_rms_envelope_20ms,
    extract_json_object,
    filter_gemini_web2api_models,
    postprocess_gateway_segments,
    sort_9router_models,
)
from app.engines.translator import TranslationEngine


# ======================================================================
# 1. Config Persistence
# ======================================================================


def test_gateway_config_persistence_roundtrip(tmp_path: Path) -> None:
    paths = StoragePaths.resolve(tmp_path)
    assert paths.gateways.is_dir()

    s1 = AppSettings()
    s1.set_gateway_settings(
        GATEWAY_9ROUTER,
        endpoint="http://127.0.0.1:20128/v1",
        translate_model="gc/gemini-2.5-flash",
        asr_model="gc/gemini-2.5-flash",
        api_key="secret-9r-key",
    )
    s1.set_gateway_settings(
        GATEWAY_GEMINI_WEB2API,
        endpoint="http://127.0.0.1:8007/v1",
        translate_model="gemini-2.5-pro",
        asr_model="gemini-auto",
        api_key="secret-web2api",
    )
    s1.save(paths.settings_file)

    s2 = AppSettings.load(paths.settings_file)
    cfg_9r = s2.get_gateway_settings(GATEWAY_9ROUTER)
    cfg_gw = s2.get_gateway_settings(GATEWAY_GEMINI_WEB2API)

    assert cfg_9r == {
        "endpoint": "http://127.0.0.1:20128/v1",
        "translate_model": "gc/gemini-2.5-flash",
        "asr_model": "gc/gemini-2.5-flash",
        "api_key": "secret-9r-key",
    }
    assert cfg_gw == {
        "endpoint": "http://127.0.0.1:8007/v1",
        "translate_model": "gemini-2.5-pro",
        "asr_model": "gemini-auto",
        "api_key": "secret-web2api",
    }


# ======================================================================
# 2. 9Router 0-Account Detection, Model Sorting, Smart Routing & Fallback
# ======================================================================


def _make_mock_http(routes: Dict[Tuple[str, str], Tuple[int, Any]], calls: Optional[List[Dict[str, Any]]] = None):
    def _http(
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
        timeout: float = 15.0,
    ) -> Tuple[int, bytes]:
        if calls is not None:
            calls.append(
                {
                    "method": method.upper(),
                    "url": url,
                    "headers": dict(headers or {}),
                    "body": json.loads(body.decode("utf-8")) if body else None,
                }
            )
        key = (method.upper(), url)
        if key not in routes:
            return 404, b'{"error": "not found"}'
        code, payload = routes[key]
        if isinstance(payload, (bytes, bytearray)):
            return code, bytes(payload)
        return code, json.dumps(payload).encode("utf-8")

    return _http


def test_9router_zero_accounts_detection_no_fallback_on_ping_but_fallback_on_chat(tmp_path: Path) -> None:
    calls: List[Dict[str, Any]] = []
    routes = {
        ("GET", "http://127.0.0.1:20128/v1/models"): (
            200,
            {"data": [{"id": "ag/gemini-2.5-flash"}, {"id": "gc/gemini-2.5-pro"}]},
        ),
        ("GET", "http://127.0.0.1:20128/api/providers"): (200, {"connections": []}),
        ("GET", "http://127.0.0.1:20128/api/combos"): (200, {"combos": []}),
        ("GET", "http://127.0.0.1:8007/v1/models"): (
            200,
            {
                "data": [
                    {"id": "gemini-video"},
                    {"id": "gemini-2.5-flash"},
                    {"id": "gemini-auto"},
                    {"id": "gemini-3.1-flash-image"},
                ]
            },
        ),
        ("GET", "http://127.0.0.1:8007/api/status"): (
            200,
            {
                "version": "1.4.2",
                "ready": True,
                "accounts": {"total": 2, "available": 2},
                "guest": {"state": "ready"},
            },
        ),
        ("POST", "http://127.0.0.1:8007/v1/chat/completions"): (
            200,
            {"choices": [{"message": {"content": '["សួស្តី"]'}}]},
        ),
    }

    mgr = LocalGatewayManager(gateways_dir=tmp_path / "gateways", http_request_fn=_make_mock_http(routes, calls))

    st_9r = mgr.get_status(GATEWAY_9ROUTER)
    assert st_9r.running is True
    assert st_9r.accounts_total == 0
    assert st_9r.accounts_available == 0
    assert st_9r.needs_login is True
    assert st_9r.ready is False

    # Gemini Web2API filters non-chat models & prioritizes gemini-auto
    st_web = mgr.get_status(GATEWAY_GEMINI_WEB2API)
    assert st_web.running is True
    assert st_web.ready is True
    assert st_web.version == "1.4.2"
    assert st_web.accounts_available == 2
    assert st_web.guest_state == "ready"
    assert st_web.models == ["gemini-auto", "gemini-2.5-flash"]

    # Explicit Test Ping on 9Router MUST NOT fall back to Gemini Web2API
    ping = mgr.test_gateway(GATEWAY_9ROUTER)
    assert ping["ok"] is False
    assert "0 connected accounts" in ping["error"]
    assert "http://127.0.0.1:20128/dashboard" in ping["error"]
    assert not any(c["method"] == "POST" and "8007" in c["url"] for c in calls)

    # Normal chat/translate call DOES automatically fall back to Gemini Web2API
    reply, used_model, eff_gid = mgr.chat_completions(
        GATEWAY_9ROUTER,
        messages=[{"role": "user", "content": "Translate hello"}],
        model="ag/gemini-2.5-flash",
        allow_fallback=True,
    )
    assert eff_gid == GATEWAY_GEMINI_WEB2API
    assert used_model == "gemini-auto"
    assert reply == '["សួស្តី"]'


def test_9router_active_provider_sorting_and_smart_model_reroute(tmp_path: Path) -> None:
    calls: List[Dict[str, Any]] = []
    routes = {
        ("GET", "http://127.0.0.1:20128/v1/models"): (
            200,
            {
                "data": [
                    {"id": "ag/claude-3-7-sonnet", "capabilities": {"audioInput": False}},
                    {"id": "gc/gemini-2.5-flash", "capabilities": {"audioInput": True}},
                    {"id": "cx/gpt-4o", "capabilities": {"audioInput": False}},
                ]
            },
        ),
        ("GET", "http://127.0.0.1:20128/api/providers"): (
            200,
            {
                "connections": [
                    {"provider": "gemini-cli", "status": "active", "isActive": True, "email": "user@gmail.com"},
                    {"provider": "antigravity", "status": "expired", "isActive": False},
                ]
            },
        ),
        ("GET", "http://127.0.0.1:20128/api/combos"): (200, {"combos": [{"name": "smart-fast"}]}),
        ("POST", "http://127.0.0.1:20128/v1/chat/completions"): (
            200,
            {"choices": [{"message": {"content": "OK"}}]},
        ),
    }

    mgr = LocalGatewayManager(gateways_dir=tmp_path / "gateways", http_request_fn=_make_mock_http(routes, calls))
    st = mgr.get_status(GATEWAY_9ROUTER)
    assert st.accounts_total == 2
    assert st.accounts_available == 1
    assert st.needs_login is False
    assert st.ready is True
    # Combos first, then active provider (gc/), then inactive (ag/, cx/)
    assert st.models[0] == "smart-fast"
    assert st.models[1] == "gc/gemini-2.5-flash"

    # Requesting inactive `ag/claude-3-7-sonnet` automatically reroutes to active provider / combo
    reply, used_model, eff_gid = mgr.chat_completions(
        GATEWAY_9ROUTER,
        messages=[{"role": "user", "content": "Reply with OK"}],
        model="ag/claude-3-7-sonnet",
        allow_fallback=False,
    )
    assert eff_gid == GATEWAY_9ROUTER
    assert used_model in ("smart-fast", "gc/gemini-2.5-flash")
    assert reply == "OK"
    post_calls = [c for c in calls if c["method"] == "POST"]
    assert post_calls[-1]["body"]["model"] == used_model


def test_sort_and_filter_helpers() -> None:
    sorted_m = sort_9router_models(
        models=["ag/model-a", "gc/gemini-2.5-flash", "cx/gpt-5", "gc/gemini-2.5-pro"],
        combos=["combo-default"],
        active_providers=["gemini-cli"],
    )
    assert sorted_m[:3] == ["combo-default", "gc/gemini-2.5-flash", "gc/gemini-2.5-pro"]

    filtered = filter_gemini_web2api_models(
        ["gemini-video", "gemini-music", "gemini-2.5-pro", "gemini-canvas", "gemini-3.1-flash-image", "gemini-auto"]
    )
    assert filtered == ["gemini-auto", "gemini-2.5-pro"]


# ======================================================================
# 3. JSON Extraction
# ======================================================================


def test_extract_json_object_variants() -> None:
    # Plain JSON
    obj1 = extract_json_object('{"language": "zh", "segments": [{"start": 0.1, "end": 1.2, "text": "你好"}]}')
    assert obj1["language"] == "zh"
    assert len(obj1["segments"]) == 1

    # Fenced JSON with surrounding commentary and braces inside strings
    raw = (
        "Here is your transcription:\n"
        "```json\n"
        '{"language": "en", "segments": [{"start": 0.0, "end": 1.5, "text": "Hello {world}!"}]}\n'
        "```\n"
        "Hope this helps!"
    )
    obj2 = extract_json_object(raw)
    assert obj2["language"] == "en"
    assert obj2["segments"][0]["text"] == "Hello {world}!"

    with pytest.raises(ValueError):
        extract_json_object("no json anywhere here")


# ======================================================================
# 4. Multi-Clause Subtitle Cue Splitting & RMS Silence Snapping
# ======================================================================


def test_multiclause_split_at_waveform_pause_valley_and_silence_snap() -> None:
    sr = 16000
    dur_s = 6.0
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    audio = np.zeros_like(t)

    # Leading dead silence 0.00..0.40s
    # Clause 1 speech: 0.40..2.10s
    c1 = (t >= 0.40) & (t < 2.10)
    audio[c1] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t[c1])
    # Quiet pause valley: 2.10..2.60s (midpoint = 2.35s)
    # Clause 2 speech: 2.60..4.40s
    c2 = (t >= 2.60) & (t < 4.40)
    audio[c2] = 0.25 * np.sin(2.0 * np.pi * 300.0 * t[c2])
    # Trailing dead silence 4.40..5.20s

    rms, frame_sec = compute_rms_envelope_20ms(audio, sample_rate=sr)
    assert frame_sec == pytest.approx(0.020)

    raw_segs = [
        {
            "start": 0.00,
            "end": 5.20,
            "speaker": "S1",
            "gender": "female",
            "text": "殿下我知道你看不上我，咱俩大伙过日子就行！",
        }
    ]
    out = postprocess_gateway_segments(raw_segs, rms=rms, frame_sec=frame_sec, audio_duration=dur_s, default_language="zh")

    assert len(out) == 2
    # First cue trimmed leading silence near ~0.36..0.42s and ended near speech end (~2.10..2.38s)
    assert 0.30 <= out[0].start <= 0.45
    assert 2.05 <= out[0].end <= 2.45
    # Second cue started near ~2.52..2.64s and trimmed trailing silence near ~4.36..4.50s
    assert 2.45 <= out[1].start <= 2.68
    assert 4.35 <= out[1].end <= 4.55
    # Non-overlapping & gender preserved
    assert out[0].end <= out[1].start
    assert all(s.gender == "female" and s.gender_source == "gateway_llm" for s in out)


def test_latin_oversized_segment_splits_cleanly_without_overlap() -> None:
    raw = [
        {
            "start": 0.5,
            "end": 4.9,
            "gender": "male",
            "text": "We have to leave the palace immediately, otherwise the guards will find us before sunrise!",
        },
        {
            "start": 5.0,
            "end": 6.2,
            "gender": "female",
            "text": "Right behind you.",
        },
    ]
    out = postprocess_gateway_segments(raw, rms=None, audio_duration=7.0, default_language="en")
    assert len(out) == 3
    assert out[0].end <= out[1].start <= out[1].end <= out[2].start


# ======================================================================
# 5. TranslationEngine Integration & Official Installer Extraction
# ======================================================================


def test_translation_engine_routes_through_local_gateways(tmp_path: Path) -> None:
    calls: List[Dict[str, Any]] = []
    routes = {
        ("GET", "http://127.0.0.1:8007/v1/models"): (200, {"data": [{"id": "gemini-auto"}]}),
        ("GET", "http://127.0.0.1:8007/api/status"): (
            200,
            {"version": "1.0.0", "ready": True, "accounts": {"total": 1, "available": 1}},
        ),
        ("POST", "http://127.0.0.1:8007/v1/chat/completions"): (
            200,
            {"choices": [{"message": {"content": "[1] សួស្តី។  [speaker: female]\n[2] អរគុណ។"}}]},
        ),
    }
    mgr = LocalGatewayManager(gateways_dir=tmp_path / "gateways", http_request_fn=_make_mock_http(routes, calls))
    ks = CredentialKeyStore(service_name="DubByOP_TestGW")
    ks._keyring_available = False
    kp = KeyPoolManager(store=ks)
    engine = TranslationEngine(key_pool=kp, prefer_gpu=False, gateway_manager=mgr)

    out = engine.translate_batch(
        ["Hello", "Thank you"],
        provider=GATEWAY_GEMINI_WEB2API,
        target_lang="km",
        gender_hints=["female", "male"],
    )
    assert out == ["សួស្តី។", "អរគុណ។"]
    post_req = [c for c in calls if c["method"] == "POST"][-1]
    user_prompt = post_req["body"]["messages"][1]["content"]
    assert "Rules:" in user_prompt
    assert "[1] Hello  [speaker: female]" in user_prompt
    assert "[2] Thank you  [speaker: male]" in user_prompt
    assert 'End statements with the Khmer khan "។"' in user_prompt


def test_gemini_web2api_installer_atomic_zip_extraction(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("gemini-web2api-windows-amd64/gemini-web2api.exe", b"MZ-FAKE-EXE-PAYLOAD")
    zip_bytes = buf.getvalue()

    routes = {
        ("GET", "https://api.github.com/repos/Mag1cFall/Gemini-Web2API/releases/latest"): (
            200,
            {
                "tag_name": "v1.2.3",
                "assets": [
                    {
                        "name": "gemini-web2api-windows-amd64.zip",
                        "browser_download_url": "https://example.test/gemini-web2api-windows-amd64.zip",
                    }
                ],
            },
        ),
        ("GET", "https://example.test/gemini-web2api-windows-amd64.zip"): (200, zip_bytes),
    }
    mgr = LocalGatewayManager(gateways_dir=tmp_path / "gateways", http_request_fn=_make_mock_http(routes))
    exe = mgr.install_gateway(GATEWAY_GEMINI_WEB2API)
    assert exe.is_file()
    assert exe.name == "gemini-web2api.exe"
    assert exe.read_bytes() == b"MZ-FAKE-EXE-PAYLOAD"
    assert mgr.discover_binary(GATEWAY_GEMINI_WEB2API) == exe
