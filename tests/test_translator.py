# tests/test_translator.py
"""Unit tests for multi-key failover (429/401/402/5xx), per-key cooldowns, and Khmer mixed-script leak verification."""

from __future__ import annotations

import json

from app.core.key_store import CredentialKeyStore, KeyPoolManager
from app.core.models import DubSegment
from app.engines.translator import ProviderHTTPError, TranslationEngine, verify_khmer_script_clean


def test_khmer_mixed_script_leak_verifier():
    clean_kh = "សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះយើងសាកល្បងកម្មវិធី Dub by OP 2026!"
    ok, leaked = verify_khmer_script_clean(clean_kh)
    assert ok is True
    assert leaked == []

    # Thai script leak (\u0E00-\u0E7F)
    thai_leak = "សួស្តី สวัสดี ទាំងអស់គ្នា"
    ok_th, leaked_th = verify_khmer_script_clean(thai_leak)
    assert ok_th is False
    assert any("\u0E00" <= c <= "\u0E7F" for c in leaked_th)

    # CJK script leak (\u4E00-\u9FFF / \u3040-\u30FF)
    cjk_leak = "សួស្តី 你好 みんな"
    ok_cjk, leaked_cjk = verify_khmer_script_clean(cjk_leak)
    assert ok_cjk is False
    assert "你" in leaked_cjk


def test_multi_key_failover_and_leak_auto_retry():
    store = CredentialKeyStore(service_name="DubByOP_Test_NoKeyring")
    store._keyring_available = False  # Pure in-memory for deterministic CI
    pool = KeyPoolManager(store=store)

    call_log = []

    def fake_post(url: str, payload: dict, headers: dict):
        call_log.append(url)
        # First key gets HTTP 429
        if "KEY_ONE_0001" in url:
            raise ProviderHTTPError(429, "Rate limit exceeded", retry_after=30)
        # Second key gets HTTP 401
        if "KEY_TWO_0002" in url:
            raise ProviderHTTPError(401, "Invalid API key")
        # Third key succeeds: return leaked Thai on initial call, clean Khmer on strict retry
        prompt_text = payload["contents"][0]["parts"][0]["text"]
        if "FORBIDDEN THAI/CJK" in prompt_text:
            ans = json.dumps(["សួស្តីពិភពលោក"])
        else:
            ans = json.dumps(["សួស្តី สวัสดี"])
        return {"candidates": [{"content": {"parts": [{"text": ans}]}}]}

    engine = TranslationEngine(key_pool=pool, request_fn=fake_post)
    segs = [DubSegment(id="seg1", index=0, start=0.0, end=2.0, source_text="Hello world")]

    out = engine.translate_segments(
        segs,
        provider="gemini",
        target_lang="km",
        explicit_keys=["AIzaSy_KEY_ONE_0001", "AIzaSy_KEY_TWO_0002", "AIzaSy_KEY_THREE_0003"],
    )

    assert len(out) == 1
    assert out[0].translated_text == "សួស្តីពិភពលោក"
    assert out[0].leak_warning == ""
    # Confirm KEY_ONE and KEY_TWO were placed in cooldown while KEY_THREE succeeded
    health_list = pool.snapshot_health()
    assert any(h.last_status == 429 and h.remaining_cooldown() > 0 for h in health_list)
    assert any(h.last_status == 401 and h.remaining_cooldown() > 0 for h in health_list)
    assert any(h.last_status == 200 and h.success_count >= 2 for h in health_list)


def test_gemini_503_high_demand_retries_same_model_only(monkeypatch):
    monkeypatch.setattr("app.engines.translator.time.sleep", lambda _s: None)
    store = CredentialKeyStore(service_name="DubByOP_Test_503")
    store._keyring_available = False
    pool = KeyPoolManager(store=store)

    attempts = []

    def fake_post(url: str, payload: dict, headers: dict):
        assert "gemini-3.8-flash" in url
        assert "gemini-2.0" not in url and "gemini-2.5" not in url
        attempts.append(url)
        if len(attempts) < 3:
            raise ProviderHTTPError(503, "This model is currently experiencing high demand.")
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(["សួស្តីកម្ពុជា"])}]}}]}

    engine = TranslationEngine(key_pool=pool, request_fn=fake_post)
    segs = [DubSegment(id="seg1", index=0, start=0.0, end=2.0, source_text="Hello Cambodia")]
    out = engine.translate_segments(
        segs,
        provider="gemini",
        target_lang="km",
        model="gemini-3.8-flash",
        explicit_keys=["AIzaSy_SINGLE_KEY_9999"],
    )
    assert out[0].translated_text == "សួស្តីកម្ពុជា"
    assert len(attempts) == 3


def test_translate_segments_runs_batches_in_parallel_and_preserves_order():
    import threading
    import time

    store = CredentialKeyStore(service_name="DubByOP_Test_Parallel")
    store._keyring_available = False
    pool = KeyPoolManager(store=store)

    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_post(url: str, payload: dict, headers: dict):
        nonlocal active, max_active
        prompt_text = payload["contents"][0]["parts"][0]["text"]
        input_json = prompt_text.split("Input JSON:\n", 1)[1]
        lines = json.loads(input_json)
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.25)
        finally:
            with lock:
                active -= 1
        translated = [f"បកប្រែ {ln}" for ln in lines]
        return {"candidates": [{"content": {"parts": [{"text": json.dumps(translated, ensure_ascii=False)}]}}]}

    engine = TranslationEngine(key_pool=pool, request_fn=fake_post)
    segs = [
        DubSegment(id=f"seg{i}", index=i, start=float(i), end=float(i + 1), source_text=f"Line {i}")
        for i in range(9)
    ]
    t0 = time.perf_counter()
    out = engine.translate_segments(
        segs,
        provider="gemini",
        target_lang="km",
        batch_size=3,
        explicit_keys=["AIzaSy_PARALLEL_KEY"],
    )
    elapsed = time.perf_counter() - t0
    assert max_active >= 2
    assert elapsed < 0.7  # 3 serial batches would take >= 0.75s
    assert [s.translated_text for s in out] == [f"បកប្រែ Line {i}" for i in range(9)]
    assert all(s.leak_warning == "" for s in out)


def test_translate_segments_cancel_raises_before_network():
    import pytest

    store = CredentialKeyStore(service_name="DubByOP_Test_Cancel")
    store._keyring_available = False
    pool = KeyPoolManager(store=store)
    calls = []

    def fake_post(url: str, payload: dict, headers: dict):
        calls.append(url)
        return {"candidates": []}

    engine = TranslationEngine(key_pool=pool, request_fn=fake_post)
    segs = [DubSegment(id="c1", index=0, source_text="Hello")]
    with pytest.raises(InterruptedError):
        engine.translate_segments(
            segs,
            provider="gemini",
            target_lang="km",
            explicit_keys=["AIzaSy_CANCEL_KEY"],
            cancel_cb=lambda: True,
        )
    assert calls == []


def test_prompts_include_speaker_gender_tags_and_never_guess():
    from app.engines.translator import build_web_gemini_prompt, segment_gender_hint

    segs = [
        DubSegment(id="g1", index=0, source_text="Hello everyone", gender="female", gender_source="model"),
        DubSegment(id="g2", index=1, source_text="Welcome back", gender="male", gender_source="model"),
        DubSegment(id="g3", index=2, source_text="Untagged default", gender="male", gender_source="default"),
    ]
    assert [segment_gender_hint(s) for s in segs] == ["female", "male", "unknown"]

    web_prompt = build_web_gemini_prompt(segs, target_lang="km")
    assert "[1] Hello everyone  [speaker: female]" in web_prompt
    assert "[2] Welcome back  [speaker: male]" in web_prompt
    assert "[3] Untagged default  [speaker: unknown]" in web_prompt
    assert "NEVER guess" in web_prompt
    assert "Do NOT include the [speaker: ...] tags" in web_prompt

    engine = TranslationEngine(key_pool=None)  # type: ignore[arg-type]
    api_prompt = engine._build_prompt(
        ["Hello", "Hi", "Yo"],
        "km",
        gender_hints=["female", "male", "unknown"],
    )
    assert "[1:female, 2:male, 3:unknown]" in api_prompt
    assert "never guess" in api_prompt
    assert "do NOT invent a gender" in api_prompt
    # Input JSON remains clean and parseable (no tags leaked into strings).
    import json as _json
    payload = api_prompt.split("Input JSON:\n", 1)[1]
    assert _json.loads(payload) == ["Hello", "Hi", "Yo"]


def test_translate_segments_passes_gender_hints_to_api_prompt():
    store = CredentialKeyStore(service_name="DubByOP_Test_GenderPrompt")
    store._keyring_available = False
    pool = KeyPoolManager(store=store)
    seen_prompts = []

    def fake_post(url: str, payload: dict, headers: dict):
        prompt = payload["contents"][0]["parts"][0]["text"]
        seen_prompts.append(prompt)
        lines = json.loads(prompt.split("Input JSON:\n", 1)[1])
        return {"candidates": [{"content": {"parts": [{"text": json.dumps([f"បកប្រែ {ln}" for ln in lines], ensure_ascii=False)}]}}]}

    engine = TranslationEngine(key_pool=pool, request_fn=fake_post)
    segs = [
        DubSegment(id="h1", index=0, source_text="She sings", gender="female", gender_source="model"),
        DubSegment(id="h2", index=1, source_text="He runs", gender="male", gender_source="pitch"),
        DubSegment(id="h3", index=2, source_text="Nobody detected", gender="male", gender_source="default"),
    ]
    out = engine.translate_segments(
        segs, provider="gemini", target_lang="km", explicit_keys=["AIzaSy_GENDER_PROMPT_KEY"]
    )
    assert len(seen_prompts) == 1
    assert "[1:female, 2:male, 3:unknown]" in seen_prompts[0]
    assert out[0].translated_text == "បកប្រែ She sings"
    assert out[2].translated_text == "បកប្រែ Nobody detected"


def test_web_gemini_apply_strips_echoed_speaker_tags():
    from app.engines.translator import apply_web_gemini_reply

    segs = [DubSegment(id="e1", index=0, source_text="Hello", gender="female", gender_source="model")]
    raw = '["សួស្តី  [speaker: female]"]'
    apply_web_gemini_reply(segs, raw, target_lang="km")
    assert segs[0].translated_text == "សួស្តី"


def test_web_gemini_prompt_parse_and_apply():
    from app.engines.translator import (
        apply_web_gemini_reply,
        build_web_gemini_prompt,
        parse_web_gemini_reply,
    )

    segs = [
        DubSegment(id="w1", index=0, start=0.0, end=1.5, source_text="Hello everyone"),
        DubSegment(id="w2", index=1, start=1.6, end=3.2, source_text="Welcome back"),
    ]
    prompt = build_web_gemini_prompt(segs, target_lang="km")
    assert "[1] Hello everyone" in prompt and "[2] Welcome back" in prompt
    assert "Khmer" in prompt

    # Supports fenced JSON with chat prose around it
    reply_json = 'Here is the translation:\n```json\n["សួស្តីអ្នកទាំងអស់គ្នា", "សូមស្វាគមន៍ការត្រឡប់មកវិញ"]\n```'
    assert parse_web_gemini_reply(reply_json, 2) == ["សួស្តីអ្នកទាំងអស់គ្នា", "សូមស្វាគមន៍ការត្រឡប់មកវិញ"]

    # Supports numbered lines
    reply_num = "[1] សួស្តីអ្នកទាំងអស់គ្នា\n[2] សួស្តី สวัสดี"
    updated, warns = apply_web_gemini_reply(segs, reply_num, target_lang="km")
    assert updated[0].translated_text == "សួស្តីអ្នកទាំងអស់គ្នា"
    assert updated[0].leak_warning == ""
    assert warns == 1 and "Mixed-script leak" in updated[1].leak_warning
