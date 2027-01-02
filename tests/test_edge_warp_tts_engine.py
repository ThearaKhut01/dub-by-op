# tests/test_edge_warp_tts_engine.py
"""Unit tests for the Edge TTS (WARP) engine: chunking, retries, proxy connector, cache, reconnect, registry, CLI."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from pathlib import Path

import edge_tts
import pytest

from app.core.config import AppSettings
from app.core.models import DubSegment
from app.engines import edge_bridge
from app.engines import edge_warp_tts_engine as warp
from app.engines.edge_tts_engine import EdgeTTSEngine
from app.engines.edge_warp_tts_engine import (
    EdgeWarpClient,
    EdgeWarpConfig,
    EdgeWarpProxyError,
    EdgeWarpSynthesisError,
    EdgeWarpTTSEngine,
    WarpEgressPool,
    check_warp_async,
    compute_chunk_cache_key,
    filter_voices,
    is_block_like,
    is_retryable,
    list_voices_async,
    parse_egress_specs,
    proxy_port_open,
    require_proxy_port,
    resolve_proxy,
    retry_delay,
    split_chunks,
)
from app.engines.tts_registry import (
    create_tts_engine,
    get_tts_engine_spec,
    list_tts_engines,
    normalize_tts_engine_id,
)


class _FakeResponseError(Exception):
    def __init__(self, status: int, headers=None):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.headers = headers or {}


class _FakeConnector:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


def _fake_mp3(text: str) -> bytes:
    return b"ID3" + hashlib.sha256(text.encode("utf-8")).digest()[:12]


def _install_fake_communicate(monkeypatch, handler):
    class FakeCommunicate:
        def __init__(self, text, **kwargs):
            self.text = text
            self.kwargs = kwargs
            handler["init"](text, kwargs)

        async def stream(self):
            async for item in handler["stream"](self.text, self.kwargs):
                yield item

    monkeypatch.setattr(warp.edge_tts, "Communicate", FakeCommunicate)


def test_split_chunks_sentence_aware_skips_empty_and_hard_splits():
    text = "  \n\n  សួស្តី។ ខ្ញុំសុខសប្បាយ។ \n\n Hello world! How are you?  \n\n"
    chunks = split_chunks(text, 18)
    assert chunks
    assert all(chunk.strip() == chunk and chunk for chunk in chunks)
    assert all(len(chunk) <= 18 for chunk in chunks)
    assert "សួស្តី។" in " ".join(chunks)
    assert split_chunks("", 100) == []
    assert split_chunks(" \n\n \t ", 100) == []

    long_no_punct = "x" * 45
    parts = split_chunks(long_no_punct, 10)
    assert [len(p) for p in parts] == [10, 10, 10, 10, 5]
    assert "".join(parts) == long_no_punct


def test_chunk_cache_key_matches_documented_sha256():
    voice, rate, pitch, volume, text = "km-KH-PisethNeural", "+0%", "+0Hz", "+0%", "សួស្តី"
    expected = hashlib.sha256(f"{voice}|{rate}|{pitch}|{volume}|{text}".encode("utf-8")).hexdigest()
    assert compute_chunk_cache_key(voice, rate, pitch, volume, text) == expected
    assert compute_chunk_cache_key(voice, rate, pitch, volume, text + "!") != expected


def test_retry_delay_backoff_jitter_and_retry_after(monkeypatch):
    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 1.0)
    assert retry_delay(RuntimeError("x"), 1, 1.5) == pytest.approx(1.5)
    assert retry_delay(RuntimeError("x"), 2, 1.5) == pytest.approx(3.0)
    assert retry_delay(RuntimeError("x"), 3, 1.5) == pytest.approx(6.0)
    assert retry_delay(RuntimeError("x"), 99, 1.5) == pytest.approx(30.0)

    err_429 = _FakeResponseError(429, {"Retry-After": "7"})
    assert retry_delay(err_429, 1, 1.5) == pytest.approx(7.0)
    assert retry_delay(_FakeResponseError(500, {"Retry-After": "7"}), 1, 1.5) == pytest.approx(1.5)

    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 0.7)
    assert retry_delay(RuntimeError("x"), 1, 1.5) == pytest.approx(1.05)
    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 1.3)
    assert retry_delay(RuntimeError("x"), 99, 1.5) == pytest.approx(30.0)

    assert is_retryable(err_429)
    assert is_retryable(edge_tts.exceptions.NoAudioReceived("none"))
    assert is_retryable(asyncio.TimeoutError())
    assert not is_retryable(_FakeResponseError(400))
    assert is_block_like(edge_tts.exceptions.ConnectionClosedBeforeAudio("closed", close_code=1006))
    assert is_block_like(edge_tts.exceptions.NoAudioReceived("none"))
    assert not is_block_like(_FakeResponseError(429))


def test_proxy_preflight_error_is_clear(monkeypatch):
    def _refuse(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(socket, "create_connection", _refuse)
    assert proxy_port_open("socks5://127.0.0.1:40000", timeout=0.1) is False
    with pytest.raises(EdgeWarpProxyError) as info:
        require_proxy_port("socks5://127.0.0.1:40000", timeout=0.1)
    message = str(info.value)
    assert "Cloudflare One Client" in message
    assert "Connected" in message
    assert "Mode = Local proxy" in message
    assert "127.0.0.1:40000" in message


def test_proxy_resolution_env_config_and_explicit(monkeypatch):
    monkeypatch.delenv("WARP_PROXY", raising=False)
    assert resolve_proxy(None, None) == "socks5://127.0.0.1:40000"
    monkeypatch.setenv("WARP_PROXY", "socks5h://127.0.0.1:41000")
    assert resolve_proxy(None, None) == "socks5://127.0.0.1:41000"
    assert resolve_proxy("socks5://127.0.0.1:42000", None) == "socks5://127.0.0.1:42000"
    assert resolve_proxy(None, "socks5://127.0.0.1:43000") == "socks5://127.0.0.1:43000"
    assert resolve_proxy("", "socks5://127.0.0.1:43000") == "socks5://127.0.0.1:43000"


def test_communicate_uses_one_shared_connector_and_never_proxy(monkeypatch, tmp_path):
    seen = []
    connector = _FakeConnector()
    make_calls = []
    text = " ".join(f"Sentence number {i} is right here." for i in range(1, 9))

    def _make_connector(proxy, limit):
        make_calls.append((proxy, limit))
        return connector

    def _init(t, kwargs):
        seen.append((t, kwargs))

    async def _stream(t, kwargs):
        await asyncio.sleep(0.005)
        yield {"type": "audio", "data": _fake_mp3(t)}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    monkeypatch.setattr(warp, "make_connector", _make_connector)
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)

    config = EdgeWarpConfig(
        proxy="socks5://127.0.0.1:40000",
        concurrency=4,
        chunk_chars=100,
        cache_dir=tmp_path / "cache",
        use_cache=False,
        rate="+5%",
        pitch="+2Hz",
        volume="+0%",
    )
    client = EdgeWarpClient(config)
    result = asyncio.run(client.synthesize_bytes_async(text, voice="km-KH-PisethNeural"))

    assert result == b"".join(_fake_mp3(c) for c in split_chunks(text, 100))
    assert make_calls == [("socks5://127.0.0.1:40000", 4 * 2 + 4)]
    assert connector.closed is True
    assert len(seen) >= 2
    for _chunk_text, kwargs in seen:
        assert kwargs["connector"] is connector
        assert "proxy" not in kwargs
        assert kwargs["connect_timeout"] == 15
        assert kwargs["receive_timeout"] == 90
        assert kwargs["max_retries"] == 0
        assert kwargs["voice"] == "km-KH-PisethNeural"
        assert kwargs["rate"] == "+5%"
        assert kwargs["pitch"] == "+2Hz"
        assert kwargs["volume"] == "+0%"


def test_direct_mode_passes_neither_connector_nor_proxy(monkeypatch, tmp_path):
    seen = []

    def _init(_t, kwargs):
        seen.append(kwargs)

    async def _stream(_t, _kwargs):
        yield {"type": "audio", "data": b"ID3direct-audio"}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    monkeypatch.setattr(
        warp, "make_connector", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no connector in direct"))
    )
    client = EdgeWarpClient(
        EdgeWarpConfig(direct=True, cache_dir=tmp_path / "cache", use_cache=False, chunk_chars=100)
    )
    audio = asyncio.run(client.synthesize_bytes_async("Direct mode test."))
    assert audio == b"ID3direct-audio"
    assert seen and "connector" not in seen[0] and "proxy" not in seen[0]


def test_multi_chunk_order_and_bounded_concurrency(monkeypatch, tmp_path):
    active = 0
    max_active = 0
    init_count = 0
    text = " ".join(f"Sentence number {i} " + "x" * 34 + "." for i in range(6))
    chunks = split_chunks(text, 100)
    expected = {chunk: _fake_mp3(chunk) for chunk in chunks}

    def _init(_t, _kwargs):
        nonlocal init_count
        init_count += 1

    async def _stream(t, _kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.02)
            yield {"type": "audio", "data": expected[t]}
        finally:
            active -= 1

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    client = EdgeWarpClient(
        EdgeWarpConfig(direct=True, concurrency=2, chunk_chars=100, cache_dir=tmp_path / "cache", use_cache=False)
    )
    result = asyncio.run(client.synthesize_bytes_async(text))
    assert len(chunks) >= 3
    assert result == b"".join(expected[chunk] for chunk in chunks)
    assert init_count == len(chunks)
    assert 1 < max_active <= 2


def test_cache_hits_skip_network_and_write_atomic_files(monkeypatch, tmp_path):
    calls = 0

    def _init(_t, _kwargs):
        nonlocal calls
        calls += 1

    async def _stream(t, _kwargs):
        yield {"type": "audio", "data": _fake_mp3(t)}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    cache_dir = tmp_path / ".tts_cache"
    client = EdgeWarpClient(
        EdgeWarpConfig(
            direct=True,
            chunk_chars=100,
            cache_dir=cache_dir,
            use_cache=True,
            rate="+0%",
            pitch="+0Hz",
            volume="+0%",
        )
    )
    text = "First Khmer sentence. Second Khmer sentence is a little longer than the first."
    first = asyncio.run(client.synthesize_bytes_async(text, voice="km-KH-SreymomNeural"))
    assert calls >= 1
    key = compute_chunk_cache_key("km-KH-SreymomNeural", "+0%", "+0Hz", "+0%", split_chunks(text, 100)[0])
    assert (cache_dir / f"{key}.mp3").is_file()
    assert not list(cache_dir.glob("*.tmp"))
    calls_after_first = calls

    second = asyncio.run(client.synthesize_bytes_async(text, voice="km-KH-SreymomNeural"))
    assert second == first
    assert calls == calls_after_first  # all chunks served from cache; no Communicate created
    assert client.last_result is not None
    assert client.last_result.network == 0
    assert client.last_result.cached == len(split_chunks(text, 100))

    # A different prosody produces a different cache key and therefore network calls.
    third = asyncio.run(client.synthesize_bytes_async(text, voice="km-KH-SreymomNeural", rate="+1%"))
    assert third == first
    assert calls > calls_after_first


def test_retry_transient_then_success(monkeypatch, tmp_path):
    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 1.0)
    sleeps = []

    async def _sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(warp.asyncio, "sleep", _sleep)
    attempts = 0

    def _init(_t, _kwargs):
        nonlocal attempts
        attempts += 1

    async def _stream(t, _kwargs):
        if attempts < 3:
            raise edge_tts.exceptions.ConnectionClosedBeforeAudio("closed before audio", close_code=1006)
        yield {"type": "audio", "data": _fake_mp3(t)}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    client = EdgeWarpClient(
        EdgeWarpConfig(direct=True, cache_dir=tmp_path / "cache", use_cache=False, retries=5)
    )
    audio = asyncio.run(client.synthesize_bytes_async("Retry me."))
    assert audio == _fake_mp3("Retry me.")
    assert attempts == 3
    assert sleeps == [pytest.approx(0.06), pytest.approx(0.06)]
    assert client.last_result is not None
    assert client.last_result.retries == 2


def test_block_error_triggers_warp_reconnect_and_one_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 1.0)
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    monkeypatch.setattr(warp, "make_connector", lambda *a, **k: _FakeConnector())
    sleeps = []

    async def _sleep(delay):
        sleeps.append(delay)

    async def _real_sleep(delay):
        await asyncio.sleep(0)

    # Retry sleeps are recorded no-ops so the fast 1006 loop runs instantly.
    async def _patched_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(warp.asyncio, "sleep", _patched_sleep)
    attempts = 0

    def _init(_t, _kwargs):
        nonlocal attempts
        attempts += 1

    async def _stream(t, _kwargs):
        if attempts <= warp.DROP_RETRY_LIMIT:
            raise edge_tts.exceptions.ConnectionClosedBeforeAudio("blocked", close_code=1006)
        yield {"type": "audio", "data": _fake_mp3(t)}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    client = EdgeWarpClient(
        EdgeWarpConfig(
            direct=False,
            retries=5,
            reconnect=True,
            max_reconnects=2,
            cache_dir=tmp_path / "cache",
            use_cache=False,
        )
    )
    reconnects = []

    async def _fake_maybe_reconnect(state):
        state.reconnects += 1
        state.warp_verified_on = True
        reconnects.append(state.reconnects)
        return True, ""

    monkeypatch.setattr(client, "_maybe_reconnect_warp", _fake_maybe_reconnect)
    audio = asyncio.run(client.synthesize_bytes_async("Recover me."))
    assert audio == _fake_mp3("Recover me.")
    assert attempts == warp.DROP_RETRY_LIMIT + 1  # fast 1006 retries, then retry after reconnect
    assert reconnects == [1]
    assert sleeps == [pytest.approx(warp.DROP_RETRY_DELAY)] * (warp.DROP_RETRY_LIMIT - 1)
    assert client.last_result is not None
    assert client.last_result.reconnects == 1
    assert client.last_result.retries == warp.DROP_RETRY_LIMIT - 1


def test_missing_warp_cli_gives_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(warp.random, "uniform", lambda a, b: 1.0)

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr(warp.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    monkeypatch.setattr(warp, "make_connector", lambda *a, **k: _FakeConnector())
    monkeypatch.setattr(warp, "find_warp_cli", lambda preferred="": None)

    def _init(_t, _kwargs):
        return None

    async def _stream(_t, _kwargs):
        raise edge_tts.exceptions.ConnectionClosedBeforeAudio("blocked", close_code=1006)
        yield  # pragma: no cover

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    client = EdgeWarpClient(
        EdgeWarpConfig(
            direct=False,
            retries=5,
            reconnect=True,
            cache_dir=tmp_path / "cache",
            use_cache=False,
        )
    )
    with pytest.raises(EdgeWarpSynthesisError) as info:
        asyncio.run(client.synthesize_bytes_async("Will fail."))
    assert "warp-cli was not found" in str(info.value)


def test_voice_filter_finds_khmer_voices():
    voices = [
        {
            "ShortName": "en-US-AriaNeural",
            "Gender": "Female",
            "Locale": "en-US",
            "FriendlyName": "Microsoft Aria Online (Natural) - English (United States)",
        },
        {
            "ShortName": "km-KH-PisethNeural",
            "Gender": "Male",
            "Locale": "km-KH",
            "FriendlyName": "Microsoft Piseth Online (Natural) - Khmer (Cambodia)",
        },
        {
            "ShortName": "km-KH-SreymomNeural",
            "Gender": "Female",
            "Locale": "km-KH",
            "FriendlyName": "Microsoft Sreymom Online (Natural) - Khmer (Cambodia)",
        },
    ]
    names = [v["ShortName"] for v in filter_voices(voices, "km-KH")]
    assert names == ["km-KH-PisethNeural", "km-KH-SreymomNeural"]
    assert [v["ShortName"] for v in filter_voices(voices, "khmer")] == names
    assert [v["ShortName"] for v in filter_voices(voices, "")] == [
        "en-US-AriaNeural",
        "km-KH-PisethNeural",
        "km-KH-SreymomNeural",
    ]


def test_config_bounds_and_registry_factory(monkeypatch, tmp_path):
    monkeypatch.delenv("WARP_PROXY", raising=False)
    cfg = EdgeWarpConfig(concurrency=99, chunk_chars=9999, max_reconnects=-3, retries=0)
    assert cfg.concurrency == 20
    assert cfg.chunk_chars == 1200
    assert cfg.max_reconnects == 0
    assert cfg.retries == 1

    specs = list_tts_engines()
    assert [spec.id for spec in specs] == ["edge", "edge_warp"]
    assert specs[1].display_name == "Edge TTS (WARP)"
    assert get_tts_engine_spec("edge_warp").id == "edge_warp"
    assert get_tts_engine_spec("warp").id == "edge_warp"
    assert normalize_tts_engine_id("unknown-engine") == "edge"

    settings = AppSettings()
    assert settings.active_tts_engine == "edge"
    assert settings.tts_warp_concurrency == 12
    assert settings.tts_warp_per_egress_concurrency == 8
    assert settings.tts_warp_bridge_batch is False
    assert settings.tts_warp_proxy == ""
    assert settings.tts_warp_direct is False
    assert settings.tts_warp_use_cache is True

    edge_engine = create_tts_engine("edge", cache_dir=tmp_path / "edge_cache", settings=settings)
    assert type(edge_engine) is EdgeTTSEngine
    warp_engine = create_tts_engine("edge_warp", cache_dir=tmp_path / "warp_cache", settings=settings)
    assert isinstance(warp_engine, EdgeWarpTTSEngine)
    assert warp_engine.warp_config.proxy == "socks5://127.0.0.1:40000"
    assert warp_engine.warp_config.concurrency == 12
    assert warp_engine.warp_config.per_egress_concurrency == 8
    assert warp_engine.warp_config.cache_dir == Path(".tts_cache")


def test_auto_egress_adds_bridge_and_skips_dead_warp_proxy(monkeypatch):
    monkeypatch.setattr(edge_bridge, "bridge_available", lambda: True)
    monkeypatch.setattr(warp, "proxy_port_open", lambda *a, **k: False)
    client = EdgeWarpClient(EdgeWarpConfig(proxy="socks5://127.0.0.1:40000"))
    client.refresh_auto_egress()
    assert [entry.label for entry in client.entries] == ["chrome-bridge"]
    assert client.pool_mode is True

    monkeypatch.setattr(warp, "proxy_port_open", lambda *a, **k: True)
    client._auto_egress_base = None
    client.refresh_auto_egress()
    assert [entry.label for entry in client.entries] == ["chrome-bridge", "warp-1"]
    assert client.pool_mode is True

    monkeypatch.setattr(edge_bridge, "bridge_available", lambda: False)
    client.refresh_auto_egress()
    assert [entry.label for entry in client.entries] == ["warp-1"]
    assert client.pool_mode is False


def test_bridge_close_1006_is_fast_service_drop():
    exc = edge_bridge.ChromeBridgeError("Edge TTS closed before audio (close 1006)")
    assert warp.is_service_drop(exc) is True
    assert warp.retry_delay_for(exc, 1) == pytest.approx(warp.DROP_RETRY_DELAY)
    assert warp.retry_delay_for(edge_bridge.ChromeBridgeError("worker disconnected"), 1) < 0.5


def test_pool_single_bridge_failure_does_not_lock_out(monkeypatch):
    entries = parse_egress_specs("chrome-bridge")
    pool = WarpEgressPool(entries, per_egress_concurrency=1)
    first = pool.pick()
    assert first is not None
    pool.release(first, ok=False, exc=edge_bridge.ChromeBridgeError("Edge TTS closed before audio (close 1006)"))
    assert pool.pick() is not None


def test_settings_migration_upgrades_legacy_warp_concurrency(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "tts_warp_concurrency": 4,
                "tts_warp_per_egress_concurrency": 4,
                "tts_warp_bridge_batch": True,
                "tts_warp_proxy": "",
            }
        ),
        encoding="utf-8",
    )
    loaded = AppSettings.load(path)
    assert loaded.tts_warp_concurrency == 12
    assert loaded.tts_warp_per_egress_concurrency == 8
    assert loaded.tts_warp_bridge_batch is False


def test_warp_dubbing_engine_preflights_proxy_with_clear_message(monkeypatch, tmp_path):
    monkeypatch.delenv("WARP_PROXY", raising=False)
    engine = create_tts_engine(
        "edge_warp",
        cache_dir=tmp_path / "warp_cache",
        settings=AppSettings(tts_warp_proxy="socks5://127.0.0.1:40000"),
    )
    monkeypatch.setattr(warp, "proxy_port_open", lambda *a, **k: False)
    with pytest.raises(EdgeWarpProxyError) as info:
        asyncio.run(engine.synthesize_segments_async([], tmp_path / "dub"))
    message = str(info.value)
    assert "Cloudflare One Client" in message and "Local proxy" in message


def test_warp_dubbing_engine_parallel_segments_share_one_connector(monkeypatch, tmp_path):
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    connector = _FakeConnector()
    make_calls = []

    def _make_connector(proxy, limit):
        make_calls.append((proxy, limit))
        return connector

    monkeypatch.setattr(warp, "make_connector", _make_connector)
    engine = EdgeWarpTTSEngine(
        cache_dir=tmp_path / "cache",
        config=EdgeWarpConfig(
            proxy="socks5://127.0.0.1:40000",
            concurrency=3,
            use_cache=False,
            cache_dir=tmp_path / "chunks",
        ),
    )
    active = 0
    max_active = 0
    seen_connectors = []
    seen_states = []

    async def _fake_single_locked(seg, lock, out_path):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        seen_connectors.append(engine._warp_dubbing_client.shared_connector)
        seen_states.append(engine._warp_dubbing_client.run_state)
        try:
            await asyncio.sleep(0.03)
            out_path.write_bytes(b"ID3" + b"\x00" * 32)
            return out_path, 1.0
        finally:
            active -= 1

    monkeypatch.setattr(engine, "_synthesize_single_locked", _fake_single_locked)
    segs = [
        DubSegment(
            id=f"seg-{i}",
            index=i,
            gender="female" if i % 2 else "male",
            translated_text=f"Sentence {i}",
            language="km",
        )
        for i in range(6)
    ]
    progress = []
    run_dir, rate = asyncio.run(
        engine.synthesize_segments_async(
            segs,
            tmp_path / "dub",
            progress_cb=lambda p, m: progress.append((p, m)),
            resume_completed=False,
        )
    )
    assert rate == 1.0
    assert run_dir.is_dir()
    assert all(s.tts_status == "ok" and s.gender in ("male", "female") for s in segs)
    assert 1 < max_active <= 3
    assert make_calls == [("socks5://127.0.0.1:40000", 3 * 2 + 4)]
    assert connector.closed is True
    # All parallel segment calls shared the single run connector and run state.
    assert all(c is connector for c in seen_connectors)
    assert all(s is seen_states[0] for s in seen_states)
    assert len(progress) == 6
    assert progress[-1][0] == 100
    assert engine._warp_dubbing_client.shared_connector is None
    assert engine._warp_dubbing_client.run_state is None


def test_client_uses_external_shared_connector_without_closing_it(monkeypatch, tmp_path):
    connector = _FakeConnector()
    seen = []

    def _init(_t, kwargs):
        seen.append(kwargs)

    async def _stream(t, _kwargs):
        yield {"type": "audio", "data": _fake_mp3(t)}

    _install_fake_communicate(monkeypatch, {"init": _init, "stream": _stream})
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    monkeypatch.setattr(
        warp,
        "make_connector",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not create own connector")),
    )
    client = EdgeWarpClient(
        EdgeWarpConfig(
            direct=False,
            chunk_chars=100,
            use_cache=False,
            concurrency=1,
            cache_dir=tmp_path / "cache",
        )
    )
    text = " ".join(f"Shared connector sentence {i} is here." for i in range(1, 6))
    assert len(split_chunks(text, 100)) >= 2
    run_state = warp._RunState(total=1)
    audio = asyncio.run(
        client.synthesize_bytes_async(
            text, shared_connector=connector, run_state=run_state
        )
    )
    assert audio == b"".join(_fake_mp3(c) for c in split_chunks(text, 100))
    assert seen and all(kwargs["connector"] is connector for kwargs in seen)
    assert connector.closed is False
    assert client.last_result is not None and client.last_result.chunks == len(
        split_chunks(text, 100)
    )


def test_check_warp_async_reports_trace_fields(monkeypatch):
    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)

    async def _trace(proxy, timeout=15.0):
        return {"warp": "on", "loc": "KH", "colo": "SIN", "ip": "203.0.113.10"}

    monkeypatch.setattr(warp, "trace_through", _trace)
    result = asyncio.run(check_warp_async(proxy="socks5://127.0.0.1:40000"))
    assert result["ready"] is True
    assert result["warp"] == "on"
    assert result["loc"] == "KH"
    assert result["colo"] == "SIN"
    assert result["ip"] == "203.0.113.10"
    assert result["edge_tts_version"]

    async def _trace_off(proxy, timeout=15.0):
        return {"warp": "off", "loc": "KH", "colo": "SIN", "ip": "203.0.113.10"}

    monkeypatch.setattr(warp, "trace_through", _trace_off)
    result_off = asyncio.run(check_warp_async(proxy="socks5://127.0.0.1:40000"))
    assert result_off["ready"] is False


def test_list_voices_async_uses_filter_and_connector(monkeypatch):
    connector = _FakeConnector()
    calls = []

    def _make_connector(proxy, limit):
        calls.append((proxy, limit))
        return connector

    async def _fake_list_voices(*, connector=None):
        assert connector is not None
        return [
            {"ShortName": "km-KH-PisethNeural", "Gender": "Male", "Locale": "km-KH"},
            {"ShortName": "km-KH-SreymomNeural", "Gender": "Female", "Locale": "km-KH"},
            {"ShortName": "en-US-AriaNeural", "Gender": "Female", "Locale": "en-US"},
        ]

    monkeypatch.setattr(warp, "require_proxy_port", lambda *a, **k: None)
    monkeypatch.setattr(warp, "make_connector", _make_connector)
    monkeypatch.setattr(warp.edge_tts, "list_voices", _fake_list_voices)
    voices = asyncio.run(list_voices_async("km-KH", proxy="socks5://127.0.0.1:40000"))
    assert [v["ShortName"] for v in voices] == ["km-KH-PisethNeural", "km-KH-SreymomNeural"]
    assert calls == [("socks5://127.0.0.1:40000", 12 * 2 + 4)]
    assert connector.closed is True


def test_cli_check_direct_and_voice_list_filter(monkeypatch, capsys):
    rc = warp.main(["--check", "--no-proxy"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "edge-tts" in out
    assert "direct" in out

    async def _fake_list_voices_async(filter_text="", proxy=None, direct=False, proxy_timeout=1.5):
        base = [
            {"ShortName": "km-KH-PisethNeural", "Gender": "Male", "Locale": "km-KH"},
            {"ShortName": "km-KH-SreymomNeural", "Gender": "Female", "Locale": "km-KH"},
            {"ShortName": "en-US-AriaNeural", "Gender": "Female", "Locale": "en-US"},
        ]
        return filter_voices(base, filter_text)

    monkeypatch.setattr(warp, "list_voices_async", _fake_list_voices_async)
    rc = warp.main(["--list-voices", "km-KH", "--no-proxy"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "km-KH-PisethNeural" in out
    assert "km-KH-SreymomNeural" in out
    assert "en-US-AriaNeural" not in out
