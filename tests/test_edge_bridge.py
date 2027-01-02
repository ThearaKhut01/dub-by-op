# tests/test_edge_bridge.py
"""Tests for the Chrome VPN bridge hub, extension protocol, batch WordBoundary cuts and egress pool."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from pathlib import Path

import aiohttp
import pytest

from app.core.models import DubSegment
from app.engines import edge_bridge
from app.engines import edge_warp_tts_engine as warp
from app.engines.edge_bridge import (
    ChromeBridgeError,
    ChromeBridgeServer,
    _parse_bridge_events,
    build_tts_requests,
)
from app.engines.edge_warp_tts_engine import (
    EdgeWarpConfig,
    EdgeWarpTTSEngine,
    WarpEgress,
    WarpEgressPool,
    _cut_mp3,
    _line_split_seconds,
    group_bridge_batches,
    parse_egress_specs,
    reachable_egress_count,
    resolve_egress_list,
)

EXT_DIR = Path(__file__).resolve().parents[1] / "app" / "engines" / "chrome_bridge_extension"


def _make_mp3_frames(count: int) -> bytes:
    """Synthetic MPEG2 Layer III 24kHz 48kbps frames: 144 bytes, 0.024s each."""
    header = bytes([0xFF, 0xF3, 0x64, 0x00])
    return (header + b"\x00" * 140) * count


def _genuine_audio_bytes(size: int = 4096) -> bytes:
    frames = _make_mp3_frames(max(1, size // 144))
    return frames


def test_build_tts_requests_enables_word_boundary():
    requests = build_tts_requests(
        "សួស្តី\nHello world", "km-KH-PisethNeural", word_boundary=True
    )
    assert len(requests) == 1
    req = requests[0]
    assert "Sec-MS-GEC=" in req["wsUrl"] and "ConnectionId=" in req["wsUrl"]
    assert '"wordBoundaryEnabled":"true"' in req["speechConfig"]
    assert req["boundary"] == "WordBoundary"
    assert "<speak" in req["ssml"] and "speech.config" in req["speechConfig"]
    req2 = build_tts_requests("hi", "en-US-AriaNeural", word_boundary=False)[0]
    assert '"wordBoundaryEnabled":"false"' in req2["speechConfig"]
    assert req2["boundary"] == "SentenceBoundary"


def test_parse_bridge_events_validates_and_drops_malformed():
    events = _parse_bridge_events(
        [
            {"offset": 100, "duration": 20, "text": "hi"},
            {"Offset": 50, "Duration": 10, "Text": "ok"},
            {"offset": -5, "duration": 1, "text": "bad"},
            {"offset": True, "duration": 1, "text": "bad"},
            {"offset": "x", "duration": 1, "text": "bad"},
            {"offset": 1, "duration": 2, "text": 123},
            ["5", "6"],
            (7, 8, "tuple"),
        ]
    )
    assert events == [(100, 20, "hi"), (50, 10, "ok"), (7, 8, "tuple")]
    with pytest.raises(ChromeBridgeError):
        _parse_bridge_events("not-a-list")


def _run_ws_hub(scenario):
    """Start a hub on an ephemeral port, run scenario(url, status_dict), then stop."""
    server = ChromeBridgeServer(host="127.0.0.1", port=0)
    assert server.start(timeout=5.0)
    url = edge_bridge.bridge_url(server.port)

    async def _main():
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(url + "/ws", max_msg_size=16 * 1024 * 1024) as ws:
                await scenario(session, server, ws)

    try:
        asyncio.run(_main())
    finally:
        server.stop(timeout=5.0)


def _send(ws, payload):
    return ws.send_str(json.dumps(payload))


def test_hub_hello_ping_geo_and_tts_res_roundtrip():
    audio = _genuine_audio_bytes(1024)
    captured = []

    async def scenario(session, server, ws):
        await _send(
            ws,
            {
                "type": "hello",
                "workerId": "chrome_test",
                "country": "kh",
                "ip": "203.0.113.7",
                "colo": "SIN",
                "warp": "off",
                "geoAt": 1_790_000_000_000,
                "geoError": "",
                "served": 2,
                "avgMs": 150,
            },
        )
        ack = await asyncio.wait_for(ws.receive_json(), 3.0)
        assert ack["type"] == "hello_ok" and ack["port"] == server.port
        await _send(ws, {"type": "ping"})
        assert (await asyncio.wait_for(ws.receive_json(), 3.0))["type"] == "pong"
        status = server.status()
        assert status["worker_count"] == 1
        worker = status["workers"][0]
        assert worker["country"] == "KH"
        assert worker["ip"] == "203.0.113.7"
        assert worker["warp"] == "off"  # valid Urban VPN egress, not an error
        assert worker["geo_updated_at"] == pytest.approx(1_790_000_000.0)
        assert worker["geo_error"] == ""
        assert edge_bridge.bridge_available() is False  # module singleton is separate

        async def _worker_loop():
            while True:
                msg = await ws.receive_json()
                if msg.get("type") == "tts_req":
                    captured.append(msg)
                    await _send(
                        ws,
                        {
                            "type": "tts_res",
                            "id": msg["id"],
                            "ok": True,
                            "audioBase64": base64.b64encode(audio).decode("ascii"),
                            "events": [{"offset": 500000, "duration": 900000, "text": "សួស្តី"}],
                            "elapsedMs": 120,
                        },
                    )
                elif msg.get("type") == "refresh_geo":
                    await _send(
                        ws,
                        {
                            "type": "hello",
                            "workerId": "chrome_test",
                            "country": "US",
                            "ip": "198.51.100.9",
                            "colo": "LAX",
                            "warp": "off",
                            "geoAt": 1_790_000_012_000,
                            "geoError": "",
                            "served": 3,
                            "avgMs": 110,
                        },
                    )
                else:
                    return

        loop_task = asyncio.create_task(_worker_loop())
        try:
            audio_out, events = await server.synthesize_async(
                "សួស្តី", "km-KH-PisethNeural", boundary="WordBoundary", timeout=5.0
            )
            assert audio_out == audio
            assert events == [(500000, 900000, "សួស្តី")]
            assert captured and captured[0]["boundary"] == "WordBoundary"
            assert "wordBoundaryEnabled" in captured[0]["speechConfig"]

            notified = server.request_refresh_geo()
            assert notified == 1
            await asyncio.wait_for(loop_task, 3.0)
            for _ in range(20):
                if server.status()["workers"][0]["country"] == "US":
                    break
                await asyncio.sleep(0.05)
            assert server.status()["workers"][0]["country"] == "US"
            assert server.status()["workers"][0]["geo_updated_at"] == pytest.approx(1_790_000_012.0)
        finally:
            if not loop_task.done():
                loop_task.cancel()

    _run_ws_hub(scenario)


def test_hub_worker_disconnect_fails_pending_and_oversized_rejected():
    async def scenario(session, server, ws):
        await _send(ws, {"type": "hello", "workerId": "chrome_drop", "country": "KH"})
        await asyncio.wait_for(ws.receive_json(), 3.0)

        async def _drop_worker():
            msg = await ws.receive_json()
            assert msg["type"] == "tts_req"
            await ws.close()

        dropper = asyncio.create_task(_drop_worker())
        with pytest.raises(ChromeBridgeError):
            await server.synthesize_async("hello", "en-US-AriaNeural", timeout=5.0)
        await dropper
        assert server.worker_count() == 0

    _run_ws_hub(scenario)

    # Oversized/malformed response fails closed.
    server = ChromeBridgeServer(host="127.0.0.1", port=0)
    assert server.start(timeout=5.0)

    async def _bad():
        async with aiohttp.ClientSession() as session:
            async with session.ws_connect(edge_bridge.bridge_url(server.port) + "/ws") as ws:
                await _send(ws, {"type": "hello", "workerId": "chrome_bad", "country": "KH"})
                await ws.receive_json()

                async def _worker():
                    msg = await ws.receive_json()
                    await _send(
                        ws,
                        {"type": "tts_res", "id": msg["id"], "ok": True, "audioBase64": "!!!notb64"},
                    )
                    msg = await ws.receive_json()
                    await _send(
                        ws,
                        {
                            "type": "tts_res",
                            "id": msg["id"],
                            "ok": True,
                            "audioBase64": base64.b64encode(b"x" * 5000).decode(),
                        },
                    )

                task = asyncio.create_task(_worker())
                with pytest.raises(ChromeBridgeError):
                    await server.synthesize_async("a", "en-US-AriaNeural", timeout=5.0)
                # The 5000 fake bytes are not a valid MP3 stream and must be rejected too.
                with pytest.raises(ChromeBridgeError):
                    await server.synthesize_async("b", "en-US-AriaNeural", timeout=5.0)
                await asyncio.wait_for(task, 3.0)

    try:
        asyncio.run(_bad())
    finally:
        server.stop(timeout=5.0)


def test_line_split_seconds_and_cut_mp3_frame_aligned():
    lines = ["សួស្តី", "Hello world"]
    # spoken chars: "សួស្តីHello world" (Khmer no spaces, "Hello world" squashed to "Helloworld")
    events = [
        (0, 8000000, "សួស្តី"),  # 0..0.8s
        (10000000, 4000000, "Hello"),  # 1.0..1.4s
        (14000000, 4000000, "world"),  # 1.4..1.8s
    ]
    cuts = _line_split_seconds(events, lines)
    assert cuts is not None and len(cuts) == 1
    assert cuts[0] == pytest.approx((0.8 + 1.0) / 2.0)

    frames = _make_mp3_frames(100)  # 2.4s
    pieces = _cut_mp3(frames, cuts)
    assert pieces is not None and len(pieces) == 2
    assert pieces[0] + pieces[1] == frames
    assert all(len(p) % 144 == 0 for p in pieces)
    assert abs(len(pieces[0]) // 144 * 0.024 - cuts[0]) <= 0.024

    # A word crossing a line boundary makes the split fail closed.
    assert _line_split_seconds([(0, 10000000, "HelloWorld")], lines) is None
    assert _cut_mp3(b"not mp3 data", [0.5]) is None


def test_group_bridge_batches_respects_voice_limits_and_bytes():
    segs = [
        DubSegment(id=f"s{i}", index=i, gender="male", translated_text=f"បន្ទាត់ {i}", language="km")
        for i in range(12)
    ]
    locks = {
        s.id: type("L", (), {"voice_id": "km-KH-PisethNeural", "gender": "male"})()
        for s in segs
    }
    batches = group_bridge_batches(segs, locks)
    assert all(len(b) <= 8 for b in batches)
    assert sum(len(b) for b in batches) == 12
    assert len(batches) >= 2
    # Voice change forces a new batch.
    locks[segs[2].id].voice_id = "km-KH-SreymomNeural"
    batches2 = group_bridge_batches(segs, locks)
    assert any(b[0].id == "s2" for b in batches2)


class _FakeProxyConnector:
    def __init__(self, *a, **k):
        self.closed = False

    async def close(self):
        self.closed = True


def test_pool_rotation_failover_cooldown_and_reachable_count(monkeypatch):
    entries = parse_egress_specs(
        "warp-1=socks5://127.0.0.1:40000, chrome-bridge, warp-2=socks5://127.0.0.1:40001"
    )
    assert [e.label for e in entries] == ["warp-1", "chrome-bridge", "warp-2"]
    assert [e.kind for e in entries] == ["proxy", "bridge", "proxy"]
    # Legacy config resolves to the single proxy path.
    legacy = resolve_egress_list(EdgeWarpConfig(proxy="socks5://127.0.0.1:40000"))
    assert len(legacy) == 1 and legacy[0].kind == "proxy"

    pool = WarpEgressPool(entries, per_egress_concurrency=1)
    base = warp.time.monotonic()
    picks = []
    for _ in range(3):
        entry = pool.pick(now=base + 1.0)
        assert entry is not None
        picks.append(entry.label)
        pool.release(entry, ok=True, elapsed_ms=100)
    assert set(picks) == {"warp-1", "chrome-bridge", "warp-2"}

    # Bridge failure cools it down while others stay healthy; rotation continues.
    bridge_entry = next(e for e in entries if e.is_bridge)
    reserved = pool.pick(now=base + 2.0)
    assert reserved is not None
    pool.release(reserved, ok=True)
    bridge_entry = pool.pick(bridge_only=True, now=base + 3.0)
    assert bridge_entry is not None
    pool.release(bridge_entry, ok=False, exc=edge_bridge.ChromeBridgeUnavailableError("down"))
    assert pool.pick(bridge_only=True, now=base + 4.0) is None  # cooling (single bridge entry)
    assert pool.status()["summary"]["cooldown"] >= 1
    assert pool.soonest_cooldown_remaining() > 0
    # After cooldown expires it is selectable again.
    assert pool.pick(now=base + 100.0) is not None

    # Only reachable egresses count for gate sizing.
    def _reachable(entry, timeout=1.5):
        if entry.is_bridge:
            return False
        if entry.proxy and entry.proxy.endswith(":40000"):
            return True
        return False

    monkeypatch.setattr(warp, "egress_reachable", _reachable)
    assert reachable_egress_count(entries) == 1
    assert reachable_egress_count(entries[:1]) == 1
    assert reachable_egress_count(entries[1:]) == 0


def test_bridge_batch_synthesis_cuts_cache_and_rerun(monkeypatch, tmp_path):
    # Two MP3 lines: 0.6s first, 0.6s second => choose cut at 0.6s boundary.
    frames = _make_mp3_frames(50)  # 1.2s
    lines = ["សួស្តី", "Hello"]
    events = [
        (0, 4500000, "សួស្តី"),
        (6000000, 4500000, "Hello"),
    ]
    monkeypatch.setattr(edge_bridge, "bridge_available", lambda: True)

    calls = []

    async def _fake_batch(self, text, voice, rate, pitch, volume, state, progress_cb=None, cancel_cb=None):
        calls.append((text, voice, rate, pitch, volume))
        return frames, events

    monkeypatch.setattr(warp.EdgeWarpClient, "synthesize_batch_bridge_async", _fake_batch)
    engine = EdgeWarpTTSEngine(
        cache_dir=tmp_path / "cache",
        config=EdgeWarpConfig(
            egresses="chrome-bridge",
            use_cache=True,
            cache_dir=tmp_path / "chunks",
            bridge_batch=True,
        ),
    )
    segs = [
        DubSegment(id=f"b{i}", index=i, gender="male", translated_text=text, start=0.0, end=1.0, language="km")
        for i, text in enumerate(lines)
    ]

    fitted_calls = []

    def _fake_trim(raw_mp3, out_mp3, duration, flag):
        fitted_calls.append((Path(raw_mp3), Path(out_mp3)))
        data = Path(raw_mp3).read_bytes()
        Path(out_mp3).write_bytes(data)
        return 0.5

    monkeypatch.setattr(engine, "_trim_and_fit_to_mp3", _fake_trim)
    monkeypatch.setattr(engine, "_check_audible", lambda p: (True, 1.0))

    run_dir, rate = asyncio.run(
        engine.synthesize_segments_async(segs, tmp_path / "dub", resume_completed=False)
    )
    assert rate == 1.0
    assert len(calls) == 1  # both lines in one batch request
    assert "\n" in calls[0][0]
    assert all(s.tts_status == "ok" and Path(s.audio_path).exists() for s in segs)
    # Raw cache seeded for both lines.
    for seg in segs:
        raw_key = warp.compute_tts_cache_key(seg.voice_id, seg.translated_text, speed=1.0)
        assert (engine.cache_dir / f"{raw_key}.mp3").exists()
    assert len(fitted_calls) == 2
    assert len({(seg.audio_duration, seg.duration) for seg in segs}) == 1

    # Instant rerun: no bridge batch request, per-line raw cache hits (no network).
    async def _no_network(*a, **k):
        raise AssertionError("rerun must not hit network")

    monkeypatch.setattr(warp.EdgeWarpClient, "synthesize_batch_bridge_async", _no_network)
    monkeypatch.setattr(warp.EdgeWarpClient, "_stream_once_with_boundaries", _no_network)
    fitted_before = len(fitted_calls)
    segs2 = [
        DubSegment(id=f"r{i}", index=i, gender="male", translated_text=text, start=0.0, end=1.0, language="km")
        for i, text in enumerate(lines)
    ]
    run_dir2, rate2 = asyncio.run(
        engine.synthesize_segments_async(segs2, tmp_path / "dub2", resume_completed=False)
    )
    assert rate2 == 1.0
    assert len(calls) == 1
    assert all(s.tts_status == "ok" for s in segs2)


def test_bridge_batch_failure_falls_back_per_line_without_losing_finished(monkeypatch, tmp_path):
    monkeypatch.setattr(edge_bridge, "bridge_available", lambda: True)

    async def _fail_batch(*a, **k):
        raise edge_bridge.ChromeBridgeUnavailableError("bridge worker disconnected")

    monkeypatch.setattr(warp.EdgeWarpClient, "synthesize_batch_bridge_async", _fail_batch)

    # Per-line single bridge synthesis: chunked client path returns valid MP3 via pool bridge.
    line_audio = _make_mp3_frames(10)

    async def _fake_stream(self, text, voice, rate, pitch, volume, connector, *, boundary=None, egress=None):
        assert egress is not None and egress.is_bridge
        return line_audio, []

    monkeypatch.setattr(warp.EdgeWarpClient, "_stream_once_with_boundaries", _fake_stream)
    monkeypatch.setattr(warp.EdgeWarpClient, "reachable_egress_count", lambda self, timeout=None: 1)
    monkeypatch.setattr(edge_bridge, "maybe_autostart", lambda: {})
    engine = EdgeWarpTTSEngine(
        cache_dir=tmp_path / "cache",
        config=EdgeWarpConfig(
            egresses="chrome-bridge",
            use_cache=False,
            cache_dir=tmp_path / "chunks",
            bridge_batch=True,
        ),
    )
    segs = [
        DubSegment(id=f"f{i}", index=i, gender="male", translated_text=f"line {i}", start=0.0, end=1.0, language="km")
        for i in range(3)
    ]

    def _fake_trim(raw_mp3, out_mp3, duration, flag):
        Path(out_mp3).write_bytes(Path(raw_mp3).read_bytes())
        return 0.3

    monkeypatch.setattr(engine, "_trim_and_fit_to_mp3", _fake_trim)
    monkeypatch.setattr(engine, "_check_audible", lambda p: (True, 1.0))

    run_dir, rate = asyncio.run(
        engine.synthesize_segments_async(segs, tmp_path / "dub", resume_completed=False)
    )
    assert rate == 1.0
    assert all(s.tts_status == "ok" and Path(s.audio_path).exists() for s in segs)


def test_extension_protocol_js_parses_metadata_and_frames():
    script = r"""
const proto = require(process.argv[1]);
const events = proto.parseMetadataPayload(JSON.stringify({
  Metadata: [
    { Type: "WordBoundary", Data: { Offset: 500000, Duration: 900000, text: { Text: "Hello" } } },
    { Type: "SentenceBoundary", Data: { Offset: 0, Duration: 1500000, text: { Text: "Hi." } } },
    { Type: "WordBoundary", Data: { Offset: -1, Duration: 5, text: { Text: "bad" } } }
  ]
}));
const tf = proto.parseTextFrame("X-RequestId:abc\r\nPath:audio.metadata\r\n\r\n{\"Metadata\":[]}");
const header = "Path:audio\r\nContent-Type:audio/mpeg\r\n";
const bytes = new Uint8Array(2 + header.length + 3);
bytes[0] = header.length >> 8; bytes[1] = header.length & 0xff;
for (let i = 0; i < header.length; i++) bytes[2 + i] = header.charCodeAt(i);
bytes[2 + header.length] = 0xff; bytes[3 + header.length] = 0xf3; bytes[4 + header.length] = 0x54;
const bf = proto.parseBinaryFrame(bytes);
console.log(JSON.stringify({
  events,
  textPath: tf.path,
  binPath: bf.path,
  payload: Array.from(bf.payload),
  badJson: proto.parseMetadataPayload("not json"),
}));
"""
    proc = subprocess.run(
        ["node", "-e", script, str(EXT_DIR / "protocol.js")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["events"] == [
        {"type": "WordBoundary", "offset": 500000, "duration": 900000, "text": "Hello"},
        {"type": "SentenceBoundary", "offset": 0, "duration": 1500000, "text": "Hi."},
    ]
    assert data["textPath"] == "audio.metadata"
    assert data["binPath"] == "audio"
    assert data["payload"] == [0xFF, 0xF3, 0x54]
    assert data["badJson"] == []


def test_extension_bundle_files_and_manifest_valid():
    for name in edge_bridge.EXTENSION_FILES:
        assert (EXT_DIR / name).is_file(), f"missing extension file {name}"
    manifest = json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert "offscreen" in manifest["permissions"]
    assert manifest["background"]["service_worker"] == "background.js"
    assert manifest["action"]["default_popup"] == "popup.html"
    popup_js = (EXT_DIR / "popup.js").read_text(encoding="utf-8")
    popup_html = (EXT_DIR / "popup.html").read_text(encoding="utf-8")
    offscreen_js = (EXT_DIR / "offscreen.js").read_text(encoding="utf-8")
    assert "eppiocemhmnlbhjplcgkofciiegomcon" in popup_js
    assert "chrome.tabs.create" in popup_js
    assert "Install Urban VPN" in popup_html
    # Popup wake button must actually request a geo refresh and offscreen must handle it.
    assert 'type: "refresh_geo"' in popup_js
    assert 'msg.type === "refresh_geo"' in offscreen_js
    assert "geoError" in offscreen_js


def test_ensure_extension_dir_injects_config(tmp_path, monkeypatch):
    monkeypatch.setenv("EDGE_BRIDGE_EXT_DIR", str(tmp_path / "ext"))
    target = edge_bridge.ensure_extension_dir(20201)
    assert target == tmp_path / "ext"
    cfg = json.loads((target / "bridge_config.json").read_text(encoding="utf-8"))
    assert cfg == {"url": "ws://127.0.0.1:20201", "port": 20201}
    for name in edge_bridge.EXTENSION_FILES:
        assert (target / name).is_file()


def test_hub_serves_loopback_relay_page_for_extension_iframe():
    server = ChromeBridgeServer(host="127.0.0.1", port=0)
    assert server.start(timeout=5.0)

    async def _fetch():
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{server.port}/bridge-iframe") as resp:
                return resp.status, resp.headers.get("Content-Security-Policy", ""), await resp.text()

    try:
        status, csp, html = asyncio.run(_fetch())
    finally:
        server.stop(timeout=5.0)
    assert status == 200
    assert "postMessage" in html and "/ws" in html
    assert "frame-ancestors chrome-extension:" in csp

