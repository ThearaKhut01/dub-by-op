# Dub by OP & Local Multi-Account Web HTTP/2 API Server

**Dub by OP** is a Windows x64, ONNX-first **AI Video Dubbing Studio** (PySide6 / Qt6) paired with an embedded and standalone **Local Multi-Account Web HTTP/2 API Server** (`local_api_server`, FastAPI + Uvicorn + HTTPX HTTP/2).

---

![Tool Screenshot](image/tool.png)

---


## Features

### 1. Dub by OP — AI Video Dubbing Studio (`app/`)
- **Vocal / BGM Separation:** ONNX-based vocal isolation (`Kim_Vocal_2` / `UVR`) with automatic CPU fallback and memory registry unloading.
- **Speech-to-Text & Gender Detection:** SenseVoice / Faster-Whisper transcription with VAD filtering, majority-language re-decode, and voice gender classification.
- **Multi-Provider Translation Engine:**
  - **Local Web Gemini (15-Slot HTTP/2)** — built-in embedded local server (`http://127.0.0.1:8000`) with zero API keys required.
  - **Google Gemini API / OpenAI / Custom OpenAI-Compatible** — multi-key pool stored in Windows Credential Manager (`keyring`) with automatic failover.
  - **Web Gemini Chat Assist / Google Translate (Free) / Offline Qwen3 4B GGUF**.
  - Built-in **Khmer mixed-script leak verifier** (auto-retries if Thai or CJK characters leak into Khmer output).
- **Edge TTS Dubbing Engine (default, unchanged):** Direct WebSocket client + `edge-tts` fallback, `StrictVoiceLock` voice binding, Khmer prosody safety (`+0% / +0Hz / +0%`), silence splitting, FFmpeg `atempo` speed fitting, SHA-256 clip caching, and SQLite3 resume checkpoints.
- **Edge TTS (WARP) Dubbing Engine (new, selectable):** Separate `edge_warp` engine that sends Edge TTS through **Cloudflare One Client (WARP)** in **Local proxy** mode (`socks5://127.0.0.1:40000`). Adds sentence-aware 1200-char chunking, bounded concurrency (default 4, max 8), retries with jitter/`Retry-After`, serialized `warp-cli` reconnect recovery, `.tts_cache/<sha256>.mp3` chunk cache, voice listing through the proxy, and a direct-mode fallback. The original Edge TTS engine remains the default and untouched.
- **Single-Pass FFmpeg Exporter:** Burns calibrated ASS subtitles, mixes ducked BGM + loudnorm dubbed vocals, and supports NVENC / QSV / AMF / libx264.

### 2. Local API Server & Multi-Account Web HTTP/2 Client (`local_api_server/`)
1. **Local FastAPI + Uvicorn Server (`http://127.0.0.1:8000`):**
   - Exposes `POST /v1/translate`, `POST /v1/chat/completions` (JSON + SSE `stream=true`), and `GET /v1/status`.
   - Strict Pydantic v2 validation (`extra="forbid"`) with custom exception handlers returning **`HTTP 400`** immediately on any invalid or malformed input.
2. **Isolated Browser Login & Fernet Encrypted Atomic Storage:**
   - Launches a real **Chrome** or **Opera** window via Playwright (`headless=False`) using a fresh isolated temporary user profile directory.
   - Captures all session cookies after sign-in, closes the browser cleanly, and **immediately deletes** the temporary profile directory.
   - Encrypts cookies with `cryptography.fernet` and persists them atomically (`.tmp` + `fsync` → `.bak` backup → atomic `os.replace`) with automatic `.bak` fallback recovery.
3. **Multi-Account Slot Manager (15 Isolated Slots):**
   - Supports up to 15 completely isolated account slots (`gemini_acc_0` through `gemini_acc_14`), each with its own encrypted cookie file, `httpx.Cookies` jar, dynamic tokens, and `asyncio.Lock`.
   - Verifies the authenticated Gmail address after login and **immediately rejects & discards** the session if that Gmail (including canonical dot/alias/case variants) already exists in another active slot.
4. **Direct Web HTTP/2 Client (`httpx[http2]`):**
   - Performs direct HTTP/2 inference with persistent per-slot cookie jars (no headless browser automation for inference).
   - Fetches and maintains dynamic web session tokens (`at`, `bl`, `f.sid`, `modelHash`).
   - Sends `POST` requests with `application/x-www-form-urlencoded` payloads, automatically captures rotated `Set-Cookie` headers back into encrypted storage, and parses chunked streaming responses using a custom character-level **balanced-bracket JSON array parser** (`BalancedBracketParser`).
5. **SRT Chunking, FIFO Queueing & Concurrency Control:**
   - Automatically detects SRT subtitle payloads and splits them into **25–40 block chunks** per prompt while strictly preserving original index numbers and timestamps.
   - Routes requests through an async **FIFO Queue** (`asyncio.Queue`) paired with a **Round-Robin** idle-slot scheduler.
   - Enforces per-slot **`asyncio.Lock`** serialization followed by a mandatory **2-second cooldown** before returning each slot to the idle pool.
   - Supports **`request_id` idempotency** (via body `request_id` or `X-Request-Id` / `Idempotency-Key` headers), caching completed responses and deduplicating concurrent in-flight requests.
6. **Health Check, Keep-Alive & Self-Healing Error Recovery:**
   - Runs a periodic background **Health Check & Keep-Alive** task (`asyncio.create_task`) that inspects each slot's encrypted cookie storage and `httpx.Cookies` jar for expiration/validity and sends lightweight keep-alive pings on idle slots.
   - Automatic recovery during request execution:
     - **HTTP 401 / 403 or stale session error:** Refreshes `at`, `bl`, `f.sid` tokens and retries.
     - **HTTP 429 (Rate Limit):** Marks the current slot rate-limited and seamlessly fails over to the next idle slot in the Round-Robin pool.
     - **Non-JSON / malformed payload:** Switches to a fallback/alternate `modelHash` and retries.

---

## Project Structure

```text
dub-by-op/
├── app/
│   ├── main.py                      # PySide6 studio entry point + auto-start LocalServerBridge
│   ├── core/
│   │   ├── config.py                # Storage layout, AppSettings, hardware detection, memory registry
│   │   ├── key_store.py             # Windows Credential Manager key pool & failover tracker
│   │   ├── local_server_bridge.py   # Embedded Uvicorn controller linking local_api_server to Qt UI
│   │   ├── media_utils.py           # FFmpeg / FFprobe helpers
│   │   ├── model_manager.py         # On-demand ONNX / GGUF model downloader
│   │   ├── models.py                # ProjectState, DubSegment, StrictVoiceLock, VoiceCatalog
│   │   └── project_store.py         # SQLite3 persistence for projects and resumable TTS clips
│   ├── engines/
│   │   ├── edge_tts_engine.py       # Direct WebSocket Edge TTS + fallback + atempo fitting (unchanged default)
│   │   ├── edge_warp_tts_engine.py  # Edge TTS (WARP): SOCKS5 proxy, chunking, retries, reconnect, cache, CLI
│   │   ├── tts_registry.py          # TTS engine registry/factory: "edge" (default) + "edge_warp"
│   │   ├── exporter.py              # Single-pass FFmpeg subtitle burn-in & audio muxer
│   │   ├── gender.py                # Voice gender classifier + pitch fallback
│   │   ├── separator.py             # ONNX vocal/BGM separator
│   │   ├── stt_sensevoice.py        # SenseVoice ONNX STT
│   │   ├── stt_whisper.py           # Faster-Whisper STT
│   │   └── translator.py            # Multi-provider translator (incl. local_web_api)
│   └── ui/
│       ├── main_window.py           # Main Dub by OP desktop studio window
│       ├── providers_dialog.py      # API Keys, Web Accounts (15 Slots), Live Monitor dialog
│       ├── dubbing_table.py         # Segment editor table
│       ├── preview_widget.py        # Dual video preview & interactive subtitle layout editor
│       ├── model_manager_dialog.py  # Model download manager UI
│       └── window_chrome.py         # Windows dark titlebar & icon helpers
├── local_api_server/
│   ├── __main__.py                  # CLI: serve | login | status | remove
│   ├── config.py                    # Host/port, 15 slot IDs, cooldowns, fallback model hashes
│   ├── storage.py                   # Fernet encryption + atomic .tmp -> .bak -> rename writes
│   ├── browser_login.py             # Isolated Playwright Chrome/Opera login + temp profile deletion
│   ├── parser.py                    # BalancedBracketParser, StreamChunkParser, HTML token extractor
│   ├── srt.py                       # SRT parser, 25-40 block chunker, index/timestamp reassembler
│   ├── scheduler.py                 # AsyncFIFOScheduler (asyncio.Queue + 2s cooldown) & IdempotencyCache
│   ├── http_client.py               # Direct HTTP/2 client, Set-Cookie rotation, keep-alive, recovery
│   ├── slot_manager.py              # 15-slot manager, Gmail dedup, RR failover, periodic health check
│   ├── schemas.py                   # Strict Pydantic v2 schemas (HTTP 400 on invalid input)
│   └── server.py                    # FastAPI app & Uvicorn runner
├── scripts/
│   ├── build_installer.ps1          # PyInstaller --onedir + Inno Setup Windows builder
│   └── edge_warp_tts.py             # Launcher for the Edge TTS (WARP) CLI
├── tests/                           # Pytest test suite
└── requirements.txt                 # Python 3.12 dependencies
```

---

## Setup (Windows / Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note:** Isolated browser login launches your system's installed **Google Chrome** or **Opera** directly (`headless=False`), so no extra Playwright browser download is required if Chrome or Opera is installed.

---

## Usage

### Option A: Launch Dub by OP Desktop Studio (Recommended)
```powershell
.\.venv\Scripts\python.exe -m app.main
```
1. The embedded Local API Server starts automatically on `http://127.0.0.1:8000` (storing encrypted slots in `%LOCALAPPDATA%\Dub by OP\web_slots`).
2. Click **Providers → Web Accounts (15)**, select **Auto / Google Chrome / Opera**, click **Login** on any slot (`gemini_acc_0`..`gemini_acc_14`), and click **Set as Active Provider**.
3. Import a video and run **Auto Dub** or step-by-step (**1. Separate** → **2. Transcribe** → **3. Translate** → **4. Generate Edge TTS** → **5. Export MP4**).

### Selecting the TTS Engine (UI)

In the left workflow sidebar, choose **TTS**:

- **Edge TTS** — existing direct engine (default, unchanged).
- **Edge TTS (WARP)** — new engine that goes through Cloudflare One Client.

Step 4 and **Auto Dub** use the selected engine; the button relabels to **4. Generate Edge TTS (WARP)** and the Engine Readiness card shows whether the local WARP proxy port is reachable. The choice is saved as `active_tts_engine` (`"edge"` or `"edge_warp"`) in `%LOCALAPPDATA%\Dub by OP\settings.json`. Voices (male/female), rate/pitch/volume, and all other engine settings come from the same settings/`VoiceCatalog` flow as the existing engine.

Before selecting **Edge TTS (WARP)**:

1. Open **Cloudflare One Client** (the WARP app) → **Connected**.
2. Set **Mode = Local proxy** (SOCKS5 at `127.0.0.1:40000`).
3. Keep the app running while synthesizing. If the port is closed, the engine returns a clear error telling you to open Cloudflare One Client → Connected → Mode = Local proxy.

### Edge TTS (WARP) — Standalone CLI & Configuration

Works from the project root with the existing Python environment:

```powershell
# 1. Self-test: TCP-check proxy, GET https://www.cloudflare.com/cdn-cgi/trace, verify warp=on
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine --check

# 2. Khmer male / female voices (km-KH-PisethNeural = male, km-KH-SreymomNeural = female)
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine "សួស្តី នេះជាការសាកល្បងសំឡេងខ្មែរ។" -v km-KH-PisethNeural -o khmer_male.mp3
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine "សួស្តី នេះជាការសាកល្បងសំឡេងខ្មែរ។" -v km-KH-SreymomNeural -o khmer_female.mp3

# 3. Long UTF-8 text file, sentence-aware chunks, concurrency 4
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine --file book.txt -v km-KH-PisethNeural --concurrency 4 -o book.mp3

# 4. List voices through the proxy, optionally filtered (e.g. km-KH, Khmer, en-US)
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine --list-voices km-KH

# 5. Re-run with cache disabled, or use direct mode (no proxy / no WARP reconnect)
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine "Hello" -v en-US-AriaNeural -o hello_nocache.mp3 --no-cache
.\.venv\Scripts\python.exe -m app.engines.edge_warp_tts_engine "Hello" -v en-US-AriaNeural -o hello_direct.mp3 --no-proxy
```

`scripts\edge_warp_tts.py` is a launcher for the same CLI:

```powershell
.\.venv\Scripts\python.exe .\scripts\edge_warp_tts.py --check
```

Key CLI options: `--voice/-v`, `--rate`, `--pitch`, `--volume`, `--proxy` (default `WARP_PROXY` env or `socks5://127.0.0.1:40000`), `--no-proxy`, `--concurrency` (default 12, bounded 1–20), `--chunk-chars` (default 1200), `--retries` (default 5), `--cache-dir` (default `.tts_cache`), `--no-cache`, `--no-reconnect`, `--max-reconnects` (default 2), `--warp-cli`, `--file`, `--out`, `--list-voices [FILTER]`, `--check` / `--self-test`.

Config keys in `settings.json` (same file as the rest of the app):

| Key | Default | Purpose |
|---|---|---|
| `active_tts_engine` | `"edge"` | `"edge"` (existing) or `"edge_warp"` |
| `tts_warp_proxy` | `""` | Blank = `WARP_PROXY` env or `socks5://127.0.0.1:40000`; non-blank overrides env |
| `tts_warp_direct` | `false` | `true` = direct mode (no proxy, no reconnect) |
| `tts_warp_concurrency` | `12` | Parallel chunks, clamped 1–20 |
| `tts_warp_chunk_chars` | `1200` | Sentence-aware chunk size, 100–1200 |
| `tts_warp_cache_dir` | `""` | Blank = `.tts_cache` in the working directory |
| `tts_warp_use_cache` | `true` | Per-chunk disk cache |
| `tts_warp_reconnect` | `true` | Automatic `warp-cli disconnect` → wait 2s → `connect` → trace poll (max ~20s) on 403 / 1006 / no-audio blocks |
| `tts_warp_max_reconnects` | `2` | Reconnect cap per run (45s cooldown, serialized with a lock) |
| `tts_warp_warp_cli` | `""` | Blank = auto-detect `warp-cli` (PATH + default Cloudflare install path) |
| `tts_warp_rate` / `tts_warp_pitch` / `tts_warp_volume` | `"+0%"` / `"+0Hz"` / `"+0%"` | Prosody passed to Edge TTS (Khmer dubbing keeps the existing `+0/+0Hz/+0` safety) |
| `tts_warp_egresses` | `""` | Egress pool spec, e.g. `warp-1=socks5://127.0.0.1:40000, chrome-bridge`. Blank = WARP/direct, plus a live `chrome-bridge` automatically |
| `tts_warp_per_egress_concurrency` | `8` | Parallel requests per egress, clamped 1–12 |
| `tts_warp_bridge_batch` | `false` | Opt-in WordBoundary batch mode for bridge (per-line parallel requests are faster for short Khmer lines) |

Cache and retry behavior:

- Chunk cache path: `.tts_cache/<sha256(voice|rate|pitch|volume|text)>.mp3` (configurable via `--cache-dir` / `tts_warp_cache_dir`). Writes are atomic (temp file + replace). Reruns reuse cached chunks without creating a proxy connector or making network requests.
- Retry/backoff: 1006 close-before-audio drops use up to 12 fast retries at 60ms; transport/proxy failures use a fast 0.25s base delay; other errors use exponential backoff capped at 30s with jitter 0.7–1.3; 429 honors `Retry-After`. Retries 403, 429, `ConnectionClosedBeforeAudio` / 1006, `NoAudioReceived`, timeouts, and network errors.
- Reconnect recovery: after retries are exhausted on a block-like error in proxy mode, reconnects WARP through `warp-cli` (serialized, ~45s cooldown, max 2 per run), confirms `warp=on` via the trace URL, retries the chunk once, and leaves WARP connected. If `warp-cli` is missing, the error tells you to reconnect Cloudflare One Client manually.
- Concurrency: one shared `aiohttp_socks.ProxyConnector.from_url(proxy, rdns=True, limit=concurrency*2+4)` per run is passed as `connector=` to `edge_tts.Communicate(..., connect_timeout=15, receive_timeout=90, max_retries=0)`. `proxy=` is never passed together with `connector=`. Direct mode passes neither.
- Windows console output uses UTF-8; `--file` reads UTF-8 (BOM-safe) text.

> **Note:** Edge TTS uses Microsoft's unofficial consumer Edge "Read Aloud" endpoint through Cloudflare egress: no SLA, ToS risk, endpoint/token can change. Default concurrency is 12 (max 20); do not run the 100-request Khmer stress test unless you intend to.

### Option B: Run Standalone Local API Server CLI
```powershell
# Log into an isolated account slot (gemini_acc_0 .. gemini_acc_14)
.\.venv\Scripts\python.exe -m local_api_server login --slot gemini_acc_0 --browser chrome

# Inspect all 15 slots
.\.venv\Scripts\python.exe -m local_api_server status

# Remove a slot's encrypted session
.\.venv\Scripts\python.exe -m local_api_server remove --slot gemini_acc_0

# Start the FastAPI + Uvicorn server on http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m local_api_server serve
```

---

## API Reference (`http://127.0.0.1:8000`)

All invalid or malformed payloads immediately return **`HTTP 400`**.

### `GET /v1/status`
Returns server uptime, active/healthy slot counts (out of 15), FIFO queue telemetry, idempotency cache metrics, background health-check status, and per-slot cookie/rotation state.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/status
```

### `POST /v1/translate`
Supports plain text, JSON string arrays, and **SRT subtitles** (auto-chunked into 25–40 blocks preserving indices and timestamps), plus `request_id` idempotency.

```json
{
  "text": "1\n00:00:01,000 --> 00:00:03,000\nHello everyone!\n\n2\n00:00:03,500 --> 00:00:05,500\nWelcome back.",
  "source_lang": "auto",
  "target_lang": "km",
  "format": "srt",
  "srt_chunk_size": 30,
  "model": "gemini-2.5-flash",
  "request_id": "job-001"
}
```

### `POST /v1/chat/completions`
OpenAI-compatible chat endpoint supporting both JSON (`stream: false`) and Server-Sent Events (`stream: true`), plus `request_id` idempotency.

```json
{
  "model": "gemini-2.5-flash",
  "messages": [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Say hello in Khmer."}
  ],
  "stream": false,
  "request_id": "chat-001"
}
```

---

## Testing & Building

### Run Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Build Windows Installer (Optional)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_installer.ps1 -Version 1.0.0 -FullPyTorch
```
The build script installs/verifies the **Edge TTS (WARP)** dependencies (`edge-tts>=7.4.3`, `aiohttp-socks>=0.8.0`) and bundles `aiohttp_socks`, `python_socks`, `edge_tts`, `app.engines.edge_warp_tts_engine`, and `app.engines.tts_registry` into the frozen app. Cloudflare One Client / WARP is not bundled — install it separately and keep **Connected + Mode = Local proxy** (or use direct mode / existing Edge TTS).
