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
- **Edge TTS Dubbing Engine:** Direct WebSocket client + `edge-tts` fallback, `StrictVoiceLock` voice binding, Khmer prosody safety (`+0% / +0Hz / +0%`), silence splitting, FFmpeg `atempo` speed fitting, SHA-256 clip caching, and SQLite3 resume checkpoints.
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
│   │   ├── edge_tts_engine.py       # Direct WebSocket Edge TTS + fallback + atempo fitting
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
│   └── build_installer.ps1          # PyInstaller --onedir + Inno Setup Windows builder
├── tests/                           # Pytest test suite (26 tests)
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
