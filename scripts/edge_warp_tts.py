#!/usr/bin/env python3
"""Launcher for the Edge TTS (WARP) engine CLI.

Usage (from the project root):
  python scripts/edge_warp_tts.py --check
  python scripts/edge_warp_tts.py "Hello" -o hello.mp3
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.engines.edge_warp_tts_engine import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
