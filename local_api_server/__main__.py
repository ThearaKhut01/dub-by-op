# local_api_server/__main__.py
"""CLI entry point for starting the local API server and managing isolated browser slot logins."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from local_api_server.config import SERVER_HOST, SERVER_PORT, SLOT_IDS, ServerConfig
from local_api_server.server import run_server
from local_api_server.slot_manager import DuplicateAccountError, MultiAccountSlotManager


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m local_api_server",
        description="Local FastAPI Server & Multi-Account Web HTTP/2 Client (15 isolated slots).",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="Optional directory override for encrypted slot cookie storage.",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error"),
    )

    sub = parser.add_subparsers(dest="command", required=False)

    serve_cmd = sub.add_parser("serve", help="Run the FastAPI server via Uvicorn (default: 127.0.0.1:8000).")
    serve_cmd.add_argument("--host", default=SERVER_HOST)
    serve_cmd.add_argument("--port", type=int, default=SERVER_PORT)

    login_cmd = sub.add_parser("login", help="Launch isolated Chrome/Opera login for an account slot.")
    login_cmd.add_argument("--slot", required=True, choices=SLOT_IDS, help="Target slot (gemini_acc_0..gemini_acc_14).")
    login_cmd.add_argument(
        "--browser",
        default="auto",
        choices=("auto", "chrome", "opera"),
        help="Real browser to launch with an isolated temporary user profile.",
    )
    login_cmd.add_argument("--timeout", type=float, default=300.0, help="Login timeout in seconds.")

    sub.add_parser("status", help="Print status of all 15 account slots.")

    remove_cmd = sub.add_parser("remove", help="Remove and delete encrypted storage for an account slot.")
    remove_cmd.add_argument("--slot", required=True, choices=SLOT_IDS)

    return parser


def _make_config(storage_dir: Optional[Path], host: str = SERVER_HOST, port: int = SERVER_PORT, timeout: float = 300.0) -> ServerConfig:
    if storage_dir is not None:
        return ServerConfig(host=host, port=port, storage_dir=storage_dir.resolve(), login_timeout=timeout)
    return ServerConfig(host=host, port=port, login_timeout=timeout)


async def _run_login(cfg: ServerConfig, slot_id: str, browser: str) -> int:
    manager = MultiAccountSlotManager(config=cfg)
    try:
        state = await manager.login_slot(slot_id=slot_id, browser=browser)
        print(json.dumps(state.to_status_dict(), indent=2))
        return 0
    except DuplicateAccountError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        await manager.close_all()


async def _run_status(cfg: ServerConfig) -> int:
    manager = MultiAccountSlotManager(config=cfg)
    try:
        print(json.dumps(manager.get_status(), indent=2))
        return 0
    finally:
        await manager.close_all()


async def _run_remove(cfg: ServerConfig, slot_id: str) -> int:
    manager = MultiAccountSlotManager(config=cfg)
    try:
        removed = await manager.remove_slot(slot_id)
        print(json.dumps({"slot_id": slot_id, "removed": removed}))
        return 0
    finally:
        await manager.close_all()


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    command = args.command or "serve"
    if command == "serve":
        host = getattr(args, "host", SERVER_HOST)
        port = getattr(args, "port", SERVER_PORT)
        cfg = _make_config(args.storage_dir, host=host, port=port)
        run_server(host=host, port=port, config=cfg, log_level=args.log_level)
        return 0

    if command == "login":
        cfg = _make_config(args.storage_dir, timeout=args.timeout)
        return asyncio.run(_run_login(cfg, slot_id=args.slot, browser=args.browser))

    if command == "status":
        cfg = _make_config(args.storage_dir)
        return asyncio.run(_run_status(cfg))

    if command == "remove":
        cfg = _make_config(args.storage_dir)
        return asyncio.run(_run_remove(cfg, slot_id=args.slot))

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
