# local_api_server/server.py
"""Local FastAPI + Uvicorn API Server on http://127.0.0.1:8000 exposing
POST /v1/translate, POST /v1/chat/completions, and GET /v1/status with strict HTTP 400 validation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from local_api_server.config import SERVER_HOST, SERVER_PORT, ServerConfig
from local_api_server.http_client import AuthExpiredError, RateLimitError, WebClientError
from local_api_server.parser import BalancedBracketParser
from local_api_server.schemas import (
    ChatChoiceMessage,
    ChatCompletionChoice,
    ChatCompletionsRequest,
    ChatCompletionsResponse,
    ChatMessage,
    ChatUsage,
    StatusResponse,
    TranslateRequest,
    TranslateResponse,
)
from local_api_server.slot_manager import (
    InvalidSlotError,
    MultiAccountSlotManager,
    NoAvailableSlotError,
)

logger = logging.getLogger("local_api_server.server")


def _build_translation_prompt(req: TranslateRequest) -> str:
    source_desc = "the automatically detected source language" if req.source_lang.lower() == "auto" else req.source_lang
    context_block = f"\nContext: {req.context}\n" if req.context else ""

    if isinstance(req.text, list):
        serialized = json.dumps(req.text, ensure_ascii=False)
        return (
            f"Translate each item in the following JSON array from {source_desc} into {req.target_lang}. "
            f"Return ONLY a valid JSON array of translated strings with the exact same length ({len(req.text)}) "
            f"and order, without markdown fences or commentary.{context_block}\n"
            f"{serialized}"
        )

    return (
        f"Translate the following text from {source_desc} into {req.target_lang}. "
        f"Return ONLY the translated text without commentary or quotation marks.{context_block}\n"
        f"{req.text}"
    )


def _extract_batch_translations(raw_output: str, expected_len: int) -> List[str]:
    arrays = BalancedBracketParser.parse_arrays(raw_output)
    for arr in arrays:
        if len(arr) == expected_len and all(isinstance(item, str) for item in arr):
            return [item.strip() for item in arr]

    lines = [line.strip() for line in raw_output.splitlines() if line.strip()]
    if len(lines) == expected_len:
        return lines
    raise WebClientError(
        f"Batch translation response did not match expected length {expected_len}.",
        status_code=502,
    )


def _format_chat_prompt(messages: List[ChatMessage]) -> str:
    if len(messages) == 1 and messages[0].role == "user":
        return messages[0].content

    parts: List[str] = []
    for msg in messages:
        label = msg.role.upper()
        parts.append(f"[{label}]\n{msg.content}")
    return "\n\n".join(parts)


def _estimate_tokens(text: str) -> int:
    return max(1, len((text or "").split()))


def create_app(
    config: Optional[ServerConfig] = None,
    slot_manager: Optional[MultiAccountSlotManager] = None,
) -> FastAPI:
    """Create and configure the local FastAPI application."""
    cfg = config or ServerConfig()
    started_at = time.monotonic()
    owns_manager = slot_manager is None
    manager = slot_manager or MultiAccountSlotManager(config=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_manager:
                await manager.close_all()

    app = FastAPI(
        title="Local Multi-Account Web HTTP API Server",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.slot_manager = manager
    app.state.started_at = started_at

    # --- Strict HTTP 400 validation error handlers ---
    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors: List[Dict[str, Any]] = []
        for err in exc.errors():
            sanitized_errors.append(
                {
                    "loc": list(err.get("loc", ())),
                    "msg": str(err.get("msg", "Invalid input")),
                    "type": str(err.get("type", "value_error")),
                }
            )
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_request",
                "detail": sanitized_errors,
            },
        )

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation_error(
        _request: Request, exc: ValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_request",
                "detail": exc.errors(),
            },
        )

    @app.exception_handler(InvalidSlotError)
    async def _handle_invalid_slot_error(_request: Request, exc: InvalidSlotError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": "invalid_slot", "detail": str(exc)},
        )

    # --- Endpoint 1: POST /v1/translate ---
    @app.post("/v1/translate", response_model=TranslateResponse)
    async def translate_endpoint(payload: TranslateRequest) -> TranslateResponse:
        prompt = _build_translation_prompt(payload)
        try:
            result = await manager.generate(
                prompt=prompt,
                model=payload.model,
                slot_id=payload.slot_id,
            )
        except NoAvailableSlotError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except AuthExpiredError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except WebClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        if isinstance(payload.text, list):
            try:
                translated: Any = _extract_batch_translations(result.text, len(payload.text))
            except WebClientError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        else:
            translated = result.text.strip()

        return TranslateResponse(
            translated_text=translated,
            source_lang=payload.source_lang,
            target_lang=payload.target_lang,
            model=payload.model,
            slot_id=result.slot_id,
        )

    # --- Endpoint 2: POST /v1/chat/completions ---
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions_endpoint(payload: ChatCompletionsRequest) -> Any:
        prompt = _format_chat_prompt(payload.messages)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created_ts = int(time.time())

        if payload.stream:
            try:
                used_slot, frame_stream = await manager.stream_generate(
                    prompt=prompt,
                    model=payload.model,
                    slot_id=payload.slot_id,
                )
            except NoAvailableSlotError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except RateLimitError as exc:
                raise HTTPException(status_code=429, detail=str(exc)) from exc
            except AuthExpiredError as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
            except WebClientError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

            async def _sse_generator() -> AsyncIterator[str]:
                role_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": payload.model,
                    "slot_id": used_slot,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

                async for frame in frame_stream:
                    if frame.delta:
                        chunk_obj = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": payload.model,
                            "slot_id": used_slot,
                            "choices": [{"index": 0, "delta": {"content": frame.delta}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n"

                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": payload.model,
                    "slot_id": used_slot,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_generator(), media_type="text/event-stream")

        try:
            result = await manager.generate(
                prompt=prompt,
                model=payload.model,
                slot_id=payload.slot_id,
            )
        except NoAvailableSlotError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except AuthExpiredError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except WebClientError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        prompt_tokens = _estimate_tokens(prompt)
        completion_tokens = _estimate_tokens(result.text)

        return ChatCompletionsResponse(
            id=completion_id,
            created=created_ts,
            model=payload.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatChoiceMessage(content=result.text),
                    finish_reason="stop",
                )
            ],
            usage=ChatUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            slot_id=result.slot_id,
        )

    # --- Endpoint 3: GET /v1/status ---
    @app.get("/v1/status", response_model=StatusResponse)
    async def status_endpoint() -> StatusResponse:
        pool_status = manager.get_status()
        uptime = round(time.monotonic() - started_at, 3)
        overall = "ok" if pool_status["healthy_slots"] > 0 else "degraded"
        return StatusResponse(
            status=overall,
            server=f"http://{cfg.host}:{cfg.port}",
            uptime_seconds=uptime,
            max_slots=pool_status["max_slots"],
            active_slots=pool_status["active_slots"],
            healthy_slots=pool_status["healthy_slots"],
            slots=pool_status["slots"],
        )

    return app


def run_server(
    host: str = SERVER_HOST,
    port: int = SERVER_PORT,
    config: Optional[ServerConfig] = None,
    log_level: str = "info",
) -> None:
    """Start the local FastAPI server with Uvicorn on http://127.0.0.1:8000."""
    cfg = config or ServerConfig(host=host, port=port)
    app = create_app(config=cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=log_level)
