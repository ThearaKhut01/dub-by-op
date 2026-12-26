# local_api_server/server.py
"""Local FastAPI + Uvicorn API Server on http://127.0.0.1:8000 exposing
POST /v1/translate (with automatic 25-40 block SRT chunking), POST /v1/chat/completions,
and GET /v1/status with strict HTTP 400 validation, request_id idempotency, FIFO queueing,
and background Health Check / Keep-Alive lifecycle."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from local_api_server.config import SERVER_HOST, SERVER_PORT, ServerConfig
from local_api_server.http_client import (
    AuthExpiredError,
    MalformedResponseError,
    RateLimitError,
    WebClientError,
)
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
from local_api_server.srt import (
    SRTBlock,
    build_srt_chunk_prompt,
    chunk_srt_blocks,
    extract_translated_srt_chunk,
    format_srt,
    is_srt_content,
    parse_srt,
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
    raise MalformedResponseError(
        f"Batch translation response did not match expected length {expected_len}."
    )


def _validate_batch_json_output(raw_output: str, expected_len: int) -> Optional[str]:
    try:
        _extract_batch_translations(raw_output, expected_len)
        return None
    except MalformedResponseError as exc:
        return str(exc)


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


def _resolve_request_id(body_request_id: Optional[str], request: Request) -> Optional[str]:
    if body_request_id:
        return body_request_id.strip()
    for header_name in ("x-request-id", "idempotency-key"):
        header_val = (request.headers.get(header_name) or "").strip()
        if header_val:
            return header_val[:128]
    return None


def _map_execution_error(exc: Exception) -> HTTPException:
    if isinstance(exc, NoAvailableSlotError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, RateLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, AuthExpiredError):
        return HTTPException(status_code=401, detail=str(exc))
    if isinstance(exc, MalformedResponseError):
        return HTTPException(status_code=502, detail=str(exc))
    if isinstance(exc, WebClientError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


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
        manager.start_background_tasks()
        try:
            yield
        finally:
            if owns_manager:
                await manager.close_all()
            else:
                await manager.stop_background_tasks()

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
    async def translate_endpoint(payload: TranslateRequest, request: Request) -> TranslateResponse:
        req_id = _resolve_request_id(payload.request_id, request)
        cache_key = f"translate:{req_id}" if req_id else None

        is_srt = False
        if isinstance(payload.text, str):
            if payload.format == "srt":
                blocks = parse_srt(payload.text)
                if not blocks:
                    raise HTTPException(
                        status_code=400,
                        detail="format='srt' was specified, but no valid SRT subtitle blocks were found.",
                    )
                is_srt = True
            elif payload.format == "auto" and is_srt_content(payload.text):
                is_srt = True

        async def _execute_translate() -> TranslateResponse:
            if is_srt and isinstance(payload.text, str):
                blocks = parse_srt(payload.text)
                chunks = chunk_srt_blocks(blocks, chunk_size=payload.srt_chunk_size)

                async def _translate_chunk(chunk: List[SRTBlock]) -> Tuple[List[SRTBlock], str]:
                    chunk_prompt = build_srt_chunk_prompt(
                        chunk=chunk,
                        source_lang=payload.source_lang,
                        target_lang=payload.target_lang,
                        context=payload.context,
                    )

                    def _validate_srt(raw_out: str) -> Optional[str]:
                        _parsed, err = extract_translated_srt_chunk(raw_out, chunk)
                        return err

                    result = await manager.generate(
                        prompt=chunk_prompt,
                        model=payload.model,
                        slot_id=payload.slot_id,
                        validate_output=_validate_srt,
                    )
                    translated_blocks, err = extract_translated_srt_chunk(result.text, chunk)
                    if translated_blocks is None:
                        raise MalformedResponseError(err or "Malformed SRT chunk translation.")
                    return translated_blocks, result.slot_id

                # Enqueue all chunks in strict FIFO order; Round-Robin distributes across idle slots
                chunk_results = await asyncio.gather(*(_translate_chunk(ch) for ch in chunks))
                merged_blocks: List[SRTBlock] = []
                used_slots: List[str] = []
                for translated_blocks, sid in chunk_results:
                    merged_blocks.extend(translated_blocks)
                    if sid not in used_slots:
                        used_slots.append(sid)

                return TranslateResponse(
                    translated_text=format_srt(merged_blocks),
                    source_lang=payload.source_lang,
                    target_lang=payload.target_lang,
                    model=payload.model,
                    slot_id=",".join(used_slots),
                    format="srt",
                    chunks_processed=len(chunks),
                    request_id=req_id,
                    cached=False,
                )

            prompt = _build_translation_prompt(payload)
            validator = (
                (lambda out: _validate_batch_json_output(out, len(payload.text)))
                if isinstance(payload.text, list)
                else None
            )
            result = await manager.generate(
                prompt=prompt,
                model=payload.model,
                slot_id=payload.slot_id,
                validate_output=validator,
            )

            if isinstance(payload.text, list):
                translated: Any = _extract_batch_translations(result.text, len(payload.text))
            else:
                translated = result.text.strip()

            return TranslateResponse(
                translated_text=translated,
                source_lang=payload.source_lang,
                target_lang=payload.target_lang,
                model=payload.model,
                slot_id=result.slot_id,
                format="plain",
                chunks_processed=1,
                request_id=req_id,
                cached=False,
            )

        try:
            response_obj, was_cached = await manager.idempotency.get_or_execute(cache_key, _execute_translate)
        except HTTPException:
            raise
        except Exception as exc:
            raise _map_execution_error(exc) from exc

        if was_cached:
            return response_obj.model_copy(update={"cached": True})
        return response_obj

    # --- Endpoint 2: POST /v1/chat/completions ---
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions_endpoint(payload: ChatCompletionsRequest, request: Request) -> Any:
        prompt = _format_chat_prompt(payload.messages)
        req_id = _resolve_request_id(payload.request_id, request)
        cache_key = f"chat:{req_id}" if req_id else None

        if payload.stream:
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created_ts = int(time.time())
            try:
                used_slot, frame_stream = await manager.stream_generate(
                    prompt=prompt,
                    model=payload.model,
                    slot_id=payload.slot_id,
                )
            except Exception as exc:
                raise _map_execution_error(exc) from exc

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

        async def _execute_chat() -> ChatCompletionsResponse:
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created_ts = int(time.time())
            result = await manager.generate(
                prompt=prompt,
                model=payload.model,
                slot_id=payload.slot_id,
            )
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
                request_id=req_id,
                cached=False,
            )

        try:
            response_obj, was_cached = await manager.idempotency.get_or_execute(cache_key, _execute_chat)
        except Exception as exc:
            raise _map_execution_error(exc) from exc

        if was_cached:
            return response_obj.model_copy(update={"cached": True})
        return response_obj

    # --- Endpoint 3: GET /v1/status ---
    @app.get("/v1/status", response_model=StatusResponse)
    async def status_endpoint() -> StatusResponse:
        pool_status = manager.get_status()
        uptime = round(time.monotonic() - started_at, 3)
        overall = "ok" if pool_status["active_slots"] > 0 else "degraded"
        return StatusResponse(
            status=overall,
            server=f"http://{cfg.host}:{cfg.port}",
            uptime_seconds=uptime,
            max_slots=pool_status["max_slots"],
            active_slots=pool_status["active_slots"],
            healthy_slots=pool_status["healthy_slots"],
            health_check_running=pool_status["health_check_running"],
            health_check_cycles=pool_status["health_check_cycles"],
            queue=pool_status["queue"],
            idempotency=pool_status["idempotency"],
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
