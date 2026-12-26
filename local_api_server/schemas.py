# local_api_server/schemas.py
"""Strict Pydantic v2 request and response schemas for the Local API Server."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from local_api_server.config import MAX_SLOTS, SLOT_ID_SET


class TranslateRequest(BaseModel):
    """Payload schema for `POST /v1/translate`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: Union[str, List[str]] = Field(
        ...,
        description="Single text string or non-empty list of strings to translate.",
    )
    source_lang: str = Field(
        default="auto",
        min_length=1,
        max_length=64,
        description="Source language code/name or 'auto'.",
    )
    target_lang: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Target language code or name (e.g. 'en', 'km', 'Japanese').",
    )
    model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=128)
    slot_id: Optional[str] = Field(default=None, description="Optional explicit slot (gemini_acc_0..gemini_acc_14).")
    context: Optional[str] = Field(default=None, max_length=4000)

    @field_validator("text")
    @classmethod
    def _validate_text(cls, value: Union[str, List[str]]) -> Union[str, List[str]]:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("'text' must be a non-empty string.")
            return value
        if isinstance(value, list):
            if not value:
                raise ValueError("'text' list must contain at least one item.")
            cleaned: List[str] = []
            for idx, item in enumerate(value):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"'text[{idx}]' must be a non-empty string.")
                cleaned.append(item.strip())
            return cleaned
        raise ValueError("'text' must be a string or a list of strings.")

    @field_validator("slot_id")
    @classmethod
    def _validate_slot_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if value not in SLOT_ID_SET:
            raise ValueError(f"Invalid slot_id '{value}'. Must be gemini_acc_0 .. gemini_acc_{MAX_SLOTS - 1}.")
        return value


class TranslateResponse(BaseModel):
    """Response schema for `POST /v1/translate`."""

    translated_text: Union[str, List[str]]
    source_lang: str
    target_lang: str
    model: str
    slot_id: str


class ChatMessage(BaseModel):
    """Single message turn for `POST /v1/chat/completions`."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message 'content' must not be blank.")
        return value


class ChatCompletionsRequest(BaseModel):
    """OpenAI-compatible request schema for `POST /v1/chat/completions`."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default="gemini-2.5-flash", min_length=1, max_length=128)
    messages: List[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=1_000_000)
    stream: bool = False
    slot_id: Optional[str] = Field(default=None, description="Optional explicit slot (gemini_acc_0..gemini_acc_14).")

    @field_validator("slot_id")
    @classmethod
    def _validate_slot_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if value not in SLOT_ID_SET:
            raise ValueError(f"Invalid slot_id '{value}'. Must be gemini_acc_0 .. gemini_acc_{MAX_SLOTS - 1}.")
        return value


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: str = "stop"


class ChatUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionsResponse(BaseModel):
    """Response schema for non-streaming `POST /v1/chat/completions`."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: ChatUsage
    slot_id: str


class SlotStatusItem(BaseModel):
    slot_id: str
    email: Optional[str] = None
    active: bool
    healthy: bool
    available: bool
    cooldown_remaining_seconds: float
    request_count: int
    error_count: int
    cookie_count: int
    cookie_rotation_count: int
    tokens_ready: bool
    model_hash: Optional[str] = None
    last_error: Optional[str] = None


class StatusResponse(BaseModel):
    """Response schema for `GET /v1/status`."""

    status: Literal["ok", "degraded"]
    server: str
    uptime_seconds: float
    max_slots: int
    active_slots: int
    healthy_slots: int
    slots: List[SlotStatusItem]


class ErrorResponse(BaseModel):
    error: str
    detail: Any
