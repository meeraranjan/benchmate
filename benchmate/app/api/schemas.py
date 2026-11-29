"""Request and response bodies for the HTTP API (AGENTS.md §5.11).

Shapes only. Shared domain types (phases, events, message kinds) stay in app/contracts.py.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CommandSource = Literal["text", "voice", "button"]


class CommandIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    source: CommandSource = "text"

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text is blank")
        return value


class CommandOut(BaseModel):
    accepted: bool = True
    kind: str  # a MessageKind value
    verb: str | None = None
    reply: str | None = None  # the robot's first chat line for this message, if quick enough


class Accepted(BaseModel):
    accepted: bool = True


class EstopOut(BaseModel):
    stopped: bool = True


class TtsIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=400)
    voice: str | None = Field(None, max_length=40)  # a Kokoro voice id, e.g. "af_heart"
    speed: float | None = Field(None, ge=0.5, le=2.0)


class DebugHandIn(BaseModel):
    in_zone: bool


class ErrorOut(BaseModel):
    error: str  # short machine-readable code, e.g. "bridge_timeout"
    detail: str | list | None = None
