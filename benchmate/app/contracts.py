"""Shared contracts for BenchMate's app layer. Every module imports from here.

Copied verbatim from AGENTS.md section 5. Change it only with the whole team's agreement,
then update AGENTS.md in the same commit.
"""

from __future__ import annotations

import asyncio
import itertools
import re
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal


# ---- phases ---------------------------------------------------------------------------


class Phase(StrEnum):
    IDLE = "IDLE"  # no session yet, or after /reset
    NEGOTIATING = "NEGOTIATING"  # turn 0: inventory + split contract, waiting for "Agree & Start"
    SORTING = "SORTING"  # working the SORT_KIT frame
    ASSISTING = "ASSISTING"  # working an interrupt frame (deliver, hold board, ...)
    AWAITING_USER = "AWAITING_USER"  # a question is open; the arm is parked or holding still
    PAUSED = "PAUSED"  # the user said stop; motion held until "continue"
    ESTOPPED = "ESTOPPED"  # emergency stop; only /resume or /reset leaves it
    DONE = "DONE"  # everything sorted, stack empty


# ---- inventory (memory stream B) ------------------------------------------------------

ItemKind = Literal["motor", "wheel", "tool"]
KIND_TO_BIN: dict[str, str] = {"motor": "motors", "wheel": "wheels", "tool": "tools"}

# status is one of: "unsorted", "sorted:<bin>", "held_by_gripper", "handed_to_human",
# "taken_by_human", "missing"
STATIC_STATUSES = {"unsorted", "held_by_gripper", "handed_to_human", "taken_by_human", "missing"}


def is_valid_status(status: str) -> bool:
    return status in STATIC_STATUSES or (status.startswith("sorted:") and len(status) > 7)


@dataclass
class InventoryItem:
    id: str  # "<kind>_<NN>", e.g. "motor_01"; never reused within a session
    kind: str  # an ItemKind
    status: str = "unsorted"
    box_2d: list[int] | None = None  # last Gemini box on the scene image, 0-1000 [ymin, xmin, ymax, xmax]
    table_mm: list[int] | None = None  # last measured centre [x, y] in the robot frame
    updated_ts: float = field(default_factory=time.time)
    note: str = ""  # short human-readable reason for the last change

    def __post_init__(self) -> None:
        if not is_valid_status(self.status):
            raise ValueError(f"bad item status {self.status!r}")

    def to_dict(self) -> dict:
        return asdict(self)


# ---- task stack (memory stream A) -----------------------------------------------------

FrameKind = Literal["SORT_KIT", "DELIVER_PART", "HOLD_BOARD", "CLARIFY", "CUSTOM"]
FrameStatus = Literal["pending", "active", "paused", "waiting_user", "done", "failed", "cancelled"]
_frame_ids = itertools.count(1)


@dataclass
class TaskFrame:
    kind: str  # a FrameKind
    args: dict = field(default_factory=dict)  # e.g. {"kind": "motor"} or {"tilt_deg": 45}
    source_text: str = ""  # the user words that created it ("" for SORT_KIT)
    status: str = "pending"  # a FrameStatus
    cursor: dict = field(default_factory=dict)  # SORT_KIT: {"done": 3, "total": 5, "current": "wheel_02"}
    attempts: int = 0  # failed attempts on the current step (retry once, then ask)
    id: str = field(default_factory=lambda: f"f{next(_frame_ids)}")
    created_ts: float = field(default_factory=time.time)

    def label(self) -> str:
        """What the HUD shows, e.g. 'SORT_KIT (3/5)' or 'DELIVER_PART(motor)'."""
        if self.kind == "SORT_KIT" and self.cursor:
            return f"SORT_KIT ({self.cursor.get('done', 0)}/{self.cursor.get('total', 0)})"
        inner = ",".join(f"{v}" for v in self.args.values())
        return f"{self.kind}({inner})" if inner else self.kind

    def to_dict(self) -> dict:
        return {**asdict(self), "label": self.label()}


# ---- user messages --------------------------------------------------------------------


class MessageKind(StrEnum):
    STOP = "stop"  # code only, < 0.5 s
    CONTROL = "control"  # code only, < 0.5 s
    ANSWER = "answer"  # Gemini, with the open question and its choices
    REQUEST = "request"  # Gemini inbox


STOP_WORDS = ("stop", "wait", "hold on", "freeze", "pause", "halt")
CONTROL_WORDS = {
    "continue": ("continue", "go on", "go ahead", "resume", "carry on", "keep going"),
    "done": ("done", "finished", "all done", "that's it", "thats it", "release", "let go"),
    "cancel": ("never mind", "nevermind", "cancel that", "cancel", "forget it", "skip it"),
    "agree": ("agree", "agreed", "agreed start", "agree and start", "let's go", "lets go", "yes start"),
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z' ]+", " ", text.lower()).strip()


def classify_message(text: str, *, question_open: bool) -> tuple[MessageKind, str | None]:
    """Route a user message. Returns (kind, control_verb). control_verb is set for CONTROL.

    Short commands only: a stop/control word must be the whole message or start it
    ("stop!", "wait a sec", "done, thanks"). Longer sentences go to Gemini.
    """
    words = _norm(text)
    if not words:
        return MessageKind.REQUEST, None
    for phrase in STOP_WORDS:
        if words == phrase or (words.startswith(phrase + " ") and len(words.split()) <= 4):
            return MessageKind.STOP, None
    for verb, phrases in CONTROL_WORDS.items():
        for phrase in phrases:
            if words == phrase or (words.startswith(phrase + " ") and len(words.split()) <= 4):
                return MessageKind.CONTROL, verb
    if question_open:
        return MessageKind.ANSWER, None
    return MessageKind.REQUEST, None


# ---- events ---------------------------------------------------------------------------


class EventType(StrEnum):
    SNAPSHOT = "snapshot"  # payload: full get_state() dict (sent first on every /stream connection)
    PHASE = "phase"  # {"from": str, "to": str, "reason": str}
    CHAT = "chat"  # {"role": "user"|"robot", "text": str, "source": "text"|"voice"|"button"|None}
    QUESTION = "question"  # {"id": str, "text": str, "choices": [str]} ; {"id": ..., "resolved": true}
    TASK = "task"  # {"op": "push"|"pop"|"update"|"done"|"failed"|"cancelled", "frame": TaskFrame.to_dict()}
    SKILL = "skill"  # {"phase": "start"|"result", "tool": str, "args": dict, "result": dict|None, "ms": int|None}
    INVENTORY = "inventory"  # {"item": InventoryItem.to_dict(), "from": str|None, "reason": str}
    SAFETY = "safety"  # {"state": "trip"|"clear"|"estop"|"estop_cleared", "reason": str, "snapshot_jpeg": str|None, "error": str|None (optional; set -> HUD error popup)}
    CONTRACT = "contract"  # {"agreed": bool, "robot_scope": str, "human_scope": str, "hooks": [str]}
    METRIC = "metric"  # {"name": str, "value": float}
    LOG = "log"  # {"level": "info"|"warn"|"error", "text": str}  -- debug panel only
    FRAME = "frame"  # {"jpeg_b64": str}  -- /stream video only: sent as `event: frame`, never on the bus


EventSource = Literal["orchestrator", "planner", "safety", "world", "hud", "skills"]
_event_ids = itertools.count(1)


@dataclass(frozen=True)
class Event:
    type: EventType
    source: str  # an EventSource
    payload: dict[str, Any]
    id: int = field(default_factory=lambda: next(_event_ids))
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"id": self.id, "ts": self.ts, "type": str(self.type), "source": self.source, "payload": self.payload}


class EventBus:
    """In-process fan-out. publish() never blocks; slow subscribers drop their oldest events."""

    def __init__(self, history: int = 500, queue_size: int = 1000) -> None:
        self.history: deque[Event] = deque(maxlen=history)
        self._queues: set[asyncio.Queue[Event]] = set()
        self._queue_size = queue_size

    def publish(self, type: EventType, source: str, payload: dict[str, Any]) -> Event:
        event = Event(EventType(type), source, payload)
        self.history.append(event)
        for queue in list(self._queues):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(event)
        return event

    async def subscribe(self) -> AsyncIterator[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue(self._queue_size)
        self._queues.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._queues.discard(queue)

    def recent(self, n: int = 50, types: set[EventType] | None = None) -> list[Event]:
        events = [e for e in self.history if types is None or e.type in types]
        return events[-n:]


# ---- safety ---------------------------------------------------------------------------


@dataclass
class SafetyState:
    hand_in_zone: bool = False  # the gate is tripped by a hand right now
    estop: bool = False
    user_paused: bool = False  # the user said stop
    handover_allowed: bool = False  # orchestrator set: hands are allowed in the handoff zone
    trips: int = 0  # total hand trips this session

    @property
    def motion_allowed(self) -> bool:
        return not (self.hand_in_zone or self.estop or self.user_paused)

    def to_dict(self) -> dict:
        return {**asdict(self), "motion_allowed": self.motion_allowed}
