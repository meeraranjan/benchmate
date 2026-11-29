# AGENTS.md: BenchMate (Hebbian RUA Hackathon, Sun 29 Nov 2026)

This file is the single source of truth for every teammate and every coding agent. The
shared contracts (§5) live here. If code and this file disagree on a contract, this file
wins: fix the code, or change both in one commit after telling the whole team.

The project plan is `benchmate/Hebbian Hackathon Nov 29 2026.pdf`. Robot-skill details are in
`benchmate/README.md`. RUA docs are in `rua/docs/`.

---

## 0. Before you start a task (humans and agents)

1. Find your work stream in §7. **Only edit the files your stream owns** (§3).
2. Import shared types from `benchmate/app/contracts.py` (§5.4). Never redefine them locally.
3. Build against `MockBenchMate` first (no robot needed), then the simulator. Use the real arm
   only in your slot (§8).
4. From `benchmate/`, run `uv run pytest tests/test_*.py` before every push. It includes
   `tests/test_interfaces.py`, which checks your module against the exact calls Stream A makes (§5.15).
5. Move the arm **only** through `skills/api.py` (`BenchMate`). Never open serial ports and
   never call RUA motion directly from `app/`.

---

## 1. What we are building

**BenchMate** turns an SO-101 arm into an interruptible workbench partner, powered by Hebbian
RUA and Gemini 4 Carbon:

- It **agrees a work split** with the person (turn 0).
- It **sorts** mixed parts (motors, wheels, a screwdriver) into bins in the background.
- It **stops the moment a hand comes near the moving arm**, then updates its inventory when the
  hand leaves, because the person may have taken a part.
- It handles **interruptions**. For "pass me a yellow motor" it pauses sorting, puts a motor in
  the person's hand, and returns to the exact item it was sorting.
- P2: "hold my board at 45°" as a third hand.

It runs **two memory streams**:

- **Stream A, the episodic task and interrupt stack** (`task_stack.py`): what we are doing and
  what is paused underneath.
- **Stream B, the spatial inventory and safety state** (`world_state.py`, `safety.py`): where
  every part is and whether motion is allowed.

**Judging:** innovation (working around constraints), reliability (does it work), x factor,
and style (did the room gasp).

**Hard deadlines today**

| Time | What |
|---|---|
| 10:00 | Rules briefing. Ask if hardware setup or prepared code before 10:30 is allowed. |
| 10:30 | Hacking begins. |
| **17:00** | **Submission hard stop:** one-liner, one paragraph, a **public** YouTube video of up to 1 minute, and a GitHub link. The plan PDF puts video capture at 17:15–18:00. That is **after** the deadline; ignore it. |
| 18:00 | Live finals: 3-minute pitch and 2-minute Q&A. |

---

## 2. Ground rules for all code

- **Motion goes only through `BenchMate`.** All arm motion and camera access goes through the
  RUA station, via `skills/` (from `benchmate/CLAUDE.md`).
  - **Superseded:** the PDF says "all motion through `GeminiRobotTools`". We don't do that.
  - Gemini calls our **skill tools** (`skills/tools.py`), and those use RUA underneath. Never
    give Gemini raw RUA `action_sequence` tools.
- **One process, asyncio.** `app/main.py` starts everything in one event loop.
  - CPU work (MediaPipe, OpenCV, JPEG encoding) runs in `await asyncio.to_thread(...)`.
  - Never block the loop: the safety gate must react within 300 ms.
- **Only one skill call runs at a time.** The orchestrator holds `bench_lock`. The exceptions
  can be called any time from anywhere:
  - `bench.stop()`
  - `bench.hold_motion()` and `bench.release_motion()`
  - `bench.scene_frame()`
  - `bench.state()`: read-only. The safety gate polls it at 5 Hz for the tool position, while skills
    run (sim-tested: median 1 ms, never over its 200 ms timeout).
- **Never cancel a running skill's asyncio task.** To pause, hold the motion gate (§5.3). This
  keeps `bench.holding` correct.
- **Units:** mm and degrees in `app/`. `skills/` converts to metres and radians at the RUA
  boundary. Frame: +x forward from the arm base, +y left, +z up, table at z = 0.
- **Logging:** publish `EventType.LOG` on the bus. Pass `log=` into `BenchMate.connect` so skill
  logs reach the bus too.
- **Secrets:** keys go in `benchmate/.env` (git-ignored). Never commit `.env`.
- **Schema changes:** a new event type, item status or frame kind goes into
  `app/contracts.py` **and** this file in the same commit. Announce it in the team chat.

---

## 3. Repo map and ownership

Paths are relative to the workspace root. Code lives in `benchmate/`; run commands from there.

| Path | Status | Owner |
|---|---|---|
| `rua/` | RUA submodule, pinned to v0.1.8 | do not edit |
| `benchmate/skills/*` | **done and sim-tested**: pick, place, deliver, stop, state, tool schemas | W1 |
| `benchmate/skills/arm.py`, `skills/api.py` | add the motion gate (§5.3), `revision()`, `hold_board` (P2) | W1 |
| `benchmate/stubs/mock_robot.py` | done; W1 keeps it in step with `api.py` | W1 |
| `benchmate/scripts/`, `benchmate/sim/`, `benchmate/config/scene_map.json`, `wrist_camera.json` | calibration and sim | W1 |
| `benchmate/app/contracts.py`, `tests/test_contracts.py` | **in repo**, identical to §5.4, tested | changes need the whole team |
| `benchmate/app/main.py` | new: wires everything, CLI `--mode mock\|sim\|real`, `--planner fake\|gemini\|hybrid` | W3 |
| `benchmate/app/orchestrator.py` | new: phases, message routing, the main loop, `get_state()` | W3 |
| `benchmate/app/planner.py` | new: Gemini 4 Carbon turns, app tools, `detect_items()` | W3 |
| `benchmate/app/task_stack.py` | new: Stream A | W3 |
| `benchmate/app/standins.py` | stand-ins used only while W1/W2 pieces are missing (§5.15) | W3 |
| `benchmate/skills/board.py` | HOLD_BOARD: reach out, grab the board the person hands over, hold it at an angle, let go (§5.16) | W3 wrote it, with the user's OK; W1 owns `skills/` |
| `benchmate/app/console.py` | `--console`: a terminal stand-in for the HUD (prints events, takes typed commands) | W3 |
| `benchmate/app/world_state.py` | new: Stream B inventory and reconcile | W2 |
| `benchmate/app/safety.py` | moving-bubble hand gate (arm capsule vs hand circles), fixed `arm_zone` fallback, annotated frame | W2 |
| `benchmate/config/zones.json` | zone polygons in table mm; the gate uses only `arm_zone`, as its fallback (§5.9) | W2 |
| `benchmate/config/settings.yaml` | new: runtime settings (§5.14) | W3 creates, all may add keys |
| `benchmate/app/hud.py` | new: FastAPI server and `Bridge` | W4 |
| `benchmate/static/index.html` | new: dashboard (Tailwind CDN plus vanilla JS, no build step) | W4 |
| `benchmate/data/` | runtime output (`task_stack.json`, `world_state.json`, `runs.jsonl`, `safety/*.jpg`); git-ignored | written by app |
| `benchmate/tests/test_<module>.py` | fast tests per module, no sim | the module owner |
| `benchmate/pyproject.toml` | add dependencies (§6): **W3 only**, in the first commit | W3 |

Branches: `w1-robot`, `w2-perception`, `w3-orchestrator`, `w4-hud`. Merge to `main` at each
checkpoint (§8). Keep PRs small, and merge your own once tests pass.

---

## 4. Architecture

```
                         ┌───────────────────────── one Python process (app/main.py) ─────────────────────────┐
 Browser (static/        │                                                                                     │
 index.html) ──HTTP──►   │  hud.py (FastAPI) ──Bridge──► orchestrator.py ──► planner.py ──► Gemini 4 Carbon    │
   /command /resume      │     ▲  SSE /stream               │   ▲   │            (1 request per turn: state      │
   /estop /reset         │     │  MJPEG /video              │   │   │             summary + 1 scene JPEG)        │
   ◄─ /stream /video     │     │                            │   │   └──► task_stack.py   (Stream A)             │
                         │     │                            │   └──────  world_state.py  (Stream B, inventory)  │
                         │  EventBus (contracts.py) ◄───────┴──── all modules publish events                    │
                         │     ▲                            │ skill calls (one at a time, bench_lock)            │
                         │     │                            ▼                                                    │
                         │  safety.py ──hold_motion()/release_motion()──► skills/api.py BenchMate ──► RUA station │
                         │   (12 fps hand gate,                                         (lease, motion checks,    │
                         │    never calls Gemini)  ◄── scene_frame() ───────────────────  cameras over HTTP)      │
                         └─────────────────────────────────────────────────────────────────────────────────────┘
```

- **Cameras.** The RUA station owns both cameras. Any code can fetch the latest JPEG with
  `bench.scene_frame()`, which calls `station.camera_jpeg(...)` over HTTP. The safety loop and
  the planner share the overhead camera this way, so there is no USB-camera contention.
  - Real cameras: overhead `phone_overhead` (phone via LiveKit, `scripts/phone.sh`), wrist
    `wrist`.
  - Sim cameras: `sim_overhead` and `sim_wrist`.
  - **`phone_overhead` is rotated 90° clockwise on decode** (`skills/arm.py`
    `CAMERA_ROTATIONS` / `decode_frame`). Every pixel, `box_2d`, homography and HUD frame refers
    to the rotated, upright image. Get frames only through `bench.scene_frame()` (or
    `decode_frame`), never raw `camera_jpeg()`, or the coordinates won't line up. If the phone
    mount changes, change the rotation there and redo `map_scene.py markers` and `bins`.
- **Safety path** (never waits for Gemini): a hand comes near the moving arm (its bubble touches the
  arm's capsule, §5.9) → `safety.py` calls
  `bench.hold_motion("hand")` → the arm brakes and the next motion primitive blocks →
  a `SAFETY trip` event is published → the HUD turns amber. After `clear_seconds` with no hand:
  `release_motion()`, a `SAFETY clear` event, and `world.needs_reconcile = True`.
- **Request path:** `/command` text → `classify_message()` → STOP/CONTROL handled in code within
  0.5 s; ANSWER/REQUEST go to the planner inbox. The current skill finishes, then the next
  planner turn sees the message and may `push_task(...)`.
- **Stateless planner turns.** Each Gemini call is rebuilt from current state: the stack,
  inventory, recent results, inbox and one scene image. We don't keep a long chat history. The
  stack and inventory **are** the memory, which is why interruptions don't lose context.

---

## 5. Shared contracts

### 5.1 Units, frames, identifiers

- **Units:** mm and degrees in `app/`. Times are `time.time()` seconds; durations are integer ms.
- **Scene-image coordinates** for Gemini: `box_2d = [ymin, xmin, ymax, xmax]` and
  `point = [y, x]`, both on a **0–1000** scale of the scene image. Skills accept these directly.
- **Item ids:** `<kind>_<NN>` (`motor_01`, `wheel_02`, `tool_01`). WorldState assigns them, and
  an id is never reused within a session. Pass the id as `label=` to `pick`/`deliver`; it comes
  back as `holding`.
- **Kinds and bins:** `motor → motors`, `wheel → wheels`, `tool → tools` (`KIND_TO_BIN`). The
  real bins **must** be mapped with exactly these names (`scripts/map_scene.py bins`).

### 5.2 Robot interface (exists, `skills/api.py`; the mock is identical)

| Method | Returns | Notes |
|---|---|---|
| `await bench.pick(target, label=)` | `SkillResult` | empty gripper only |
| `await bench.place(bin)` | `SkillResult` | parks after placing |
| `await bench.deliver(target=None, hand=None, label=)` | `SkillResult` | the hand is found by skin colour in the scene frame; on doubt, **keeps holding** (`no_hand`) |
| `await bench.home()` | `SkillResult` | park above the table |
| `await bench.stop()` | `SkillResult` | brakes now; no lease needed; safe from anywhere |
| `await bench.state()` | `{"tool_mm", "gripper_opening", "holding", "bins"}` | |
| `await bench.scene_frame()` / `wrist_frame()` | BGR `np.ndarray` | |
| `skills.tools.DECLARATIONS`, `await call(bench, name, args)` | tool schemas, and a dispatcher returning `SkillResult.to_agent()` | for Gemini |

**Target** forms: `{"box_2d": [...]}`, `{"point": [y, x]}`, `{"pixel": [u, v]}` or `{"table_mm": [x, y]}`.

**SkillResult** fields: `success`, `code`, `detail`, `holding`, `part` (`position_mm`, `width_mm`,
`length_mm`, `in_bin`) and `extra`. The mock puts `extra["item"]` = mock id.

**Codes:** `ok`, `not_found`*, `grasp_failed`*, `no_hand`*, `unreachable`, `blocked`, `not_delivered`,
`not_holding`, `already_holding`, `unknown_bin`, `bad_target`, `error` (* = retry helps).

**Timing:** a pick takes about 15–30 s in sim. Plan the demo around 4–5 parts.

### 5.3 Motion gate (**W1 adds this; everyone relies on it**)

The new methods go on `BenchMate`, **and identically on `MockBenchMate`**:

```python
async def hold_motion(self, reason: str) -> SkillResult   # clear the gate, then await self.stop()
def release_motion(self) -> None                           # set the gate
@property
def motion_held(self) -> bool
async def revision(self) -> int                            # RUA arm revision (mock: a counter), for the HUD
```

How it works:

- `Arm.motion_gate: asyncio.Event`, set at start.
- **Every** motion-sending primitive in `skills/arm.py` (`move_to`, `move_delta`, `rotate_delta`,
  `move_along_tool`, `lift`, `unstick`, `gripper`/`open`/`close`, `home`, `rest`) first does
  `await self.motion_gate.wait()`.
- In the mock, `_work()` awaits the gate.

Behaviour:

- The primitive that was braked returns its non-ok `Outcome` as today.
- The skill then either blocks at its next primitive until release, or finishes with a normal
  failure code.
- Nothing raises, and the task is never cancelled.

**Known effect:** a stop during a pick's descend can look like "contact", so the pick may
continue and then report `grasp_failed`. The orchestrator handles this, because it marks results
that overlapped a hold as `interrupted` (§5.8).

### 5.4 `benchmate/app/contracts.py` (already in the repo; identical copy, tested)

```python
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
```

### 5.5 Inventory status transitions (Stream B)

Only `WorldState` mutates items. Every change publishes `EventType.INVENTORY`.

| From → To | Trigger | Called by |
|---|---|---|
| (new) → `unsorted` | turn-0 `detect_items()`, or a new detection during reconcile | W2 `world.init_from_detections` / `world.reconcile` |
| `unsorted` or `sorted:<bin>` → `held_by_gripper` | `pick`/`deliver` result with `holding == id` | W3 orchestrator → `world.apply_skill_result(tool, args, result)` |
| `held_by_gripper` → `sorted:<bin>` | `place` success (`part.in_bin`) | same |
| `held_by_gripper` → `handed_to_human` | `deliver` success | same |
| `held_by_gripper` → `unsorted` | the result says holding nothing after a pick/deliver failure | same |
| `unsorted` → `taken_by_human` | reconcile: the item is gone **and** a hand trip happened since the last check | W2 `world.reconcile` |
| `unsorted` → `missing` | reconcile: the item is gone with no hand trip | W2 `world.reconcile` |
| any → any | Gemini `update_item` correction (logged with reason) | W3 planner → `world.set_status` |

**Matching in reconcile:** match each detection to an existing item of the same `kind` by
nearest box centre, within 80 on the 0–1000 scale. Items in `sorted:*`, `handed_to_human` or
`held_by_gripper` are never marked missing.

### 5.6 Events (`EventBus`): who publishes, and where they show

| Type | Publisher | HUD panel |
|---|---|---|
| `snapshot` | hud, on each `/stream` connect | rebuild everything |
| `phase` | orchestrator | top-bar phase badge |
| `chat` | hud (user), orchestrator/planner (robot `say`) | chat and event stream |
| `question` | orchestrator | chat, with choice buttons |
| `task` | task_stack | Stream A stack column |
| `skill` | orchestrator | event stream: "agreed events" = skill start/result and task push/pop |
| `inventory` | world_state | Stream B table |
| `safety` | safety (trip/clear), orchestrator (estop) | top-bar gate badge, plus a hazard thumbnail from `snapshot_jpeg` |
| `contract` | orchestrator | the split contract card, with Agree & Start when `agreed` is false |
| `metric` | orchestrator | metrics strip |
| `log` | anyone | debug log panel only |

`snapshot_jpeg` is a path served by the HUD at `/data/safety/<file>.jpg`.
A `safety` event with `error` set, or a `log` event at level `error` from source `safety`, opens
the HUD's safety error popup; every safety event and safety-loop log line is listed in its safety log.

### 5.7 Message routing (`classify_message`)

| Kind | Examples | Handler | Action | Target time |
|---|---|---|---|---|
| STOP | "stop", "wait", "hold on", "freeze"; the **STOP** button | orchestrator, code only | `bench.hold_motion("user")`, `safety.user_paused = True`, phase → `PAUSED`. The top frame stays; the skill blocks at its next primitive. | < 0.5 s |
| CONTROL `continue` | "continue", "go on", **Resume** | code | if `PAUSED`: release motion, restore the previous phase. If `ESTOPPED`: same, plus `estop = False`. | < 0.5 s |
| CONTROL `done` | "done", "finished", **Resume** while a HOLD_BOARD is waiting | code | complete the waiting top frame; if none, say "Nothing to finish." | < 0.5 s |
| CONTROL `cancel` | "never mind", "cancel that" | code | mark the top **interrupt** frame `cancelled` and pop it (never the SORT_KIT frame); if the arm is holding the item, the next planner turn decides where it goes | < 0.5 s |
| CONTROL `agree` | "Agreed, start", **Agree & Start** | code | `contract.agreed = True`, push SORT_KIT, phase → `SORTING` | < 0.5 s |
| ANSWER | any non-control text while a question is open (even "?"); a choice button, or its number ("2") | planner | resolve the question, phase → previous, wake the loop | ack < 0.5 s, act in 1–3 s |
| REQUEST | "pass me a motor", "which one is the screwdriver?" | planner inbox | a robot ack `chat` immediately ("On it after this move."), then handled on the next turn | ack < 0.5 s |

`POST /resume` = CONTROL `done` if the top frame is `waiting_user`, otherwise CONTROL `continue`.

### 5.8 Orchestrator rules (phases and the stack)

- **Phases:** `IDLE` →(`/reset` or startup)→ `NEGOTIATING` →(agree)→ `SORTING` ⇄ `ASSISTING`
  (an interrupt frame is on top) → `DONE`. `AWAITING_USER` while a question is open. Any phase
  → `PAUSED` (user stop) or `ESTOPPED`.
- **Stack ops** (`TaskStack`, all publish `task` events and persist `data/task_stack.json`):
  - `push(frame)`: the current top becomes `paused`, the new frame `active`.
  - `pop(status)`: the top ends as `done`/`failed`/`cancelled`, and the next frame below is
    re-activated with its cursor intact.
  - `top()`, `frames()`, `update(frame)`.
- **An interrupt never cuts a skill mid-call.** Only STOP and safety do, via the gate. Requests
  wait for the current skill call to return.
- **If the arm holds a part when a DELIVER_PART is pushed:** if it's the requested kind, deliver
  it (`deliver(target=None)`). Otherwise place it in its bin first.
- **A step counts as done only when verified:**
  - pick → `holding == id`
  - place → `in_bin` matches the kind's bin
  - deliver → `ok`
- **Failure policy:** retry once if `retry_helps` (`frame.attempts`); otherwise, or on a second
  failure, `ask_user` with choices.
- **Interrupted results:** remember `safety.trips` and the pause count before each skill call. If
  either changed, add `"interrupted": true` to the `skill` event. Tell Gemini "interrupted by a
  safety stop: re-check the scene"; it doesn't count as an attempt.
- **Keeping the inventory up to date:** the orchestrator re-detects the parts (`detect_items` →
  `world.reconcile`), so parts hidden at turn 0 (e.g. under the arm) and parts added later are found:
  - after a hand trip clears (`world.needs_reconcile`), before anything else;
  - every `world.refresh_s` (20 s) while sorting, between moves, with the gripper empty, never during
    a delivery or a held board. W1's `bench.survey()` lifts the arm out of the camera's view first;
  - once more before saying "All sorted";
  - when a pick finds nothing where the part was (`not_found`);
  - every `world.refresh_idle_s` (60 s) once everything is sorted; new parts restart sorting.

  A part marked `missing` or `taken_by_human` that is seen again near its last spot goes back to
  `unsorted` **with its old id** (through `world.set_status`, before `reconcile`), instead of turning
  into a duplicate. New and found-again parts are announced ("I see new parts: motor_03"). Each
  re-check is one `detect_items` call (about $0.004 with Gemini); 0 turns either timer off.
- **SORT_KIT cursor:** `{"done", "total", "current"}`. `total` = parts sorted so far + parts
  still `unsorted` + the one in the gripper, recomputed after every result and reconcile. So parts
  taken by the human, handed over or marked missing drop out of it.

### 5.9 Safety gate rules (`safety.py`)

The gate uses **moving bubbles**, not fixed zones: it trips when a hand comes near the arm, wherever
the arm is, and ignores hands that are elsewhere on the bench (typing, wiring at the side). It
falls back to a fixed zone only when it doesn't know where the arm is.

- **Frames:** `bench.scene_frame()` at `safety.fps` (12); inference in `asyncio.to_thread`. Never the
  wrist camera, and never the raw `camera_jpeg()` (the phone image is rotated on decode, §4).
- **Detector:** MediaPipe Hand Landmarker, through W1's `skills.hand_tracker.HandTracker`, up to two
  hands. **Without `skills/hand_tracker.py` no hands are detected** (`app.main` warns at startup).
- **Geometry:** landmark pixels → table mm through `H = scene.homography(frame)` (pixels → metres,
  × 1000).
- **Robot bubble:** a capsule from the arm base (0, 0) to the tool's table position `tool_mm[:2]`,
  radius `robot_radius_mm` (70).
- **Hand bubble:** one circle per detected hand, centred on its landmarks, radius `hand_radius_mm`
  (100), or wider if the hand's landmarks spread wider. It's generous because the camera sees the
  hand from an angle, above the table.
- **Arm position:** the gate reads `bench.state()` in its own loop at `state_hz` (5), at most one call
  in flight, never cancelled. A read slower than `state_timeout_s` (0.2) counts as missed.
- **Fallback:** when the last good reading is older than `state_stale_s` (0.6), the gate uses the
  fixed `arm_zone` from `config/zones.json` instead (wrist and fingertips, zone grown by
  `zone_margin_mm`, 40), so it never stops protecting. The other polygons in `zones.json`
  (`handoff_zone`, `build_zone`, `input_mat`) are no longer used by the gate.
- **Trip:** a hand bubble overlaps the robot capsule (or, in fallback, a landmark is in `arm_zone`)
  for `trip_frames` (2) frames in a row. Then:
  - `await bench.hold_motion("hand")`
  - `state.hand_in_zone = True`, `trips += 1`
  - save a JPEG to `data/safety/`
  - publish `SAFETY trip`
- **Clear:** no tripping hand for `clear_seconds` (1.0) → `release_motion()` (only if
  `motion_allowed`, so a user pause or e-stop still holds) → `SAFETY clear` →
  `world.needs_reconcile = True`.
- **`handover_allowed`: while it's on, the gate checks no hands at all.** So the orchestrator keeps
  it as short as possible:
  - A delivery always **picks the part first** with the gate fully on. `handover_allowed` goes True
    when the hand-over of the part already held starts, and stays True across failed attempts (the
    person's hand is still out next to the arm) until the delivery task ends or any other skill starts. Any
    `deliver_to_hand` with a target is split in code into `pick_part` then the hand-over, and the
    model isn't given `deliver_to_hand` at all.
  - HOLD_BOARD: True only while the arm is still at the person: from when it has reached out (the
    person brings the board to its fingers), through holding the board, until it has let go. False
    while it reaches out and while it parks afterwards (§5.16).
- **Names:** `SafetyState.hand_in_zone` and `POST /debug/hand {"in_zone": ...}` keep their names
  from §5.4 and §5.11; they now mean "a hand is too near the arm".
- **Budget:** trip to `stop()` sent in under 300 ms.
- **Testing without hands:** `SafetyGate.inject(hand_in_zone: bool)` (mock and sim only), exposed as
  `POST /debug/hand` and the console's `/hand on|off`. It latches: real detection stays off until the
  opposite value is injected.
- **Frame source:** `bench` (default), `local:<index>` (laptop webcam) or `file:<path.mp4>`. Webcam
  demo with a fake sweeping arm: `uv run python -m app.safety --source local:0`.
- **Settings:** the `safety:` block of `settings.yaml` (§5.14). All keys have defaults.

### 5.10 `get_state()` snapshot (orchestrator → HUD; `GET /state` and SSE `snapshot`)

```json
{
  "phase": "SORTING",
  "rua_revision": 42,
  "latency_ms": 1840,
  "safety": {"hand_in_zone": false, "estop": false, "user_paused": false, "handover_allowed": false, "trips": 1, "motion_allowed": true},
  "contract": {"agreed": true, "robot_scope": "Sort motors, wheels and tools into bins", "human_scope": "Wiring on the green perfboard (right side)", "hooks": ["pass me <part>", "hold my board", "stop"]},
  "task_stack": [{"id": "f2", "kind": "DELIVER_PART", "label": "DELIVER_PART(motor)", "status": "active", "args": {"kind": "motor"}, "cursor": {}, "attempts": 0, "source_text": "pass me a yellow motor", "created_ts": 1795912420.1},
                 {"id": "f1", "kind": "SORT_KIT", "label": "SORT_KIT (3/5)", "status": "paused", "args": {}, "cursor": {"done": 3, "total": 5, "current": "wheel_02"}, "attempts": 0, "source_text": "", "created_ts": 1795912400.0}],
  "inventory": [{"id": "motor_01", "kind": "motor", "status": "sorted:motors", "box_2d": [400, 520, 470, 600], "table_mm": [261, 85], "updated_ts": 1795912410.2, "note": "placed"}],
  "holding": null,
  "question": null,
  "metrics": {"parts_sorted": 3, "tasks_done": 1, "safety_trips": 1, "reply_ms_last": 420, "reply_ms_avg": 510, "model_calls": 14, "est_cost_usd": 0.21},
  "logs": ["10:41:02 pick_part motor_01 → ok (18.2 s)"]
}
```

- `task_stack` is ordered **top first**.
- `question`: `{"id", "text", "choices": [...]}` or `null`.
- `latency_ms`: duration of the last Gemini call.
- `reply_ms`: from `/command` receipt to the first robot `chat` or `skill start` caused by it.

### 5.11 HTTP API (`hud.py`, `http://127.0.0.1:8000`)

| Method and path | Body | Response | Calls |
|---|---|---|---|
| `GET /` | | `static/index.html` | |
| `GET /state` | | the §5.10 JSON | `bridge.get_state_fn()` |
| `GET /stream` | | `text/event-stream`: first a `snapshot`, then every bus event as `data: <Event.to_dict() JSON>\n\n` | `bus.subscribe()` |
| `GET /video` (alias `/video_feed`) | | `multipart/x-mixed-replace` MJPEG at about 10 fps | `bridge.get_frame_fn()` → JPEG bytes |
| `POST /command` | `{"text": str, "source": "text"\|"voice"\|"button"}` | **202** `{"accepted": true, "kind": "<MessageKind>", "verb": str\|null, "reply": str\|null}`; `reply` is the first robot `chat` within 1.5 s of `on_command` returning (it is still published on the bus) | `bridge.on_command_fn(text, source)` |
| `POST /resume` | | **202** | `bridge.on_resume_fn()` |
| `POST /estop` | | **200** `{"stopped": true}`, returned only after `bench.stop()` | `bridge.on_estop_fn()`: hold motion, `estop = True`, phase `ESTOPPED`, no Gemini |
| `POST /reset` | | **202** | `bridge.on_reset_fn()`: new session (clear stack, re-detect inventory, phase `NEGOTIATING`) |
| `POST /debug/hand` | `{"in_zone": bool}` | 202 (mock/sim only) | `safety.inject(...)` |
| `GET /data/safety/{file}` | | JPEG | static |

```python
# app/hud.py
@dataclass
class Bridge:
    get_state_fn: Callable[[], dict]
    get_frame_fn: Callable[[], bytes | None]             # latest annotated JPEG
    on_command_fn: Callable[[str, str], Awaitable[dict]] # returns {"accepted","kind","verb"}
    on_resume_fn: Callable[[], Awaitable[None]]
    on_estop_fn: Callable[[], Awaitable[None]]
    on_reset_fn: Callable[[], Awaitable[None]]
    on_debug_hand_fn: Callable[[bool], None] | None = None
def create_app(bridge: Bridge, bus: EventBus) -> FastAPI: ...
```

### 5.12 Module interfaces (build to these signatures)

```python
# app/task_stack.py  (W3), Stream A
class TaskStack:
    def __init__(self, bus: EventBus, path: Path = Path("data/task_stack.json")): ...
    def push(self, frame: TaskFrame) -> TaskFrame
    def pop(self, status: str = "done") -> TaskFrame | None   # re-activates the frame below
    def top(self) -> TaskFrame | None
    def top_interrupt(self) -> TaskFrame | None                # the top frame unless it is SORT_KIT
    def find(self, frame_id: str) -> TaskFrame | None
    def update(self, frame: TaskFrame) -> None                 # publishes TASK op="update"
    def frames(self) -> list[TaskFrame]                        # top first
    def clear(self) -> None

# app/world_state.py  (W2), Stream B
class WorldState:
    needs_reconcile: bool
    def __init__(self, bus: EventBus, path: Path = Path("data/world_state.json")): ...
    def init_from_detections(self, detections: list[dict]) -> list[InventoryItem]  # [{"kind","box_2d"}]
    def reconcile(self, detections: list[dict], *, hand_trip_since_last: bool) -> list[InventoryItem]  # changed items
    def apply_skill_result(self, tool: str, args: dict, result: dict) -> None      # result = SkillResult.to_agent()
    def set_status(self, item_id: str, status: str, reason: str) -> None
    def items(self, status: str | None = None, kind: str | None = None) -> list[InventoryItem]
    def get(self, item_id: str) -> InventoryItem | None
    def annotate(self, frame_bgr) -> None                      # draw item boxes and ids (used by safety.annotated_jpeg)

# app/safety.py  (W2)
class SafetyGate:
    state: SafetyState
    def __init__(self, bench, bus: EventBus, world: WorldState, zones: dict, settings: dict): ...
    async def run(self) -> None                                # the 12 fps loop; never raises
    def inject(self, hand_in_zone: bool) -> None               # tests and /debug/hand
    def latest_jpeg(self) -> bytes | None                      # annotated: robot capsule (or arm_zone), hand circles, items, badge
    def set_handover(self, allowed: bool) -> None

# app/planner.py  (W3)
class Planner:                                                # Gemini; RulePlanner has the same surface, no model
    calls: int; last_ms: int; needs_image: bool; budget: Budget | None
    def __init__(self, settings: dict, bus: EventBus, *, mode="gemini"|"hybrid", client=None, budget=None): ...
    async def detect_items(self, scene_jpeg: bytes) -> list[dict]   # [{"kind","box_2d"}], structured output
    async def propose_contract(self, scene_jpeg: bytes, items: list[InventoryItem], user_goal: str) -> dict
    async def turn(self, context: PlannerContext) -> list[ToolCall]  # function calls from one generate_content
    # PlannerContext / ToolCall are W3-internal dataclasses in planner.py (not shared contracts)
def make_planner(settings, bus, kind: "fake"|"gemini"|"hybrid", detect_fn=None)  # fake = RulePlanner

# app/orchestrator.py  (W3)
class Orchestrator:
    def __init__(self, bench, bus, stack, world, safety, planner, settings): ...
    async def run(self) -> None
    async def on_command(self, text: str, source: str) -> dict
    async def on_resume(self) -> None
    async def on_estop(self) -> None
    async def on_reset(self) -> None
    def get_state(self) -> dict                                # §5.10
```

### 5.13 Gemini planner contract

**Config** (verified against `google-genai` 3.x):

```python
from google import genai
from google.genai import types
from skills.tools import DECLARATIONS

tools = [types.Tool(function_declarations=[
    types.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d["parameters"])
    for d in SKILL_DECLARATIONS + APP_DECLARATIONS])]  # SKILL_DECLARATIONS = DECLARATIONS minus stop_arm, get_state
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT, tools=tools,
    thinking_config=types.ThinkingConfig(thinking_level="low"), max_output_tokens=settings["max_output_tokens"],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    media_resolution="MEDIA_RESOLUTION_MEDIUM")  # from settings budget.media_resolution
client = genai.Client()  # GEMINI_API_KEY from .env
response = await client.aio.models.generate_content(model=settings["model"], contents=[...], config=config)
```

- Model id: `gemini-4-carbon`. Confirm the exact id in AI Studio at the event.
- `detect_items` and `propose_contract` use `response_mime_type="application/json"` and
  `response_json_schema=...`, with no tools.

**App tools** (`APP_DECLARATIONS` in `planner.py`), on top of the skill tools:

| Tool | Args | Effect |
|---|---|---|
| `push_task` | `kind` (`DELIVER_PART`\|`HOLD_BOARD`\|`CUSTOM`), `args` (object), `source_text` | the orchestrator pushes a TaskFrame |
| `complete_task` | `frame_id`, `outcome` (`done`\|`failed`), `note` | pop with that status |
| `ask_user` | `question`, `choices` (string[]) | opens a question, phase `AWAITING_USER`; no more turns until answered |
| `say` | `text` | robot `chat` event (short, plain) |
| `update_item` | `id`, `status`, `reason` | `world.set_status` (corrections only) |
| HOLD_BOARD | `push_task` with `args.tilt_deg` | the board's angle from the table; the hand-over, holding and letting go are code steps (§5.16), no model calls |

**Turn rules** (enforced in code, not just the prompt):

- At most **one robot-motion tool** per turn (`pick_part`, `place_in_bin`, `park_arm`,
  `hold_board`). Any extra motion calls get the error "one motion per turn". `deliver_to_hand` is
  code-only: the model picks the part, and the orchestrator hands it over (§5.9).
- App tools are unlimited and run first.
- `stop_arm` is **not** given to Gemini; stopping is code-only. `get_state` isn't either: the state
  block already has everything it returns, so a turn spent on it is a wasted call.
- At most one `say` per turn (extras are dropped). A reply with text and no calls becomes one `say`.

**Per-turn `contents`** (rebuilt each turn; no long history):

1. A text state block:
   - phase
   - the top frame and the paused frames (labels and cursors)
   - the inventory table (id, kind, status, box_2d)
   - `holding`
   - bins
   - the last 6 skill results (`to_agent()` dicts, with `interrupted` flags)
   - new inbox messages (role user, with source)
   - the open question, if any
2. The latest scene JPEG, `types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")`.
3. The instruction: "Decide the next step for the top frame."

**System prompt must say:**

- **Role:** a workbench partner. The person's build zone is off-limits.
- **Targets:** give pick targets as `box_2d` from the image just shown; label = inventory id.
- **Sort mapping:** motor → motors, wheel → wheels, tool → tools.
- **Requests and interrupts:**
  - Handle new user requests by pushing a task.
  - For DELIVER_PART, `pick_part` the requested part; handing it over is done in code.
  - After an interrupt is done, `complete_task` it; sorting resumes automatically.
- **Failures:**
  - Retry once when `retry_helps`, otherwise `ask_user`.
  - After an `interrupted` result, look again before acting.
- **Never invent items:** if the scene and the inventory disagree, call `update_item` with a
  reason.
- **Style:** be brief. One `say` per turn at most, and only when it helps the person.

### 5.14 Config files

`benchmate/config/settings.yaml`:

```yaml
mode: mock                 # mock | sim | real   (--mode overrides)
planner: fake              # fake | gemini        (--planner overrides; real Gemini is opt-in to save credit)
model: gemini-4-carbon     # confirm the exact id in AI Studio
thinking_level: low
max_output_tokens: 2048    # §5.14 said 8192; lowered to cap the cost of one call
scene_camera: null         # null = take SceneMap.camera (phone_overhead real, sim_overhead sim)
hud: {host: 127.0.0.1, port: 8000, video_fps: 10}
safety:                    # W2's gate (AGENTS.md §5.9): moving bubbles, fixed arm_zone as fallback
  fps: 12                  # hand-detection frames per second
  trip_frames: 2           # consecutive tripping frames before holding the arm
  clear_seconds: 1.0       # no tripping hand for this long before releasing
  robot_radius_mm: 70      # robot bubble: a capsule from the base to the tool, this thick
  hand_radius_mm: 100      # hand bubble: at least this radius around each hand's landmarks
  state_hz: 25             # how often the gate reads bench.state() (a read takes ~0.3 ms on the real station)
  state_timeout_s: 0.1     # one state read longer than this counts as missed
  state_stale_s: 0.3       # no fresh arm state for this long -> fall back to the fixed arm_zone
  zone_margin_mm: 40       # fallback only: arm_zone grown by this (hands float above the table)
  hand_model: models/hand_landmarker.task
world:                     # keeping the inventory up to date (AGENTS.md §5.8)
  refresh_s: 20            # re-check the table this often while sorting (between moves, gripper empty); 0 = off
  refresh_idle_s: 60       # and this often once everything is sorted (new parts restart sorting); 0 = off
kinds: {motor: motors, wheel: wheels, tool: tools}
demo: {max_items: 5}

# Gemini spend guards (we have ~$50 of credit in total, shared by the team).
budget:
  price_in_per_m: 2.0      # USD per million input tokens (confirm in AI Studio; reportedly doubles on 1 Dec)
  price_out_per_m: 10.0    # USD per million output tokens, thinking included
  session_usd: 3.0         # stop calling Gemini after this much in one run of app.main
  total_usd: 35.0          # stop after this much across runs on this machine (data/usage.json)
  min_interval_s: 1.0      # at least this long between planner calls
  max_calls_per_min: 20
  max_consecutive_errors: 3
  call_timeout_s: 20
  image_max_px: 768        # scene JPEG long side sent to Gemini
  image_quality: 70
  media_resolution: medium # low | medium | high
```

`benchmate/config/zones.json` holds polygons in **table mm**, robot frame, clockwise. The safety
gate uses only `arm_zone`, as its fallback when arm state is stale (§5.9); the others are kept for
the table layout. W2 measures the real `arm_zone`; these are placeholders:

```json
{
  "arm_zone":     [[110, 230], [400, 230], [400, -150], [110, -150]],
  "handoff_zone": [[150, -160], [300, -160], [300, -260], [150, -260]],
  "build_zone":   [[100, -270], [420, -270], [420, -480], [100, -480]],
  "input_mat":    [[180, 160], [340, 160], [340, -40], [180, -40]]
}
```

The bins come from `config/scene_map.json` (`SceneMap.bins`), not from `zones.json`.

`max_output_tokens` is 2048, not the 8192 first planned: thinking tokens are billed as output,
and we have about $50 of credit in total (§5.15).

### 5.15 Stream A integration notes (W3, as built)

What the orchestrator and planner actually call on other streams' objects, and what they expect
back. Build your side to this. If you need it changed, tell W3.

**Stand-ins** (`app/standins.py`). `app/main.py` uses the real module when it can be imported, and
logs `stand-in: ...` at startup when it can't:

| Stand-in | Replaced by | Notes |
|---|---|---|
| `ensure_motion_gate(bench)` | W1's `hold_motion` on `BenchMate` and `MockBenchMate` | Attached only when `bench` has no `hold_motion`. It wraps each §5.3 primitive on the `bench.arm` instance (the mock's `_work`) with `await gate.wait()`, so a held skill blocks at its next primitive. Its `revision()` counts moves; W1's real one should read the station's `arms[0].revision`. Sim-tested: STOP froze the arm (0.0000 rad drift over 3 s) and `continue` resumed it. |
| `SimpleWorld` | W2's `app/world_state.py` `WorldState` | Implements §5.5 and §5.12 minimally |
| `NullSafety` | W2's `app/safety.py` `SafetyGate`, the moving-bubble gate (on `main`; passes `tests/test_interfaces.py`) | Only used if `app/safety.py` is missing. No hand detection: `inject()` only |
| `mock_detections(bench)` | `Planner.detect_items` | Mock mode only: the mock's loose items as 0–1000 boxes |

**W2: what the orchestrator calls on `WorldState`**
- `apply_skill_result(tool, args, result)` after **every** skill call except `get_state`. `result`
  is `SkillResult.to_agent()`, without `extra` or `interrupted`. Calls rejected by the turn rules
  never reach it.
- **`args["label"]` is always the inventory id** for `pick_part` and for `deliver_to_hand` with a
  target. The orchestrator rejects those calls when the label isn't a known id, or the item is
  `held_by_gripper`, `handed_to_human` or `taken_by_human`. `deliver_to_hand` without a target hands
  over the `held_by_gripper` item. `place_in_bin` acts on the `held_by_gripper` item;
  `result["part"]["in_bin"]` is the bin.
- `init_from_detections(...)` at turn 0 and on `/reset`; `items("unsorted")`, `items()`, `get(id)`;
  `set_status(...)` for Gemini's `update_item` (it must raise `KeyError` or `ValueError` on bad
  input; the orchestrator reports that back to the model).
- **Reconcile:** at the top of the loop, when `world.needs_reconcile` is true and the arm may move,
  the orchestrator sets `world.needs_reconcile = False` (one attempt per trip), runs `detect_items`,
  then `world.reconcile(detections, hand_trip_since_last=<safety.state.trips changed since the last
  reconcile>)`. If detection fails, reconcile is skipped: the orchestrator never passes `[]` for a
  failed detection.

**W2: what the orchestrator does with `SafetyGate`**
- Reads `state.trips` (interrupted flags, reconcile) and `state.motion_allowed`: no planner turn and
  no skill starts while motion isn't allowed.
- Writes `state.user_paused` (STOP / continue) and `state.estop` (e-stop / continue / reset). When
  clearing either, it calls `bench.release_motion()` only if `state.motion_allowed`, so a hand still
  in the zone keeps the hold. Your clear path must do the same, and must set
  `world.needs_reconcile = True`.
- `set_handover(True)` when a `deliver_to_hand` starts (always with the part already held). It stays
  True across retries of that delivery, and goes False when the DELIVER_PART frame ends (done,
  failed or cancelled) or any other skill starts. For HOLD_BOARD: True from when the arm has reached
  out until `release_board` returns (§5.16), and on cancel or reset it goes False. Never while the arm
  travels: never during a pick, a place, `reach_for_board` or the park afterwards (tested).
- `run()` is started by `main.py` next to the orchestrator; `latest_jpeg()` is the `/video` frame.
- **Threading:** call `world.annotate(frame)` on the event loop, not inside `asyncio.to_thread`. The
  inventory changes on the loop, and reading it from a worker thread raised "dictionary changed size
  during iteration" in the stand-in. Draw on the loop (it's cheap), then encode the JPEG in the thread.

**W4: the HUD**
- `get_state()` follows §5.10, plus `metrics.est_cost_usd` (estimated Gemini spend this session).
- The orchestrator does **not** publish the user's `chat` event; the HUD does (§5.6). The orchestrator
  publishes every robot `chat`, `phase`, `question`, `contract`, `skill`, `metric` (`reply_ms`) and
  `safety` `estop` / `estop_cleared` event.
- `skill` result payloads carry an extra `"interrupted": bool` (§5.8).
- `on_command` returns `{"accepted", "kind", "verb"}`. For STOP it returns after `bench.stop()`
  (about 100 ms in the sim), so the 202 means "stopped".
- Question choice buttons send the choice text through `/command`. Choices avoid control words
  ("try again", "skip this part", "put it in the bin"), so they arrive as answers.
- `on_debug_hand_fn` is `None` in real mode: never fake a hand on the real arm.
- `contract.hooks` is fixed in code (`planner.HOOKS`: "pass me <part>", "hold my board", "stop",
  "continue"), so the card never offers something BenchMate can't do. Gemini only writes the two scope lines.

**Dependencies and merging** (checked by building this branch + `main` + `w1-robot` together:
104 tests pass, and the trip → hold → clear → resume flow runs end to end):
- `pyproject.toml` core dependencies now include `fastapi`, `uvicorn[standard]`, `pyyaml`,
  `mediapipe>=1.2.3`, `python-dotenv` and **`google-genai`**. `google-genai` is core, not just in the
  `gemini` extra, because the devcontainer's `uv sync --group dev` uninstalled it.
- Merging `w1-robot` conflicts only in `pyproject.toml` (both add `mediapipe>=1.2.3`; keep the
  longer list) and `uv.lock`: take either side, then run `uv lock` and commit the result.
- W2's `app/safety.py` detects hands with W1's `skills/hand_tracker.py`, which is only on `w1-robot`.
  Until that's merged, the gate logs `ModuleNotFoundError` about 12 times a second and **detects no
  hands**, while the badge still says CLEAR. `app.main` prints `stand-in: NO HAND DETECTION ...` at
  startup in that case. **W1: merge `w1-robot` into `main` first.**
- `app.main` passes W2's gate `scene_map_path` for the mode (`config/sim_scene_map.json` in sim), plus
  absolute `safety.hand_model` and `safety_dir` paths.
- `SafetyGate.inject(False)` latches: real hand detection stays off until `inject(True)`. That's fine
  for mock and sim, but restart the app after using `/debug/hand` or `/hand`.
- W4: call `bridge.get_frame_fn()` on the event loop, not in `asyncio.to_thread`. W2's
  `latest_jpeg()` draws the inventory, which changes on the loop.

**Talking to the person:** the hand-over prompt ("Hold your open hand out now, palm up and still")
is said once per delivery, not on every attempt; after a failed attempt the question says what to do.
The robot never says the same sentence twice within 8 s, whatever loop asks it to. A skill result
that is *interrupted* three times in a row counts as a failed attempt, so it can't retry forever.

**Mock mode runs no hand detection:** `app.main` gives the gate no hand model in mock mode. The
synthetic image has no hands (fake them with `/hand` or `/debug/hand`), and building a MediaPipe
tracker per test hung `tests/test_orchestrator.py`. W2: `SafetyGate.stop()` never closes its tracker.

**Steps decided in code, not by the model** (cheaper and more reliable): placing a just-picked
SORT_KIT part in `KIND_TO_BIN[kind]` (the fast path, skipped while messages are waiting); for
DELIVER_PART, picking first (a planner `deliver_to_hand` with a target is split), then handing over
the held part if it's the right kind, otherwise putting it away first; popping DELIVER_PART after a verified delivery; popping SORT_KIT when nothing is left;
starting HOLD_BOARD and setting the board down on "done"; retry once, then ask. A part put away
while an interrupt is on top still counts toward SORT_KIT `done`.

**Gemini budget** (we have about $50 of credit in total, on one shared key):
- `--planner fake` (no model) is the default. Tests never touch the network.
- Every call goes through `Budget`: token counts from `usage_metadata` × `budget.price_*` →
  `session_usd` and `total_usd`, the total kept in `data/usage.json` (per machine; the AI Studio
  usage page is the shared truth).
- Past a cap, no more calls: turns fall back to the rules planner, with one robot `chat` saying so,
  and detection is skipped.
- Also at least `min_interval_s` between calls and at most `max_calls_per_min`. The planner runs
  only when something changed, never on an idle tick. After 3 errors in a row it asks the person.
- In the sim, a full sort of 2 parts made 0 model calls with `fake`. With `gemini`, a full mock sort of
  5 parts with one "pass me the screwdriver" interrupt made 8 calls for $0.041 (turns 2.8–5.4 s): about
  1 call per part, plus 2 at turn 0, 1 per request and 1 per reconcile.

### 5.16 HOLD_BOARD: the arm holds a circuit board in the air (W3, as built)

The person holds the board up within the arm's reach; the arm takes it from the other side and
holds it still, at the angle asked for, while they work on it. Everything is a code step; Gemini
only turns the words into `push_task(HOLD_BOARD, {"tilt_deg": angle})`.

| Stage (`frame.cursor.stage`) | The arm | The person / robot says | Safety gate |
|---|---|---|---|
| `reaching` | `reach_for_board(angle)`: to the hold spot, fingers set for the angle, jaws wide open | "Hold the board up near me, and keep your hand back while I reach out." | **on** (it moves) |
| `offered` | still | Question: "Slide the board's edge between my fingers, then say ready." [ready, never mind] | off |
| (answer) | `grab_board()`: close on the edge | if the jaws find nothing: "I don't feel the board…" and asks again | off |
| `holding` (`waiting_user`) | holds the board still | "Got it. Holding it at 45 degrees, you can let go. Say done when you're finished." | off |
| `returning` (`waiting_user`) | still | after "done": "Hold the board, then say let go." | off |
| `releasing` | `release_board()`: open, pull the fingers back 4 cm | after "let go" / "done" / Resume: "Letting go." | off |
| `parking` | `park_arm` | "Back to sorting." The frame ends and SORT_KIT resumes. | **on** |

- **Never dropped:** the board is let go of only after the person says they hold it ("let go").
  "never mind" while it's held goes to `returning`, not to a drop; before the grab it cancels.
- **The angle:** the SO-101 is 5-axis, so its fingers only tip outward, away from the base, and a
  board gripped by its edge hangs along the fingers. The board's angle from the table is
  `acos(|cos(jaw_yaw − arm_direction)| · sin(tilt))`, and `skills/board.py choose_hold` picks the
  reachable pose closest to the angle asked for. In the sim, the arm's *measured* pose gave 46.5°,
  31.1° and 61.1° for 45°, 30° and 60° (`tests/sim_board.py`).
- **Did it grab?** The jaws stopping on the edge (`jaw_blocked`). Closing on nothing is not blocked
  (sim-checked), so a missed hand-over is caught and asked again. A 1–3 mm board is too thin to tell
  from the opening.
- **Skills:** `BenchMate.reach_for_board(angle_deg)`, `grab_board()`, `release_board()` and
  `board_held`, the same on `MockBenchMate`. The hold spot defaults to (200, −170, 150) mm, on the
  person's side; override it with `config/board.json` `{"hold_mm": [x, y, z], "default_angle_deg": 45}`.
- **Not tested yet:** a real grab (it needs a person holding a board: §8.1 step 6b), and how firmly
  the real jaws hold a 1.6 mm edge. Pressing hard on the board can push the arm; it's for light work.
  `/reset` while the board is held leaves it in the jaws: say "done", then "let go" first.

---

## 6. Setup and running

From `benchmate/`:

```sh
uv sync --group dev --extra gemini
# W3 adds these in the first commit:
uv add fastapi "uvicorn[standard]" pyyaml mediapipe python-dotenv
cp .env.example .env            # add GEMINI_API_KEY; LiveKit keys for the phone camera (real mode)
uv run pytest tests/test_*.py   # fast tests
```

**Modes**

| Mode | Command | Needs |
|---|---|---|
| mock | `uv run python -m app.main --mode mock` (add `--planner gemini` to spend credit on real turns) | nothing (synthetic scene, fake hand via `/debug/hand`) |
| sim | `sim/setup.sh` (once), `sim/up.sh`, then `uv run python -m app.main --mode sim --planner hybrid` | MuJoCo; `BenchMate.connect(sim=True)`; a Gemini key (detection) |
| real | RUA station running with the SO-101 profile and LiveKit cameras, then `uv run python -m app.main --mode real --planner gemini` | calibrated arm, `phone_overhead` and `wrist` cameras, scene map, zones |

Then open <http://127.0.0.1:8000>.

`--planner`: `fake` = rules only, no model calls (the default; in mock mode it "detects" from the
mock's own item list). `gemini` = Gemini plans every turn. `hybrid` = Gemini only for
`detect_items` and the contract, rules for turns (about 3–5× fewer calls). The fast Stream A
checks: `uv run pytest tests/test_task_stack.py tests/test_planner.py tests/test_orchestrator.py
tests/test_main.py tests/test_console.py`; on the sim: `uv run python tests/sim_orchestrator.py` (no model calls).

`--console` (until the HUD exists, or next to it): prints the robot's messages, phases, tasks, skills and
Gemini cost lines, and takes typed commands exactly as `/command` would (`agree`, `stop`, `continue`,
`pass me a motor`; a number answers the open question; `/state`, `/estop`, `/resume`, `/reset`,
`/hand on|off`, `/quit`). Example: `uv run python -m app.main --mode mock --console`.

**Only one process may hold the arm lease.** Stop `app.main` before running
`tests/sim_*.py` or `scripts/*`.

**MediaPipe model:** download `hand_landmarker.task` to `benchmate/models/`, and add `models/` to `benchmate/.gitignore` (W3, first commit). The
standard URL is
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`;
check that it downloads on the venue network early.

---

## 7. Work streams

Each stream can be built **in parallel against the mock**. "Provides" is what other streams
import, so do it first. "Done when" is the acceptance check.

### W1: Robot and skills (owner: ____)

**Mission:** the arm works on the real bench, and the motion gate exists.
**Owns:** `skills/*`, `stubs/mock_robot.py`, `scripts/*`, `sim/*`, calibration files in `config/`.
**Provides, first hour:** `hold_motion`, `release_motion`, `motion_held` and `revision` on
`BenchMate` **and** `MockBenchMate` (§5.3), with a test in `tests/test_mock_robot.py`.

| Pri | Task | Done when |
|---|---|---|
| P0 | Motion gate in `arm.py`, `api.py` and the mock (§5.3) | mock test: `hold_motion` during a delayed `pick` blocks until `release_motion`; sim: the arm brakes mid-move and resumes |
| P0 | Hardware bring-up: clamp the base, `so101-calibrate`, set table height and speed cap in the profile, check manual control | the arm moves to home under RUA |
| P0 | Cameras: phone overhead via `scripts/phone.sh` (`phone_overhead`), wrist camera | `curl http://127.0.0.1:8792/cameras` lists both |
| P0 | Calibrate: `scripts/calibrate_wrist.py` (held-out error < 5 mm), `scripts/map_scene.py markers`, then `bins`, named **motors**, **wheels**, **tools** | `map_scene.py show` looks right |
| P0 | Real-gripper tuning: jaw opening vs gap (`grasp_plan.py`), close speed (`arm.py`), grip floor (`pick.py`) | 8/10 picks of motor and wheel; 5/5 screwdriver or drop it |
| P0 | Real place and deliver | 5/5 into bins; 3/5 into a flat open hand |
| P1 | `revision()` from the RUA arm state | the HUD shows a changing `RUA REV` |
| P1 | Trial log in `data/runs.jsonl` per skill call: tool, ms, code | |
| P2 | HOLD_BOARD (done by W3 in `skills/board.py`, §5.16): tune on the real arm. The jaws must grip a 1.6 mm board's edge firmly; `config/board.json` sets the hold spot if the default isn't comfortable | holds a perfboard 20 s while someone works on it |

**Test without others:** `tests/test_mock_robot.py`, `tests/sim_*.py`.

### W2: Perception, safety and inventory (owner: ____), Stream B

**Mission:** a hand in the arm's area stops the arm within 300 ms, and the inventory is always
true.
**Owns:** `app/safety.py`, `app/world_state.py`, `config/zones.json`, `tests/test_world_state.py`,
`tests/test_safety.py`.
**Provides, first hour:** `WorldState` with all methods (§5.12) working on fake detections, and
`SafetyGate.inject()` plus `latest_jpeg()` returning the scene with the bubbles drawn.

| Pri | Task | Done when |
|---|---|---|
| P0 | `WorldState`: ids, transitions per §5.5, `apply_skill_result` for pick/place/deliver results (use the mock's `to_agent()` outputs), persist `data/world_state.json` | unit tests cover every row of §5.5 |
| P0 | `SafetyGate.run()`: `FrameSource` (`bench`, `local:0`, `file:`), MediaPipe Tasks hand landmarker, pixel → table mm via scene homography, robot capsule vs hand circles (fixed `arm_zone` fallback), trip/clear with hysteresis (§5.9) | with a laptop webcam (`local:0`): trips within 300 ms, clears 1 s after |
| P0 | Call `bench.hold_motion("hand")` / `release_motion()`; respect `state.motion_allowed` and `handover_allowed`; publish `SAFETY` events; save the trip JPEG | the mock shows `motion_held` toggling; events appear on the bus |
| P0 | `latest_jpeg()`: scene plus the robot capsule (or `arm_zone` in fallback), hand circles (red when tripping), item boxes from the inventory, small gate badge | `/video` shows it |
| P1 | `reconcile(detections, hand_trip_since_last)`, matching per §5.5 | a test where motor_02 vanishes after a trip → `taken_by_human` |
| P1 | Measure the real `arm_zone` (the fallback) with the scene map, or with a ruler from the base | the outline matches the table in `/video` |
| P2 | Cheap local presence check per unsorted item: a patch diff vs the turn-0 crop, to set `needs_reconcile` without a trip | |

**Test without others:** `MockBenchMate.scene_frame()` (synthetic) plus `local:0` webcam for hands.
Feed `WorldState` with hand-written detection lists.

**Gotchas:**
- `mediapipe` 1.2.x has **no `mp.solutions`**; use `mp.tasks.vision.HandLandmarker` with
  `mp.tasks.BaseOptions(model_asset_path=...)` and `detect_for_video(mp.Image(...), ts_ms)`.
- MediaPipe pulls in `opencv-contrib-python` alongside `opencv-python-headless`. Both imported
  fine together in testing; if `cv2` breaks, uninstall one.
- `deliver` finds the hand by **skin colour**, so keep skin-toned props off the table.

### W3: Orchestrator, planner and task stack (owner: ____), Stream A

**Mission:** Gemini drives sorting, interrupts push and pop cleanly, and STOP/CONTROL always
work instantly.
**Owns:** `app/main.py`, `app/orchestrator.py`,
`app/planner.py`, `app/task_stack.py`, `config/settings.yaml`, `pyproject.toml` dependencies, and
their tests.
**Provides, first 30 minutes:** dependencies (`contracts.py` is already in the repo); a `main.py` that
runs mock bench, bus and HUD stub so W4 can connect; `Orchestrator.get_state()` returning the
§5.10 shape, even with fake values.

| Pri | Task | Done when |
|---|---|---|
| P0 | `TaskStack` per §5.8, persisted | tests: push/pop restores the cursor; cancel never pops SORT_KIT |
| P0 | `on_command`: `classify_message` → STOP/CONTROL in code (§5.7); `chat` events; 202 reply in < 50 ms | test with the mock: STOP calls `hold_motion` within 0.5 s while a skill runs |
| P0 | `Planner.turn` with Gemini 4 Carbon (§5.13): state block plus scene image → function calls; one-motion rule; app tools | mock mode: sorts all 5 mock items with `failure_rate=0` |
| P0 | Main loop: `bench_lock`, skill dispatch via `skills.tools.call`, `world.apply_skill_result`, interrupted flag, retry-once-then-ask, `handover_allowed` only around the hand-over (§5.9) | mock with `failure_rate=0.2`: finishes or asks, never hangs |
| P0 | Interrupt flow: "pass me a motor" → `push_task(DELIVER_PART)` → deliver → `complete_task` → SORT_KIT resumes at the same cursor | mock end to end, visible in `/state` |
| P0 | `on_estop`, `on_resume`, `on_reset` | e-stop returns only after `bench.stop()` |
| P1 | Turn 0: `detect_items` → `world.init_from_detections` → `propose_contract` → `contract` event → wait for agree | the HUD shows the contract card; agree starts sorting |
| P1 | Metrics: parts_sorted, tasks_done, safety_trips, reply_ms, model_calls, latency_ms | |
| P1 | Fast path: after a SORT_KIT pick succeeds, place into `KIND_TO_BIN[kind]` without asking Gemini | saves 1 model call per item |
| P2 | `hold_board` wiring: HOLD_BOARD frame waits as `waiting_user` until "done" / Resume | |

**Test without others:** `MockBenchMate` plus a `FakePlanner` that returns scripted tool calls,
so the loop can be tested without API calls. Use `SafetyGate.inject` (or a stub) to test pause
and resume.

### W4: HUD, voice, demo and submission (owner: ____)

**Mission:** the room sees both memory streams live, and we submit on time.
**Owns:** `app/hud.py`, `static/index.html`, the table setup and props, video, submission text,
pitch.
**Provides, first hour:** `create_app(bridge, bus)` running against the stub `get_state()`.

| Pri | Task | Done when |
|---|---|---|
| P0 | FastAPI endpoints per §5.11, including SSE (`snapshot` first) and MJPEG | `curl -N /stream` streams events; `/video` plays in Chrome |
| P0 | `index.html`, 100vh 3-column dark layout (PDF "GUI side"): top bar (phase badge; safety badge green/amber-pulsing/red; RUA rev; latency); left: contract card plus Agree & Start, the stack (active amber/cyan border, paused frames dimmed with cursor); centre: `/video` plus the event stream; right: the inventory table with status pills, text input, **Resume**, big red **EMERGENCY STOP** | every element updates from SSE without a page reload |
| P0 | Event stream shows only "agreed" events (`chat`, `task`, `skill`, `safety`, `inventory`); `log` goes to a collapsible debug panel | |
| P0 | Table: 4 ArUco markers, 3 labelled bins, parts spread 4–5 cm apart on a matte mat, perfboard on the right | W2 confirms the overlay lines up |
| P1 | Voice: Web Speech API (Chrome) push-to-talk → `POST /command {"source":"voice"}` | "stop" by voice halts the arm |
| P1 | Safety hazard thumbnail from `snapshot_jpeg`, and a metrics strip | |
| P0 (14:30 on) | Submission: one-liner, paragraph, record the video (§9), upload **public** to YouTube, make the repo public, submit by 16:30 | links work in a private window |
| P0 | 3-minute pitch and Q&A prep | rehearsed twice |

**Test without others:** run `hud.py` with a fake `Bridge` and a script that publishes sample
events.

---

## 8. Integration plan and timeline

| Time | Goal | Gate |
|---|---|---|
| 10:30–10:50 | W3 commits dependencies, `settings.yaml`, a skeleton `main.py`. Everyone pulls `main`. | `uv run python -m app.main --mode mock` serves the stub HUD |
| 10:50–12:00 | Parallel P0 work against the mock. W1 owns the real arm. | |
| **12:00 checkpoint 1** | **Mock:** sort plus STOP plus HUD live. **Real:** W1 picks and places one part. | merge all to `main` |
| 12:00–13:00 | Real mode: Gemini sorts on the real arm; W2 hand gate on the real camera | |
| 13:00–13:30 | Lunch in shifts; the arm never idles | |
| 13:30–14:30 | Interrupt (deliver to hand plus resume), reconcile after hand trip, turn-0 contract, voice | |
| **14:30 checkpoint 2** | One full demo run (§9) on the real arm | merge |
| 14:30–15:00 | HOLD_BOARD, **only if** the 14:30 run was clean | |
| **15:00 feature freeze** | Only bug fixes after this | |
| 15:00–15:45 | W4 records several video takes while the others run reliability tests | |
| 15:45–16:30 | Upload (public), repo public, write the one-liner and paragraph | |
| **16:30 submit** | 30 minutes of buffer before the 17:00 hard stop | |
| 17:00–18:00 | Pitch rehearsal | |

**Real-arm slots:** W1 until 12:00, then turns of 20 minutes or less, booked in the team chat.

### 8.1 First real-arm run of the full app (Stream A)

A minimal test plan that fits in one 20-minute slot. Each step must pass before the next one.
Gemini spend for the whole plan is under $0.30.

> **Safety first.** Hands are detected only when W2's `app/safety.py`, W1's `skills/hand_tracker.py`,
> `models/hand_landmarker.task` and a real `config/scene_map.json` are all present, and `app.main`
> prints no `NO HAND DETECTION` or `SafetyGate` stand-in line at startup. Until then, **nothing detects hands**: keep hands away from the arm while it moves. The one exception is
> step 6, where an open hand waits still for the hand-over. One person sits at
> the console, ready to type `stop` or `/estop`, with the arm's power cut-off within reach.

**Before the slot (W1):**
- The arm is calibrated and moves to home under RUA.
- `curl http://127.0.0.1:8792/cameras` lists `phone_overhead` and `wrist`.
- `config/wrist_camera.json` and `config/scene_map.json` exist (real, not `sim_*`).
- The bins are mapped as `motors`, `wheels`, `tools`.
- Nothing else holds the lease: no `tests/sim_*.py`, `scripts/*` or other `app.main` running.

Run everything from `benchmate/`, and keep a log of each run:
`... --console | tee data/real_$(date +%H%M).log`

| # | Do | Pass when |
|---|---|---|
| 1 | One motor on the mat. `uv run python -m app.main --mode real --planner hybrid --console` | Turn 0 lists exactly `motor_01` (`/state`). Hybrid: Gemini only detects (~$0.006). |
| 2 | Type `agree` | The arm picks the motor and puts it in `motors`; `[skill] ... -> ok` twice; `robot> All sorted.` |
| 3 | `/reset` with two parts on the mat, `agree`, then type `stop` mid-pick | The arm halts within 0.5 s and stays still for 5 s. `continue` resumes it; that result shows `INTERRUPTED`. |
| 4 | During the next move, type `/estop`, then `continue` | The command returns only once the arm has stopped; phase `ESTOPPED`, then sorting resumes. |
| 5 | `/quit`. Three parts (motor, wheel, screwdriver). Restart with `--planner gemini` and `agree` | Gemini picks each part with sensible targets; every part ends in its bin; cost lines ≈ $0.006 per turn. |
| 6 | `/reset`, `agree`. After the first part, type `pass me the screwdriver`, then hold a flat, open hand still near the arm, ≤ 5 cm above the table | `DELIVER_PART(tool)` is pushed, and the screwdriver lands in your hand (or you're asked to open your hand: `no_hand`, and the arm keeps holding it). Then `SORT_KIT` resumes at the same count. |
| 6b | Optional: "hold my board at 45 degrees", slide a perfboard's edge into the fingers, "ready"; work on it for 20 s; "done", hold it, "let go" | The board stays put at about 45°; it is only let go of after "let go" |
| 7 | Once only: the §9 demo, without the hand-gate step | It runs start to finish. Note the total time per part for the video cut. |

**If something goes wrong:** type `stop`, then `/state`, and save the log. A wrong pick target means
a calibration or detection problem (W1, or the Gemini prompt); a wrong decision means the planner
(W3). Don't retry a failed step more than twice in one slot.

**Once hand detection works (see the box above):** add a hand trip (reach towards the arm mid-move: the arm halts,
and when the hand leaves, the reconcile marks the part you took as `taken_by_human`). Check that a hand
working at the far side of the bench does **not** trip it, and that in step 6 a hand near the arm
**does** trip it during the pick, but not during the hand-over.

---

## 9. Demo script (video and live)

1. Parts spread on the mat. The person types or says: "Sort these into motors, wheels and
   tools. I'm wiring on the right." BenchMate lists the parts and proposes the split →
   **Agree & Start**.
2. The arm sorts. The HUD shows `SORT_KIT (1/5)…(2/5)` and the inventory pills turn
   `sorted:*`.
3. The person reaches in and takes a wheel. The gate goes amber, the arm freezes
   ("HAND DETECTED · RUA HELD"). The hand leaves → clear → reconcile → the wheel shows as
   `taken_by_human`, and the total drops.
4. "Pass me a yellow motor." `DELIVER_PART(motor)` pushes over `SORT_KIT (2/4)` (dimmed). The arm
   puts a motor in the open hand → pop → sorting resumes at the same item.
5. Optional: "hold my board at 45 degrees": the arm reaches out, the person slides the board's edge
   into its fingers and says "ready"; it holds the board in the air while they work; "done", then
   "let go" (§5.16).
6. Someone says "stop" mid-move: the arm halts instantly. "Continue": it resumes.
7. End: everything sorted, metrics on screen.

**For the 1-minute video:** steps 2–4 and 6, cut tight, with the HUD and the arm side by side
(screen recording plus a phone video).

---

## 10. If we're behind, cut in this order

1. HOLD_BOARD
2. Voice (keep text)
3. The turn-0 contract (hard-code the inventory from one `detect_items` call, start immediately)
4. Reconcile (keep the hand stop itself)
5. The live finals demo (play the best recorded take and narrate)

**Never cut:** the hand-in-zone stop, STOP/e-stop, or the deliver interrupt with resume.

---

## 11. Submission checklist (due 16:30, hard stop 17:00)

- [ ] One-liner about the team's background
- [ ] One paragraph: the story behind the project (interruptible co-pilot, two memory streams,
      safety gate that never waits for the model)
- [ ] A 1-minute demo video on YouTube, **Public** (not unlisted), link checked in a private
      window
- [ ] GitHub repo **public**, README updated with how to run, and this file included
- [ ] Credits: Hebbian RUA SDK and Gemini 4 Carbon both visibly used (required)

---

## 12. Gotchas, collected

- **Lease:** `BenchMate.connect` holds the arm lease for the whole run. A second process that
  tries to drive the arm will fail.
- **Overhead camera:** real `phone_overhead` needs LiveKit keys in `.env` and
  `scripts/phone.sh`. The sim runs `--local-only-no-remote-cameras`, which also disables RUA
  recording.
- **Straight-down grasps** hit the wrist joint limit in many spots. The skills already tilt
  automatically; don't override orientations.
- **Deliver limits:** the hand must be open, still, ≤ ~5 cm above the table and near the arm.
  On doubt the arm keeps holding the part (`no_hand`).
- **Pens and thin round parts** slip; keep them out of the demo.
- **Speed:** picks are 15–30 s in sim, so keep the demo to 4–5 parts.
- **Two OpenCV packages** after adding mediapipe; see W2 gotchas.
- **RUA docs vs code:** the in-repo RUA docs can lag v0.1.8. When in doubt, read the
  installed package (`.venv/lib/python3.12/site-packages/hebbian_rua/`).
- **Gemini model id:** confirm it at the event; keep it in `settings.yaml`, never hard-coded.
- **Phone image rotation:** `phone_overhead` frames are rotated 90° clockwise in
  `skills/arm.py`. `scripts/phone.sh snapshot` saves the rotated image too. Never decode station
  JPEGs yourself.
