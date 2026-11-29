"""The planner: decides the next step for the top task frame (AGENTS.md §5.13).

Three planners share one interface (`calls`, `last_ms`, `needs_image`, `detect_items`,
`propose_contract`, `turn`):

- `Planner`: Gemini. Each turn is rebuilt from the current state plus one scene JPEG; no
  long chat history. Every call goes through `Budget`, which caps spend (we have ~$50 of
  credit) and rate. When the budget runs out, turns fall back to the rules below.
- `RulePlanner`: no model. Sorts with the inventory's boxes and handles simple requests
  ("pass me a motor"). Used in mock mode, in tests, and as the low-budget fallback.
- `make_planner(...)` picks one from settings: "fake" (rules), "gemini", or "hybrid" (Gemini
  for detection and the contract, rules for turns: about 3-5x fewer calls).

`enforce_turn_rules` applies the turn rules in code: app tools first, at most one motion
tool, no `stop_arm` (stopping is code-only), unknown tools rejected.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.contracts import KIND_TO_BIN, EventBus, EventType, InventoryItem
from skills.tools import DECLARATIONS

# ---- tools --------------------------------------------------------------------------------

MOTION_TOOLS = {"pick_part", "place_in_bin", "deliver_to_hand", "park_arm", "hold_board", "jog_arm", "look_around"}
# Not given to the model: stopping is code-only (§5.13); the state block already has
# everything get_state would return (a turn spent on it is a wasted call); and handing a held
# part over is a code step (the model picks the part, §5.9), so the model never starts a long
# handover with deliver_to_hand.
HIDDEN_SKILL_TOOLS = {"stop_arm", "get_state", "deliver_to_hand"}
SKILL_DECLARATIONS = [d for d in DECLARATIONS if d["name"] not in HIDDEN_SKILL_TOOLS]

APP_DECLARATIONS = [
    {
        "name": "push_task",
        "description": "Start a new task on top of the current one (it pauses underneath). Use for "
        "each new user request.",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["DELIVER_PART", "HOLD_BOARD", "CUSTOM"]},
                "args": {"type": "object", "description": 'e.g. {"kind": "motor"} or {"tilt_deg": 45}'},
                "source_text": {"type": "string", "description": "The user's words that asked for it."},
            },
            "required": ["kind", "args", "source_text"],
        },
    },
    {
        "name": "complete_task",
        "description": "End the top task. Sorting resumes automatically underneath.",
        "parameters": {
            "type": "object",
            "properties": {
                "frame_id": {"type": "string"},
                "outcome": {"type": "string", "enum": ["done", "failed"]},
                "note": {"type": "string"},
            },
            "required": ["frame_id", "outcome"],
        },
    },
    {
        "name": "ask_user",
        "description": "Ask the person a short question with 2-3 answer choices. No arm motion "
        "until they answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "choices": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["question", "choices"],
        },
    },
    {
        "name": "say",
        "description": "Say one short, plain sentence to the person.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "name": "update_item",
        "description": "Correct an inventory item's status when the scene and the inventory disagree.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "status": {
                    "type": "string",
                    "description": "unsorted | sorted:<bin> | held_by_gripper | handed_to_human | "
                    "taken_by_human | missing",
                },
                "reason": {"type": "string"},
            },
            "required": ["id", "status", "reason"],
        },
    },
]
APP_TOOLS = {d["name"] for d in APP_DECLARATIONS}

SYSTEM_PROMPT = """You are BenchMate, a robot arm working as a workbench partner beside a person.
The person's build zone is off-limits: never pick or put anything there.

Each turn you get the current state, one overhead scene image, and must decide the next step
for the TOP task frame by calling tools.

- Sorting: motor -> bin "motors", plug -> bin "plugs", anything else (wheel, tool) -> bin "misc". Pick one unsorted
  part per turn; placing a picked part is handled for you.
- Pick targets: give target as {"box_2d": [ymin, xmin, ymax, xmax]} (0-1000) taken from the image
  you were just shown, and label = the part's inventory id (e.g. motor_01). Always set label.
- New user requests: push_task (DELIVER_PART with args {"kind": ...}, or HOLD_BOARD with
  {"tilt_deg": ...}). For DELIVER_PART, pick_part the requested part (label = its id); handing it
  to the person is done for you. When an interrupt task is finished, complete_task it; sorting
  resumes automatically.
- Failures: retry once when retry_helps is true, otherwise ask_user with short choices.
  After a result marked interrupted, look at the image again before acting.
- Never invent items. If the image and the inventory disagree, call update_item with a reason.
- At most one arm-motion tool per turn. Be brief: at most one say per turn, only when it helps.
"""

TURN_INSTRUCTION = "Decide the next step for the top frame."


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)
    error: str | None = None  # set when the turn rules reject the call

    def to_dict(self) -> dict:
        return {"name": self.name, "args": self.args, **({"error": self.error} if self.error else {})}


@dataclass
class PlannerContext:
    phase: str
    top: dict | None  # TaskFrame.to_dict()
    paused: list[dict]  # the frames under the top, top first
    inventory: list[dict]  # InventoryItem.to_dict()
    holding: str | None
    bins: list[str]
    recent: list[dict]  # last skill results (to_agent() dicts + "tool", "args", "interrupted")
    inbox: list[dict]  # new user messages: {"text", "source", "answer_to"?}
    question: dict | None
    notes: list[str] = field(default_factory=list)
    scene_jpeg: bytes | None = None
    wrist_view_jpeg: bytes | None = None  # from look_around(), shown on the next turn only


class PlannerError(RuntimeError):
    """A planner call failed (API error, timeout, bad response)."""


class BudgetExceeded(PlannerError):
    """The spend cap is reached: no more model calls."""


def enforce_turn_rules(calls: list[ToolCall]) -> list[ToolCall]:
    """App tools first, then at most one motion tool; everything else comes back with `error`."""
    app, motion, rejected = [], [], []
    for call in calls:
        if call.name in APP_TOOLS:
            app.append(call)
        elif call.name in MOTION_TOOLS:
            if motion:
                call.error = "one motion per turn"
                rejected.append(call)
            else:
                motion.append(call)
        elif call.name in HIDDEN_SKILL_TOOLS:
            call.error = f"{call.name} is not available to the planner"
            rejected.append(call)
        else:
            call.error = f"unknown tool {call.name}"
            rejected.append(call)
    says = [c for c in app if c.name == "say"]
    for extra in says[1:]:  # at most one say per turn
        app.remove(extra)
    return app + motion + rejected


def encode_scene(frame: np.ndarray, max_px: int = 768, quality: int = 70) -> bytes:
    """BGR frame -> JPEG for the model, long side at most `max_px` (box_2d is 0-1000, so scale-free).

    CPU work: call it through asyncio.to_thread.
    """
    h, w = frame.shape[:2]
    scale = max_px / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise PlannerError("could not encode the scene image")
    return jpeg.tobytes()


def state_text(ctx: PlannerContext) -> str:
    """The text state block of one planner turn (§5.13): small, factual, rebuilt every turn."""

    def frame_line(f: dict) -> str:
        bits = [f"{f['id']} {f['label']} status={f['status']}"]
        if f.get("args"):
            bits.append(f"args={json.dumps(f['args'])}")
        if f.get("cursor"):
            bits.append(f"cursor={json.dumps(f['cursor'])}")
        if f.get("source_text"):
            bits.append(f"asked={json.dumps(f['source_text'])}")
        if f.get("attempts"):
            bits.append(f"failed_attempts={f['attempts']}")
        return " ".join(bits)

    lines = [f"PHASE: {ctx.phase}"]
    lines.append(f"TOP FRAME: {frame_line(ctx.top) if ctx.top else 'none'}")
    lines += [f"PAUSED UNDER IT: {frame_line(f)}" for f in ctx.paused]
    lines.append(f"HOLDING: {ctx.holding or 'nothing'}")
    lines.append(f"BINS: {', '.join(ctx.bins)}")
    lines.append("INVENTORY (id kind status box_2d):")
    lines += [f"  {i['id']} {i['kind']} {i['status']} {i.get('box_2d')}" for i in ctx.inventory] or ["  (empty)"]
    lines.append("RECENT RESULTS (oldest first):")
    for r in ctx.recent:
        flag = " INTERRUPTED by a safety stop: re-check the scene" if r.get("interrupted") else ""
        lines.append(f"  {r.get('tool')} {json.dumps(r.get('args', {}))} -> {r.get('message', r.get('code'))}{flag}")
    if not ctx.recent:
        lines.append("  (none)")
    lines.append("NEW MESSAGES:")
    for m in ctx.inbox:
        about = f" (answer to: {json.dumps(m['answer_to'])})" if m.get("answer_to") else ""
        lines.append(f"  user ({m.get('source') or 'text'}): {json.dumps(m['text'])}{about}")
    if not ctx.inbox:
        lines.append("  (none)")
    q = ctx.question
    lines.append(f"OPEN QUESTION: {json.dumps(q['text']) + ' choices ' + json.dumps(q['choices']) if q else 'none'}")
    lines += [f"NOTE: {n}" for n in ctx.notes]
    return "\n".join(lines)


# ---- budget -------------------------------------------------------------------------------


class Budget:
    """Spend and rate guard for model calls. Persists the running total in data/usage.json."""

    def __init__(self, settings: dict, path: Path = Path("data/usage.json")) -> None:
        cfg = settings.get("budget", {})
        self.price_in = float(cfg.get("price_in_per_m", 2.0)) / 1e6
        self.price_out = float(cfg.get("price_out_per_m", 10.0)) / 1e6
        self.session_cap = float(cfg.get("session_usd", 3.0))
        self.total_cap = float(cfg.get("total_usd", 35.0))
        self.min_interval = float(cfg.get("min_interval_s", 1.0))
        self.max_per_min = int(cfg.get("max_calls_per_min", 20))
        self.path = Path(path)
        self.session_usd = 0.0
        self.tokens_in = self.tokens_out = 0
        self._recent: deque[float] = deque()
        self._last = 0.0
        saved = self._load()
        self.total_usd = float(saved.get("total_usd", 0.0))
        self.total_calls = int(saved.get("calls", 0))

    def exhausted(self) -> str | None:
        if self.session_usd >= self.session_cap:
            return f"session budget of ${self.session_cap:.2f} reached"
        if self.total_usd >= self.total_cap:
            return f"total budget of ${self.total_cap:.2f} reached (data/usage.json)"
        return None

    async def acquire(self) -> None:
        """Wait for the rate limits; raise BudgetExceeded when a spend cap is reached."""
        reason = self.exhausted()
        if reason:
            raise BudgetExceeded(reason)
        now = time.monotonic()
        while self._recent and now - self._recent[0] > 60:
            self._recent.popleft()
        wait = self._last + self.min_interval - now
        if len(self._recent) >= self.max_per_min:
            wait = max(wait, self._recent[0] + 60 - now)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last = time.monotonic()
        self._recent.append(self._last)

    def record(self, usage: Any) -> float:
        """Add one call's usage_metadata; returns its estimated cost in USD."""
        prompt = (getattr(usage, "prompt_token_count", 0) or 0) + (getattr(usage, "tool_use_prompt_token_count", 0) or 0)
        out = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        cost = prompt * self.price_in + out * self.price_out
        self.tokens_in += prompt
        self.tokens_out += out
        self.session_usd += cost
        self.total_usd += cost
        self.total_calls += 1
        self._save()
        return cost

    def _load(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"total_usd": round(self.total_usd, 4), "calls": self.total_calls, "updated": time.time()}))
        except OSError:
            pass


# ---- rules (no model) ---------------------------------------------------------------------

# What the person can say to interrupt. Fixed in code: only things BenchMate really handles.
HOOKS = ("pass me <part>", "hold my board", "stop", "continue")

KIND_WORDS = {"motor": "motor", "wheel": "wheel", "tool": "tool", "screwdriver": "tool", "driver": "tool"}


def parse_kind(text: str) -> str | None:
    words = re.findall(r"[a-z]+", text.lower())
    for word in words:
        if word in KIND_WORDS:
            return KIND_WORDS[word]
        if word.endswith("s") and word[:-1] in KIND_WORDS:
            return KIND_WORDS[word[:-1]]
    return None


def default_contract(items: list[InventoryItem], goal: str = "") -> dict:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.kind] = counts.get(item.kind, 0) + 1
    parts = ", ".join(f"{n} {k}{'s' if n > 1 else ''}" for k, n in sorted(counts.items())) or "no parts yet"
    human = "Your build on the right side"
    if goal and re.search(r"\b(i'?m|i am)\b", goal.lower()):
        human = goal.strip().rstrip(".")
    return {
        "agreed": False,
        "robot_scope": f"Sort {parts} into the motors, wheels and tools bins",
        "human_scope": human,
        "hooks": list(HOOKS),
    }


class RulePlanner:
    """Deterministic planner: no model calls. Good enough to sort and serve simple requests."""

    needs_image = False

    def __init__(self, settings: dict, bus: EventBus, detect_fn: Callable[[], list[dict]] | None = None) -> None:
        self.settings = settings
        self.bus = bus
        self.detect_fn = detect_fn
        self.calls = 0
        self.last_ms = 0
        self.budget: Budget | None = None
        self.mode = "rules"

    async def detect_items(self, scene_jpeg: bytes | None, wrist_jpeg: bytes | None = None) -> list[dict]:
        if self.detect_fn is None:
            raise PlannerError("the rules planner has no detector in this mode")
        return self.detect_fn()[: self.settings.get("demo", {}).get("max_items", 5)]

    async def propose_contract(self, scene_jpeg: bytes | None, items: list[InventoryItem], user_goal: str) -> dict:
        return default_contract(items, user_goal)

    async def turn(self, ctx: PlannerContext) -> list[ToolCall]:
        return enforce_turn_rules(rules_turn(ctx))


def rules_turn(ctx: PlannerContext) -> list[ToolCall]:
    calls: list[ToolCall] = []
    # 1. New messages: answers to our questions, then requests.
    for message in ctx.inbox:
        text = message["text"].lower()
        if message.get("answer_to"):
            item = (message.get("context") or {}).get("item")
            if "skip" in text and item:
                calls.append(ToolCall("update_item", {"id": item, "status": "missing", "reason": "skipped by the person"}))
                return calls  # the next turn sees the updated inventory
            elif ("bin" in text or "put it" in text) and ctx.holding:
                kind = _kind_of(ctx, ctx.holding)
                if kind:
                    calls.append(ToolCall("place_in_bin", {"bin": KIND_TO_BIN[kind]}))
                if ctx.top and ctx.top["kind"] != "SORT_KIT":
                    calls.append(ToolCall("complete_task", {"frame_id": ctx.top["id"], "outcome": "failed", "note": "put away instead"}))
                return calls
            elif any(w in text for w in ("try", "again", "ready", "yes", "ok", "open")):
                continue  # retry: the top frame below picks it up again
            # anything else typed while a question was open is treated as a request
        if "hold" in text and "board" in text:
            tilt = re.search(r"(\d+)\s*(?:°|deg)", text)
            calls.append(ToolCall("push_task", {"kind": "HOLD_BOARD", "args": {"tilt_deg": int(tilt.group(1)) if tilt else 45}, "source_text": message["text"]}))
            return calls
        kind = parse_kind(text)
        if kind and any(w in text for w in ("pass", "give", "hand", "need", "bring", "get")):
            calls.append(ToolCall("push_task", {"kind": "DELIVER_PART", "args": {"kind": kind}, "source_text": message["text"]}))
            return calls  # the next turn works the new frame
        calls.append(ToolCall("say", {"text": "I can sort, pass you a motor, wheel or tool, or stop."}))
    top = ctx.top
    if top is None:
        return calls
    # 2. The top frame.
    if top["kind"] == "SORT_KIT":
        if ctx.holding:
            kind = _kind_of(ctx, ctx.holding)
            if kind:
                calls.append(ToolCall("place_in_bin", {"bin": KIND_TO_BIN[kind]}))
            return calls
        item = next((i for i in ctx.inventory if i["status"] == "unsorted" and i.get("box_2d")), None)
        if item:
            calls.append(ToolCall("pick_part", {"target": {"box_2d": item["box_2d"]}, "label": item["id"]}))
        return calls
    if top["kind"] == "DELIVER_PART":
        kind = top["args"].get("kind")
        item = next((i for i in ctx.inventory if i["status"] == "unsorted" and i["kind"] == kind and i.get("box_2d")), None)
        if item is None:
            calls.append(ToolCall("say", {"text": f"There's no {kind} left on the table."}))
            calls.append(ToolCall("complete_task", {"frame_id": top["id"], "outcome": "failed", "note": f"no {kind} available"}))
        else:
            # Pick first; the orchestrator hands the held part over (a short handover window, §5.9).
            calls.append(ToolCall("pick_part", {"target": {"box_2d": item["box_2d"]}, "label": item["id"]}))
        return calls
    # CUSTOM and anything else the rules can't do.
    calls.append(ToolCall("say", {"text": "I can't do that one without the model."}))
    calls.append(ToolCall("complete_task", {"frame_id": top["id"], "outcome": "failed", "note": "not supported by the rules"}))
    return calls


def _kind_of(ctx: PlannerContext, item_id: str) -> str | None:
    item = next((i for i in ctx.inventory if i["id"] == item_id), None)
    return item["kind"] if item else (item_id.split("_", 1)[0] if item_id.split("_", 1)[0] in KIND_TO_BIN else None)


# ---- Gemini -------------------------------------------------------------------------------

DETECT_PROMPT = (
    "List every loose part lying on the large WHITE SHEET of paper (the robot's work area), outside "
    "the bins: motors, wheels and tools (a screwdriver counts as a tool). Ignore anything off the "
    "white sheet (on the wooden desk), parts inside bins, hands, the robot arm, cables and boards. For each part give its kind and a tight box_2d [ymin, xmin, ymax, xmax] on a 0-1000 scale."
)
DETECT_WRIST_NOTE = (
    "The FIRST image is the fixed overhead camera; the SECOND is the robot's wrist camera looking "
    "around the work area from above: three panels side by side (left, centre, right of the work "
    "area), the white fingers at the bottom of each. Use the second image to find parts the "
    "overhead camera misses and to tell loose parts on the table from parts already inside a bin "
    "(bowl), but give every box_2d on the FIRST image."
)
DETECT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": sorted(KIND_TO_BIN)},
                    "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                },
                "required": ["kind", "box_2d"],
            },
        }
    },
    "required": ["items"],
}
CONTRACT_SCHEMA = {
    "type": "object",
    "properties": {"robot_scope": {"type": "string"}, "human_scope": {"type": "string"}},
    "required": ["robot_scope", "human_scope"],
}


class Planner:
    """Gemini planner (§5.12, §5.13). `mode` "gemini" plans turns with the model; "hybrid"
    uses the model only for detect_items and propose_contract."""

    needs_image = True

    def __init__(self, settings: dict, bus: EventBus, *, mode: str = "gemini", client: Any = None,
                 budget: Budget | None = None) -> None:
        from google.genai import types  # imported here so tests and mock mode don't need a key

        self.types = types
        self.settings = settings
        self.bus = bus
        self.mode = mode
        self.model = settings.get("model", "gemini-4-carbon")
        self.budget = budget or Budget(settings)
        self.calls = 0
        self.last_ms = 0
        self.timeout = float(settings.get("budget", {}).get("call_timeout_s", 20))
        self.max_items = int(settings.get("demo", {}).get("max_items", 5))
        if client is None:
            from google import genai

            client = genai.Client()  # GEMINI_API_KEY from the environment (.env)
        self.client = client
        resolution = settings.get("budget", {}).get("media_resolution", "medium")
        self.media_resolution = f"MEDIA_RESOLUTION_{str(resolution).upper()}"
        self.turn_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d["parameters"])
                for d in SKILL_DECLARATIONS + APP_DECLARATIONS
            ])],
            thinking_config=types.ThinkingConfig(thinking_level=settings.get("thinking_level", "low")),
            max_output_tokens=int(settings.get("max_output_tokens", 2048)),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            media_resolution=self.media_resolution,
        )
        self._fallback_logged = False

    def _json_config(self, schema: dict) -> Any:
        return self.types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=self.types.ThinkingConfig(thinking_level=self.settings.get("thinking_level", "low")),
            max_output_tokens=int(self.settings.get("max_output_tokens", 2048)),
            media_resolution=self.media_resolution,
        )

    async def _generate(self, purpose: str, parts: list, config: Any) -> Any:
        await self.budget.acquire()
        contents = [self.types.Content(role="user", parts=parts)]
        start = time.monotonic()
        try:
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(model=self.model, contents=contents, config=config), self.timeout
            )
        except asyncio.TimeoutError as error:
            raise PlannerError(f"{purpose}: no answer within {self.timeout:.0f} s") from error
        except Exception as error:  # the API client raises many kinds; all mean "this call failed"
            raise PlannerError(f"{purpose}: {type(error).__name__}: {error}") from error
        finally:
            self.calls += 1
            self.last_ms = round((time.monotonic() - start) * 1000)
        cost = self.budget.record(response.usage_metadata) if response.usage_metadata else 0.0
        usage = response.usage_metadata
        self._log("info", f"gemini {purpose}: {self.last_ms} ms, in {getattr(usage, 'prompt_token_count', 0)} "
                  f"out {(getattr(usage, 'candidates_token_count', 0) or 0) + (getattr(usage, 'thoughts_token_count', 0) or 0)} "
                  f"tokens, ~${cost:.4f} (session ${self.budget.session_usd:.3f})")
        return response

    def _image(self, scene_jpeg: bytes | None) -> list:
        return [self.types.Part.from_bytes(data=scene_jpeg, mime_type="image/jpeg")] if scene_jpeg else []

    async def detect_items(self, scene_jpeg: bytes, wrist_jpeg: bytes | None = None) -> list[dict]:
        parts = self._image(scene_jpeg)
        if wrist_jpeg:
            parts += [self.types.Part.from_bytes(data=wrist_jpeg, mime_type="image/jpeg"),
                      self.types.Part.from_text(text=DETECT_WRIST_NOTE)]
        parts.append(self.types.Part.from_text(text=DETECT_PROMPT))
        response = await self._generate("detect_items", parts, self._json_config(DETECT_SCHEMA))
        try:
            items = json.loads(response.text or "{}").get("items", [])
        except ValueError as error:
            raise PlannerError(f"detect_items: bad JSON: {error}") from error
        clean = []
        for item in items:
            box = item.get("box_2d")
            if item.get("kind") in KIND_TO_BIN and isinstance(box, list) and len(box) == 4:
                box = [max(0, min(1000, int(v))) for v in box]
                if box[0] < box[2] and box[1] < box[3]:
                    clean.append({"kind": item["kind"], "box_2d": box})
        return clean[: self.max_items]

    async def propose_contract(self, scene_jpeg: bytes | None, items: list[InventoryItem], user_goal: str) -> dict:
        listing = ", ".join(f"{i.id} ({i.kind})" for i in items) or "none"
        prompt = (
            f"Parts on the table: {listing}. The person said: {json.dumps(user_goal or 'nothing yet')}.\n"
            "Propose a work split for a robot arm that sorts parts into the motors, wheels and tools bins "
            "while the person builds. robot_scope and human_scope: one short line each, no trailing period."
        )
        try:
            response = await self._generate("propose_contract", [self.types.Part.from_text(text=prompt)], self._json_config(CONTRACT_SCHEMA))
            data = json.loads(response.text or "{}")
            return {"agreed": False, "robot_scope": str(data["robot_scope"]).strip(),
                    "human_scope": str(data["human_scope"]).strip(), "hooks": list(HOOKS)}
        except (PlannerError, ValueError, KeyError, TypeError) as error:
            self._log("warn", f"propose_contract fell back to the default: {error}")
            return default_contract(items, user_goal)

    async def turn(self, ctx: PlannerContext) -> list[ToolCall]:
        if self.mode == "hybrid" or self.budget.exhausted():
            if self.mode != "hybrid" and not self._fallback_logged:
                self._fallback_logged = True
                self._log("warn", f"Gemini {self.budget.exhausted()}: planning turns with the rules from now on")
                self.bus.publish(EventType.CHAT, "planner", {"role": "robot", "text": "Planner budget reached; I'll keep going on simple rules.", "source": None})
            return enforce_turn_rules(rules_turn(ctx))
        parts = [self.types.Part.from_text(text=state_text(ctx))] + self._image(ctx.scene_jpeg)
        if ctx.wrist_view_jpeg:
            parts.append(self.types.Part.from_text(text=(
                "The next image is the wrist camera's look_around sweep of the work area, seen from "
                "above (left, centre, right panels). Use it to find parts and bins; targets for "
                "pick_part are still given on the overhead image above.")))
            parts += self._image(ctx.wrist_view_jpeg)
        parts.append(self.types.Part.from_text(text=TURN_INSTRUCTION))
        response = await self._generate("turn", parts, self.turn_config)
        return enforce_turn_rules(parse_function_calls(response))

    def _log(self, level: str, text: str) -> None:
        self.bus.publish(EventType.LOG, "planner", {"level": level, "text": text})


def parse_function_calls(response: Any) -> list[ToolCall]:
    """Function calls from one response; plain text (no calls) becomes a `say`."""
    calls: list[ToolCall] = []
    texts: list[str] = []
    for candidate in (getattr(response, "candidates", None) or [])[:1]:
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            fc = getattr(part, "function_call", None)
            if fc is not None and fc.name:
                calls.append(ToolCall(fc.name, dict(fc.args or {})))
            elif getattr(part, "text", None) and not getattr(part, "thought", False):
                texts.append(part.text.strip())
    if not calls and texts:
        calls.append(ToolCall("say", {"text": " ".join(texts)[:200]}))
    return calls


def make_planner(settings: dict, bus: EventBus, kind: str, detect_fn: Callable[[], list[dict]] | None = None):
    """kind: "fake" (rules only, no model), "gemini", or "hybrid" (model for detection only)."""
    if kind == "fake":
        return RulePlanner(settings, bus, detect_fn)
    if kind in ("gemini", "hybrid"):
        return Planner(settings, bus, mode=kind)
    raise ValueError(f"planner must be fake, gemini or hybrid, not {kind!r}")
