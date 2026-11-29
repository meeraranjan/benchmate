"""The orchestrator: phases, message routing and the main loop (AGENTS.md §5.7, §5.8).

- One skill call at a time, under `bench_lock`, through `_run_skill`. A running skill is
  never cancelled; STOP and safety pause it through the motion gate.
- STOP / CONTROL messages are handled here in code, without the planner, in well under 0.5 s.
  Requests and answers go to the planner's inbox and are handled on the next turn.
- Steps that need no judgement are done in code, not by the model: placing a just-picked
  part in its bin (the fast path), handing over a held part for DELIVER_PART, completing a
  delivery, finishing SORT_KIT. That keeps model calls (and spend) down.
- The planner is called only when something changed (a result, a message, a new frame),
  never on an idle tick.
"""

from __future__ import annotations

import asyncio
import itertools
import math
import re
import time
import traceback
from collections import deque

from app.contracts import KIND_TO_BIN, EventBus, EventType, MessageKind, Phase, TaskFrame, classify_message
from app.planner import APP_TOOLS, PlannerContext, PlannerError, ToolCall, encode_scene

# Choices when turn 0 can't detect the parts. Neither may start with a control word
# ("continue", "cancel", ...), or classify_message would route the button as CONTROL.
DETECT_RETRY = "try again"
DETECT_SKIP = "start without parts"


def detect_failure_reason(error: Exception) -> str:
    """A short, plain reason for the chat, from a detect_items PlannerError."""
    text = str(error).lower()
    if "429" in text or "resource_exhausted" in text or "quota" in text or "budget" in text:
        return "the Gemini quota or budget is used up"
    if "401" in text or "403" in text or "permission" in text or "api key" in text or "api_key" in text:
        return "the Gemini API key was refused"
    if "no answer within" in text or "timeout" in text or "timed out" in text:
        return "the vision model took too long"
    if "bad json" in text:
        return "the vision model's answer was unreadable"
    if "no detector" in text:
        return "there's no part detector in this mode"
    if any(w in text for w in ("connect", "network", "nodename", "unreachable", "ssl", "dns")):
        return "I couldn't reach the vision model"
    return "the vision model failed"
from skills import tools as skill_tools
from skills.results import CODES

ACTIVE = (Phase.SORTING, Phase.ASSISTING)
VERBS = {"pick_part": "pick up", "place_in_bin": "put away", "deliver_to_hand": "hand over",
         "park_arm": "park", "reach_for_board": "reach out for", "grab_board": "grab", "release_board": "let go of"}
PUSHABLE = ("DELIVER_PART", "HOLD_BOARD", "CUSTOM")
BOARD_SKILLS = ("reach_for_board", "grab_board", "release_board")  # HOLD_BOARD's steps (skills/board.py)
MAX_NO_PROGRESS_TURNS = 4
MAX_INTERRUPTED_STREAK = 3  # interrupted results in a row before one counts as a failed attempt
REPEAT_WINDOW_S = 8.0  # the robot never says the same sentence twice within this
REVIVE_RADIUS = 80  # 0-1000 scale, as WorldState's MATCH_RADIUS (§5.5)
_question_ids = itertools.count(1)


class Orchestrator:
    def __init__(self, bench, bus: EventBus, stack, world, safety, planner, settings: dict) -> None:
        self.bench = bench
        self.bus = bus
        self.stack = stack
        self.world = world
        self.safety = safety
        self.planner = planner
        self.settings = settings
        self.kind_to_bin = dict(settings.get("kinds") or KIND_TO_BIN)
        budget = settings.get("budget", {})
        self.image_max_px = int(budget.get("image_max_px", 768))
        self.image_quality = int(budget.get("image_quality", 70))
        self.max_errors = int(budget.get("max_consecutive_errors", 3))
        self.tick = 0.5  # seconds between idle checks (no model call happens on a tick)

        self.phase = Phase.IDLE
        self.bench_lock = asyncio.Lock()
        self.inbox: list[dict] = []
        self.question: dict | None = None
        self.recent: deque[dict] = deque(maxlen=6)
        self.contract = {"agreed": False, "robot_scope": "", "human_scope": "", "hooks": []}
        self.pause_count = 0
        self.metrics = {"parts_sorted": 0, "tasks_done": 0}
        self._reply_samples: list[int] = []
        self._reply_started: float | None = None
        self._wake = asyncio.Event()
        self._dirty = False
        self._need_turn0 = True
        self._need_contract = False
        self._user_goal = ""
        self._contract_goal: str | None = None  # the goal the current contract was proposed with
        self._phase_before_pause: Phase | None = None
        self._phase_before_question: Phase | None = None
        self._notes: list[str] = []
        self._planner_errors = 0
        self._no_progress_turns = 0
        self._trips_at_reconcile = 0
        self._revision = 0
        self._revision_ts = 0.0
        self._skill_running: str | None = None
        self._pending_call: ToolCall | None = None  # a step decided in code, run on the next loop pass
        self._handover_active = False  # the bubble gate is switched off for a delivery task
        # Keeping the inventory up to date (§5.8): re-check the table on a timer, not only after
        # a hand trip, so parts hidden at turn 0 or added later are found.
        world = settings.get("world") or {}
        self.refresh_s = float(world.get("refresh_s", 20))  # while sorting; 0 = off
        self.refresh_idle_s = float(world.get("refresh_idle_s", 60))  # when everything is sorted; 0 = off
        self._last_refresh = time.monotonic()
        self._refresh_requested: str | None = None  # a reason to re-check at the next safe moment
        self._interrupted_streak = 0
        self._said: dict[str, float] = {}  # robot sentence -> when it was last said
        self._stopping = False

    # ==== the main loop ====================================================================

    async def run(self) -> None:
        self._set_phase(Phase.NEGOTIATING, "startup")
        while not self._stopping:
            try:
                await self._step()
            except Exception as error:  # the loop must survive anything
                self._log("error", f"loop: {type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}")
                await asyncio.sleep(1.0)

    def stop_loop(self) -> None:
        self._stopping = True
        self._wake.set()

    async def _step(self) -> None:
        await self._refresh_revision()
        if self.phase == Phase.NEGOTIATING:
            if self._need_turn0:
                await self._turn_zero()
            elif self._need_contract and self._user_goal == self._contract_goal:
                self._need_contract = False  # turn 0 already proposed with this goal
            elif self._need_contract:
                await self._propose_contract()
            else:
                await self._idle()
            return
        if self.phase == Phase.DONE and self.inbox:
            self._set_phase(Phase.SORTING, "new request")
        if self.phase == Phase.DONE and self._refresh_due(self.refresh_idle_s):
            await self._reconcile("idle check")
            if self.world.items("unsorted") and self.stack.top() is None:
                self._restart_sorting()
            return
        if self.phase not in ACTIVE or not self.safety.state.motion_allowed:
            await self._idle()
            return
        if self.world.needs_reconcile:
            await self._reconcile("hand left")
        elif self._refresh_due(self.refresh_s):
            await self._reconcile(self._refresh_requested or "routine check")
        self._sync_phase()
        frame = self.stack.top()
        if frame is None and not self.inbox:
            self._set_phase(Phase.DONE, "nothing left to do")
            return
        if frame is not None and frame.kind == "SORT_KIT" and not self.inbox and self._sort_complete():
            if self.refresh_s > 0 and time.monotonic() - self._last_refresh > min(5.0, self.refresh_s):
                await self._reconcile("before finishing")  # a part hidden earlier, or a new one?
                return
            self._pop("done")
            self._say("All sorted.")
            return
        if frame is not None and frame.status == "waiting_user":
            await self._idle()
            return
        call, self._pending_call = self._pending_call, None
        if call is None and frame is not None:
            call = self._code_step(frame)
        if call is not None:
            await self._execute([call])
            return
        if not self._dirty:
            await self._idle()
            return
        await self._planner_turn()

    async def _idle(self) -> None:
        try:
            await asyncio.wait_for(self._wake.wait(), self.tick)
        except asyncio.TimeoutError:
            pass
        self._wake.clear()

    def _poke(self) -> None:
        self._dirty = True
        self._wake.set()

    # ==== turn 0: inventory and the work split =============================================

    async def _turn_zero(self) -> None:
        self._need_turn0 = False
        jpeg, wrist = await self._survey()
        if jpeg is None and self.planner.needs_image:
            self._log("warn", "turn 0 detect_items: no scene image")
            self._ask_detect_again("I couldn't get a picture of the table from the camera.")
            return
        try:
            detections = await (self.planner.detect_items(jpeg, wrist_jpeg=wrist) if wrist else self.planner.detect_items(jpeg))
        except PlannerError as error:
            self._log("warn", f"turn 0 detect_items: {error}")
            self._ask_detect_again(f"I couldn't see the parts on the table: {detect_failure_reason(error)}.")
            return
        if not detections:
            self._log("warn", "turn 0 detect_items: no parts found")
            self._ask_detect_again("I don't see any parts on the table.")
            return
        self.world.init_from_detections(detections)
        self._recount()
        await self._propose_contract(jpeg)

    def _ask_detect_again(self, problem: str) -> None:
        """Turn 0 found nothing usable: say why and let the person retry, instead of proposing
        an empty split that would 'finish' a sort of zero parts."""
        self._open_question(f"{problem} Try again, or start without parts?",
                            [DETECT_RETRY, DETECT_SKIP], {"kind": "detect"})

    def _resolve_detect_question(self, text: str) -> None:
        words = text.lower()
        if any(w in words for w in ("try", "again", "retry", "look", "yes")):
            self._need_turn0 = True
            self._say("Looking at the table again.")
        else:
            self.world.init_from_detections([])
            self._recount()
            self._need_contract = True
            self._say("Starting with an empty inventory. Ask me for a part, or press Reset to look again.")
        self._poke()

    async def _propose_contract(self, jpeg: bytes | None = None) -> None:
        self._need_contract = False
        self._contract_goal = self._user_goal
        items = self.world.items()
        if jpeg is None and self.planner.needs_image and not items:
            jpeg = await self._scene_jpeg()
        self.contract = await self.planner.propose_contract(jpeg, items, self._user_goal)
        self.contract["agreed"] = False
        self.bus.publish(EventType.CONTRACT, "orchestrator", dict(self.contract))
        listing = ", ".join(i.id for i in items) or "no parts"
        me, you = (str(self.contract[k]).strip().rstrip(".") for k in ("robot_scope", "human_scope"))
        self._say(f"I see {listing}. Proposed split. Me: {me}. You: {you}. Press Agree & Start when ready.")

    def _agree(self) -> None:
        if self.phase != Phase.NEGOTIATING:
            self._say("We've already agreed the split.")
            return
        self.contract["agreed"] = True
        self.bus.publish(EventType.CONTRACT, "orchestrator", dict(self.contract))
        total = len(self.world.items("unsorted"))
        self.stack.clear()
        self.stack.push(TaskFrame("SORT_KIT", cursor={"done": 0, "total": total, "current": None}))
        self._set_phase(Phase.SORTING, "agreed")
        self._say(f"Starting: {total} part{'s' if total != 1 else ''} to sort.")
        self._poke()

    # ==== reconcile (§5.8 "reconcile first") ================================================

    def _refresh_due(self, interval: float) -> bool:
        """Is it time (and safe) to re-check the table? Only between moves, with the gripper empty
        (a held part and the arm hide the table), never during a delivery or a held board."""
        if self._refresh_requested is None and (interval <= 0 or time.monotonic() - self._last_refresh < interval):
            return False
        if not self.safety.state.motion_allowed or self.question is not None or self._skill_running:
            return False
        top = self.stack.top()
        return self._holding() is None and (top is None or top.kind == "SORT_KIT")

    def _restart_sorting(self) -> None:
        """Everything was sorted, and a re-check found new parts: sort those too."""
        unsorted = self.world.items("unsorted")
        self.stack.push(TaskFrame("SORT_KIT", cursor={"done": 0, "total": len(unsorted), "current": None}))
        self._set_phase(Phase.SORTING, "new parts on the table")
        self._say("Sorting them too.")
        self._poke()

    def _revive_seen_again(self, detections: list[dict]) -> list:
        """A part marked missing or taken that is seen again near its last spot comes back as
        unsorted with its old id, before reconcile (which only matches unsorted parts) would add
        it as a new part. Uses only WorldState's public set_status."""
        revived = []
        unsorted = [i for i in self.world.items("unsorted") if i.box_2d]

        def centre(box):
            return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

        free = list(detections)
        for item in [i for i in self.world.items() if i.status in ("missing", "taken_by_human") and i.box_2d]:
            near = [d for d in free if d.get("kind") == item.kind and d.get("box_2d")
                    and math.dist(centre(d["box_2d"]), centre(item.box_2d)) <= REVIVE_RADIUS]
            if not near:
                continue
            best = min(near, key=lambda d: math.dist(centre(d["box_2d"]), centre(item.box_2d)))
            claimed = any(u.kind == item.kind and math.dist(centre(best["box_2d"]), centre(u.box_2d))
                          < math.dist(centre(best["box_2d"]), centre(item.box_2d)) for u in unsorted)
            if claimed:
                continue  # that detection is a part we already track
            free.remove(best)
            self.world.set_status(item.id, "unsorted", "seen again")
            revived.append(item)
        return revived

    async def _reconcile(self, reason: str = "hand left") -> None:
        """Re-detect the parts and update the inventory: after a hand trip (§5.8), and on the
        refresh timer, before finishing, or when a pick found nothing (see _refresh_due)."""
        self.world.needs_reconcile = False  # one attempt per trip, even if it fails
        self._refresh_requested = None
        self._last_refresh = time.monotonic()
        jpeg, wrist = await self._survey()
        try:
            detections = await (self.planner.detect_items(jpeg, wrist_jpeg=wrist) if wrist else self.planner.detect_items(jpeg))
        except PlannerError as error:
            self._last_refresh = time.monotonic()
            self._log("warn", f"re-check ({reason}) skipped: {error}")
            if reason == "hand left":
                self._say(f"I couldn't re-check the table after the hand left ({detect_failure_reason(error)}), "
                          "so my parts list may be out of date.")
            return
        self._last_refresh = time.monotonic()
        trips = self.safety.state.trips
        hand = trips != self._trips_at_reconcile
        self._trips_at_reconcile = trips
        revived = self._revive_seen_again(detections)
        changed = self.world.reconcile(detections, hand_trip_since_last=hand)
        self._log("info", f"re-checked the table ({reason}): {len(detections)} parts seen, "
                          f"{len(changed)} changed, {len(revived)} seen again")
        new = [i.id for i in changed if i.status == "unsorted" and (i.note or "").startswith("new")]
        if new:
            self._say(f"I see new parts: {', '.join(new)}.")
        if revived:
            self._say(f"Found {', '.join(i.id for i in revived)} again.")
        changed = changed + revived
        if changed and self._pending_call is not None:
            self._log("info", f"dropped held {self._pending_call.name}: the parts changed")
            self._pending_call = None
            self._dirty = True  # plan again from the new inventory
        taken = [i.id for i in changed if i.status == "taken_by_human"]
        if taken:
            self._say(f"I see you took {', '.join(taken)}.")
        self._recount()
        self._poke()

    # ==== planner turns ====================================================================

    async def _planner_turn(self) -> None:
        ctx = await self._context()
        given = list(ctx.inbox)  # exactly what the planner sees; later messages wait for the next turn
        self._dirty = False
        try:
            calls = await self.planner.turn(ctx)
        except PlannerError as error:
            self._planner_errors += 1
            self._log("error", f"planner turn failed ({self._planner_errors}/{self.max_errors}): {error}")
            if self._planner_errors >= self.max_errors:
                self._planner_errors = 0
                self._open_question("The planner isn't answering. Try again?", ["try again"])
            else:
                await asyncio.sleep(min(2.0 ** self._planner_errors, 8.0))
                self._dirty = True
            return
        self._planner_errors = 0
        self.inbox = [m for m in self.inbox if m not in given]
        if given:
            self._no_progress_turns = 0
        self._log("info", "plan: " + (", ".join(f"{c.name}{' (rejected: ' + c.error + ')' if c.error else ''}" for c in calls) or "nothing"))
        progressed = await self._execute(calls)
        self._no_progress_turns = 0 if progressed else self._no_progress_turns + 1
        if self._no_progress_turns >= MAX_NO_PROGRESS_TURNS:
            self._no_progress_turns = 0
            self._open_question("I'm not sure what to do next. What should I do?", ["try again", "park the arm"])

    async def _execute(self, calls: list[ToolCall]) -> bool:
        """Run app tools, then at most one motion call. Returns True if anything changed."""
        progressed = False
        for call in calls:
            if call.error:
                self._reject(call, call.error)
                continue
            if call.name in APP_TOOLS:
                progressed |= self._app_tool(call)
                continue
            if self.question is not None:
                self._reject(call, "skipped: a question is open")
                continue
            if self.phase not in ACTIVE or not self.safety.state.motion_allowed:
                # Held while the planner was thinking (user stop or hand trip): keep the move and
                # run it once motion is allowed, instead of paying for a new planner turn.
                # A reconcile that changes the inventory drops it (see _reconcile).
                self._pending_call = call
                self._log("info", f"holding {call.name} until motion is allowed")
                continue
            if call.name == "deliver_to_hand" and call.args.get("target") is not None:
                call = self._split_delivery(call)
            problem = self._validate(call)
            if problem:
                self._reject(call, problem)
                continue
            await self._run_skill(call)
            progressed = True
        return progressed

    def _app_tool(self, call: ToolCall) -> bool:
        args = call.args
        if call.name == "say":
            self._say(str(args.get("text", ""))[:200])
            return False
        if call.name == "push_task":
            kind = args.get("kind")
            if kind not in PUSHABLE:
                self._reject(call, f"push_task kind must be one of {PUSHABLE}")
                return False
            frame_args = dict(args.get("args") or {})
            if kind == "DELIVER_PART" and frame_args.get("kind") not in self.kind_to_bin:
                self._reject(call, f"DELIVER_PART needs args.kind, one of {sorted(self.kind_to_bin)}")
                return False
            frame = self.stack.push(TaskFrame(kind, frame_args, str(args.get("source_text", ""))))
            self._sync_phase()
            self._log("info", f"pushed {frame.label()}")
            self._dirty = True
            return True
        if call.name == "complete_task":
            top = self.stack.top()
            frame_id = args.get("frame_id") or (top.id if top else None)
            outcome = args.get("outcome", "done")
            if top is None or top.id != frame_id:
                self._reject(call, "only the top frame can be completed")
                return False
            if top.kind == "SORT_KIT" and self.world.items("unsorted"):
                self._reject(call, "SORT_KIT still has unsorted parts")
                return False
            if outcome not in ("done", "failed"):
                outcome = "done"
            self._pop(outcome)
            return True
        if call.name == "ask_user":
            choices = [str(c) for c in (args.get("choices") or [])][:4]
            self._open_question(str(args.get("question", "What should I do?")), choices)
            return True
        if call.name == "update_item":
            try:
                self.world.set_status(str(args.get("id")), str(args.get("status")), str(args.get("reason", "planner correction")))
            except (KeyError, ValueError) as error:
                self._reject(call, str(error))
                return False
            self._recount()
            self._dirty = True
            return True
        return False

    def _split_delivery(self, call: ToolCall) -> ToolCall:
        """deliver_to_hand with a target = pick + hand over in one skill call, and the safety gate
        checks no hands at all while a handover runs (§5.9). So pick first, with the gate fully on;
        the hand-over of the held part follows as a code step, and only that runs with handover on."""
        self._log("info", f"delivery split: pick {call.args.get('label')} first, then hand it over")
        return ToolCall("pick_part", {"target": call.args["target"], "label": call.args.get("label")})

    def _validate(self, call: ToolCall) -> str | None:
        args = call.args
        if call.name in ("pick_part", "deliver_to_hand") and args.get("target") is not None:
            label = args.get("label")
            item = self.world.get(label) if label else None
            if item is None:
                return "label must be an inventory id (e.g. motor_01)"
            if item.status in ("handed_to_human", "taken_by_human", "held_by_gripper"):
                return f"{label} is {item.status}"
            top = self.stack.top()
            wanted = top.args.get("kind") if top is not None and top.kind == "DELIVER_PART" else None
            if call.name in ("pick_part", "deliver_to_hand") and wanted and item.kind != wanted:
                return f"{label} is a {item.kind}, but the person asked for a {wanted}"
        if call.name == "pick_part" and args.get("target") is None:
            return "pick_part needs a target"
        if call.name == "place_in_bin" and args.get("bin") not in self.bench.bins():
            return f"unknown bin {args.get('bin')!r}; bins are {self.bench.bins()}"
        return None

    def _reject(self, call: ToolCall, why: str) -> None:
        self._log("warn", f"rejected {call.name}: {why}")
        self.recent.append({"tool": call.name, "args": call.args, "success": False, "code": "error",
                            "message": f"Rejected: {why}.", "holding": self._holding(), "retry_helps": False,
                            "interrupted": False})

    # ==== steps done in code ===============================================================

    def _code_step(self, frame: TaskFrame) -> ToolCall | None:
        held = self._holding()
        held_kind = self._kind_of(held) if held else None
        if frame.kind == "SORT_KIT":
            # Fast path: a picked part goes straight to its bin, no model call. Waiting
            # messages go first: one may be a request for this very part.
            if held_kind and not self.inbox and self.question is None:
                return ToolCall("place_in_bin", {"bin": self.kind_to_bin[held_kind]})
            return None
        if frame.kind == "DELIVER_PART" and held:
            if held_kind == frame.args.get("kind"):
                return ToolCall("deliver_to_hand", {"label": held})  # hand over what we hold
            if held_kind:
                return ToolCall("place_in_bin", {"bin": self.kind_to_bin[held_kind]})  # clear the gripper first
            return None
        if frame.kind == "HOLD_BOARD":
            return self._board_step(frame, held_kind)
        return None

    # ==== HOLD_BOARD: the person hands the board over, the arm holds it in the air =========
    #
    # Stages (frame.cursor["stage"]), each a code step, no model calls:
    #   None/"reaching" -> reach_for_board: the arm reaches out, jaws open (safety gate ON, it moves)
    #   "offered"       -> asks "slide the board in, say ready"; the gate is OFF from here on (the
    #                      person's hand is at the fingers); the answer -> grab_board
    #   "holding"       -> waiting_user: the arm holds the board still while the person works
    #   "returning"     -> after "done": "hold the board, then say let go" (still waiting_user)
    #   "releasing"     -> after "let go": release_board, then the gate is ON again
    #   "parking"       -> park_arm, then the frame is done and sorting resumes
    # The board is never let go of unless the person said they are holding it.

    def _board_step(self, frame: TaskFrame, held_kind: str | None) -> ToolCall | None:
        stage = frame.cursor.get("stage")
        if not hasattr(self.bench, "reach_for_board"):
            self._say("I can't hold boards yet.")
            self._pop("failed")
            return None
        if stage in (None, "reaching"):
            if held_kind:
                return ToolCall("place_in_bin", {"bin": self.kind_to_bin[held_kind]})  # empty jaws first
            if stage is None:
                frame.cursor["stage"] = "reaching"
                self.stack.update(frame)
                self._say("Hold the board up near me, and keep your hand back while I reach out.")
            return ToolCall("reach_for_board", {"tilt_deg": frame.args.get("tilt_deg", 45)})
        if stage == "offered" and self.question is None:
            return ToolCall("grab_board", {})
        if stage == "releasing":
            return ToolCall("release_board", {})
        if stage == "parking":
            return ToolCall("park_arm", {})
        return None

    def _board_result(self, frame: TaskFrame, name: str, result: dict, interrupted: bool) -> None:
        ok = bool(result.get("success"))
        if name == "reach_for_board":
            if ok:
                angle = re.search(r"(\d+) degrees", result.get("message", ""))
                frame.cursor.update(stage="offered", angle=int(angle.group(1)) if angle else None)
                self.stack.update(frame)
                self.safety.set_handover(True)  # the arm is still; the person brings the board to it
                self._open_question("Slide the board's edge between my fingers, then say ready.",
                                    ["ready", "never mind"], {"board": True})
            elif interrupted and self._interrupted_streak < MAX_INTERRUPTED_STREAK:
                self._interrupted_streak += 1  # stopped by a hand or a pause: reach out again
            else:
                why = CODES.get(result.get("code", "error"), "it failed")
                self._open_question(f"I couldn't reach out for the board: {why}. What should I do?",
                                    ["try again", "never mind"], {"board": True})
        elif name == "grab_board":
            if ok:
                frame.cursor["stage"] = "holding"
                frame.status = "waiting_user"
                self.stack.update(frame)
                angle = frame.cursor.get("angle")
                self._say(f"Got it. Holding it{f' at {angle} degrees' if angle else ''}, you can let go. "
                          "Say done when you're finished.")
            else:
                self._open_question("I don't feel the board between my fingers. Slide its edge in, then say ready.",
                                    ["ready", "never mind"], {"board": True})
        elif name == "release_board":
            self.safety.set_handover(False)  # fingers are off the board: hand checks on before the arm moves
            frame.cursor["stage"] = "parking"
            self.stack.update(frame)
        elif name == "park_arm":
            self._pop("done")
            self._say("Back to sorting.")

    # ==== the one way a skill runs =========================================================

    async def _run_skill(self, call: ToolCall) -> dict:
        name, args = call.name, dict(call.args)
        frame = self.stack.top()
        held_before = self._holding()
        if frame is not None and frame.kind == "SORT_KIT" and name == "pick_part":
            frame.cursor["current"] = args.get("label")
            self.stack.update(frame)
        trips_before, pauses_before = self.safety.state.trips, self.pause_count
        self._note_reply()
        self.bus.publish(EventType.SKILL, "orchestrator", {"phase": "start", "tool": name, "args": args, "result": None, "ms": None})
        start = time.monotonic()
        # The gate skips every hand check while handover is on (§5.9), so keep it to the hand-over
        # itself: deliver_to_hand always runs with the part already held (see _split_delivery).
        # HOLD_BOARD turns it on only while the arm is still at the person (see _board_result).
        handover = name == "deliver_to_hand"
        async with self.bench_lock:
            self._skill_running = name
            if handover:
                self._handover_gate(True)
            elif self._handover_active:
                self._handover_gate(False)  # the arm moves for something else: hand checks back on
            if handover and frame is not None and not frame.cursor.get("hand_prompted"):
                # Only now is a hand near the arm expected: before this (the pick) the bubble
                # gate would rightly stop the arm for it. Once per delivery: on a failed attempt
                # the question that follows says what to do, so retries don't repeat this.
                frame.cursor["hand_prompted"] = True
                self.stack.update(frame)
                self._say("Hold your open hand out now, palm up and still.")
            try:
                result = await self._call_tool(name, args)
            except Exception as error:  # skills shouldn't raise; if one does, it's a failed step
                result = {"success": False, "code": "error", "message": f"{name} raised {type(error).__name__}: {error}",
                          "holding": self._holding(), "retry_helps": False}
            finally:
                self._skill_running = None
                # The bubble gate stays OFF for the whole delivery task, not just this call: after
                # a failed attempt the person's hand is still out next to the arm, waiting.
                # It comes back on when the task ends (_pop) or any other skill starts.
        ms = round((time.monotonic() - start) * 1000)
        interrupted = self.safety.state.trips != trips_before or self.pause_count != pauses_before
        self.bus.publish(EventType.SKILL, "orchestrator", {"phase": "result", "tool": name, "args": args, "result": result,
                                                           "ms": ms, "interrupted": interrupted})
        self._log("info", f"{name} {args.get('label') or args.get('bin') or ''} -> {result.get('code')} ({ms / 1000:.1f} s)"
                  f"{' INTERRUPTED' if interrupted else ''}")
        if name not in ("get_state",):
            self.world.apply_skill_result(name, args, result)
        self.recent.append({"tool": name, "args": args, **result, "interrupted": interrupted})
        self._after_result(frame, name, args, result, interrupted, held_before)
        self._dirty = True
        return result

    async def _call_tool(self, name: str, args: dict) -> dict:
        if name == "reach_for_board":
            return (await self.bench.reach_for_board(args.get("tilt_deg", 45))).to_agent()
        if name in BOARD_SKILLS:
            return (await getattr(self.bench, name)()).to_agent()
        return await skill_tools.call(self.bench, name, args)

    def _verified(self, name: str, args: dict, result: dict, held_before: str | None) -> bool:
        if not result.get("success"):
            return False
        if name == "pick_part":
            return result.get("holding") == args.get("label")
        if name == "place_in_bin":
            in_bin = (result.get("part") or {}).get("in_bin")
            kind = self._kind_of(held_before) if held_before else None
            return in_bin == (self.kind_to_bin.get(kind) if kind else args.get("bin"))
        return True

    def _after_result(self, frame: TaskFrame | None, name: str, args: dict, result: dict, interrupted: bool,
                      held_before: str | None) -> None:
        if frame is None or self.stack.find(frame.id) is None:
            return  # the frame went away meanwhile (reset, cancel)
        if frame.kind == "HOLD_BOARD" and (name in BOARD_SKILLS or (name == "park_arm" and frame.cursor.get("stage") == "parking")):
            self._board_result(frame, name, result, interrupted)
            return
        if self._verified(name, args, result, held_before):
            self._interrupted_streak = 0
            frame.attempts = 0
            if name == "place_in_bin" and held_before:
                # A part put away counts for sorting even when an interrupt was on top
                # (e.g. clearing the gripper before a delivery).
                sort = self._sort_frame()
                if sort is not None:
                    sort.cursor["done"] = sort.cursor.get("done", 0) + 1
                    if sort.cursor.get("current") == held_before:
                        sort.cursor["current"] = None
                    if sort is not frame:
                        self.stack.update(sort)
                self.metrics["parts_sorted"] += 1
            if frame.kind == "DELIVER_PART" and name == "deliver_to_hand":
                self.stack.update(frame)
                self._pop("done")
                self._say("Here you go.")
                self._recount()
                return
            self.stack.update(frame)
            self._recount()
            return
        if frame.kind == "SORT_KIT" and name == "pick_part" and not result.get("holding"):
            frame.cursor["current"] = None
        if interrupted:
            self._interrupted_streak += 1
            if self._interrupted_streak < MAX_INTERRUPTED_STREAK:
                self._notes.append("The last result was interrupted by a safety stop: re-check the scene before acting.")
                self.stack.update(frame)
                return
            # Interrupted again and again (e.g. a hand that keeps the gate tripping): count it as
            # a failed attempt, so the retry limit and the question apply instead of looping.
            self._log("warn", f"{name} interrupted {self._interrupted_streak} times in a row: counting it as a failure")
        self._interrupted_streak = 0
        if result.get("code") == "not_found":
            self._refresh_requested = "a part wasn't where I expected"
        if name == "park_arm" or result.get("code") in ("already_holding", "not_holding"):
            self.stack.update(frame)
            return
        frame.attempts += 1
        self.stack.update(frame)
        if result.get("retry_helps") and frame.attempts < 2:
            return  # the next turn retries once
        label = args.get("label") or result.get("holding") or "that part"
        why = CODES.get(result.get("code", "error"), "it failed")
        text = None
        if result.get("code") == "no_hand" and result.get("holding"):
            choices = ["ready, my hand is open", "put it in the bin"]
        else:
            choices = ["try again", "skip this part"]
        text = text or f"I couldn't {VERBS.get(name, name)} {label}: {why}. What should I do?"
        self._open_question(text, choices, {"item": args.get("label")})

    # ==== commands (§5.7): code only ========================================================

    async def on_command(self, text: str, source: str = "text") -> dict:
        text = (text or "").strip()
        question = self.question
        if question and text.isdigit() and 1 <= int(text) <= len(question["choices"]):
            text = question["choices"][int(text) - 1]  # "2" picks the second choice, as in the console
        kind, verb = classify_message(text, question_open=question is not None)
        if question is not None and kind == MessageKind.REQUEST:
            # §5.7: any non-control text while a question is open answers it. classify_message calls
            # text with no letters ("?", "1") a request, which left the question open and stuck.
            kind = MessageKind.ANSWER
        self._reply_started = time.monotonic()
        if kind == MessageKind.STOP:
            await self._user_stop()
        elif kind == MessageKind.CONTROL:
            await self._control(verb)
        elif kind == MessageKind.ANSWER:
            self._resolve_question(text, source)
        else:
            self._request(text, source)
        return {"accepted": True, "kind": str(kind), "verb": verb}

    async def _user_stop(self) -> None:
        if self.phase == Phase.ESTOPPED:
            self._say("Emergency-stopped. Say continue or reset.")
            return
        await self.bench.hold_motion("user")
        self.safety.state.user_paused = True
        self.pause_count += 1
        if self.phase != Phase.PAUSED:
            self._phase_before_pause = self.phase
            self._set_phase(Phase.PAUSED, "user said stop")
        self._say("Stopped. Say continue when ready.")

    async def _control(self, verb: str | None) -> None:
        if verb == "continue":
            self._continue()
        elif verb == "done":
            self._done()
        elif verb == "cancel":
            self._cancel()
        elif verb == "agree":
            self._agree()

    def _continue(self) -> None:
        if self.phase == Phase.ESTOPPED:
            self.safety.state.estop = False
            self.bus.publish(EventType.SAFETY, "orchestrator", {"state": "estop_cleared", "reason": "continue", "snapshot_jpeg": None})
        elif self.phase != Phase.PAUSED:
            self._say("I'm not paused." if self.phase in ACTIVE else "Nothing to continue.")
            return
        self.safety.state.user_paused = False
        if self.safety.state.motion_allowed:
            self.bench.release_motion()
        else:
            self._say("Waiting for the hand to leave the work area.")
        self._set_phase(self._phase_before_pause or Phase.SORTING, "continue")
        self._phase_before_pause = None
        self._sync_phase()
        self._say("Continuing.")
        self._poke()

    def _done(self) -> None:
        top = self.stack.top()
        if top is None or top.status != "waiting_user":
            self._say("Nothing to finish.")
            return
        if top.kind == "HOLD_BOARD":
            if top.cursor.get("stage") == "holding":
                top.cursor["stage"] = "returning"  # never let go before the person holds it again
                self.stack.update(top)
                self._say("Hold the board, then say let go.")
                return
            top.status = "active"  # "returning": they have it, so "let go" / "done" / Resume releases
            top.cursor["stage"] = "releasing"
            self.stack.update(top)
            self._say("Letting go.")
        else:
            self._pop("done")
        self._poke()

    def _cancel(self) -> None:
        frame = self.stack.top_interrupt()
        if self.question is not None:
            self._close_question()
        if frame is None:
            self._say("Nothing to cancel.")
            return
        if frame.kind == "HOLD_BOARD":
            if getattr(self.bench, "board_held", False) or frame.cursor.get("stage") in ("holding", "returning", "releasing"):
                if frame.cursor.get("stage") in ("returning", "releasing"):
                    return  # already on the way back to the person
                frame.cursor["stage"] = "returning"  # it's in the jaws: hand it back, don't drop it
                frame.status = "waiting_user"
                self.stack.update(frame)
                self._say("Hold the board, then say let go.")
                return
            self.safety.set_handover(False)
        self._pop("cancelled")
        self._say(f"Cancelled {frame.label()}.")
        self._poke()

    def _request(self, text: str, source: str) -> None:
        if self.phase in (Phase.IDLE, Phase.NEGOTIATING):
            self._user_goal = text
            self._need_contract = True
            self._say("Let me propose a split.")
            self._wake.set()
            return
        self.inbox.append({"text": text, "source": source})
        self._say("On it after this move." if self._skill_running else "On it.")
        self._poke()

    async def on_resume(self) -> None:
        top = self.stack.top()
        if top is not None and top.status == "waiting_user":
            self._done()
        else:
            self._continue()

    async def on_estop(self) -> None:
        await self.bench.hold_motion("estop")  # returns after bench.stop()
        self.safety.state.estop = True
        if self.phase not in (Phase.PAUSED, Phase.ESTOPPED):
            self._phase_before_pause = self.phase
        self._set_phase(Phase.ESTOPPED, "emergency stop")
        self.bus.publish(EventType.SAFETY, "orchestrator", {"state": "estop", "reason": "emergency stop", "snapshot_jpeg": None})

    async def on_reset(self) -> None:
        self.stack.clear()
        self.inbox.clear()
        if self.question is not None:
            self._close_question()
        self.recent.clear()
        self._notes.clear()
        self.contract = {"agreed": False, "robot_scope": "", "human_scope": "", "hooks": []}
        self.metrics = {"parts_sorted": 0, "tasks_done": 0}
        state = self.safety.state
        if state.estop:
            self.bus.publish(EventType.SAFETY, "orchestrator", {"state": "estop_cleared", "reason": "reset", "snapshot_jpeg": None})
        state.estop = state.user_paused = False
        self.safety.set_handover(False)
        if state.motion_allowed:
            self.bench.release_motion()
        self._phase_before_pause = self._phase_before_question = None
        self._user_goal = ""
        self._contract_goal = None
        self._need_turn0 = True
        self._dirty = False
        self._set_phase(Phase.NEGOTIATING, "reset")
        self._wake.set()

    # ==== questions ========================================================================

    def _open_question(self, text: str, choices: list[str], context: dict | None = None) -> None:
        if self.question is not None:
            self._close_question()
        self.question = {"id": f"q{next(_question_ids)}", "text": text, "choices": choices, "context": context or {}}
        self.bus.publish(EventType.QUESTION, "orchestrator", {"id": self.question["id"], "text": text, "choices": choices})
        self._say(text)
        if self.phase in (Phase.PAUSED, Phase.ESTOPPED):
            self._phase_before_question = self._phase_before_pause
            self._phase_before_pause = Phase.AWAITING_USER
        elif self.phase != Phase.AWAITING_USER:
            self._phase_before_question = self.phase
            self._set_phase(Phase.AWAITING_USER, "question open")

    def _close_question(self) -> dict | None:
        question, self.question = self.question, None
        if question is None:
            return None
        self.bus.publish(EventType.QUESTION, "orchestrator", {"id": question["id"], "resolved": True})
        back = self._phase_before_question or Phase.SORTING
        if self.phase == Phase.AWAITING_USER:
            self._set_phase(back, "question answered")
            self._sync_phase()
        elif self._phase_before_pause == Phase.AWAITING_USER:
            self._phase_before_pause = back
        self._phase_before_question = None
        return question

    def _resolve_question(self, text: str, source: str) -> None:
        question = self._close_question()
        if question is None:
            self._request(text, source)
            return
        if (question.get("context") or {}).get("kind") == "detect":
            self._resolve_detect_question(text)
            return
        if (question.get("context") or {}).get("board"):
            self._poke()  # "ready" / "try again": the HOLD_BOARD stage takes the next step
            return
        top = self.stack.top()
        if top is not None and top.attempts:
            top.attempts = 0
            self.stack.update(top)
        if "park" in text.lower():
            self._pending_call = ToolCall("park_arm", {})
            self._say("Parking the arm.")
            self._poke()
            return
        self.inbox.append({"text": text, "source": source, "answer_to": question["text"], "context": question["context"]})
        self._say("Got it.")
        self._poke()

    # ==== helpers ==========================================================================

    def _handover_gate(self, off: bool) -> None:
        """Explicitly switch the bubble gate off (True) or back on (False) for a handover."""
        if off != self._handover_active:
            self._handover_active = off
            self._log("info", "bubble gate OFF: handover in progress" if off else "bubble gate ON: handover over")
        self.safety.set_handover(off)

    def _pop(self, status: str) -> TaskFrame | None:
        if self._handover_active and (top := self.stack.top()) is not None and top.kind == "DELIVER_PART":
            self._handover_gate(False)
        frame = self.stack.pop(status)
        if frame is not None and status == "done":
            self.metrics["tasks_done"] += 1
        self._sync_phase()
        self._dirty = True
        return frame

    def _sync_phase(self) -> None:
        if self.phase not in ACTIVE:
            return
        top = self.stack.top()
        want = Phase.SORTING if top is None or top.kind == "SORT_KIT" else Phase.ASSISTING
        self._set_phase(want, f"top frame {top.label() if top else 'none'}")

    def _set_phase(self, to: Phase, reason: str) -> None:
        if to == self.phase:
            return
        self.bus.publish(EventType.PHASE, "orchestrator", {"from": str(self.phase), "to": str(to), "reason": reason})
        self.phase = to

    def _sort_complete(self) -> bool:
        return not self.world.items("unsorted") and self._holding() is None

    def _sort_frame(self) -> TaskFrame | None:
        return next((f for f in self.stack.frames() if f.kind == "SORT_KIT"), None)

    def _recount(self) -> None:
        """SORT_KIT total = parts sorted so far + parts still to sort (taken or handed ones drop out)."""
        frame = self._sort_frame()
        if frame is None:
            return
        current = frame.cursor.get("current")
        held = self.world.get(current) if current else None
        in_hand = 1 if held is not None and held.status == "held_by_gripper" else 0
        total = frame.cursor.get("done", 0) + len(self.world.items("unsorted")) + in_hand
        if frame.cursor.get("total") != total:
            frame.cursor["total"] = total
            self.stack.update(frame)

    def _holding(self) -> str | None:
        return getattr(self.bench, "held_label", None) if getattr(self.bench, "holding", False) else None

    def _kind_of(self, label: str | None) -> str | None:
        if not label:
            return None
        item = self.world.get(label)
        kind = item.kind if item is not None else label.split("_", 1)[0]
        return kind if kind in self.kind_to_bin else None

    async def _context(self) -> PlannerContext:
        frames = self.stack.frames()
        notes, self._notes = self._notes, []
        return PlannerContext(
            phase=str(self.phase),
            top=frames[0].to_dict() if frames else None,
            paused=[f.to_dict() for f in frames[1:]],
            inventory=[{"id": i.id, "kind": i.kind, "status": i.status, "box_2d": i.box_2d} for i in self.world.items()],
            holding=self._holding(),
            bins=self.bench.bins(),
            recent=list(self.recent),
            inbox=list(self.inbox),
            question=self.question,
            notes=notes,
            scene_jpeg=await self._scene_jpeg() if self.planner.needs_image else None,
        )

    async def _survey(self) -> tuple[bytes | None, bytes | None]:
        """Rise to the high look pose (out of the phone's view), then the scene image and the
        wrist camera's view from above, for detection. Motion still obeys the gate."""
        wrist = None
        if self.planner.needs_image and hasattr(self.bench, "survey") and not self.bench.holding:
            try:
                async with self.bench_lock:
                    await self.bench.survey()
                frame = await self.bench.wrist_frame()
                wrist = await asyncio.to_thread(encode_scene, frame, self.image_max_px, self.image_quality)
            except Exception as error:
                self._log("warn", f"survey: {error}")
        return await self._scene_jpeg(), wrist

    async def _scene_jpeg(self) -> bytes | None:
        if not self.planner.needs_image:
            return None
        try:
            frame = await self.bench.scene_frame()
            return await asyncio.to_thread(encode_scene, frame, self.image_max_px, self.image_quality)
        except Exception as error:
            self._log("warn", f"scene frame: {error}")
            return None

    async def _refresh_revision(self) -> None:
        now = time.monotonic()
        if now - self._revision_ts < 1.0 or not hasattr(self.bench, "revision"):
            return
        self._revision_ts = now
        try:
            self._revision = int(await self.bench.revision())
        except Exception:
            pass

    def _say(self, text: str) -> None:
        if not text:
            return
        now = time.monotonic()
        if now - self._said.get(text, -1e9) < REPEAT_WINDOW_S:
            self._log("info", f"not repeating: {text}")  # a loop somewhere must not make the robot nag
            return
        self._said = {t: ts for t, ts in self._said.items() if now - ts < REPEAT_WINDOW_S}
        self._said[text] = now
        self._note_reply()
        self.bus.publish(EventType.CHAT, "orchestrator", {"role": "robot", "text": text, "source": None})

    def _note_reply(self) -> None:
        if self._reply_started is None:
            return
        ms = round((time.monotonic() - self._reply_started) * 1000)
        self._reply_started = None
        self._reply_samples = (self._reply_samples + [ms])[-50:]
        self.bus.publish(EventType.METRIC, "orchestrator", {"name": "reply_ms", "value": ms})

    def _log(self, level: str, text: str) -> None:
        self.bus.publish(EventType.LOG, "orchestrator", {"level": level, "text": text})

    # ==== the HUD snapshot (§5.10) ==========================================================

    def get_state(self) -> dict:
        budget = getattr(self.planner, "budget", None)
        samples = self._reply_samples
        logs = [f"{time.strftime('%H:%M:%S', time.localtime(e.ts))} {e.payload.get('text', '')}"
                for e in self.bus.recent(20, {EventType.LOG})]
        return {
            "phase": str(self.phase),
            "rua_revision": self._revision,
            "latency_ms": self.planner.last_ms,
            "safety": self.safety.state.to_dict(),
            "contract": dict(self.contract),
            "task_stack": [f.to_dict() for f in self.stack.frames()],
            "inventory": [i.to_dict() for i in self.world.items()],
            "holding": self._holding() or ("board" if getattr(self.bench, "board_held", False) else None),
            "question": {k: self.question[k] for k in ("id", "text", "choices")} if self.question else None,
            "metrics": {
                "parts_sorted": self.metrics["parts_sorted"],
                "tasks_done": self.metrics["tasks_done"],
                "safety_trips": self.safety.state.trips,
                "reply_ms_last": samples[-1] if samples else None,
                "reply_ms_avg": round(sum(samples) / len(samples)) if samples else None,
                "model_calls": self.planner.calls,
                "est_cost_usd": round(budget.session_usd, 4) if budget else 0.0,
            },
            "logs": logs,
        }
