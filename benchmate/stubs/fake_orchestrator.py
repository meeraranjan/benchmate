"""Fake orchestrator: drive the HUD and API with no robot, no Gemini and no camera.

    cd benchmate && python -m stubs.fake_orchestrator      # then open http://127.0.0.1:8000

It honours the §5.11 Bridge, routes messages with the real classify_message(), and plays a
pretend sorting run so the chat, event stream, safety badge and video all have something
to show. Try: "agree", "pass me a motor", "stop", "continue", the E-stop, /debug/hand.
"""

from __future__ import annotations

import asyncio
import random
import time

from app.api.routes import Bridge, create_app
from app.contracts import (
    KIND_TO_BIN, EventBus, EventType, InventoryItem, MessageKind, Phase, SafetyState,
    TaskFrame, classify_message,
)

try:
    import cv2
    import numpy as np
except ImportError:  # video stays blank without OpenCV; everything else works
    cv2 = None


class FakeOrchestrator:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.safety = SafetyState()
        self._loop_task: asyncio.Task | None = None
        self._new_session()

    # ---- state --------------------------------------------------------------------------

    def _new_session(self) -> None:
        self.phase = Phase.NEGOTIATING
        self._before_pause = Phase.NEGOTIATING
        self.stack: list[TaskFrame] = []  # top last
        self.question: dict | None = None
        self.holding: str | None = None
        self.contract = {
            "agreed": False,
            "robot_scope": "Sort motors, wheels and tools into bins",
            "human_scope": "Wiring on the green perfboard (right side)",
            "hooks": ["pass me <part>", "hold my board", "stop"],
        }
        kinds = ["motor", "motor", "wheel", "wheel", "tool"]
        self.inventory = [InventoryItem(f"{k}_{i:02d}", k) for i, k in enumerate(kinds, 1)]
        self.metrics = {"parts_sorted": 0, "tasks_done": 0, "safety_trips": 0,
                        "reply_ms_last": 0, "reply_ms_avg": 0, "model_calls": 0}

    def get_state(self) -> dict:
        return {
            "phase": str(self.phase),
            "rua_revision": 42,
            "latency_ms": random.randint(900, 2200),
            "safety": self.safety.to_dict(),
            "contract": self.contract,
            "task_stack": [f.to_dict() for f in reversed(self.stack)],
            "inventory": [i.to_dict() for i in self.inventory],
            "holding": self.holding,
            "question": self.question,
            "metrics": self.metrics,
            "logs": [],
        }

    def _set_phase(self, to: Phase, reason: str) -> None:
        if to != self.phase:
            self.bus.publish(EventType.PHASE, "orchestrator", {"from": str(self.phase), "to": str(to), "reason": reason})
            self.phase = to

    def _say(self, text: str) -> None:
        self.bus.publish(EventType.CHAT, "orchestrator", {"role": "robot", "text": text, "source": None})

    # ---- bridge callbacks ---------------------------------------------------------------

    async def on_command(self, text: str, source: str) -> dict:
        kind, verb = classify_message(text, question_open=self.question is not None)
        if kind == MessageKind.STOP:
            self._pause("user said stop")
        elif kind == MessageKind.CONTROL:
            self._control(verb)
        elif kind == MessageKind.ANSWER:
            q, self.question = self.question, None
            self.bus.publish(EventType.QUESTION, "orchestrator", {"id": q["id"], "resolved": True})
            self._say(f"Got it: {text}.")
        else:
            self._say("On it after this move.")
            asyncio.get_running_loop().call_later(1.5, self._request, text)
        return {"accepted": True, "kind": str(kind), "verb": verb}

    async def on_resume(self) -> None:
        self._control("continue")

    async def on_estop(self) -> None:
        await asyncio.sleep(0.2)  # pretend bench.stop()
        self.safety.estop = True
        if self.phase not in (Phase.PAUSED, Phase.ESTOPPED):
            self._before_pause = self.phase
        self._set_phase(Phase.ESTOPPED, "emergency stop")
        self.bus.publish(EventType.SAFETY, "orchestrator", {"state": "estop", "reason": "E-stop button", "snapshot_jpeg": None})

    async def on_reset(self) -> None:
        await asyncio.sleep(1.0)  # pretend detect_items()
        self.safety = SafetyState()
        self._new_session()
        self.bus.publish(EventType.PHASE, "orchestrator", {"from": "IDLE", "to": str(self.phase), "reason": "reset"})
        self.bus.publish(EventType.CONTRACT, "orchestrator", self.contract)
        self._say("New session. I see 2 motors, 2 wheels and a screwdriver. Shall I sort them?")

    def on_debug_hand(self, in_zone: bool) -> None:
        self.safety.hand_in_zone = in_zone
        if in_zone:
            self.safety.trips += 1
            self.metrics["safety_trips"] = self.safety.trips
        state = "trip" if in_zone else "clear"
        self.bus.publish(EventType.SAFETY, "safety", {"state": state, "reason": "debug inject", "snapshot_jpeg": None})

    # ---- behaviour ----------------------------------------------------------------------

    def _pause(self, reason: str) -> None:
        self.safety.user_paused = True
        if self.phase not in (Phase.PAUSED, Phase.ESTOPPED):
            self._before_pause = self.phase
        self._set_phase(Phase.PAUSED, reason)
        self._say("Stopped. Say \"continue\" when ready.")

    def _control(self, verb: str | None) -> None:
        if verb == "continue":
            if self.phase not in (Phase.PAUSED, Phase.ESTOPPED):
                return self._say("I'm not paused.")
            if self.safety.estop:
                self.safety.estop = False
                self.bus.publish(EventType.SAFETY, "orchestrator", {"state": "estop_cleared", "reason": "resume", "snapshot_jpeg": None})
            self.safety.user_paused = False
            self._set_phase(self._before_pause, "resume")
            self._say("Continuing.")
        elif verb == "agree" and not self.contract["agreed"]:
            self.contract["agreed"] = True
            self.bus.publish(EventType.CONTRACT, "orchestrator", self.contract)
            self._push(TaskFrame("SORT_KIT", cursor={"done": 0, "total": len(self.inventory), "current": None}))
            self._set_phase(Phase.SORTING, "contract agreed")
            self._say("Deal. Sorting now; ask me for a part any time.")
            if self._loop_task is None or self._loop_task.done():
                self._loop_task = asyncio.create_task(self._work())
        elif verb == "cancel" and self.stack and self.stack[-1].kind != "SORT_KIT":
            self._pop("cancelled")
            self._say("Cancelled.")
        else:
            self._say("Nothing to do for that right now.")

    def _request(self, text: str) -> None:
        if "motor" in text.lower() or "wheel" in text.lower():
            kind = "motor" if "motor" in text.lower() else "wheel"
            self._push(TaskFrame("DELIVER_PART", args={"kind": kind}, source_text=text))
            self._set_phase(Phase.ASSISTING, "interrupt")
        else:
            self.question = {"id": f"q{int(time.time())}", "text": "Which part do you mean?", "choices": ["motor", "wheel", "screwdriver"]}
            self.bus.publish(EventType.QUESTION, "orchestrator", self.question)

    def _push(self, frame: TaskFrame) -> None:
        if self.stack:
            self.stack[-1].status = "paused"
            self.bus.publish(EventType.TASK, "planner", {"op": "update", "frame": self.stack[-1].to_dict()})
        frame.status = "active"
        self.stack.append(frame)
        self.bus.publish(EventType.TASK, "planner", {"op": "push", "frame": frame.to_dict()})

    def _pop(self, status: str) -> None:
        frame = self.stack.pop()
        frame.status = status
        self.bus.publish(EventType.TASK, "planner", {"op": "pop", "frame": frame.to_dict()})
        if self.stack:
            self.stack[-1].status = "active"
            self.bus.publish(EventType.TASK, "planner", {"op": "update", "frame": self.stack[-1].to_dict()})

    def _item_status(self, item: InventoryItem, status: str, reason: str) -> None:
        old, item.status, item.note, item.updated_ts = item.status, status, reason, time.time()
        self.bus.publish(EventType.INVENTORY, "world", {"item": item.to_dict(), "from": old, "reason": reason})

    async def _skill(self, tool: str, args: dict, seconds: float) -> bool:
        while not self.safety.motion_allowed:  # the motion gate
            await asyncio.sleep(0.1)
        self.bus.publish(EventType.SKILL, "orchestrator", {"phase": "start", "tool": tool, "args": args, "result": None, "ms": None})
        t0 = time.monotonic()
        await asyncio.sleep(seconds)
        while not self.safety.motion_allowed:
            await asyncio.sleep(0.1)
        ok = random.random() > 0.1
        result = {"success": ok, "code": "ok" if ok else "grasp_missed", "detail": "", "holding": args.get("item") if ok and tool != "place_part" else None}
        self.bus.publish(EventType.SKILL, "orchestrator", {"phase": "result", "tool": tool, "args": args, "result": result, "ms": int((time.monotonic() - t0) * 1000)})
        return ok

    async def _work(self) -> None:
        while self.stack:
            top = self.stack[-1]
            if top.kind == "DELIVER_PART":
                item = next((i for i in self.inventory if i.kind == top.args["kind"] and i.status == "unsorted"), None)
                if item and await self._skill("deliver_part", {"item": item.id}, 3.0):
                    self._item_status(item, "handed_to_human", "delivered")
                    self._say(f"Here's a {item.kind}.")
                self._pop("done")
                self.metrics["tasks_done"] += 1
                self._set_phase(Phase.SORTING, "back to sorting")
                continue
            item = next((i for i in self.inventory if i.status == "unsorted"), None)
            if item is None:
                self._pop("done")
                self._set_phase(Phase.DONE, "all sorted")
                self._say("All sorted.")
                return
            top.cursor["current"] = item.id
            if await self._skill("pick_part", {"item": item.id}, 2.5):
                self._item_status(item, "held_by_gripper", "picked")
                if await self._skill("place_part", {"item": item.id, "bin": KIND_TO_BIN[item.kind]}, 1.5):
                    self._item_status(item, f"sorted:{KIND_TO_BIN[item.kind]}", "placed")
                    top.cursor["done"] += 1
                    self.metrics["parts_sorted"] += 1
            self.bus.publish(EventType.TASK, "planner", {"op": "update", "frame": top.to_dict()})

    def latest_jpeg(self) -> bytes | None:
        if cv2 is None:
            return None
        img = np.full((360, 640, 3), 30, np.uint8)
        colour = (0, 0, 255) if self.safety.estop else (0, 190, 255) if not self.safety.motion_allowed else (90, 200, 90)
        cv2.putText(img, f"FAKE CAMERA  {self.phase}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        cv2.putText(img, time.strftime("%H:%M:%S"), (20, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        x = int(320 + 200 * np.sin(time.time()))
        cv2.circle(img, (x, 190), 18, colour, -1)
        return cv2.imencode(".jpg", img)[1].tobytes()


def build():
    bus = EventBus()
    fake = FakeOrchestrator(bus)
    bridge = Bridge(
        get_state_fn=fake.get_state,
        get_frame_fn=fake.latest_jpeg,
        on_command_fn=fake.on_command,
        on_resume_fn=fake.on_resume,
        on_estop_fn=fake.on_estop,
        on_reset_fn=fake.on_reset,
        on_debug_hand_fn=fake.on_debug_hand,
    )
    return create_app(bridge, bus), fake


if __name__ == "__main__":
    import uvicorn

    app, _ = build()
    uvicorn.run(app, host="127.0.0.1", port=8000)
