"""Stand-ins for other streams' pieces, so Stream A runs and is testable on its own.

Each one is used only while the real module is missing (see app/main.py), and has the same
surface as the real thing in AGENTS.md:

- `ensure_motion_gate(bench)`: W1's motion gate (§5.3), attached at runtime when `bench`
  has no `hold_motion` yet. Does nothing once W1's gate lands.
- `SimpleWorld`: W2's WorldState (§5.5, §5.12), minimal but following the same transitions.
- `NullSafety`: W2's SafetyGate (§5.9, §5.12) without a hand detector: `inject()` only,
  plus `latest_jpeg()` with the inventory drawn on the scene.
- `mock_detections(bench)`: "detect_items" for MockBenchMate, from its own item list.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from app.contracts import EventBus, EventType, InventoryItem, SafetyState, is_valid_status

# ---- W1: motion gate ----------------------------------------------------------------------

# The motion-sending primitives of skills/arm.py that must wait for the gate (§5.3).
GATED_ARM_METHODS = ("move_to", "move_delta", "rotate_delta", "move_along_tool", "lift", "unstick",
                     "gripper", "open", "close", "home", "rest")


def ensure_motion_gate(bench, log: Callable[[str], None] = print) -> bool:
    """Give `bench` hold_motion / release_motion / motion_held / revision if it lacks them.

    Wraps each arm primitive on this instance (the mock's `_work`) to `await gate.wait()`
    first, so a held skill blocks at its next primitive, as W1's gate will. Returns True
    when the fallback was attached.
    """
    if hasattr(bench, "hold_motion"):
        return False
    gate = asyncio.Event()
    gate.set()
    moves = [0]

    def wrap(owner, name: str) -> None:
        original = getattr(owner, name)

        async def gated(*args, **kwargs):
            await gate.wait()
            moves[0] += 1
            return await original(*args, **kwargs)

        setattr(owner, name, gated)

    arm = getattr(bench, "arm", None)
    if arm is not None:
        for name in GATED_ARM_METHODS:
            if hasattr(arm, name):
                wrap(arm, name)
    elif hasattr(bench, "_work"):
        wrap(bench, "_work")

    async def hold_motion(reason: str):
        gate.clear()
        bench.motion_held = True
        bench.hold_reason = reason
        return await bench.stop()

    def release_motion() -> None:
        bench.motion_held = False
        bench.hold_reason = None
        gate.set()

    async def revision() -> int:
        return moves[0]

    bench.hold_motion = hold_motion
    bench.release_motion = release_motion
    bench.revision = revision
    bench.motion_held = False
    bench.hold_reason = None
    log("motion gate: using the app/standins.py fallback until W1's hold_motion lands")
    return True


# ---- W2: world state ----------------------------------------------------------------------

MATCH_RADIUS = 80  # on the 0-1000 scale (§5.5)
NEVER_MISSING = ("sorted:", "handed_to_human", "held_by_gripper")


def _centre(box: list[int]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class SimpleWorld:
    """Stream B inventory (§5.5). Only this object changes items; every change is published."""

    def __init__(self, bus: EventBus, path: Path = Path("data/world_state.json")) -> None:
        self.bus = bus
        self.path = Path(path)
        self.needs_reconcile = False
        self._items: dict[str, InventoryItem] = {}
        self._counters: dict[str, int] = {}

    # ---- queries
    def items(self, status: str | None = None, kind: str | None = None) -> list[InventoryItem]:
        return [i for i in self._items.values()
                if (status is None or i.status == status) and (kind is None or i.kind == kind)]

    def get(self, item_id: str) -> InventoryItem | None:
        return self._items.get(item_id)

    # ---- changes
    def init_from_detections(self, detections: list[dict]) -> list[InventoryItem]:
        self._items.clear()  # a new session; ids keep counting, so none is reused
        return [self._new(d, "seen at the start") for d in detections]

    def reconcile(self, detections: list[dict], *, hand_trip_since_last: bool) -> list[InventoryItem]:
        changed: list[InventoryItem] = []
        unmatched = list(detections)
        for item in [i for i in self._items.values() if i.status == "unsorted"]:
            candidates = [d for d in unmatched if d["kind"] == item.kind and item.box_2d]
            best = min(candidates, key=lambda d: math.dist(_centre(d["box_2d"]), _centre(item.box_2d)), default=None)
            if best is not None and math.dist(_centre(best["box_2d"]), _centre(item.box_2d)) <= MATCH_RADIUS:
                unmatched.remove(best)
                if best["box_2d"] != item.box_2d:
                    item.box_2d = list(best["box_2d"])
                    self._change(item, item.status, "moved slightly")
                continue
            status, why = ("taken_by_human", "gone after a hand was in the zone") if hand_trip_since_last else ("missing", "gone, no hand seen")
            changed.append(self._change(item, status, why))
        changed += [self._new(d, "new on the table") for d in unmatched]
        self.needs_reconcile = False
        return changed

    def apply_skill_result(self, tool: str, args: dict, result: dict) -> None:
        if not isinstance(result, dict) or "success" not in result:
            return
        label = args.get("label")
        held = next(iter(self.items("held_by_gripper")), None)
        if tool in ("pick_part", "deliver_to_hand"):
            item = self.get(label) if label else None
            if tool == "deliver_to_hand" and args.get("target") is None:
                item = held
            if result["success"] and tool == "deliver_to_hand" and item:
                self._position(item, result)
                self._change(item, "handed_to_human", "put in the person's hand")
            elif result.get("holding") and item and result["holding"] == item.id:
                self._position(item, result)
                if item.status != "held_by_gripper":
                    self._change(item, "held_by_gripper", "picked")
            elif not result.get("holding") and held:
                self._change(held, "unsorted", f"{tool} failed: {result.get('code')}")
        elif tool == "place_in_bin" and result["success"] and held:
            bin_name = (result.get("part") or {}).get("in_bin") or args.get("bin")
            self._change(held, f"sorted:{bin_name}", "placed")

    def set_status(self, item_id: str, status: str, reason: str) -> None:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"no item {item_id!r}")
        if not is_valid_status(status):
            raise ValueError(f"bad item status {status!r}")
        self._change(item, status, reason)

    def annotate(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        for item in list(self._items.values()):
            if not item.box_2d or item.status != "unsorted":
                continue
            y0, x0, y1, x1 = item.box_2d
            p0, p1 = (int(x0 * w / 1000), int(y0 * h / 1000)), (int(x1 * w / 1000), int(y1 * h / 1000))
            cv2.rectangle(frame_bgr, p0, p1, (0, 200, 255), 1)
            cv2.putText(frame_bgr, item.id, (p0[0], max(10, p0[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)

    # ---- internals
    def _new(self, detection: dict, why: str) -> InventoryItem:
        kind = detection["kind"]
        self._counters[kind] = self._counters.get(kind, 0) + 1
        item = InventoryItem(f"{kind}_{self._counters[kind]:02d}", kind, box_2d=list(detection["box_2d"]), note=why)
        self._items[item.id] = item
        self._publish(item, None, why)
        return item

    def _change(self, item: InventoryItem, status: str, why: str) -> InventoryItem:
        before = item.status
        item.status, item.note = status, why
        item.updated_ts = time.time()
        self._publish(item, before, why)
        return item

    def _position(self, item: InventoryItem, result: dict) -> None:
        position = (result.get("part") or {}).get("position_mm")
        if position:
            item.table_mm = [int(position[0]), int(position[1])]

    def _publish(self, item: InventoryItem, before: str | None, why: str) -> None:
        self.bus.publish(EventType.INVENTORY, "world", {"item": item.to_dict(), "from": before, "reason": why})
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([i.to_dict() for i in self._items.values()], indent=1))
            os.replace(tmp, self.path)
        except OSError:
            pass


# ---- W2: safety gate ----------------------------------------------------------------------


class NullSafety:
    """SafetyGate surface without a hand detector. `inject()` fakes a hand (tests, /debug/hand)."""

    def __init__(self, bench, bus: EventBus, world, zones: dict, settings: dict) -> None:
        self.bench = bench
        self.bus = bus
        self.world = world
        self.state = SafetyState()
        self.fps = float(settings.get("hud", {}).get("video_fps", 10))
        self._jpeg: bytes | None = None
        self._tasks: set[asyncio.Task] = set()

    async def run(self) -> None:
        warned = False
        while True:
            try:
                frame = self._annotate(await self.bench.scene_frame())  # on the loop: reads the inventory
                self._jpeg = await asyncio.to_thread(self._encode, frame)  # in a thread: CPU only
            except Exception as error:  # never raises (§5.12)
                if not warned:
                    warned = True
                    self.bus.publish(EventType.LOG, "safety", {"level": "warn", "text": f"scene frame: {error}"})
            await asyncio.sleep(1 / self.fps)

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        """Draw the inventory and gate badge. Runs on the event loop: the inventory changes there,
        so reading it from a worker thread races ("dictionary changed size during iteration")."""
        frame = frame.copy()
        if hasattr(self.world, "annotate"):
            self.world.annotate(frame)
        colour = (0, 0, 255) if not self.state.motion_allowed else (0, 200, 0)
        label = "HAND - HELD" if self.state.hand_in_zone else ("HELD" if not self.state.motion_allowed else "CLEAR")
        cv2.putText(frame, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        return frame

    @staticmethod
    def _encode(frame: np.ndarray) -> bytes:
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return jpeg.tobytes() if ok else b""

    def inject(self, hand_in_zone: bool) -> None:
        task = asyncio.get_running_loop().create_task(self.set_hand(hand_in_zone))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def set_hand(self, hand_in_zone: bool) -> None:
        if hand_in_zone and not self.state.hand_in_zone:
            self.state.hand_in_zone = True
            self.state.trips += 1
            await self.bench.hold_motion("hand")
            self.bus.publish(EventType.SAFETY, "safety", {"state": "trip", "reason": "hand in the arm zone (injected)", "snapshot_jpeg": None})
        elif not hand_in_zone and self.state.hand_in_zone:
            self.state.hand_in_zone = False
            if self.state.motion_allowed:
                self.bench.release_motion()
            self.bus.publish(EventType.SAFETY, "safety", {"state": "clear", "reason": "hand left (injected)", "snapshot_jpeg": None})
            self.world.needs_reconcile = True

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    def set_handover(self, allowed: bool) -> None:
        self.state.handover_allowed = allowed


# ---- mock-mode detection ------------------------------------------------------------------


def mock_detections(bench, half_size_px: int = 18) -> list[dict]:
    """detect_items for MockBenchMate: its loose (unsorted) items as 0-1000 boxes."""
    from stubs.mock_robot import HEIGHT, WIDTH

    detections = []
    for item in bench.items:
        if item.status != "unsorted":
            continue
        u, v = item.pixel
        detections.append({"kind": item.kind, "box_2d": [
            round((v - half_size_px) / HEIGHT * 1000), round((u - half_size_px) / WIDTH * 1000),
            round((v + half_size_px) / HEIGHT * 1000), round((u + half_size_px) / WIDTH * 1000),
        ]})
    return detections
