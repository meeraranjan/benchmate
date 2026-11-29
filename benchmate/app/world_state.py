"""Stream B: the spatial inventory. Where every part is, as the robot believes it.

Only `WorldState` changes items (AGENTS.md 5.5). Every change publishes an INVENTORY event
(5.6) and rewrites `data/world_state.json`. Statuses:

    unsorted -> held_by_gripper -> sorted:<bin>          (pick, then place)
                                -> handed_to_human        (deliver)
                                -> unsorted               (a failure that leaves nothing held)
    unsorted -> taken_by_human | missing                  (reconcile: gone with / without a hand trip)
    any      -> any                                       (set_status: Gemini's update_item)

Ids are `<kind>_<NN>`, counted per kind and never reused while this object lives, even across a
`/reset` (`init_from_detections` clears the items but keeps counting).

What the orchestrator passes in (AGENTS.md 5.15):
- `apply_skill_result(tool, args, result)` after every skill call; `result` is
  `SkillResult.to_agent()`. `args["label"]` is the inventory id for `pick_part` and for
  `deliver_to_hand` with a target. `deliver_to_hand` without a target and `place_in_bin` act on
  the `held_by_gripper` item.
- `reconcile(detections, hand_trip_since_last=...)` after a safety trip clears. Detections are
  `{"kind", "box_2d"}` on the 0-1000 scene scale; `[]` means "the table is really empty", never
  "detection failed" (the orchestrator skips reconcile then).

Threading: `annotate()` and every other method run on the event loop. Nothing here is
thread-safe, by design: the inventory only changes on the loop (5.15).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from app.contracts import KIND_TO_BIN, EventBus, EventType, InventoryItem, is_valid_status

MATCH_RADIUS = 80  # reconcile: max box-centre distance on the 0-1000 scale (5.5)
# Never marked missing by reconcile: the robot knows where these are, or they left the table (5.5).
NEVER_MISSING_PREFIXES = ("sorted:", "handed_to_human", "held_by_gripper")
_DRAWN = {"unsorted": (0, 200, 255), "held_by_gripper": (255, 160, 0)}  # BGR per drawn status


def box_centre(box: list[int] | list[float]) -> tuple[float, float]:
    """Centre (y, x) of a [ymin, xmin, ymax, xmax] box."""
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class WorldState:
    def __init__(self, bus: EventBus, path: Path = Path("data/world_state.json")) -> None:
        self.bus = bus
        self.path = Path(path)
        self.needs_reconcile = False
        self._items: dict[str, InventoryItem] = {}
        self._last_id: dict[str, int] = {}   # per kind; only ever goes up

    # ---- queries -------------------------------------------------------------------------

    def items(self, status: str | None = None, kind: str | None = None) -> list[InventoryItem]:
        """Items in creation order, optionally filtered by exact status and kind."""
        return [i for i in self._items.values()
                if (status is None or i.status == status) and (kind is None or i.kind == kind)]

    def get(self, item_id: str) -> InventoryItem | None:
        return self._items.get(item_id)

    def held(self) -> InventoryItem | None:
        """The item in the gripper, if the inventory thinks there is one."""
        return next(iter(self.items("held_by_gripper")), None)

    # ---- turn 0 --------------------------------------------------------------------------

    def init_from_detections(self, detections: list[dict]) -> list[InventoryItem]:
        """A new session: forget all items, then one `unsorted` item per detection."""
        self._items.clear()
        self.needs_reconcile = False
        created = [self._new(d, "seen at the start") for d in self._valid(detections)]
        self._save()
        return created

    # ---- skill results -------------------------------------------------------------------

    def apply_skill_result(self, tool: str, args: dict, result: dict) -> None:
        """Update the inventory from one skill call's `to_agent()` result (5.5, 5.15)."""
        if not isinstance(result, dict) or "success" not in result:
            return
        args = args or {}
        success = bool(result["success"])
        holding = result.get("holding")
        held = self.held()

        if tool == "deliver_to_hand" and success:
            item = held if args.get("target") is None else self.get(args.get("label") or "")
            item = item or held
            if item is not None:
                self._position(item, result)
                self._change(item, "handed_to_human", "put in the person's hand")
        elif tool == "place_in_bin" and success:
            if held is not None:
                bin_name = (result.get("part") or {}).get("in_bin") or args.get("bin")
                if bin_name:
                    self._position(held, result)
                    self._change(held, f"sorted:{bin_name}", "placed")
        elif holding and self.get(holding) is not None:
            # The gripper holds a known item (a pick, or a deliver with a target that grasped
            # but didn't hand over). The result is the truth about which one.
            item = self.get(holding)
            if tool == "pick_part" or item.status != "held_by_gripper":
                self._position(item, result)
            if held is not None and held is not item:
                self._change(held, "unsorted", f"{tool}: the gripper holds {holding} instead")
            if item.status != "held_by_gripper":
                self._change(item, "held_by_gripper", "picked")
        elif not success and not holding and held is not None:
            # Any failure that leaves the gripper empty: the part is back on the table somewhere.
            self._change(held, "unsorted", f"{tool} failed ({result.get('code')}), nothing held")
        self._save()

    # ---- corrections ---------------------------------------------------------------------

    def set_status(self, item_id: str, status: str, reason: str) -> None:
        """Gemini's `update_item` (any -> any, with a reason). KeyError / ValueError on bad input."""
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"no item {item_id!r}; known: {', '.join(self._items) or 'none'}")
        if not isinstance(status, str) or not is_valid_status(status):
            raise ValueError(f"bad item status {status!r}")
        if status != item.status:
            self._change(item, status, reason or "corrected")
            self._save()

    # ---- reconcile after a hand trip -----------------------------------------------------

    def reconcile(self, detections: list[dict], *, hand_trip_since_last: bool) -> list[InventoryItem]:
        """Match a fresh detection pass against the `unsorted` items (5.5). Returns changed items.

        - Pairs are matched by kind and nearest box centre, at most MATCH_RADIUS apart, closest
          pairs first, each detection used once.
        - A matched item takes the new box (a part nudged a little).
        - An unmatched `unsorted` item is gone: `taken_by_human` if a hand trip happened since the
          last reconcile, otherwise `missing`. Sorted, held and handed items are never touched.
        - An unmatched detection is a new `unsorted` item.
        """
        detections = self._valid(detections)
        candidates = [i for i in self.items("unsorted") if i.box_2d]
        pairs = sorted(
            (math.dist(box_centre(d["box_2d"]), box_centre(item.box_2d)), n, item.id)
            for n, d in enumerate(detections)
            for item in candidates
            if d["kind"] == item.kind
        )
        matched_items: set[str] = set()
        used: set[int] = set()
        changed: list[InventoryItem] = []
        for dist, n, item_id in pairs:
            if dist > MATCH_RADIUS:
                break
            if n in used or item_id in matched_items:
                continue
            used.add(n)
            matched_items.add(item_id)
            item = self._items[item_id]
            box = [int(v) for v in detections[n]["box_2d"]]
            if box != item.box_2d:
                item.box_2d = box
                changed.append(self._change(item, item.status, "moved slightly"))

        for item in candidates:
            if item.id in matched_items:
                continue
            if hand_trip_since_last:
                changed.append(self._change(item, "taken_by_human", "gone after a hand came near the arm"))
            else:
                changed.append(self._change(item, "missing", "gone, and no hand was seen"))

        changed += [self._new(d, "new on the table") for n, d in enumerate(detections) if n not in used]
        self.needs_reconcile = False
        self._save()
        return changed

    # ---- overlay -------------------------------------------------------------------------

    def annotate(self, frame_bgr: np.ndarray) -> None:
        """Draw each unsorted / held item's last box and id, in place. On the loop; cheap."""
        if frame_bgr is None:
            return
        h, w = frame_bgr.shape[:2]
        for item in self._items.values():
            colour = _DRAWN.get(item.status)
            if colour is None or not item.box_2d:
                continue
            y0, x0, y1, x1 = item.box_2d
            p0 = (int(x0 * w / 1000), int(y0 * h / 1000))
            p1 = (int(x1 * w / 1000), int(y1 * h / 1000))
            cv2.rectangle(frame_bgr, p0, p1, colour, 2 if item.status == "held_by_gripper" else 1)
            cv2.putText(frame_bgr, item.id, (p0[0], max(12, p0[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)

    # ---- internals -----------------------------------------------------------------------

    def _valid(self, detections) -> list[dict]:
        """Detections with a known kind and a 4-number box; others are logged and dropped."""
        good = []
        for d in detections or []:
            try:
                kind, box = d["kind"], [int(round(float(v))) for v in d["box_2d"]]
                if kind not in KIND_TO_BIN or len(box) != 4:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                self.bus.publish(EventType.LOG, "world", {"level": "warn", "text": f"ignored detection {d!r}"})
                continue
            good.append({"kind": kind, "box_2d": box})
        return good

    def _new(self, detection: dict, why: str) -> InventoryItem:
        kind = detection["kind"]
        self._last_id[kind] = self._last_id.get(kind, 0) + 1
        item = InventoryItem(f"{kind}_{self._last_id[kind]:02d}", kind, box_2d=list(detection["box_2d"]), note=why)
        self._items[item.id] = item
        self._publish(item, None, why)
        return item

    def _change(self, item: InventoryItem, status: str, why: str) -> InventoryItem:
        before = item.status
        item.status, item.note, item.updated_ts = status, why, time.time()
        self._publish(item, before, why)
        return item

    @staticmethod
    def _position(item: InventoryItem, result: dict) -> None:
        position = (result.get("part") or {}).get("position_mm")
        if position and len(position) >= 2:
            item.table_mm = [int(round(position[0])), int(round(position[1]))]

    def _publish(self, item: InventoryItem, before: str | None, why: str) -> None:
        self.bus.publish(EventType.INVENTORY, "world", {"item": item.to_dict(), "from": before, "reason": why})

    def _save(self) -> None:
        """Atomic rewrite of the JSON file; a disk error never breaks the app."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"items": [i.to_dict() for i in self._items.values()],
                                       "last_id": self._last_id}, indent=1))
            os.replace(tmp, self.path)
        except OSError as error:
            self.bus.publish(EventType.LOG, "world", {"level": "warn", "text": f"world_state not saved: {error}"})
