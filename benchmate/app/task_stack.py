"""Memory stream A: the episodic task and interrupt stack (AGENTS.md §5.8, §5.12).

The bottom frame is normally SORT_KIT. An interrupt ("pass me a motor") is pushed on top,
which pauses the frame below with its cursor intact; popping it re-activates that frame, so
sorting resumes at the exact item it was on. Every change publishes a TASK event and is
saved to data/task_stack.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.contracts import EventBus, EventType, TaskFrame

END_STATUSES = {"done", "failed", "cancelled"}


class TaskStack:
    def __init__(self, bus: EventBus, path: Path = Path("data/task_stack.json")) -> None:
        self.bus = bus
        self.path = Path(path)
        self._frames: list[TaskFrame] = []  # top = last

    # ---- queries -------------------------------------------------------------------------

    def top(self) -> TaskFrame | None:
        return self._frames[-1] if self._frames else None

    def top_interrupt(self) -> TaskFrame | None:
        """The top frame if it is an interrupt (anything but SORT_KIT), else None."""
        top = self.top()
        return top if top is not None and top.kind != "SORT_KIT" else None

    def find(self, frame_id: str) -> TaskFrame | None:
        return next((f for f in self._frames if f.id == frame_id), None)

    def frames(self) -> list[TaskFrame]:
        """Top first, as the HUD shows them."""
        return list(reversed(self._frames))

    def __len__(self) -> int:
        return len(self._frames)

    # ---- changes -------------------------------------------------------------------------

    def push(self, frame: TaskFrame) -> TaskFrame:
        below = self.top()
        if below is not None and below.status == "active":
            below.status = "paused"
            self._publish("update", below)
        frame.status = "active"
        self._frames.append(frame)
        self._publish("push", frame)
        self._save()
        return frame

    def pop(self, status: str = "done") -> TaskFrame | None:
        """End the top frame with `status` and re-activate the frame below, cursor intact."""
        if status not in END_STATUSES:
            raise ValueError(f"pop status must be one of {sorted(END_STATUSES)}, not {status!r}")
        if not self._frames:
            return None
        frame = self._frames.pop()
        frame.status = status
        self._publish(status, frame)
        below = self.top()
        if below is not None and below.status in ("paused", "pending"):
            below.status = "active"
            self._publish("update", below)
        self._save()
        return frame

    def update(self, frame: TaskFrame) -> None:
        self._publish("update", frame)
        self._save()

    def clear(self) -> None:
        self._frames.clear()
        self._save()

    # ---- internals -----------------------------------------------------------------------

    def _publish(self, op: str, frame: TaskFrame) -> None:
        self.bus.publish(EventType.TASK, "orchestrator", {"op": op, "frame": frame.to_dict()})

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([f.to_dict() for f in self.frames()], indent=1))
            os.replace(tmp, self.path)
        except OSError as error:  # persistence is a convenience; never break the loop for it
            self.bus.publish(EventType.LOG, "orchestrator", {"level": "warn", "text": f"task_stack save: {error}"})
