"""A stand-in for `skills.api.BenchMate` with no robot, simulator or RUA install.

Same methods, same inputs (skills/results.py `Target`) and same `SkillResult`s, instant
(or with `delay`). Use it to build the planner, task stack, world state and HUD in parallel
with the robot work:

    from stubs.mock_robot import MockBenchMate
    from skills.tools import call

    async with MockBenchMate.connect(failure_rate=0.2) as bench:
        frame = await bench.scene_frame()                       # synthetic overhead image
        print(await call(bench, "pick_part", {"target": {"pixel": [250, 260]}}))

The mock keeps a small inventory (`bench.items`) so state changes can be checked: a picked
part is "held_by_gripper", a placed one "sorted:<bin>", a delivered one "handed_to_human".
Targets given as table_mm use a fixed fake mapping (1 px = 1 mm around the image centre).
"""

import asyncio
import math
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import cv2
import numpy as np

from skills.results import SkillResult, Target, classify, target_pixel

WIDTH, HEIGHT = 640, 480
REACH_PIXELS = 40
# Failures the mock draws from, in the real skills' own words.
PICK_FAILURES = [
    "jaws stopped but the part did not come along",
    "jaws closed on nothing",
    "no grasp: too wide, or neighbours block every angle",
]


@dataclass
class MockItem:
    id: str
    kind: str  # "motor", "wheel", "tool"
    pixel: tuple[float, float]
    colour: tuple[int, int, int]  # BGR
    status: str = "unsorted"


def default_items() -> list[MockItem]:
    return [
        MockItem("motor_01", "motor", (250, 260), (30, 200, 240)),
        MockItem("motor_02", "motor", (330, 300), (30, 200, 240)),
        MockItem("wheel_01", "wheel", (290, 200), (40, 40, 40)),
        MockItem("wheel_02", "wheel", (380, 230), (40, 40, 40)),
        MockItem("tool_01", "tool", (220, 330), (20, 210, 250)),
    ]


def _fake_table_to_pixel(xy: np.ndarray) -> tuple[float, float]:
    return WIDTH / 2 + xy[1] * -1000, HEIGHT / 2 + xy[0] * -1000 + 250


class MockBenchMate:
    def __init__(
        self, *, failure_rate: float = 0.0, delay: float = 0.0, seed: int | None = None, log=print
    ) -> None:
        self.failure_rate = failure_rate
        self.delay = delay
        self.random = random.Random(seed)
        self.log = log
        self.items = default_items()
        self.bin_pixels = {"motors": (110, 90), "wheels": (230, 70), "tools": (350, 60)}
        self.hand_pixel: tuple[float, float] | None = (520, 330)
        self.held: MockItem | None = None
        self.held_label: str | None = None
        self.stopped = False
        self.board_held = False  # HOLD_BOARD: the person handed the board over; the jaws are on it

    @classmethod
    @asynccontextmanager
    async def connect(cls, **options) -> AsyncIterator["MockBenchMate"]:
        yield cls(**options)

    @property
    def holding(self) -> bool:
        return self.held is not None

    async def _work(self, label: str) -> bool:
        self.log(f"[mock] {label}")
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.random.random() >= self.failure_rate

    def _result(self, success: bool, detail: str, item: MockItem | None = None) -> SkillResult:
        part = None
        if item is not None:
            in_bin = item.status.split(":", 1)[1] if item.status.startswith("sorted:") else None
            part = {"position_mm": [250, 0, 20], "width_mm": 27, "length_mm": 50, "in_bin": in_bin}
        return SkillResult(
            success, "ok" if success else classify(detail), detail, self.held_label if self.held else None, part,
            {"item": item.id if item else None},
        )

    def _pixel(self, target: Target) -> tuple[float, float] | SkillResult:
        try:
            return target_pixel(target, (WIDTH, HEIGHT), _fake_table_to_pixel)
        except ValueError as error:
            return SkillResult(False, "bad_target", str(error), self.held_label if self.held else None)

    def _nearest(self, point: tuple[float, float]) -> MockItem | None:
        candidates = [i for i in self.items if i.status == "unsorted" or i.status.startswith("sorted:")]
        if not candidates:
            return None
        item = min(candidates, key=lambda i: math.dist(i.pixel, point))
        return item if math.dist(item.pixel, point) <= REACH_PIXELS else None

    # ---- skills (same as skills.api.BenchMate) --------------------------------------------

    async def pick(self, target: Target, *, label: str | None = None) -> SkillResult:
        if self.held:
            return self._result(False, "already holding a part")
        point = self._pixel(target)
        if isinstance(point, SkillResult):
            return point
        item = self._nearest(point)
        if item is None:
            return self._result(False, "could not see a part near that point from two places")
        if not await self._work(f"pick {item.id}"):
            return self._result(False, self.random.choice(PICK_FAILURES), item)
        where = f"out of the {item.status.split(':', 1)[1]} bin" if item.status.startswith("sorted:") else "from the table"
        item.status, self.held, self.held_label = "held_by_gripper", item, label or item.id
        return self._result(True, f"picked {self.held_label} (27 x 50 mm) {where}", item)

    async def place(self, bin_name: str) -> SkillResult:
        if self.held is None:
            return self._result(False, "not holding a part")
        if bin_name not in self.bin_pixels:
            return self._result(False, f"no bin {bin_name!r}; bins are {self.bins()}")
        item = self.held
        if not await self._work(f"place {item.id} in {bin_name}"):
            return self._result(False, f"cannot reach {bin_name}", item)
        item.status, item.pixel = f"sorted:{bin_name}", self.bin_pixels[bin_name]
        self.held = self.held_label = None
        return self._result(True, f"put {item.id} in {bin_name}", item)

    async def deliver(
        self, target: Target | None = None, hand: Target | None = None, *, label: str | None = None
    ) -> SkillResult:
        if target is not None and self.held:
            return self._result(False, "already holding a part; omit the target to hand it over")
        if target is None and not self.held:
            return self._result(False, "not holding a part and no target given")
        hand_pixel = self.hand_pixel if hand is None else self._pixel(hand)
        if isinstance(hand_pixel, SkillResult):
            return hand_pixel
        if target is not None:
            if hand_pixel is None:
                return self._result(False, "no open hand seen by the scene camera")
            picked = await self.pick(target, label=label)
            if not picked.success:
                return picked
        if hand_pixel is None:
            return self._result(False, "holding the part; hand: no open hand seen", self.held)
        item = self.held
        if not await self._work(f"deliver {item.id}"):
            return self._result(False, "holding the part; hand: hand only partly seen from the survey", item)
        given = self.held_label
        item.status, item.pixel = "handed_to_human", hand_pixel
        self.held = self.held_label = None
        return self._result(True, f"put {given} into the person's hand", item)

    async def home(self) -> SkillResult:
        await self._work("park")
        return self._result(True, "parked above the table")

    async def reach_for_board(self, angle_deg: float | None = None) -> SkillResult:
        """Same as BenchMate.reach_for_board: reach out with open jaws for the person's board."""
        if self.held:
            return self._result(False, "already holding a part")
        if not await self._work("reach out for the board"):
            return SkillResult(False, "unreachable", "cannot reach the spot to hold the board")
        angle = round(45 if angle_deg is None else min(70, max(25, float(angle_deg))))
        return SkillResult(True, "ok", f"ready for the board at {angle} degrees", extra={"angle_deg": angle})

    async def grab_board(self) -> SkillResult:
        if not await self._work("grab the board"):
            return SkillResult(False, "grasp_failed", "jaws closed on nothing: no board between the fingers")
        self.board_held = True
        return SkillResult(True, "ok", "holding the board", "board")

    async def release_board(self) -> SkillResult:
        await self._work("let go of the board")
        self.board_held = False
        return SkillResult(True, "ok", "let go of the board")

    async def survey(self) -> SkillResult:
        await self._work("survey")
        return self._result(True, "looking over the table")

    async def stop(self) -> SkillResult:
        self.stopped = True
        self.log("[mock] STOP")
        return SkillResult(True, "ok", "stopped (completed)", self.held_label if self.held else None)

    # ---- observation ---------------------------------------------------------------------

    async def scene_frame(self) -> np.ndarray:
        """A synthetic overhead view: bins, parts, the hand."""
        image = np.full((HEIGHT, WIDTH, 3), 45, np.uint8)
        for name, (u, v) in self.bin_pixels.items():
            cv2.rectangle(image, (u - 45, v - 30), (u + 45, v + 30), (200, 200, 200), 2)
            cv2.putText(image, name, (u - 40, v + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        if self.hand_pixel:
            u, v = (int(c) for c in self.hand_pixel)
            cv2.ellipse(image, (u, v), (45, 35), 0, 0, 360, (110, 140, 190), -1)
        for item in self.items:
            if item.status != "held_by_gripper":
                u, v = (int(c) for c in item.pixel)
                cv2.circle(image, (u, v), 14, item.colour, -1)
                cv2.putText(image, item.id, (u - 28, v - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1)
        return image

    async def wrist_frame(self) -> np.ndarray:
        return np.full((HEIGHT, WIDTH, 3), 60, np.uint8)

    def bins(self) -> list[str]:
        return list(self.bin_pixels)

    async def state(self) -> dict:
        return {
            "tool_mm": [190, 0, 75],
            "gripper_opening": 0.1 if self.held or self.board_held else 0.6,
            "holding": self.held_label if self.held else ("board" if self.board_held else None),
            "bins": self.bins(),
        }
