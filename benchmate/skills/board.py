"""Hold a circuit board in the air for the person to work on (HOLD_BOARD).

The person holds the board up within reach; the robot takes it from the other side:

1. `reach_out`: the arm moves to the hold spot, fingers tipped to give the angle asked for, and
   opens its jaws wide.
2. The person slides the board's edge between the fingers and says "ready".
3. `grab`: the jaws close on the edge. The person lets go and works on the board while the arm
   holds it still in the air.
4. On "done" the person takes hold of the board again and says "let go"; `let_go` opens the jaws
   and backs the fingers off the board.

The angle: the SO-101 is a 5-axis arm, so its fingers can only tip outward, away from the base,
and a board gripped by its edge hangs along the fingers. Its angle from the table comes from the
finger tip `tilt` and the jaw yaw relative to the arm's direction together:

    angle = degrees(acos(|cos(jaw_yaw - arm_direction)| * sin(tilt)))

`choose_hold` picks the reachable (yaw, tilt) closest to the angle asked for (30, 45 and 60 are
exact at the default hold spot in the sim).

Did it grab the board? The jaws stop on the board's edge (`jaw_blocked`); closing on nothing
does not block (checked in the sim). A 1-3 mm board is too thin to tell from the opening.

Units: metres and radians inside; config/board.json is in mm and degrees (AGENTS.md §2).
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path

from skills.arm import PAN_AXIS_XY, Arm

SLOW = 0.5  # rad/s: the arm moves near the person and their board
BACK_OFF = 0.04  # m, fingers pull back along themselves after letting go


@dataclass(frozen=True)
class BoardConfig:
    """Where the arm holds the board up. Defaults: in reach on the person's side (sim-checked)."""

    hold_x: float = 0.20  # tool point while holding, robot frame (m)
    hold_y: float = -0.17
    hold_z: float = 0.15
    default_angle: float = 45.0  # degrees from the table

    @classmethod
    def load(cls, path: Path) -> "BoardConfig":
        """config/board.json, in mm and degrees: {"hold_mm": [x, y, z], "default_angle_deg": 45}."""
        d = json.loads(Path(path).read_text())
        x, y, z = (v / 1000 for v in d["hold_mm"])
        return cls(x, y, z, float(d.get("default_angle_deg", cls.default_angle)))


def arm_direction(x: float, y: float) -> float:
    return math.atan2(y - PAN_AXIS_XY[1], x - PAN_AXIS_XY[0])


def board_angle(x: float, y: float, yaw: float, tilt: float) -> float:
    """Degrees from the table of a board gripped by its edge, with the tool at (x, y)."""
    return math.degrees(math.acos(min(1.0, abs(math.cos(yaw - arm_direction(x, y))) * math.sin(tilt))))


async def choose_hold(arm: Arm, cfg: BoardConfig, angle: float) -> tuple[float, float, float] | None:
    """(yaw, tilt, achieved angle) for the reachable hold pose whose board angle is closest to
    `angle` degrees; None if nothing at the hold spot is reachable."""
    x, y, z = cfg.hold_x, cfg.hold_y, cfg.hold_z
    candidates = sorted(
        (abs(board_angle(x, y, math.radians(yd), math.radians(td)) - angle), math.radians(yd), math.radians(td))
        for yd in range(-90, 91, 5) for td in range(0, 75, 5)
    )
    for checked, (_, yaw, tilt) in enumerate(candidates):
        if checked >= 150:  # previews are cheap, but don't stall the loop
            break
        if await arm.reachable(x, y, z, yaw, tilt):
            return yaw, tilt, board_angle(x, y, yaw, tilt)
    return None


async def reach_out(arm: Arm, cfg: BoardConfig, angle: float) -> tuple[float | None, str]:
    """Move to the hold spot at the angle and open wide. Returns (achieved angle, "") or (None, why)."""
    choice = await choose_hold(arm, cfg, angle)
    if choice is None:
        return None, "cannot reach the spot to hold the board"
    yaw, tilt, achieved = choice
    await arm.lift()
    moved = await arm.move_to(cfg.hold_x, cfg.hold_y, cfg.hold_z, yaw, tilt=tilt, speed=SLOW, allow_flip=False)
    if not moved.ok:
        return None, f"cannot reach the spot to hold the board: {moved.outcome}"
    await arm.open(1.0)
    return achieved, ""


async def grab(arm: Arm) -> bool:
    """Close on the board's edge. True if the jaws stopped on it; otherwise they open again."""
    closed = await arm.close()
    if closed.jaw_blocked:
        return True
    await arm.open(1.0)
    return False


async def let_go(arm: Arm) -> None:
    """Open, then pull the fingers back off the board (the person is holding it)."""
    await arm.open(1.0)
    await asyncio.sleep(0.3)
    await arm.move_along_tool(-BACK_OFF, speed=SLOW)
