"""Put the held part down: at a point, or into a bin from the scene map."""

import math

from skills.arm import SAFE_Z, Arm
from skills.scene_map import Bin

CARRY_Z = SAFE_Z
RIM_CLEARANCE = 0.030  # tool height above a rim at release; the held part hangs below it
RELEASE_OPENING = 0.6
SET_DOWN_GAP = 0.003  # released this far above where it was gripped
SET_DOWN_OPENING = 0.3  # how much wider than the grip to open near the table


async def place(
    arm: Arm,
    x: float,
    y: float,
    z: float = 0.03,
    *,
    opening: float = RELEASE_OPENING,
    log=print,
) -> bool:
    """Carry the held part to (x, y), lower to tool height `z`, release, and lift away."""
    await arm.lift(CARRY_Z)
    height = max(CARRY_Z, z + 0.02)
    above = await arm.move_to(x, y, height, math.pi / 2)
    if not above.ok:
        log(f"place: cannot reach above ({x * 1000:.0f}, {y * 1000:.0f}) mm: {above}")
        return False
    down = await arm.move_to(x, y, z, speed=0.6)
    if down.outcome == "unreachable" or not (down.ok or down.contact):
        log(f"place: cannot lower: {down}")
        return False
    await arm.open(opening)
    # Straight up first, so the open fingers do not drag the part along.
    await arm.move_delta(dz=0.03)
    await arm.lift(height)
    return True


async def set_down(arm: Arm, spot: Bin, grip_height: float, *, log=print) -> bool:
    """Set the held part gently on a flat spot, at the height it was picked up from."""
    held = (await arm.pose()).opening or 0.0
    log(f"place: setting down on {spot.name} at ({spot.x * 1000:.0f}, {spot.y * 1000:.0f}) mm")
    return await place(
        arm,
        spot.x,
        spot.y,
        grip_height + SET_DOWN_GAP,
        opening=min(1.0, held + SET_DOWN_OPENING),
        log=log,
    )


async def place_in_bin(arm: Arm, target: Bin, *, log=print) -> bool:
    log(f"place: into {target.name} at ({target.x * 1000:.0f}, {target.y * 1000:.0f}) mm")
    return await place(arm, target.x, target.y, target.rim + RIM_CLEARANCE, log=log)
