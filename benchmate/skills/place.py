"""Put the held part down: at a point, or into a bin from the scene map."""

import asyncio
import math

import numpy as np

from skills.arm import PAN_AXIS_XY, SAFE_Z, Arm, wrap_angle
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


# Dropping into a far bin (as skills/assist.py does on the real arm): release from above the
# rim, leaning the fingers forward and stopping a little short of the centre if need be.
DROP_ABOVE_RIM = 0.06
DROP_MIN_Z = 0.09
DROP_TILTS_DEGREES = (10, 25, 40, 50, 60, 70)
DROP_SHORT = (0.0, 0.01, 0.02, 0.03)  # metres short of the bin centre, toward the base


async def _drop_pose(arm: Arm, target: Bin, height: float):
    """((x, y), yaw, tilt) nearest the bin centre that the arm can reach, or None."""
    outward = np.array([target.x, target.y]) - PAN_AXIS_XY
    radial = wrap_angle(math.atan2(outward[1], outward[0]) + math.pi / 2)
    yaws = [(await arm.pose()).yaw, radial]  # keep the wrist still if possible: less shaking
    outward = outward / np.linalg.norm(outward)
    for short in DROP_SHORT:
        x, y = (float(v) for v in np.array([target.x, target.y]) - short * outward)
        for tilt in (math.radians(t) for t in DROP_TILTS_DEGREES):
            for yaw in yaws:
                if await arm.reachable(x, y, height, yaw, tilt):
                    return (x, y), yaw, tilt
    return None


async def place_in_bin(arm: Arm, target: Bin, *, log=print) -> bool:
    log(f"place: into {target.name} at ({target.x * 1000:.0f}, {target.y * 1000:.0f}) mm")
    height = max(DROP_MIN_Z, target.rim + DROP_ABOVE_RIM)
    pose = await _drop_pose(arm, target, height)
    if pose is None:
        log(f"place: no reachable release pose over {target.name}")
        return False
    (x, y), yaw, tilt = pose
    await arm.lift(height)
    above = await arm.move_to(x, y, height, yaw, tilt=tilt, allow_flip=False)
    if not above.ok:
        log(f"place: cannot get above {target.name}: {above}")
        return False
    await arm.open(RELEASE_OPENING)
    await asyncio.sleep(0.8)  # let the part fall clear before moving away
    return True
