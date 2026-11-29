"""Task skills: pick a part found by the wrist camera, and place it somewhere."""

import asyncio
import math
from dataclasses import dataclass

import numpy as np

from skills.arm import PAN_AXIS_XY, SAFE_Z, Arm, radial_approach
from skills.calibration import Calibration
from skills.grasp_plan import ENOUGH_CLEARANCE, plan_grasps
from skills.servo import SETTLE_SECONDS, Located, Log, ServoError, locate
from skills.vision import Detector, find_blob

# On the real arm, gripping at mid-height drags the moving finger on the table and stalls
# it; just below the top works (a motor with its top at 21 mm: grip at 17-18 mm).
FINGER_DEPTH = 0.005  # how far below the part's top the tool point aims
MIN_GRASP_Z = 0.012  # lowest tool height: lower, the moving finger drags on the table
GRASP_TILTS_DEGREES = (0, 5, 15, 25, 35)  # straight down first
TILTED_SQUEEZE_PENALTY = 0.010  # metres of extra width a fully tilted closing line costs
RETRY_LOWER = 0.005  # each retry after a miss grips this much lower
VERIFY_STEP = 0.025  # sideways move used to check that the part travels with the gripper
HELD_MAX_SHIFT = 18  # pixels a held part may move during that move, in a 640 wide image
APPROACH_LENGTH = 0.05
HOLDING_MIN_OPENING = 0.015  # the jaw stopping above this means something is between



@dataclass(frozen=True)
class PickResult:
    success: bool
    reason: str
    part: Located | None = None
    grip_height: float = 0.0  # tool height above the part's support when it was gripped
    detector: Detector | None = None  # finds the held part in the wrist camera


async def travels_with_gripper(arm: Arm, detector: Detector, log: Log = print) -> bool:
    """Move sideways: a held part stays put in the wrist image, a left-behind one slides."""
    image = await arm.wrist_frame()
    before = find_blob(image, detector)
    here = await arm.pose()
    for dy in (VERIFY_STEP, -VERIFY_STEP):
        if (await arm.move_to(here.x, here.y + dy, here.z, here.yaw)).ok:
            break
    else:
        log("verify: no room to move; cannot check the grasp visually")
        return False
    await asyncio.sleep(SETTLE_SECONDS)
    after = find_blob(await arm.wrist_frame(), detector)
    if before is None or after is None:
        log("verify: part not visible at the gripper")
        return False
    shift = float(np.linalg.norm(after.centre - before.centre))
    log(f"verify: part moved {shift:.0f} px in the wrist view")
    return shift < HELD_MAX_SHIFT * image.shape[1] / 640


async def grasp(
    arm: Arm,
    part: Located,
    detector: Detector,
    log: Log = print,
    *,
    lower: float = 0.0,
    floor: float = 0.0,
    opening: float | None = None,
) -> PickResult:
    """Pick a grasp clear of neighbours, approach along the fingers, close and verify."""
    plans = plan_grasps(part.outline, part.neighbours)
    if not plans:
        return PickResult(False, "no grasp: too wide, or neighbours block every angle", part)
    # The fingers lean away from the base, so a closing line pointing at the base is tilted
    # and squeezes round parts up and out of the grip. Prefer closing lines across that
    # direction when the part is about as wide either way.
    radial = math.atan2(part.y - PAN_AXIS_XY[1], part.x - PAN_AXIS_XY[0])
    plans.sort(
        key=lambda plan: plan.width
        - min(plan.clearance, ENOUGH_CLEARANCE)
        + TILTED_SQUEEZE_PENALTY * abs(math.cos(plan.yaw - radial))
    )
    # Deep: the finger pads run up from the tool point, so a lower tool point puts more pad
    # on the part. Limited by the table (MIN_GRASP_Z) and, for tall parts, FINGER_DEPTH.
    grasp_z = max(floor + MIN_GRASP_Z, part.top_z - FINGER_DEPTH - lower)
    hover = max(SAFE_Z, part.top_z + 0.05)

    last = "unreachable"
    for plan in plans:
        x, y = np.array([part.x, part.y]) + plan.tool_offset
        # Straight down first; lean outward only where vertical is out of reach.
        for tilt in (math.radians(t) for t in GRASP_TILTS_DEGREES):
            approach = radial_approach(x, y, tilt)
            above = [
                x - APPROACH_LENGTH * approach[0],
                y - APPROACH_LENGTH * approach[1],
                grasp_z - APPROACH_LENGTH * approach[2],
            ]
            await arm.lift(hover)
            jaws = plan.opening if opening is None else max(opening, plan.opening)
            await arm.open(jaws)
            moved = await arm.move_to(*above, plan.yaw, approach=approach, allow_flip=False)
            if moved.outcome == "unreachable":
                last = moved.detail or last
                continue
            if not moved.ok:
                return PickResult(False, f"pre-grasp move: {moved}", part)
            log(
                f"grasp: jaws {math.degrees(plan.yaw):.0f}°, part {plan.width * 1000:.0f} mm"
                f" across, opening {jaws:.2f}, neighbour clearance"
                f" {min(plan.clearance, 0.099) * 1000:.0f} mm"
            )
            down = await arm.move_to(
                x, y, grasp_z, plan.yaw, approach=approach, allow_flip=False, speed=0.6
            )
            if down.outcome == "unreachable":
                last = down.detail or last
                continue
            if not (down.ok or down.contact):
                return PickResult(False, f"descend: {down}", part)
            if down.contact:
                log(f"descend stopped on contact at {down.pose}")
            here = await arm.pose()
            log(
                f"at grasp: wanted ({x * 1000:.0f}, {y * 1000:.0f}, {grasp_z * 1000:.0f}) mm,"
                f" reached {here}"
            )
            closed = await arm.close()
            await arm.lift(hover)
            held = (await arm.pose()).opening or 0.0
            log(f"close: blocked={closed.jaw_blocked} opening after lift {held:.2f}")
            if not (closed.jaw_blocked and held > HOLDING_MIN_OPENING):
                return PickResult(False, "jaws closed on nothing", part)
            if not await travels_with_gripper(arm, detector, log):
                return PickResult(False, "jaws stopped but the part did not come along", part)
            return PickResult(True, "holding", part, grasp_z - floor, detector)
    return PickResult(False, f"no reachable grasp: {last}", part)


async def pick(
    arm: Arm,
    detector: Detector,
    *,
    attempts: int = 3,
    log: Log = print,
    calibration: Calibration | None = None,
) -> PickResult:
    """Find the target with the wrist camera and pick it up; re-look after a miss."""
    result = PickResult(False, "not attempted")
    misses = 0
    for attempt in range(attempts):
        if attempt:
            log("retrying")
        await arm.lift()
        await arm.open(0.6)
        try:
            part = await locate(arm, detector, log, calibration=calibration)
        except ServoError as error:
            result = PickResult(False, str(error))
            continue
        result = await grasp(arm, part, detector, log, lower=misses * RETRY_LOWER)
        misses += 1
        if result.success:
            return result
    return result
