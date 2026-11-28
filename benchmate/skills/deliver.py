"""Hand a part to a person: pick what is pointed at and lower it into their open hand.

After the pick the arm rises to a survey pose looking down over the work area, takes one
wrist image, and finds the palm's centre and height from the hand's outline and its
assumed width. Then it places. The scene camera's point only says which side the hand is
on (and is the fallback viewpoint if the survey cannot see the hand). On any doubt about
the hand the arm keeps holding the part.
"""

import asyncio
import math
from dataclasses import dataclass

import cv2
import numpy as np

from skills.arm import Arm
from skills.calibration import Calibration
from skills.pick import PickResult
from skills.point_pick import _look, _on_plane, pick_at
from skills.scene_map import SceneMap, to_table
from skills.servo import ServoError
from skills.vision import Detector, find_blob, skin_detector

HAND_WIDTH = 0.09  # assumed width of the open hand (the sim bowl's rim is ~9 cm)
# Survey pose: tool point here, fingers leaning outward, wrist camera over the work area.
# Chosen in the sim; its y follows the hand's side.
SURVEY_X, SURVEY_Y, SURVEY_Z = 0.19, 0.06, 0.14
SURVEY_TILT = math.radians(35)
LOOK_Z = 0.10  # fallback viewpoint height (the SO-101 reaches little higher)
LOOK_BACK = 0.05  # viewpoint shifted toward the scene camera (a raised hand maps short)
HOLDING_SPEED = 1.2  # rad/s: gentler moves while carrying a part
STILL_SECONDS = 1.0
STILL_PIXELS = 8  # palm may shift this much in the image and still count as still
RELEASE_GAP = 0.015  # held part's bottom this far above the palm plane at release
APPROACH_ABOVE = 0.02  # start of the slow final descent, above the release point
APPROACH_SPEED = 0.3  # rad/s, final descent toward the hand
CONFIRM_MARGIN_PX = 25
HELD_PART_MARGIN_PX = 21  # ignore skin-like pixels this close to the held part
HEIGHTS = np.linspace(-0.01, 0.15, 161)  # candidate palm heights, 1 mm apart


@dataclass(frozen=True)
class Palm:
    x: float
    y: float
    z: float  # middle of the visible palm (bowl), metres
    miss: float


def _skin(image: np.ndarray, held: Detector | None) -> np.ndarray:
    """Skin pixels, minus anything at or next to the part the gripper is holding."""
    mask = skin_detector(image)
    if held is not None:
        kernel = np.ones((HELD_PART_MARGIN_PX, HELD_PART_MARGIN_PX), np.uint8)
        mask &= ~cv2.dilate(held(image), kernel)
    return mask


def palm_from_outline(
    calibration: Calibration, tool: np.ndarray, contour: np.ndarray
) -> tuple[float, float, float] | None:
    """Centre and height of a horizontal palm of HAND_WIDTH that would look like `contour`.

    The outline is projected onto planes at each candidate height; a higher plane is nearer
    the camera, so the same outline shrinks. The height where it is HAND_WIDTH wide wins.
    """
    best = None
    for z in HEIGHTS:
        points = _on_plane(calibration, tool, contour, float(z))
        if len(points) < 10:
            continue
        (_, _), (a, b), _ = cv2.minAreaRect(points.astype(np.float32))
        error = abs(max(a, b) - HAND_WIDTH)
        if best is None or error < best[0]:
            centre = points.mean(axis=0)
            best = (error, float(centre[0]), float(centre[1]), float(z))
    if best is None or best[0] > 0.01:
        return None
    return best[1], best[2], best[3]


def _yaws(current: float) -> list[float]:
    """Jaw angles to try where the angle does not matter: current first (no wrist roll)."""
    return [current, current + math.pi / 2, math.pi / 2, 0.0]


async def _move_any_yaw(arm: Arm, x: float, y: float, z: float, *, speed: float | None = None):
    """Move to (x, y, z) with whichever jaw angle reaches it, current angle first."""
    result = None
    for yaw in _yaws((await arm.pose()).yaw):
        result = await arm.move_to(x, y, z, yaw, speed=speed)
        if result.outcome != "unreachable":
            return result
    return result


async def find_palm(
    arm: Arm,
    calibration: Calibration,
    hint: np.ndarray,
    *,
    held: Detector | None = None,
    toward_camera: np.ndarray = np.zeros(2),
    log=print,
) -> Palm:
    """One look from the survey pose (or, failing that, from beside the hint)."""
    survey = np.array([SURVEY_X, math.copysign(SURVEY_Y, hint[1])])
    views = [
        ("survey", survey, SURVEY_Z, SURVEY_TILT),
        ("viewpoint beside the hand", hint + LOOK_BACK * toward_camera, LOOK_Z, None),
    ]
    problem = "no viewpoint reachable"
    for name, xy, z, tilt in views:
        looked = None
        for yaw in _yaws((await arm.pose()).yaw):
            try:
                looked = await _look(arm, xy, z, yaw=yaw, tilt=tilt, speed=HOLDING_SPEED)
            except ServoError as error:
                raise LookupError(f"could not reach the {name}: {error}") from error
            if looked is not None:
                break
        if looked is None:
            problem = f"{name} is out of reach"
            continue
        image, tool = looked
        blob = find_blob(image, lambda img: _skin(img, held), min_area=400)
        if blob is None or blob.clipped:
            problem = f"hand {'only partly' if blob else 'not'} seen from the {name}"
            log(problem)
            continue
        found = palm_from_outline(calibration, tool, blob.contour)
        if found is None:
            problem = "hand outline does not match an open hand"
            continue
        x, y, z = found
        log(f"palm at ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm from the {name}")
        return Palm(x, y, z, 0.0)
    raise LookupError(problem)


async def hand_is_still(arm: Arm, held: Detector | None) -> bool:
    """From where the arm is: does the palm stay put in the image for a moment?"""
    first = find_blob(await arm.wrist_frame(), lambda img: _skin(img, held), min_area=400)
    await asyncio.sleep(STILL_SECONDS)
    second = find_blob(await arm.wrist_frame(), lambda img: _skin(img, held), min_area=400)
    if first is None or second is None:
        return False
    return float(np.linalg.norm(second.centre - first.centre)) < STILL_PIXELS


async def _part_in_hand(arm: Arm, detector: Detector) -> bool:
    """From where the arm is (just above the palm): is the part inside the hand's outline?"""
    await asyncio.sleep(0.3)
    image = await arm.wrist_frame()
    part = find_blob(image, detector)
    hand = find_blob(image, skin_detector, min_area=400)
    if part is None or hand is None:
        return False
    low = hand.contour.min(axis=0) - CONFIRM_MARGIN_PX
    high = hand.contour.max(axis=0) + CONFIRM_MARGIN_PX
    return bool(np.all(part.centre > low) and np.all(part.centre < high))


async def deliver_part(
    arm: Arm,
    calibration: Calibration,
    scene: SceneMap,
    part_pixel: tuple[float, float] | None,
    hand_pixel: tuple[float, float],
    *,
    held: PickResult | None = None,
    log=print,
) -> PickResult:
    """Pick the part at `part_pixel` (or use `held`, a part already in the gripper) and put
    it in the hand at `hand_pixel` (scene camera).

    On any doubt about the hand the arm keeps holding the part and reports why.
    """
    if part_pixel is None:
        if held is None:
            return PickResult(False, "not holding a part")
        result = held
    else:
        result = await pick_at(arm, calibration, scene, part_pixel, log=log)
        if not result.success:
            return result
    held = PickResult(False, "", result.part, result.grip_height, result.detector)

    image = await arm.frame(scene.camera)
    H = scene.homography(image)
    hint = to_table(H, hand_pixel)
    # Table direction toward the scene camera: what lies lower in its image.
    toward = to_table(H, (hand_pixel[0], hand_pixel[1] + 40)) - hint
    toward_camera = toward / (np.linalg.norm(toward) or 1.0)
    log(f"hand point ({hand_pixel[0]:.0f}, {hand_pixel[1]:.0f}) -> table"
        f" ({hint[0] * 1000:.0f}, {hint[1] * 1000:.0f}) mm (exact only at table height)")
    try:
        palm = await find_palm(
            arm, calibration, hint, held=result.detector, toward_camera=toward_camera, log=log
        )
    except LookupError as error:
        return PickResult(False, f"holding the part; hand: {error}", *_rest(held))
    if not await hand_is_still(arm, result.detector):  # same pose, two frames: no move
        return PickResult(False, "holding the part; the hand is moving", *_rest(held))

    release_z = palm.z + result.grip_height + RELEASE_GAP
    above = release_z + APPROACH_ABOVE
    moved = await _move_any_yaw(arm, palm.x, palm.y, above, speed=HOLDING_SPEED)
    if moved.outcome == "unreachable":
        return PickResult(False, "holding the part; the hand is out of reach", *_rest(held))
    if not moved.ok:
        return PickResult(False, f"holding the part; cannot get above the hand: {moved}", *_rest(held))
    down = await arm.move_to(palm.x, palm.y, release_z, speed=APPROACH_SPEED)
    if down.outcome == "unreachable":
        return PickResult(False, "holding the part; cannot lower to the hand", *_rest(held))
    if down.contact:
        log("touched the hand on the way down; releasing there")
    opening = (await arm.pose()).opening or 0.0
    await arm.open(min(1.0, opening + 0.3))  # jaws only ever open near the hand
    await arm.move_delta(dz=APPROACH_ABOVE)
    if result.detector is not None and not await _part_in_hand(arm, result.detector):
        await arm.home()
        return PickResult(False, "released, but the part is not seen in the hand", *_rest(held))
    await arm.home()
    return PickResult(True, "delivered to hand", *_rest(held))


def _rest(result: PickResult) -> tuple:
    return result.part, result.grip_height, result.detector
