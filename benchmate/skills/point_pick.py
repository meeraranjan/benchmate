"""Pick the part someone points at in the scene camera, using the calibrated wrist camera.

The scene point only has to be roughly right (a raised part maps a few centimetres off):
the arm goes there, looks, finds the nearest part, and measures it from two viewpoints.
"""

import asyncio
import math

import cv2
import numpy as np

from skills.arm import SAFE_Z, Arm
from skills.calibration import Calibration, tool_transform, triangulate
from skills.pick import RETRY_LOWER, PickResult, grasp
from skills.scene_map import Bin, SceneMap, to_table
from skills.servo import SETTLE_SECONDS, VISIBLE_CENTRE_BELOW_TOP, Located, Log, ServoError
from skills.vision import (
    Blob,
    Detector,
    Segmenter,
    clutter_detector,
    colour_at,
    colour_segmenter,
    only_colour,
    other_things,
)

LOOK_YAW = math.pi / 2
SIDE_STEP = 0.05
TYPICAL_HEIGHT = 0.015  # first guess at the height of the point, before measuring
NEIGHBOUR_RADIUS = 0.12


def gemini_point(point: list[float], width: int, height: int) -> tuple[float, float]:
    """Gemini's [y, x] on a 0..1000 scale -> (u, v) pixels."""
    y, x = point
    return x / 1000 * width, y / 1000 * height


def _wall_points(box: Bin, centre: np.ndarray) -> np.ndarray:
    """A bin's inner walls as obstacles, relative to the part."""
    x = np.linspace(-box.width / 2, box.width / 2, 36)
    y = np.linspace(-box.depth / 2, box.depth / 2, 31)
    walls = np.vstack(
        [np.column_stack([x, np.full_like(x, s * box.depth / 2)]) for s in (-1, 1)]
        + [np.column_stack([np.full_like(y, s * box.width / 2), y]) for s in (-1, 1)]
    )
    return walls + [box.x, box.y] - centre


def _on_plane(calibration: Calibration, tool: np.ndarray, pixels: np.ndarray, z: float) -> np.ndarray:
    """World XY where the lines of sight through pixels cross the height z."""
    points = []
    for pixel in pixels:
        origin, direction = calibration.ray(tool, pixel)
        if direction[2] < -0.2:  # ignore near-horizontal sight lines
            points.append((origin + direction * (z - origin[2]) / direction[2])[:2])
    return np.array(points).reshape(-1, 2)


def _project(calibration: Calibration, tool: np.ndarray, point: np.ndarray) -> np.ndarray:
    T = np.linalg.inv(tool @ calibration.T_tool_camera)
    pixels, _ = cv2.projectPoints(
        point.reshape(1, 3), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], calibration.K, calibration.distortion
    )
    return pixels.reshape(2)


async def _look(
    arm: Arm,
    xy: np.ndarray,
    z: float,
    *,
    yaw: float = LOOK_YAW,
    tilt: float | None = None,
    speed: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Move to view `xy`; return (frame, tool pose), or None if unreachable."""
    moved = await arm.move_to(float(xy[0]), float(xy[1]), z, yaw, tilt=tilt, speed=speed)
    if moved.outcome == "unreachable":
        return None
    if not moved.ok:
        raise ServoError(f"look move failed: {moved}")
    await asyncio.sleep(SETTLE_SECONDS)
    image = await arm.wrist_frame()
    state = await arm.station.arm(arm.name).state()
    return image, tool_transform(state.tool.position, state.tool.quaternion)


async def measure(
    arm: Arm,
    calibration: Calibration,
    hint: np.ndarray,
    *,
    container: Bin | None = None,
    segmenter: Segmenter = colour_segmenter,
    log: Log = print,
) -> tuple[Located, Detector]:
    """Find the part near table point `hint` and measure it from the wrist camera."""
    floor = container.floor if container else 0.0
    height = max(SAFE_Z, (container.rim if container else 0.0) + 0.06)
    guess = np.array([hint[0], hint[1], floor + TYPICAL_HEIGHT])
    views: list[tuple[np.ndarray, np.ndarray, Detector, Blob]] = []

    async def see(xy: np.ndarray) -> bool:
        looked = await _look(arm, xy, height)
        if looked is None:
            return False
        image, tool = looked
        found = segmenter(image, _project(calibration, tool, guess))
        if found is None or found[1].clipped:
            return False
        views.append((image, tool, *found))
        return True

    await see(guess[:2])
    for offset in ((0, SIDE_STEP), (0, -SIDE_STEP), (-SIDE_STEP, 0)):
        if len(views) >= 2:
            break
        await see(guess[:2] + offset)
    if len(views) < 2:
        raise ServoError("could not see a part near that point from two places")

    def crossing() -> tuple[np.ndarray, float]:
        return triangulate([calibration.ray(tool, blob.centre) for _, tool, _, blob in views])

    guess, miss = crossing()
    # A third look from straight over the estimate gives the cleanest outline.
    if await see(guess[:2]):
        guess, miss = crossing()
    if miss > 0.012:
        raise ServoError(f"views disagree ({miss * 1000:.0f} mm): probably different parts")

    image, tool, detector, blob = views[-1]
    centre, middle_z = guess[:2], float(guess[2])
    outline = _on_plane(calibration, tool, blob.contour, middle_z) - centre
    (_, _), (a, b), angle = cv2.minAreaRect((outline * 1000).astype(np.float32))

    nearby = []
    for image_, tool_, detector_, blob_ in views:
        mask = np.zeros(image_.shape[:2], np.uint8)
        cv2.drawContours(mask, [blob_.contour.astype(np.int32)], -1, 255, cv2.FILLED)
        other = other_things(image_, mask, clutter_detector())
        v, u = np.nonzero(other[::3, ::3])
        if len(u):
            points = _on_plane(calibration, tool_, np.column_stack([u, v]) * 3.0, middle_z) - centre
            nearby.append(points[np.linalg.norm(points, axis=1) < NEIGHBOUR_RADIUS])
    if container:
        nearby.append(_wall_points(container, centre))
    neighbours = np.unique(np.vstack(nearby).round(3), axis=0) if nearby else np.empty((0, 2))

    part = Located(
        x=float(centre[0]),
        y=float(centre[1]),
        top_z=middle_z + VISIBLE_CENTRE_BELOW_TOP,
        width=min(a, b) / 1000,
        length=max(a, b) / 1000,
        axis_yaw=math.radians(angle if a >= b else angle + 90),
        offset_error=miss,
        outline=outline,
        neighbours=neighbours,
    )
    log(
        f"located ({part.x * 1000:.0f}, {part.y * 1000:.0f}) mm, top {part.top_z * 1000:.0f} mm,"
        f" {part.width * 1000:.0f} x {part.length * 1000:.0f} mm from {len(views)} views"
        + (f", inside {container.name}" if container else "")
    )
    return part, detector


async def pick_at(
    arm: Arm,
    calibration: Calibration,
    scene: SceneMap,
    pixel: tuple[float, float],
    *,
    attempts: int = 3,
    segmenter: Segmenter | None = None,
    log: Log = print,
) -> PickResult:
    """Pick the part at `pixel` of the scene camera, whether in the open or in a bin."""
    image = await arm.frame(scene.camera)
    hint = to_table(scene.homography(image), pixel)
    container = scene.bin_containing(*hint)
    if segmenter is None:
        # What was pointed at tells which object is meant, e.g. the upper one of a stack.
        colour = colour_at(image, pixel)
        segmenter = only_colour(colour) if colour else colour_segmenter
        log(f"pointed object looks {colour or 'uncoloured'}")
    log(
        f"point ({pixel[0]:.0f}, {pixel[1]:.0f}) -> about ({hint[0] * 1000:.0f},"
        f" {hint[1] * 1000:.0f}) mm" + (f" in {container.name}" if container else " in the open")
    )
    result = PickResult(False, "not attempted")
    misses = 0
    for attempt in range(attempts):
        if attempt:
            log("retrying")
        await arm.lift()
        await arm.open(0.6)
        try:
            part, detector = await measure(
                arm, calibration, hint, container=container, segmenter=segmenter, log=log
            )
        except (ServoError, ValueError) as error:
            result = PickResult(False, str(error))
            continue
        result = await grasp(
            arm,
            part,
            detector,
            log,
            lower=misses * RETRY_LOWER,
            floor=container.floor if container else 0.0,
        )
        misses += 1
        if result.success:
            return result
        hint = np.array([part.x, part.y])  # a miss may have moved it a little
    return result
