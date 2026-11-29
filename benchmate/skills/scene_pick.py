"""Measure a part from the calibrated scene camera alone: position, footprint and height.

One camera cannot see depth, but with its lens and 3D pose known, and the part resting on
the table, a box standing on the table can only match the part's outline for a limited set
of sizes. The box's position, heading, length, width and height are fitted until its
projection overlaps the colour mask best. Height is the weakest of these: the fit reports
the range of heights that explain the outline almost as well.
"""

import asyncio
import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from skills.arm import SAFE_Z, Arm
from skills.calibration import Calibration, tool_transform
from skills.pick import RETRY_LOWER, PickResult, grasp
from skills.scene_map import CalibratedScene, to_table
from skills.servo import VISIBLE_CENTRE_BELOW_TOP, Located, Log
from skills.vision import Detector, colour_at, colour_detector, find_blob

# Search limits, metres: length, width, height of the box.
SIZE_LOW = np.array([0.012, 0.008, 0.004])
SIZE_HIGH = np.array([0.100, 0.060, 0.060])
HEIGHTS = np.arange(0.006, 0.0601, 0.003)
EQUAL_FIT = 0.015  # overlap this close to the best is not distinguishable
MIN_FIT = 0.65  # worse than this and the outline is not a box on the table
NEIGHBOUR_RADIUS = 0.12
OPENING = 0.5  # jaws half open on the way in: forgiving of a few mm; closed only at the part
# The real wrist camera washes parts out on a white mat (saturation about 60).
WRIST_SATURATION = 45
CLOSE_LOOK_Z = SAFE_Z + 0.015
CLOSE_SETTLE_SECONDS = 0.8
MAX_CORRECTION = 0.05  # a wrist view further than this from the scene estimate is something else


@dataclass(frozen=True)
class SceneFit:
    part: Located
    colour: str
    overlap: float  # intersection over union of the box and the mask, 0..1
    heights: tuple[float, float]  # range that fits about as well, metres
    corners: np.ndarray  # 8 x 2 pixels of the fitted box


def _box(p: np.ndarray, height: float) -> np.ndarray:
    """8 corners of a box on the table: p = (x, y, yaw, length, width)."""
    x, y, yaw, length, width = p
    along = np.array([np.cos(yaw), np.sin(yaw)]) * length / 2
    across = np.array([-np.sin(yaw), np.cos(yaw)]) * width / 2
    base = np.array([x, y]) + [along + across, along - across, -along - across, -along + across]
    return np.vstack([np.column_stack([base, np.full(4, z)]) for z in (0.0, height)])


def _fit_height(scene, mask: np.ndarray, origin: np.ndarray, height: float, start: np.ndarray):
    """Best (overlap, box) at a fixed height, by shrinking coordinate steps."""

    def overlap(p: np.ndarray) -> float:
        if np.any(p[3:] < SIZE_LOW[:2]) or np.any(p[3:] > SIZE_HIGH[:2]):
            return 0.0
        hull = cv2.convexHull((scene.project(_box(p, height)) - origin).astype(np.float32))
        drawn = cv2.fillConvexPoly(np.zeros_like(mask), np.round(hull * 4).astype(np.int32), 1, shift=2)
        union = np.count_nonzero(drawn | mask)
        return np.count_nonzero(drawn & mask) / union if union else 0.0

    best, score = start.copy(), overlap(start)
    steps = np.array([0.008, 0.008, 0.35, 0.010, 0.006])
    while steps[0] > 0.0004:
        improved = False
        for i in range(5):
            for sign in (1, -1):
                trial = best.copy()
                trial[i] += sign * steps[i]
                value = overlap(trial)
                if value > score:
                    best, score, improved = trial, value, True
                    break
        if not improved:
            steps /= 2
    return score, best


def measure_from_scene(image: np.ndarray, scene: CalibratedScene, pixel: tuple[float, float]) -> SceneFit:
    """The coloured part at (or nearest) `pixel`, measured from one scene frame."""
    colour = colour_at(image, pixel)
    if colour is None:
        raise ValueError("could not see a part there: the pointed spot has no clear colour")
    detector = colour_detector(colour)
    contours, _ = cv2.findContours(detector(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= 150]
    if not contours:
        raise ValueError(f"could not see a part: nothing {colour} there")
    contour = max(contours, key=lambda c: cv2.pointPolygonTest(c, (float(pixel[0]), float(pixel[1])), True))
    x, y, w, h = cv2.boundingRect(contour)
    origin = np.array([x - 40, y - 40], float)
    mask = cv2.drawContours(
        np.zeros((h + 80, w + 80), np.uint8), [contour - origin.astype(np.int32)], -1, 1, cv2.FILLED
    )

    H = scene.homography(image)
    moments = cv2.moments(contour)
    centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    outline = cv2.perspectiveTransform(contour.astype(np.float64), H).reshape(-1, 2)
    (_, _), (a, b), angle = cv2.minAreaRect((outline * 1000).astype(np.float32))
    heading = np.radians(angle if a >= b else angle + 90)
    seen = to_table(H, centre)
    towards_camera = scene.position[:2] - seen

    fits = []
    previous = None
    for height in HEIGHTS:
        # The outline's centre sits about half the height up: shift the guess toward the camera.
        shifted = seen + towards_camera * (height / 2) / scene.position[2]
        size = np.clip([max(a, b) / 1000, min(a, b) / 1000], SIZE_LOW[:2], SIZE_HIGH[:2])
        starts = [np.array([*shifted, heading + turn, *size]) for turn in (0.0, 0.3, -0.3)]
        if previous is not None:
            starts.append(previous)
        score, previous = max(
            (_fit_height(scene, mask, origin, height, s) for s in starts), key=lambda f: f[0]
        )
        fits.append((score, height, previous))
    score, height, box = max(fits, key=lambda f: f[0])
    if score < MIN_FIT:
        raise ValueError(f"could not see a part clearly: box overlap only {score:.2f}")
    alike = [f[1] for f in fits if f[0] >= score - EQUAL_FIT]

    bx, by, yaw, length, width = box
    if width > length:
        length, width, yaw = width, length, yaw + np.pi / 2
    base = _box(box, 0.0)[:4, :2]
    edges = np.vstack([
        base[i] + (base[(i + 1) % 4] - base[i]) * np.linspace(0, 1, 20)[:, None] for i in range(4)
    ])

    # Other coloured things near the part, mapped as if flat on the table (tall ones appear
    # further from the camera than they are).
    other = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (0, 110, 35), (180, 255, 255))
    other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cv2.drawContours(other, [contour], -1, 0, cv2.FILLED)
    cv2.drawContours(other, [contour], -1, 0, 15)
    v, u = np.nonzero(other[::3, ::3])
    near = np.empty((0, 2))
    if len(u):
        points = cv2.perspectiveTransform(np.column_stack([u, v]).astype(np.float64)[None] * 3, H)[0] - [bx, by]
        near = np.unique(points[np.linalg.norm(points, axis=1) < NEIGHBOUR_RADIUS].round(3), axis=0)

    part = Located(
        x=float(bx), y=float(by), top_z=float(height), width=float(width), length=float(length),
        axis_yaw=float(yaw), offset_error=0.0, outline=edges - [bx, by], neighbours=near,
    )
    return SceneFit(
        part, colour, float(score), (float(min(alike)), float(max(alike))), scene.project(_box(box, height))
    )


def see_from_wrist(
    image: np.ndarray, tool: np.ndarray, calibration: Calibration, part: Located, detector: Detector
) -> tuple[Located, bool]:
    """`part` re-centred and re-oriented from a wrist frame; also whether it was cut off.

    The scene camera's height is kept: the line of sight is cut at that height.
    """
    z = max(part.top_z - VISIBLE_CENTRE_BELOW_TOP, part.top_z / 2)
    camera = np.linalg.inv(tool @ calibration.T_tool_camera)
    expected, _ = cv2.projectPoints(
        np.float64([[part.x, part.y, z]]), cv2.Rodrigues(camera[:3, :3])[0], camera[:3, 3],
        calibration.K, calibration.distortion,
    )
    expected = expected.ravel()
    contours, _ = cv2.findContours(detector(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= 400]
    if not contours:
        raise ValueError("could not see a part with the wrist camera")
    contour = max(contours, key=lambda c: cv2.pointPolygonTest(c, (float(expected[0]), float(expected[1])), True))
    x, y, w, h = cv2.boundingRect(contour)
    clipped = x <= 1 or y <= 1 or x + w >= image.shape[1] - 1 or y + h >= image.shape[0] - 1

    def on_plane(pixels: np.ndarray) -> np.ndarray:
        rays = [calibration.ray(tool, p) for p in pixels]
        return np.array([(o + d * (z - o[2]) / d[2])[:2] for o, d in rays if d[2] < -0.2])

    filled = cv2.drawContours(np.zeros(image.shape[:2], np.uint8), [contour], -1, 1, cv2.FILLED)
    moments = cv2.moments(filled, binaryImage=True)
    centre = on_plane(np.array([[moments["m10"], moments["m01"]]]) / moments["m00"])
    outline = on_plane(contour[:, 0, :].astype(float))
    if not len(centre) or len(outline) < 8:
        raise ValueError("could not see a part below the wrist camera")
    centre = centre[0]
    off = float(np.hypot(*(centre - [part.x, part.y])))
    if off > MAX_CORRECTION:
        raise ValueError(f"views disagree ({off * 1000:.0f} mm between scene and wrist cameras)")
    (_, _), (a, b), angle = cv2.minAreaRect((outline * 1000).astype(np.float32))
    seen = replace(
        part, x=float(centre[0]), y=float(centre[1]), width=min(a, b) / 1000, length=max(a, b) / 1000,
        axis_yaw=math.radians(angle if a >= b else angle + 90), offset_error=off, outline=outline - centre,
        neighbours=part.neighbours + [part.x, part.y] - centre,
    )
    return seen, clipped


async def look_closer(
    arm: Arm, calibration: Calibration, part: Located, detector: Detector, log: Log = print
) -> Located:
    """Hover over the scene camera's estimate and refine it with the wrist camera."""
    for attempt in range(2):
        moved = await arm.move_to(part.x, part.y, max(CLOSE_LOOK_Z, part.top_z + 0.06), math.pi / 2)
        if not moved.ok:
            raise ValueError(f"cannot reach the close look: {moved}")
        await asyncio.sleep(CLOSE_SETTLE_SECONDS)
        image = await arm.wrist_frame()
        state = await arm.station.arm(arm.name).state()
        tool = tool_transform(state.tool.position, state.tool.quaternion)
        seen, clipped = see_from_wrist(image, tool, calibration, part, detector)
        log(
            f"wrist: part at ({seen.x * 1000:.0f}, {seen.y * 1000:.0f}) mm,"
            f" {seen.offset_error * 1000:.0f} mm from the estimate" + (", cut off" if clipped else "")
        )
        part = seen
        if not clipped:
            return part
    raise ValueError("could not see a part completely with the wrist camera")


async def pick_from_scene(
    arm: Arm,
    scene: CalibratedScene,
    pixel: tuple[float, float],
    *,
    calibration: Calibration | None = None,
    attempts: int = 2,
    log: Log = print,
) -> PickResult:
    """Pick the part at `pixel`: the scene camera says where and how high, then, if the wrist
    camera is calibrated, it refines the centre and angle from close up.

    Without a wrist calibration it only confirms (by colour) that the part came along.
    """
    result = PickResult(False, "not attempted")
    misses = 0
    for attempt in range(attempts):
        if attempt:
            log("retrying")
        await arm.lift()
        try:
            fit = measure_from_scene(await arm.frame(scene.camera), scene, pixel)
        except ValueError as error:
            return result if attempt else PickResult(False, str(error))
        log(describe(fit))
        detector = colour_detector(fit.colour, min_saturation=WRIST_SATURATION)
        part = fit.part
        if calibration is None:
            log("no wrist calibration: grasping from the scene camera alone")
        else:
            await arm.open(OPENING)
            try:
                part = await look_closer(arm, calibration, part, detector, log)
            except ValueError as error:
                result = PickResult(False, str(error), part)
                continue
        result = await grasp(arm, part, detector, log, lower=misses * RETRY_LOWER, opening=OPENING)
        misses += 1
        if result.success:
            return result
        pixel = tuple(scene.project([[fit.part.x, fit.part.y, fit.part.top_z / 2]])[0])
    return result


def describe(fit: SceneFit) -> str:
    part = fit.part
    return (
        f"scene: {fit.colour} part at ({part.x * 1000:.0f}, {part.y * 1000:.0f}) mm,"
        f" {part.length * 1000:.0f} x {part.width * 1000:.0f} mm, height {part.top_z * 1000:.0f} mm"
        f" ({fit.heights[0] * 1000:.0f}-{fit.heights[1] * 1000:.0f}), box overlap {fit.overlap:.2f}"
    )
