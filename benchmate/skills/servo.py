"""Locate a part with the wrist camera by moving the arm and watching the image.

Centring and orientation need no calibration or object sizes. Three
measurements are made from moves whose size the arm knows:

1. Image Jacobian: nudge the tool in X and Y and see how the part moves in the image.
   This gives pixels per metre at the part's depth, in world directions.
2. Horizontal offset: turn the wrist about the finger axis. A part lying on that axis
   stays put in the image; how far it moves says how far off the axis it is.
3. Depth: tip the fingers by a known angle about the tool point. A part further below the
   tool point swings further, so the shift gives its distance along the finger axis.

If a wrist calibration is given, step 3 is replaced: height comes from where the lines of
sight from the views already taken cross.

With the Jacobian, the part's image outline also converts to metres, giving its width and
long-axis direction.
"""

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from skills.arm import PAN_AXIS_XY, Arm, wrap_angle
from skills.calibration import Calibration, tool_transform, triangulate
from skills.vision import Blob, Detector, clutter_detector, find_blob, other_things

HOVER_Z = 0.08
TILT = math.radians(15)  # reachable over the whole input mat at HOVER_Z
YAW = math.pi / 2
PROBE = 0.015  # metres, Jacobian nudge
YAW_STEP = math.radians(35)
# Tried in order; smaller steps are reachable in more places but measure less precisely.
TILT_STEPS = tuple(math.radians(d) for d in (14, -14, 10, -10, 7, -7))
SETTLE_SECONDS = 0.25
SEARCH_XY = [(0.23, 0.0), (0.27, 0.0), (0.23, 0.06), (0.27, 0.06), (0.23, -0.06), (0.27, -0.06)]
CENTRED = 0.005  # metres
MIN_BASELINE = 0.04  # camera travel between the furthest views, for a usable height
SIDE_STEP = 0.05
# Crossed lines of sight meet at the middle of what is visible, below the top surface.
# Rough value from three simulated parts.
VISIBLE_CENTRE_BELOW_TOP = 0.006
MAX_STEP = 0.05
NEIGHBOUR_RADIUS = 0.12  # metres around the target that matter for finger clearance
# Where the servo may take the tool, to keep estimates from running out of reach.
X_RANGE, Y_RANGE = (0.17, 0.30), (-0.12, 0.12)


class ServoError(RuntimeError):
    pass


@dataclass(frozen=True)
class Located:
    x: float  # part centre, world metres
    y: float
    top_z: float  # estimated height of the visible surface
    width: float  # short side of the footprint
    length: float  # long side
    axis_yaw: float  # world direction of the long side
    offset_error: float  # last measured distance from the finger axis
    outline: np.ndarray  # N x 2 world offsets from (x, y), metres
    neighbours: np.ndarray  # M x 2 world offsets of other things near the part


Log = Callable[[str], None]


def _radial(x: float, y: float) -> np.ndarray:
    d = np.array([x - PAN_AXIS_XY[0], y - PAN_AXIS_XY[1]])
    return d / np.linalg.norm(d)


class _View:
    """Tool pose commands at hover height, plus observations of the target."""

    def __init__(self, arm: Arm, detector: Detector) -> None:
        self.arm = arm
        self.detector = detector
        self.image: np.ndarray | None = None  # frame behind the latest `see`
        self.tool: np.ndarray | None = None  # tool pose (4x4) at that frame
        self.sightings: list[tuple[np.ndarray, np.ndarray]] = []  # (tool pose, pixel)

    async def go(self, xy: np.ndarray, yaw: float = YAW, tilt: float = TILT) -> bool:
        result = await self.arm.move_to(
            float(xy[0]), float(xy[1]), HOVER_Z, yaw, tilt=tilt, allow_flip=False
        )
        if result.outcome == "unreachable":
            return False
        if not result.ok:
            raise ServoError(f"hover move failed: {result}")
        await asyncio.sleep(SETTLE_SECONDS)
        return True

    async def see(self) -> Blob | None:
        self.image = await self.arm.wrist_frame()
        state = await self.arm.station.arm(self.arm.name).state()
        self.tool = tool_transform(state.tool.position, state.tool.quaternion)
        blob = find_blob(self.image, self.detector)
        if blob is not None and not blob.clipped:
            self.sightings.append((self.tool, blob.centre))
        return blob

    async def need(self, what: str) -> Blob:
        blob = await self.see()
        if blob is None:
            raise ServoError(f"lost the target while {what}")
        return blob

    async def jacobian(
        self, xy: np.ndarray, origin: Blob, views: list[tuple[np.ndarray, Blob]]
    ) -> np.ndarray:
        """2x2 d(pixel)/d(part position) in world XY; the negative of d(pixel)/d(tool)."""
        columns = []
        for axis in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
            for sign in (1.0, -1.0):  # step the other way if the first is unreachable
                if await self.go(xy + sign * PROBE * axis):
                    blob = await self.see()
                    if blob is not None:
                        columns.append(-(blob.centre - origin.centre) / (sign * PROBE))
                        views.append((self.image, blob))
                        break
            else:
                raise ServoError("could not probe the image Jacobian")
        jacobian = np.column_stack(columns)
        if abs(np.linalg.det(jacobian)) < 1e4:  # < ~100 px per metre: nothing moved
            raise ServoError(f"degenerate image Jacobian {jacobian.round()}")
        return jacobian


async def _search(view: _View, log: Log) -> np.ndarray:
    """Hover over a few spots; keep the one that sees the most of the target."""
    best: tuple[tuple[bool, float], np.ndarray] | None = None
    for spot in SEARCH_XY:
        xy = np.array(spot)
        if not await view.go(xy):
            continue
        blob = await view.see()
        if blob is None:
            continue
        score = (not blob.clipped, blob.area)
        if best is None or score > best[0]:
            best = (score, xy)
        if not blob.clipped:
            break
    if best is None:
        raise ServoError("target not visible from any search pose")
    log(f"search: seen from ({best[1][0] * 1000:.0f}, {best[1][1] * 1000:.0f}) mm")
    return best[1]


def _neighbour_points(
    views: list[tuple[np.ndarray, Blob]],
    jacobian: np.ndarray,
    detector: Detector,
    clutter: Detector,
) -> np.ndarray:
    """Positions of other things relative to the target, merged over several viewpoints.

    Each view is referenced to where the target appears in it, so the tool's movement
    between views cancels. Pixels are mapped at the target's depth, which is approximate
    for much taller or lower neighbours.
    """
    found = []
    for image, blob in views:
        other = other_things(image, detector(image), clutter)
        v, u = np.nonzero(other[::3, ::3])
        if len(u):
            pixels = np.column_stack([u, v]) * 3.0
            found.append(np.linalg.solve(jacobian, (pixels - blob.centre).T).T)
    if not found:
        return np.empty((0, 2))
    points = np.vstack(found)
    points = points[np.linalg.norm(points, axis=1) < NEIGHBOUR_RADIUS]
    return np.unique(points.round(3), axis=0)  # 1 mm grid


async def _tilt_depth(view: _View, jacobian: np.ndarray, xy: np.ndarray) -> tuple[float, Blob]:
    """Distance along the finger axis from how far a tilt about the tool point swings it."""
    await view.go(xy)
    level = await view.need("measuring depth")
    for step in TILT_STEPS:
        if await view.go(xy, tilt=TILT + step):
            tipped = await view.need("tilting")
            break
    else:
        raise ServoError("cannot tilt the wrist here")
    swing = np.linalg.solve(jacobian, tipped.centre - level.centre)
    return float(np.linalg.norm(swing) / abs(step)), level


async def _calibrated_height(
    view: _View, calibration: Calibration, xy: np.ndarray, log: Log
) -> float:
    """Height of the part's visible centre, from lines of sight already collected."""

    def rays() -> list[tuple[np.ndarray, np.ndarray]]:
        return [calibration.ray(tool, pixel) for tool, pixel in view.sightings]

    def baseline() -> float:
        origins = np.array([o for o, _ in rays()])
        if len(origins) < 2:
            return 0.0
        return float(np.linalg.norm(origins[:, None] - origins[None], axis=2).max())

    for dy in (SIDE_STEP, -SIDE_STEP):
        if baseline() >= MIN_BASELINE:
            break
        if await view.go(xy + np.array([0.0, dy])):
            await view.see()
    if baseline() < MIN_BASELINE:
        raise ServoError("views are too close together to measure height")
    point, miss = triangulate(rays())
    log(
        f"height from {len(view.sightings)} views: {point[2] * 1000:.1f} mm"
        f" (baseline {baseline() * 1000:.0f} mm, ray miss {miss * 1000:.1f} mm)"
    )
    return float(point[2]) + VISIBLE_CENTRE_BELOW_TOP


async def locate(
    arm: Arm,
    detector: Detector,
    log: Log = print,
    *,
    clutter: Detector | None = None,
    calibration: Calibration | None = None,
) -> Located:
    """Servo above the target and measure its position, height, size and direction."""
    view = _View(arm, detector)
    xy = await _search(view, log)
    offset = np.array([np.inf, np.inf])
    jacobian = None
    for iteration in range(5):
        if not await view.go(xy):
            raise ServoError(f"pose over {xy.round(3)} is unreachable")
        origin = await view.need("measuring")
        views = [(view.image, origin)]
        jacobian = await view.jacobian(xy, origin, views)

        for step in (YAW_STEP, -YAW_STEP):
            if await view.go(xy, yaw=YAW + step):
                turned = await view.need("rotating")
                break
        else:
            raise ServoError("cannot rotate the wrist here")
        # The camera turns by +step, so relative to it the part turns by -step.
        c, s = math.cos(-step), math.sin(-step)
        turn = np.array([[c, -s], [s, c]]) - np.eye(2)
        offset = np.linalg.solve(turn, np.linalg.solve(jacobian, turned.centre - origin.centre))
        distance = float(np.linalg.norm(offset))
        log(f"servo {iteration}: off-axis by {distance * 1000:.1f} mm")
        if distance < CENTRED:
            break
        move = offset * min(1.0, MAX_STEP / distance)
        xy = np.array(
            [np.clip(xy[0] + move[0], *X_RANGE), np.clip(xy[1] + move[1], *Y_RANGE)]
        )
    assert jacobian is not None
    if np.linalg.norm(offset) > 3 * CENTRED:
        raise ServoError(f"did not converge: {np.linalg.norm(offset) * 1000:.0f} mm off")

    if calibration is not None:
        top_z = await _calibrated_height(view, calibration, xy, log)
        distance_along = (HOVER_Z - top_z) / math.cos(TILT)
        await view.go(xy)
        level = await view.need("measuring depth")
    else:
        distance_along, level = await _tilt_depth(view, jacobian, xy)
        top_z = HOVER_Z - distance_along * math.cos(TILT)

    await view.go(xy)
    seen = await view.need("measuring shape")
    views.append((view.image, seen))
    neighbours = _neighbour_points(views, jacobian, detector, clutter or clutter_detector())
    # Outline in metres relative to its centroid, in world directions.
    outline = np.linalg.solve(jacobian, (seen.contour - seen.centre).T).T
    (_, _), (side_a, side_b), angle = cv2.minAreaRect((outline * 1000).astype(np.float32))
    long_angle = math.radians(angle if side_a >= side_b else angle + 90)
    # The part centre is where the finger axis reaches its depth, plus the residual offset.
    last = np.linalg.solve(jacobian, seen.centre - level.centre)
    centre = xy + math.sin(TILT) * distance_along * _radial(*xy) + offset + last
    found = Located(
        x=float(centre[0]),
        y=float(centre[1]),
        top_z=float(top_z),
        width=min(side_a, side_b) / 1000,
        length=max(side_a, side_b) / 1000,
        axis_yaw=wrap_angle(long_angle),
        offset_error=float(np.linalg.norm(offset)),
        outline=outline,
        neighbours=neighbours,
    )
    log(
        f"located ({found.x * 1000:.0f}, {found.y * 1000:.0f}) mm, top {found.top_z * 1000:.0f} mm,"
        f" {found.width * 1000:.0f} x {found.length * 1000:.0f} mm,"
        f" long axis {math.degrees(found.axis_yaw):.0f}°"
    )
    return found
