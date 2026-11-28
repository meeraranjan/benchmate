"""Choose where the two fingers go, given a part's outline and what is around it.

Pure geometry (no robot, no camera), in the horizontal plane around the part.
"""

import math
from dataclasses import dataclass

import numpy as np

# SO-101 soft gripper, measured on the simulator's model. Re-measure on the real arm.
FIXED_FINGER_OFFSET = 0.005  # fixed finger's inner face, +jaw-axis side of the tool point
JAW_OPENINGS = (0.0, 0.2, 0.35, 0.5, 0.7, 0.9)
JAW_GAPS = (0.010, 0.036, 0.050, 0.065, 0.080, 0.095)  # between finger tips, metres
FIXED_THICKNESS = 0.014
MOVING_THICKNESS = 0.016
FINGER_HALF_WIDTH = 0.010

FIXED_CLEARANCE = 0.004  # gap left between the fixed finger and the part
MOVING_CLEARANCE = 0.005  # room between the part and the open moving finger
MAX_PART_WIDTH = 0.060
ENOUGH_CLEARANCE = 0.008  # more room than this is not worth a wider grip
MIN_CLEARANCE = 0.001


@dataclass(frozen=True)
class GraspPlan:
    yaw: float  # jaw yaw; the fixed finger is on the +yaw side
    width: float  # part size across the jaws
    opening: float  # gripper opening for the approach, 0..1
    clearance: float  # smallest distance from a finger's path to a neighbour
    tool_offset: np.ndarray  # tool point relative to the part centre


def jaw_opening(gap: float) -> float:
    return float(np.interp(gap, JAW_GAPS, JAW_OPENINGS))


def _distance_to_box(s: np.ndarray, t: np.ndarray, low: float, high: float) -> float:
    """Smallest distance from the points to the finger area [low, high] x +-half width."""
    if not len(s):
        return math.inf
    ds = np.maximum(np.maximum(low - s, s - high), 0)
    dt = np.maximum(np.abs(t) - FINGER_HALF_WIDTH, 0)
    return float(np.hypot(ds, dt).min())


def plan_grasps(
    outline: np.ndarray, neighbours: np.ndarray, *, step_degrees: int = 10
) -> list[GraspPlan]:
    """Collision-free grasps, best first: narrow across the jaws, then roomy."""
    candidates = []
    for degrees in range(-180, 180, step_degrees):
        yaw = math.radians(degrees)
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-axis[1], axis[0]])
        across = outline @ axis
        width = float(across.max() - across.min())
        if width > MAX_PART_WIDTH:
            continue
        middle = float(across.max() + across.min()) / 2
        s = neighbours @ axis - middle
        t = neighbours @ side
        fixed_face = width / 2 + FIXED_CLEARANCE
        open_face = -(width / 2 + MOVING_CLEARANCE)
        clearance = min(
            _distance_to_box(s, t, fixed_face, fixed_face + FIXED_THICKNESS),
            # The moving finger sweeps from its open position in to the part.
            _distance_to_box(s, t, open_face - MOVING_THICKNESS, -width / 2),
        )
        if clearance < MIN_CLEARANCE:
            continue
        candidates.append(
            GraspPlan(
                yaw=yaw,
                width=width,
                opening=jaw_opening(fixed_face - open_face),
                clearance=clearance,
                tool_offset=(middle + fixed_face - FIXED_FINGER_OFFSET) * axis,
            )
        )
    return sorted(
        candidates, key=lambda c: c.width - min(c.clearance, ENOUGH_CLEARANCE)
    )
