import math

import numpy as np

from skills.grasp_plan import plan_grasps


def box(length: float, width: float) -> np.ndarray:
    return np.array([[x, y] for x in (-length / 2, length / 2) for y in (-width / 2, width / 2)])


def blob(x: float, y: float) -> np.ndarray:
    return np.array([[x + dx, y + dy] for dx in (-0.005, 0, 0.005) for dy in (-0.005, 0, 0.005)])


def test_grips_across_the_short_side_and_opens_only_as_needed():
    narrow = plan_grasps(box(0.05, 0.02), np.empty((0, 2)))[0]
    wide = plan_grasps(box(0.05, 0.04), np.empty((0, 2)))[0]
    assert math.isclose(abs(math.sin(narrow.yaw)), 1.0)
    assert narrow.opening < wide.opening < 0.6


def test_keeps_both_fingers_away_from_neighbours():
    neighbour = blob(0.0, -0.03)
    plan = plan_grasps(box(0.025, 0.025), neighbour)[0]
    assert plan.clearance >= 0.008


def test_reports_nothing_when_surrounded():
    ring = np.vstack([blob(0.025 * math.cos(a), 0.025 * math.sin(a)) for a in np.linspace(0, 6.28, 24)])
    assert plan_grasps(box(0.025, 0.025), ring) == []
