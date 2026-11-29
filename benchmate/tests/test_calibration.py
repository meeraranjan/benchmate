"""Solve against synthetic views with a known camera: no robot or images needed."""

import cv2
import numpy as np

from skills.calibration import BoardSpec, View, mount_from_urdf, solve, transform


def rotation(vector) -> np.ndarray:
    return cv2.Rodrigues(np.array(vector, float))[0]


def test_recovers_lens_and_mounting():
    rng = np.random.default_rng(1)
    K = np.array([[420.0, 0, 330], [0, 415.0, 235], [0, 0, 1]])
    distortion = np.array([-0.08, 0.02, 0.0, 0.0, 0.0])
    X = transform(rotation([2.9, 0.1, -0.2]), [0.015, -0.006, 0.11])
    B = transform(rotation([0.0, 0.0, -1.55]), [0.32, 0.1, 0.0])
    points = BoardSpec().board().getChessboardCorners().astype(np.float32)
    centre = (B @ np.append(points.mean(0), 1))[:3]
    views = []
    while len(views) < 20:
        # A camera somewhere above the board, looking roughly at it.
        eye = centre + rng.uniform([-0.12, -0.12, 0.17], [0.12, 0.12, 0.28])
        forward = centre + rng.uniform(-0.02, 0.02, 3) - eye
        forward /= np.linalg.norm(forward)
        spin = rng.uniform(-1.2, 1.2)
        side = np.cross(forward, [np.cos(spin), np.sin(spin), 0])
        side /= np.linalg.norm(side)
        T_base_camera = transform(np.column_stack([side, np.cross(forward, side), forward]), eye)
        T_camera_board = np.linalg.solve(T_base_camera, B)
        pixels = cv2.projectPoints(
            points, cv2.Rodrigues(T_camera_board[:3, :3])[0], T_camera_board[:3, 3], K, distortion
        )[0].reshape(-1, 2)
        inside = np.all((pixels > 0) & (pixels < [640, 480]), axis=1)
        if inside.sum() < 12:
            continue
        noisy = (pixels[inside] + rng.normal(0, 0.2, (inside.sum(), 2))).astype(np.float32)
        views.append(View(points[inside], noisy, T_base_camera @ np.linalg.inv(X)))

    result = solve(views, (640, 480))

    assert abs(result.K[0, 0] - 420) < 6
    assert np.linalg.norm(result.T_tool_camera[:3, 3] - X[:3, 3]) < 0.003
    assert result.heldout_error_mm < 1.0


def test_urdf_mounting_matches_the_simulated_camera():
    T = mount_from_urdf()
    # Values recovered by calibrating the simulated wrist camera.
    assert np.linalg.norm(T[:3, 3] - [-0.0034, 0.0639, -0.0947]) < 0.001
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)
    assert np.isclose(np.degrees(np.arccos(T[2, 2])), 25.0, atol=0.5)
