"""Pixel -> table from a camera calibration: no robot or images needed."""

import json

import cv2
import numpy as np
import pytest

from skills.assist import raw_pixel, upright
from skills.calibration import Calibration, mount_from_urdf, tool_transform
from skills.scene_map import CalibratedScene, to_table
from skills.scene_pick import _box, measure_from_scene, see_from_wrist
from skills.servo import Located
from skills.vision import colour_detector


def test_calibrated_scene_maps_pixels_back_to_the_table(tmp_path):
    # A slanted camera about 60 cm up, to the right of the arm.
    eye, aim = np.array([0.05, -0.35, 0.6]), np.array([0.25, 0.0, 0.0])
    forward = (aim - eye) / np.linalg.norm(aim - eye)
    side = np.cross(forward, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([side, np.cross(forward, side), forward]), eye
    K = np.array([[960.0, 0, 360], [0, 960.0, 640], [0, 0, 1]])
    distortion = np.array([0.1, -0.2, 0, 0, 0])
    path = tmp_path / "scene_camera.json"
    path.write_text(json.dumps({
        "camera": "phone_overhead", "image_size": [720, 1280], "camera_matrix": K.tolist(),
        "distortion": distortion.tolist(), "T_base_camera": T.tolist(),
    }))
    scene = CalibratedScene.from_camera(path)
    H = scene.homography(np.zeros((1280, 720, 3), np.uint8))
    inverse = np.linalg.inv(T)
    for point in ([0.2, 0.0], [0.3, -0.1], [0.15, 0.1]):
        pixel = cv2.projectPoints(
            np.float64([[*point, 0]]), cv2.Rodrigues(inverse[:3, :3])[0], inverse[:3, 3], K, distortion
        )[0].ravel()
        assert np.linalg.norm(to_table(H, pixel) - point) < 0.006
    with pytest.raises(ValueError):
        scene.homography(np.zeros((720, 1280, 3), np.uint8))  # phone rotated


def test_scene_fit_recovers_a_box_and_its_height(tmp_path):
    eye, aim = np.array([0.05, -0.37, 0.6]), np.array([0.3, -0.03, 0.0])
    forward = (aim - eye) / np.linalg.norm(aim - eye)
    side = np.cross(forward, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([side, np.cross(forward, side), forward]), eye
    path = tmp_path / "scene_camera.json"
    path.write_text(json.dumps({
        "camera": "phone_overhead", "image_size": [720, 1280],
        "camera_matrix": [[960.0, 0, 360], [0, 960.0, 640], [0, 0, 1]],
        "distortion": [0, 0, 0, 0, 0], "T_base_camera": T.tolist(),
    }))
    scene = CalibratedScene.from_camera(path)
    for truth in ([0.30, -0.04, 0.6, 0.060, 0.022, 0.020], [0.25, 0.05, -0.9, 0.040, 0.030, 0.040]):
        corners = _box(np.array(truth[:5]), truth[5])
        image = np.full((1280, 720, 3), 220, np.uint8)
        hull = cv2.convexHull(scene.project(corners).astype(np.float32))
        cv2.fillConvexPoly(image, hull.astype(np.int32), (0, 230, 230))
        pixel = tuple(hull.reshape(-1, 2).mean(0))
        fit = measure_from_scene(image, scene, pixel)
        assert np.hypot(fit.part.x - truth[0], fit.part.y - truth[1]) < 0.005
        assert abs(fit.part.top_z - truth[5]) < 0.008


def test_wrist_view_corrects_the_scene_estimate():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    calibration = Calibration((1280, 720), K, np.zeros(5), mount_from_urdf(), np.eye(4), 0, 0, 0)
    # Fingers straight down, 10 cm above a part that is 12 mm from where the scene put it.
    tool = tool_transform([0.30, -0.04, 0.10], [0.7071068, 0.7071068, 0.0, 0.0])
    truth = np.array([0.310, -0.047])
    corners = _box(np.array([*truth, 0.8, 0.045, 0.018]), 0.018)[4:]
    camera = np.linalg.inv(tool @ calibration.T_tool_camera)
    pixels = cv2.projectPoints(corners, cv2.Rodrigues(camera[:3, :3])[0], camera[:3, 3], K, np.zeros(5))[0]
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.fillConvexPoly(image, cv2.convexHull(pixels.astype(np.float32)).astype(np.int32), (0, 230, 230))
    estimate = Located(0.30, -0.04, 0.024, 0.016, 0.047, 0.0, 0.0, np.zeros((4, 2)), np.empty((0, 2)))
    seen, clipped = see_from_wrist(image, tool, calibration, estimate, colour_detector("yellow"))
    assert not clipped
    assert np.hypot(seen.x - truth[0], seen.y - truth[1]) < 0.004
    assert abs(np.degrees(seen.axis_yaw - 0.8) % 180) < 6 or abs(np.degrees(seen.axis_yaw - 0.8) % 180 - 180) < 6


def test_upright_scene_pixel_maps_back_to_the_raw_frame():
    raw = np.zeros((1280, 720, 3), np.uint8)
    raw[300, 500] = 255
    turned = upright(raw)
    assert turned.shape == (720, 1280, 3)
    v, u = np.argwhere(turned[:, :, 0])[0]
    assert raw_pixel((u, v), 720) == (500, 300)
