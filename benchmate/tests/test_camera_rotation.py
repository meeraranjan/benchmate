"""Frames from the phone overhead are rotated 90° clockwise; other cameras are untouched."""

import cv2
import numpy as np

from skills.arm import decode_frame


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()  # lossless, still decodable by imdecode


def test_phone_overhead_rotates_clockwise():
    image = np.zeros((40, 60, 3), np.uint8)  # 60 wide, 40 tall
    image[0, 0] = (255, 255, 255)  # top-left pixel
    rotated = decode_frame("phone_overhead", _jpeg(image))
    assert rotated.shape == (60, 40, 3)  # now 40 wide, 60 tall
    assert tuple(rotated[0, 39]) == (255, 255, 255)  # top-left moved to top-right


def test_other_cameras_unchanged():
    image = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    for camera in ("wrist", "sim_overhead", "sim_wrist"):
        assert np.array_equal(decode_frame(camera, _jpeg(image)), image)
