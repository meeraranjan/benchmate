"""Hand tracking on a sample photo (needs scripts/get_hand_model.sh; skipped otherwise)."""

import cv2
import numpy as np
import pytest

from skills.hand_tracker import MODEL, HandTracker, draw_hands

SAMPLE = MODEL.with_name("sample_hands.jpg")
pytestmark = pytest.mark.skipif(
    not (MODEL.is_file() and SAMPLE.is_file()), reason="run scripts/get_hand_model.sh"
)


@pytest.fixture(scope="module")
def photo():
    return cv2.imread(str(SAMPLE))


def test_finds_hands_with_centres_inside_their_boxes(photo):
    with HandTracker(video=False) as tracker:
        hands = tracker.detect(photo)
    assert 1 <= len(hands) <= 2
    for hand in hands:
        x0, y0, x1, y1 = hand.box
        assert x0 < hand.centre[0] < x1 and y0 < hand.centre[1] < y1
        assert hand.landmarks.shape == (21, 2)
    assert draw_hands(photo, hands).shape == photo.shape


def test_centre_follows_the_hand(photo):
    """Shift the picture and the tracked centre moves by the same amount."""
    shifted = cv2.warpAffine(photo, np.float32([[1, 0, 40], [0, 1, 25]]), photo.shape[1::-1])
    with HandTracker(video=False, max_hands=1) as tracker:
        before = tracker.detect(photo)[0]
    with HandTracker(video=False, max_hands=2) as tracker:
        after = tracker.detect(shifted)
    expected = np.add(before.centre, (40, 25))
    assert min(np.linalg.norm(np.subtract(h.centre, expected)) for h in after) < 8


def test_video_mode_accepts_repeated_timestamps(photo):
    with HandTracker() as tracker:
        for _ in range(3):
            assert tracker.detect(photo, timestamp_ms=100)


def test_blank_frame_has_no_hands():
    with HandTracker(video=False) as tracker:
        assert tracker.detect(np.full((480, 640, 3), 60, np.uint8)) == []
