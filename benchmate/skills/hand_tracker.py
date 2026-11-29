"""Hand detection and centre tracking with MediaPipe Hand Landmarker (no colour cues).

    tracker = HandTracker()
    for hand in tracker.detect(frame_bgr):
        hand.centre, hand.box          # pixels

The model file is models/hand_landmarker.task (scripts/get_hand_model.sh downloads it).
Detection is CPU work: from async code call it through `asyncio.to_thread`.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

MODEL = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
# Wrist and the four finger knuckles: their mean stays put when the fingers move.
PALM_LANDMARKS = (0, 5, 9, 13, 17)


@dataclass(frozen=True)
class Hand:
    centre: tuple[float, float]  # palm centre, pixels (u, v)
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 around all landmarks, pixels
    landmarks: np.ndarray  # 21 x 2 pixels
    handedness: str  # "Left" / "Right" as MediaPipe labels it (assumes a mirrored image)
    score: float


class HandTracker:
    def __init__(
        self,
        model: Path = MODEL,
        *,
        max_hands: int = 2,
        min_confidence: float = 0.5,
        video: bool = True,
    ) -> None:
        """`video=True` tracks across frames (faster, steadier); False treats each alone."""
        if not model.is_file():
            raise FileNotFoundError(f"{model} is missing: run scripts/get_hand_model.sh")
        self.video = video
        self._last_ms = -1
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_hands=max_hands,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        )

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> list[Hand]:
        """Hands in a BGR frame, largest first."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            # MediaPipe requires strictly increasing timestamps.
            now = int(time.monotonic() * 1000) if timestamp_ms is None else timestamp_ms
            self._last_ms = max(now, self._last_ms + 1)
            found = self._landmarker.detect_for_video(image, self._last_ms)
        else:
            found = self._landmarker.detect(image)
        height, width = frame_bgr.shape[:2]
        hands = []
        for landmarks, label in zip(found.hand_landmarks, found.handedness):
            points = np.array([(p.x * width, p.y * height) for p in landmarks])
            centre = points[list(PALM_LANDMARKS)].mean(axis=0)
            low = np.clip(points.min(axis=0), 0, (width - 1, height - 1)).astype(int)
            high = np.clip(points.max(axis=0), 0, (width - 1, height - 1)).astype(int)
            hands.append(
                Hand(
                    centre=(float(centre[0]), float(centre[1])),
                    box=(int(low[0]), int(low[1]), int(high[0]), int(high[1])),
                    landmarks=points,
                    handedness=label[0].category_name,
                    score=float(label[0].score),
                )
            )
        return sorted(
            hands, key=lambda h: (h.box[2] - h.box[0]) * (h.box[3] - h.box[1]), reverse=True
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def draw_hands(frame_bgr: np.ndarray, hands: list[Hand]) -> np.ndarray:
    """A copy of the frame with each hand's box, landmarks and palm centre."""
    out = frame_bgr.copy()
    for hand in hands:
        x0, y0, x1, y1 = hand.box
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 255), 2)
        for u, v in hand.landmarks:
            cv2.circle(out, (int(u), int(v)), 2, (255, 255, 255), -1)
        u, v = (int(c) for c in hand.centre)
        cv2.drawMarker(out, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 22, 3)
        cv2.putText(out, f"({u}, {v}) {hand.score:.2f}", (x0, max(y0 - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return out
