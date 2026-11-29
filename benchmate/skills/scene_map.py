"""Where things on the table are, from a fixed scene camera (a slanted phone is fine).

Flat ArUco markers on the table tie the two together. Their positions in the robot frame are
measured once with the calibrated wrist camera. Any scene frame showing them then gives a
homography between its pixels and table XY. The mapping holds for points ON the table
only: anything raised appears shifted away from the camera.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from skills.calibration import write_a4_pdf

MARKER_IDS = (10, 11, 12, 13)
MIN_MARKERS = 2  # 8 corners; 4 markers recommended


def detect_markers(image: np.ndarray) -> dict[int, np.ndarray]:
    """Table marker id -> its 4 corner pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(gray)
    if ids is None:
        return {}
    return {
        int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners) if int(i) in MARKER_IDS
    }


def write_marker_pdf(path: Path, side_mm: float = 40.0) -> None:
    """The four table markers on one A4 page; cut them out with their white borders."""
    dpmm = 300 / 25.4
    page = np.full((round(210 * dpmm), round(297 * dpmm)), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = round(side_mm * dpmm)
    for number, marker in enumerate(MARKER_IDS):
        left = round((35 + (number % 2) * 130) * dpmm)
        top = round((30 + (number // 2) * 100) * dpmm)
        page[top : top + side, left : left + side] = cv2.aruco.generateImageMarker(
            dictionary, marker, side
        )
        border = round(8 * dpmm)
        cv2.rectangle(page, (left - border, top - border), (left + side + border, top + side + border), 160, 2)
        cv2.putText(page, f"table marker {marker}", (left, top + side + border + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    write_a4_pdf(path, page)


@dataclass(frozen=True)
class Bin:
    name: str
    x: float  # centre in the robot frame, metres
    y: float
    rim: float  # rim height above the table, metres
    width: float = 0.070  # inside size along world X and Y, metres
    depth: float = 0.060
    floor: float = 0.004  # inside floor height above the table


@dataclass(frozen=True)
class SceneMap:
    camera: str
    markers: dict[int, np.ndarray]  # id -> 4 x 2 table XY, metres
    bins: tuple[Bin, ...] = ()

    def homography(self, image: np.ndarray) -> np.ndarray:
        """Pixel -> table XY for this frame (so a bumped camera corrects itself)."""
        seen = {i: c for i, c in detect_markers(image).items() if i in self.markers}
        if len(seen) < MIN_MARKERS:
            raise ValueError(f"only {len(seen)} table markers visible to {self.camera}")
        pixels = np.vstack([seen[i] for i in seen])
        table = np.vstack([self.markers[i] for i in seen])
        H, _ = cv2.findHomography(pixels, table, cv2.RANSAC, 0.006)
        if H is None:
            raise ValueError("could not fit the scene mapping")
        return H

    def bin(self, name: str) -> Bin:
        for candidate in self.bins:
            if candidate.name == name:
                return candidate
        raise KeyError(f"no bin {name!r}; mapped bins: {[b.name for b in self.bins]}")

    def bin_containing(self, x: float, y: float, margin: float = 0.012) -> Bin | None:
        """The bin whose inside holds this table point, if any. Flat spots never count."""
        for b in self.bins:
            if b.rim > 0 and abs(x - b.x) < b.width / 2 + margin and abs(y - b.y) < b.depth / 2 + margin:
                return b
        return None

    def with_bin(self, new: Bin) -> "SceneMap":
        return replace(self, bins=(*(b for b in self.bins if b.name != new.name), new))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "camera": self.camera,
            "markers": {str(i): c.tolist() for i, c in self.markers.items()},
            "bins": [vars(b) for b in self.bins],
        }, indent=2))

    @classmethod
    def load(cls, path: Path) -> "SceneMap":
        data = json.loads(path.read_text())
        return cls(
            data["camera"],
            {int(i): np.array(c) for i, c in data["markers"].items()},
            tuple(Bin(**b) for b in data["bins"]),
        )


# Table area the pixel -> table fit covers when it comes from a camera calibration, metres.
WORK_X, WORK_Y = (0.08, 0.45), (-0.30, 0.30)


@dataclass(frozen=True)
class CalibratedScene(SceneMap):
    """The same mapping from a calibrated fixed camera (scripts/calibrate_scene.py).

    No table markers needed, but the camera must not move after calibration: nothing in a
    frame can reveal that it did. The homography is fitted to the lens model over the work
    area, so it is only valid there. The 3D calibration is kept too (`project`), which lets
    the camera estimate a part's height (skills/scene_pick.py).
    """

    fixed: np.ndarray | None = None
    image_size: tuple[int, int] = (0, 0)
    K: np.ndarray | None = None
    distortion: np.ndarray | None = None
    T_base_camera: np.ndarray | None = None

    @property
    def position(self) -> np.ndarray:
        """The camera in the robot frame, metres."""
        return self.T_base_camera[:3, 3]

    def project(self, points: np.ndarray) -> np.ndarray:
        """Robot-frame points (N x 3) -> pixels (N x 2), through the full lens model."""
        T = np.linalg.inv(self.T_base_camera)
        pixels, _ = cv2.projectPoints(
            np.float64(points), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], self.K, self.distortion
        )
        return pixels.reshape(-1, 2)

    def homography(self, image: np.ndarray) -> np.ndarray:
        size = (image.shape[1], image.shape[0])
        if size != self.image_size:
            raise ValueError(f"{self.camera} sends {size}, calibrated at {self.image_size}: recalibrate")
        return self.fixed

    @classmethod
    def from_camera(cls, path: Path) -> "CalibratedScene":
        data = json.loads(path.read_text())
        K, distortion = np.array(data["camera_matrix"]), np.array(data["distortion"])
        T = np.linalg.inv(np.array(data["T_base_camera"]))  # base -> camera
        width, height = data["image_size"]
        x, y = np.meshgrid(np.linspace(*WORK_X, 38), np.linspace(*WORK_Y, 61))
        table = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        pixels = cv2.projectPoints(table, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, distortion)[0].reshape(-1, 2)
        # The distortion polynomial is meaningless far outside the image, so fit inside it.
        inside = np.all((pixels > 0) & (pixels < [width, height]), axis=1)
        if inside.sum() < 20:
            raise ValueError(f"{path}: the camera barely sees the work area")
        H, _ = cv2.findHomography(pixels[inside], table[inside, :2])
        return cls(
            data["camera"], {}, (), H, (width, height), K, distortion, np.array(data["T_base_camera"])
        )


def to_table(H: np.ndarray, pixel: tuple[float, float]) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(pixel).reshape(1, 1, 2), H).ravel()


def to_pixel(H: np.ndarray, point: tuple[float, float]) -> np.ndarray:
    return to_table(np.linalg.inv(H), point)
