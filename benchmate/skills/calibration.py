"""Wrist camera calibration from a ChArUco board lying anywhere on the table.

Two things are solved, from views of the board taken at known tool poses:
  * the lens (camera matrix and distortion), and
  * where the camera sits relative to the tool point (hand-eye).
The board's own position is solved too, so it does not need to be measured or placed
precisely; it only has to stay still during the run.

Transforms are 4x4, named T_a_b: maps points in frame b into frame a. The camera frame is
OpenCV's (x right, y down, z forward).
"""

import json
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MIN_CORNERS = 8
MIN_VIEWS = 10


@dataclass(frozen=True)
class BoardSpec:
    columns: int = 7
    rows: int = 5
    square_mm: float = 25.0
    marker_mm: float = 20.0
    dictionary: str = "DICT_6X6_250"  # marker IDs start at 0

    def board(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard(
            (self.columns, self.rows), self.square_mm / 1000, self.marker_mm / 1000, dictionary
        )

    def image(self, pixels_per_mm: float) -> np.ndarray:
        size = (
            round(self.columns * self.square_mm * pixels_per_mm),
            round(self.rows * self.square_mm * pixels_per_mm),
        )
        return self.board().generateImage(size, marginSize=0)


def write_printable_pdf(path: Path, spec: BoardSpec) -> None:
    """The board at true size, centred on a landscape A4 page, with a 100 mm check bar."""
    dpmm = 300 / 25.4
    page = np.full((round(210 * dpmm), round(297 * dpmm)), 255, np.uint8)
    board = spec.image(dpmm)
    top = (page.shape[0] - board.shape[0]) // 2
    left = (page.shape[1] - board.shape[1]) // 2
    if top < 0 or left < 0:
        raise ValueError("board does not fit on landscape A4")
    page[top : top + board.shape[0], left : left + board.shape[1]] = board
    bar_y, bar_x = page.shape[0] - round(12 * dpmm), left
    page[bar_y : bar_y + 8, bar_x : bar_x + round(100 * dpmm)] = 0
    cv2.putText(
        page,
        f"100 mm bar - print at 100% scale. Square = {spec.square_mm:g} mm",
        (bar_x, bar_y - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        0,
        2,
    )
    write_a4_pdf(path, page)


def write_a4_pdf(path: Path, page: np.ndarray) -> None:
    """A grayscale image as one full landscape A4 page."""
    data = zlib.compress(page.tobytes())
    height, width = page.shape
    page_w, page_h = 297 / 25.4 * 72, 210 / 25.4 * 72
    draw = f"q {page_w:.3f} 0 0 {page_h:.3f} 0 0 cm /B Do Q".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.3f} {page_h:.3f}]"
        " /Resources << /XObject << /B 4 0 R >> >> /Contents 5 0 R >>".encode(),
        f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height}"
        " /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode"
        f" /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream",
        f"<< /Length {len(draw)} >>\nstream\n".encode() + draw + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


@dataclass(frozen=True)
class View:
    object_points: np.ndarray  # N x 3, board frame
    image_points: np.ndarray  # N x 2, pixels
    T_base_tool: np.ndarray


def detect(image: np.ndarray, spec: BoardSpec) -> tuple[np.ndarray, np.ndarray] | None:
    """(board points, pixels) of the chessboard corners found, or None if too few."""
    board = spec.board()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    object_points, image_points = board.matchImagePoints(corners, ids)
    object_points = object_points.reshape(-1, 3)
    # Corners all on one line cannot fix a pose.
    if np.linalg.matrix_rank(object_points[:, :2] - object_points[:, :2].mean(0), 1e-4) < 2:
        return None
    return object_points.astype(np.float32), image_points.reshape(-1, 2).astype(np.float32)


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = np.ravel(translation)
    return T


def tool_transform(position: list[float], quaternion_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = np.array(quaternion_xyzw) / np.linalg.norm(quaternion_xyzw)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return transform(rotation, np.array(position))


def _from_vector(v: np.ndarray) -> np.ndarray:
    return transform(cv2.Rodrigues(v[:3])[0], v[3:])


def _to_vector(T: np.ndarray) -> np.ndarray:
    return np.concatenate([cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])


@dataclass(frozen=True)
class Calibration:
    image_size: tuple[int, int]
    K: np.ndarray
    distortion: np.ndarray
    T_tool_camera: np.ndarray
    T_base_board: np.ndarray
    lens_error_px: float
    fit_error_px: float
    views_used: int
    heldout_error_mm: float | None = None

    def predict(self, view: View) -> np.ndarray:
        """Where the board corners should appear for this tool pose."""
        T_camera_board = np.linalg.solve(view.T_base_tool @ self.T_tool_camera, self.T_base_board)
        pixels, _ = cv2.projectPoints(
            view.object_points,
            cv2.Rodrigues(T_camera_board[:3, :3])[0],
            T_camera_board[:3, 3],
            self.K,
            self.distortion,
        )
        return pixels.reshape(-1, 2)

    def ray(self, T_base_tool: np.ndarray, pixel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(origin, unit direction) in the base frame of the line of sight through a pixel."""
        T_base_camera = T_base_tool @ self.T_tool_camera
        u, v = cv2.undistortPoints(
            np.float64(pixel).reshape(1, 1, 2), self.K, self.distortion
        ).ravel()
        direction = T_base_camera[:3, :3] @ np.array([u, v, 1.0])
        return T_base_camera[:3, 3], direction / np.linalg.norm(direction)

    def table_error_mm(self, view: View) -> np.ndarray:
        """For each corner: cast its pixel ray onto the board plane; distance from truth.

        This is the error that matters for picking: where the arm thinks a seen point is.
        """
        T_base_camera = view.T_base_tool @ self.T_tool_camera
        normalised = cv2.undistortPoints(
            view.image_points.reshape(-1, 1, 2), self.K, self.distortion
        ).reshape(-1, 2)
        rays = np.column_stack([normalised, np.ones(len(normalised))]) @ T_base_camera[:3, :3].T
        origin = T_base_camera[:3, 3]
        normal = self.T_base_board[:3, 2]
        distance = (self.T_base_board[:3, 3] - origin) @ normal / (rays @ normal)
        hits = origin + rays * distance[:, None]
        truth = view.object_points @ self.T_base_board[:3, :3].T + self.T_base_board[:3, 3]
        return np.linalg.norm(hits - truth, axis=1) * 1000

    def save(self, path: Path, spec: BoardSpec) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "image_size": list(self.image_size),
            "camera_matrix": self.K.tolist(),
            "distortion": self.distortion.tolist(),
            "T_tool_camera": self.T_tool_camera.tolist(),
            "T_base_board": self.T_base_board.tolist(),
            "lens_error_px": self.lens_error_px,
            "fit_error_px": self.fit_error_px,
            "heldout_error_mm": self.heldout_error_mm,
            "views_used": self.views_used,
            "board": vars(spec),
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        d = json.loads(path.read_text())
        return cls(
            tuple(d["image_size"]),
            np.array(d["camera_matrix"]),
            np.array(d["distortion"]),
            np.array(d["T_tool_camera"]),
            np.array(d["T_base_board"]),
            d["lens_error_px"],
            d["fit_error_px"],
            d["views_used"],
            d.get("heldout_error_mm"),
        )


def _refine(
    views: list[View], K: np.ndarray, distortion: np.ndarray, X: np.ndarray, B: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on camera mounting and board pose over every corner."""

    def residuals(p: np.ndarray) -> np.ndarray:
        trial = Calibration((0, 0), K, distortion, _from_vector(p[:6]), _from_vector(p[6:]), 0, 0, 0)
        r = np.concatenate([(trial.predict(v) - v.image_points).ravel() for v in views])
        # Huber-style down-weighting so a few bad corners or tool poses do not dominate.
        return r * np.minimum(1.0, np.sqrt(2.0 / np.maximum(np.abs(r), 1e-9)))

    p = np.concatenate([_to_vector(X), _to_vector(B)])
    damping = 1e-3
    r = residuals(p)
    for _ in range(60):
        J = np.column_stack(
            [(residuals(p + 1e-6 * e) - r) / 1e-6 for e in np.eye(len(p))]
        )
        A, g = J.T @ J, J.T @ r
        step = np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-9), -g)
        r_new = residuals(p + step)
        if r_new @ r_new < r @ r:
            p, r, damping = p + step, r_new, damping / 4
            if np.linalg.norm(step) < 1e-8:
                break
        else:
            damping *= 8
            if damping > 1e9:  # no step improves any more: converged
                break
    return _from_vector(p[:6]), _from_vector(p[6:])


def _solve(views: list[View], image_size: tuple[int, int]) -> Calibration:
    object_points = [v.object_points for v in views]
    image_points = [v.image_points.reshape(-1, 1, 2) for v in views]
    lens_error, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None, flags=cv2.CALIB_FIX_K3
    )
    board_in_camera = [transform(cv2.Rodrigues(r)[0], t) for r, t in zip(rvecs, tvecs)]
    R, t = cv2.calibrateHandEye(
        [v.T_base_tool[:3, :3] for v in views],
        [v.T_base_tool[:3, 3] for v in views],
        [T[:3, :3] for T in board_in_camera],
        [T[:3, 3] for T in board_in_camera],
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    X = transform(R, t)
    B = views[0].T_base_tool @ X @ board_in_camera[0]
    X, B = _refine(views, K, distortion.ravel(), X, B)
    result = Calibration(image_size, K, distortion.ravel(), X, B, float(lens_error), 0.0, len(views))
    errors = np.concatenate(
        [np.linalg.norm(result.predict(v) - v.image_points, axis=1) for v in views]
    )
    object.__setattr__(result, "fit_error_px", float(np.sqrt(np.mean(errors**2))))
    return result


WRIST_URDF = Path(__file__).resolve().parents[2] / "rua/robots/so101/robot-soft-gripper-camera.urdf"
# Lens centre out of the camera board's front face, as in RUA's MuJoCo fixture. The URDF
# stops at the board. Assumes the HBVCAM-W20217 module of RUA's soft-gripper profile.
LENS_FROM_BOARD = 0.016


def mount_from_urdf(urdf: Path = WRIST_URDF) -> np.ndarray:
    """T_tool_camera (OpenCV axes) from the robot model: the design mounting, unmeasured."""
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}

    def origin(name: str, parent: str) -> np.ndarray:
        joint = joints[name]
        if joint.find("parent").get("link") != parent:
            raise ValueError(f"{name} is not attached to {parent} in {urdf}")
        element = joint.find("origin")
        r, p, y = (float(v) for v in element.get("rpy").split())
        x_axis = cv2.Rodrigues(np.array([r, 0.0, 0.0]))[0]
        y_axis = cv2.Rodrigues(np.array([0.0, p, 0.0]))[0]
        z_axis = cv2.Rodrigues(np.array([0.0, 0.0, y]))[0]
        position = np.array([float(v) for v in element.get("xyz").split()])
        return transform(z_axis @ y_axis @ x_axis, position)

    tool = origin("gripper_frame_joint", "gripper_link")
    board = origin("wrist_camera_board_joint", "gripper_link")
    lens = transform(np.eye(3), np.array([0.0, 0.0, LENS_FROM_BOARD]))
    return np.linalg.solve(tool, board @ lens)


def triangulate(rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """The point closest to all lines of sight, and its RMS distance from them (metres)."""
    if len(rays) < 2:
        raise ValueError("need at least two lines of sight")
    projectors = [np.eye(3) - np.outer(d, d) for _, d in rays]
    A = sum(projectors)
    if np.linalg.eigvalsh(A)[0] < 0.01:
        raise ValueError("lines of sight are too nearly parallel")
    point = np.linalg.solve(A, sum(P @ o for P, (o, _) in zip(projectors, rays)))
    miss = [np.linalg.norm(P @ (point - o)) for P, (o, _) in zip(projectors, rays)]
    return point, float(np.sqrt(np.mean(np.square(miss))))


def solve(views: list[View], image_size: tuple[int, int]) -> Calibration:
    """Calibrate from all views; also report error on views held out from a second fit."""
    if len(views) < MIN_VIEWS:
        raise ValueError(f"need at least {MIN_VIEWS} board views, got {len(views)}")
    result = _solve(views, image_size)
    heldout = []
    for fold in range(4):
        train = [v for i, v in enumerate(views) if i % 4 != fold]
        partial = _solve(train, image_size)
        heldout += [partial.table_error_mm(v) for v in views[fold::4]]
    object.__setattr__(
        result, "heldout_error_mm", float(np.median(np.concatenate(heldout)))
    )
    return result
