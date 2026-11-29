"""Wrist camera: calibrate only the lens, and take the camera's mounting from the URDF.

    uv run python scripts/calibrate_lens.py --camera wrist

No arm motion and no sim. Move the ChArUco board by hand in front of the wrist camera
(different distances, tilts and positions, into the image corners); a frame is kept each
time the view changes enough. The camera-to-gripper transform is the design value from
RUA's soft-gripper-camera URDF, so your camera and mount must match it (1 degree off is
roughly 2-3 mm at working distance). Check by eye that the live image shows the fingers at
the bottom. For a measured mounting use calibrate_wrist.py instead.
"""

import asyncio
from pathlib import Path

import cv2
import cyclopts
import numpy as np

from hebbian_rua import StationClient
from skills.calibration import BoardSpec, Calibration, detect, mount_from_urdf

ROOT = Path(__file__).resolve().parents[1]
MIN_MOVE_PIXELS = 40

app = cyclopts.App(help=__doc__)


@app.default
async def main(
    *,
    camera: str = "wrist",
    frames: int = 25,
    square_mm: float = 25.0,
    marker_mm: float = 20.0,
    out: Path = ROOT / "config/wrist_camera.json",
) -> None:
    spec = BoardSpec(square_mm=square_mm, marker_mm=marker_mm)
    mount = mount_from_urdf()  # fail now, not after collecting frames
    objects, images, centres, size = [], [], [], (0, 0)
    async with StationClient() as station:
        print(f"collecting {frames} views; keep moving the board")
        while len(images) < frames:
            jpeg = (await station.camera_jpeg(camera)).jpeg
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            size = (image.shape[1], image.shape[0])
            found = detect(image, spec)
            if found:
                # Position and spread of the corners: changes with any move or tilt.
                signature = np.concatenate([found[1].mean(0), found[1].std(0) * 2])
                if all(np.linalg.norm(signature - c) > MIN_MOVE_PIXELS for c in centres):
                    objects.append(found[0])
                    images.append(found[1].reshape(-1, 1, 2))
                    centres.append(signature)
                    print(f"  view {len(images)}/{frames}: {len(found[1])} corners")
            await asyncio.sleep(0.4)
    error, K, distortion, _, _ = cv2.calibrateCamera(objects, images, size, None, None, flags=cv2.CALIB_FIX_K3)
    result = Calibration(size, K, distortion.ravel(), mount, np.eye(4), float(error), float(error), len(images))
    result.save(out, spec)
    print(f"lens error {error:.2f} px (under 0.8 is good), focal {K[0, 0]:.0f} px")
    print(f"camera mounting from the URDF: {(mount[:3, 3] * 1000).round(1)} mm from the tool point")
    print(f"saved {out}")


if __name__ == "__main__":
    app()
