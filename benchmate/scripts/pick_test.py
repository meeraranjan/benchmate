"""Try one real pick, pointed at from the scene camera.

    uv run python scripts/pick_test.py --dry-run             # find the part, move nothing
    uv run python scripts/pick_test.py                       # pick, hold, put back
    uv run python scripts/pick_test.py --pixel 293 797       # point instead of colour

Finds the largest blob of `--colour` on the table in front of the arm (a stand-in for the
model's point), saves the scene frame with it marked to data/pick_test.jpg, and picks it
after you press Enter. Position and height come from the calibrated scene camera. Ctrl+C
stops.
"""

import asyncio
from pathlib import Path

import cv2
import cyclopts
import numpy as np

from hebbian_rua import StationClient
from skills.api import ROOT, BenchMate
from skills.grasp_plan import plan_grasps
from skills.pick import FINGER_DEPTH, MIN_GRASP_Z
from skills.scene_map import CalibratedScene, SceneMap, to_pixel, to_table
from skills.scene_pick import describe, measure_from_scene
from skills.vision import colour_detector, find_blob

AREA_X, AREA_Y = (0.13, 0.40), (-0.22, 0.22)  # where a part may be, metres


def find(image: np.ndarray, scene: SceneMap, colour: str):
    H = scene.homography(image)
    corners = [(x, y) for x, y in zip((*AREA_X, *AREA_X[::-1]), (AREA_Y[0], AREA_Y[0], AREA_Y[1], AREA_Y[1]))]
    area = np.array([to_pixel(H, c) for c in corners], np.int32)
    mask = cv2.fillPoly(np.zeros(image.shape[:2], np.uint8), [area], 255)
    blob = find_blob(image, lambda img: colour_detector(colour)(img) & mask)
    return H, area, blob


app = cyclopts.App(help=__doc__)


@app.default
async def main(
    *,
    colour: str = "yellow",
    pixel: tuple[float, float] | None = None,
    speed: float = 0.5,
    dry_run: bool = False,
    out: Path = ROOT / "data/pick_test.jpg",
) -> None:
    scene = CalibratedScene.from_camera(ROOT / "config/scene_camera.json")
    async with StationClient() as station:
        jpeg = (await station.camera_jpeg(scene.camera)).jpeg
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    H, area, blob = find(image, scene, colour)
    if pixel is None:
        if blob is None:
            raise SystemExit(f"no {colour} part seen on the table area")
        pixel = (float(blob.centre[0]), float(blob.centre[1]))
    x, y = to_table(H, pixel) * 1000
    fit = measure_from_scene(image, scene, pixel)
    print(describe(fit))
    plans = plan_grasps(fit.part.outline, fit.part.neighbours)
    if not plans:
        raise SystemExit("no grasp: too wide, or neighbours too close")
    grasp_z = max(MIN_GRASP_Z, fit.part.top_z - FINGER_DEPTH)
    print(f"grasp height {grasp_z * 1000:.0f} mm, {len(plans)} jaw angles clear of neighbours")
    c = fit.corners.astype(int)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        cv2.line(image, tuple(c[a]), tuple(c[b]), (255, 0, 0), 1)
    cv2.polylines(image, [area], True, (0, 255, 0), 2)
    cv2.drawMarker(image, (int(pixel[0]), int(pixel[1])), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image)
    print(f"target pixel ({pixel[0]:.0f}, {pixel[1]:.0f}), about ({x:.0f}, {y:.0f}) mm on the table; see {out}")
    if dry_run:
        return
    await asyncio.to_thread(input, "Check the image and clear the area. Press Enter to pick (Ctrl+C cancels). ")
    async with BenchMate.connect(speed=speed) as bench:
        result = await bench.pick({"pixel": list(pixel)}, label=f"{colour} part")
        print(result.to_agent())
        if result.success:
            await asyncio.to_thread(input, "Holding it. Press Enter to put it back down. ")
            grasp = bench.held
            await bench.arm.move_to(grasp.part.x, grasp.part.y, grasp.grip_height + 0.003, speed=0.4)
            await bench.arm.open(0.6)
            await bench.arm.move_delta(dz=0.04)


if __name__ == "__main__":
    app()
