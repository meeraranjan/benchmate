"""Calibrate the wrist camera against a ChArUco board on the table.

    uv run python scripts/calibrate_wrist.py --print-board        # make the PDF to print
    uv run python scripts/calibrate_wrist.py --dry-run            # lift off the table, list poses, no tour
    uv run python scripts/calibrate_wrist.py                      # real arm, camera "wrist"
    uv run python scripts/calibrate_wrist.py --camera sim_wrist   # simulator
    uv run python scripts/calibrate_wrist.py --from-dir data/calibration/<run>  # re-solve

Put the board flat in front of the robot, centre about 25 cm from the base, long side
left-to-right, and clear everything else away. It must not move during the run. The arm
keeps its tool point at least 8 cm above the table.
"""

import asyncio
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import cyclopts
import numpy as np

from skills.arm import Arm
from skills.calibration import BoardSpec, Calibration, View, detect, solve, tool_transform, write_printable_pdf

ROOT = Path(__file__).resolve().parents[1]
SPEED = 0.6  # rad/s
SETTLE_SECONDS = 0.6


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    yaw_degrees: float
    tilt_degrees: float

    def features(self) -> np.ndarray:
        # Scaled so that ~5 cm of travel counts like ~25 degrees of rotation.
        return np.array(
            [self.x / 0.05, self.y / 0.05, self.z / 0.04, self.yaw_degrees / 25, self.tilt_degrees / 12]
        )


def candidate_poses() -> list[Pose]:
    return [
        Pose(x, y, z, 90 + yaw, tilt)
        for x, y, z, yaw, tilt in itertools.product(
            (0.19, 0.22, 0.25, 0.28),
            (-0.05, 0.0, 0.05),
            (0.08, 0.11),
            (-55, -25, 0, 25, 55),
            (0, 15, 30),
        )
    ]


def spread(poses: list[Pose], count: int) -> list[Pose]:
    """The `count` most mutually different poses, ordered to keep moves short."""
    features = np.array([p.features() for p in poses])
    chosen = [int(np.argmin(np.linalg.norm(features - features.mean(0), axis=1)))]
    while len(chosen) < min(count, len(poses)):
        distance = np.min(
            [np.linalg.norm(features - features[i], axis=1) for i in chosen], axis=0
        )
        chosen.append(int(np.argmax(distance)))
    order = [chosen.pop(0)]
    while chosen:
        nearest = min(chosen, key=lambda i: np.linalg.norm(features[i] - features[order[-1]]))
        chosen.remove(nearest)
        order.append(nearest)
    return [poses[i] for i in order]


async def capture(
    arm: Arm, spec: BoardSpec, count: int, directory: Path
) -> tuple[list[View], tuple[int, int]]:
    reachable = []
    for pose in candidate_poses():
        if await arm.reachable(
            pose.x, pose.y, pose.z, math.radians(pose.yaw_degrees), math.radians(pose.tilt_degrees)
        ):
            reachable.append(pose)
    print(f"{len(reachable)} of {len(candidate_poses())} candidate poses are reachable")
    views: list[View] = []
    size = (0, 0)
    records = []
    for number, pose in enumerate(spread(reachable, count)):
        moved = await arm.move_to(
            pose.x,
            pose.y,
            pose.z,
            math.radians(pose.yaw_degrees),
            tilt=math.radians(pose.tilt_degrees),
            allow_flip=False,
            speed=SPEED,
        )
        if moved.outcome == "unreachable":
            continue
        if not moved.ok:
            raise RuntimeError(f"move failed, stopping: {moved}")
        await asyncio.sleep(SETTLE_SECONDS)
        image = await arm.wrist_frame()
        state = await arm.station.arm(arm.name).state()
        size = (image.shape[1], image.shape[0])
        name = f"view{number:02d}.png"
        cv2.imwrite(str(directory / name), image)
        records.append(
            {"image": name, "position": state.tool.position, "quaternion": state.tool.quaternion}
        )
        found = detect(image, spec)
        print(
            f"pose {number + 1:2d}: ({pose.x * 100:.0f}, {pose.y * 100:.0f}, {pose.z * 100:.0f}) cm"
            f" yaw {pose.yaw_degrees:.0f}° tilt {pose.tilt_degrees}°  "
            + (f"{len(found[1])} corners" if found else "board not seen")
        )
        if found:
            views.append(View(*found, tool_transform(state.tool.position, state.tool.quaternion)))
        (directory / "poses.json").write_text(
            json.dumps({"board": vars(spec), "views": records}, indent=2)
        )
    return views, size


def load_run(directory: Path) -> tuple[BoardSpec, list[View], tuple[int, int]]:
    data = json.loads((directory / "poses.json").read_text())
    spec = BoardSpec(**data["board"])
    views, size = [], (0, 0)
    for record in data["views"]:
        image = cv2.imread(str(directory / record["image"]))
        size = (image.shape[1], image.shape[0])
        found = detect(image, spec)
        if found:
            views.append(View(*found, tool_transform(record["position"], record["quaternion"])))
    return spec, views, size


def report(result: Calibration, out: Path) -> None:
    K = result.K
    offset = result.T_tool_camera[:3, 3] * 1000
    print(f"\nviews used          {result.views_used}")
    print(f"focal length (px)   {K[0, 0]:.1f}, {K[1, 1]:.1f}   centre {K[0, 2]:.1f}, {K[1, 2]:.1f}")
    print(f"camera from tool    {offset.round(1)} mm")
    print(f"lens fit error      {result.lens_error_px:.2f} px")
    print(f"arm + camera error  {result.fit_error_px:.2f} px")
    print(f"held-out error      {result.heldout_error_mm:.1f} mm on the table (median)")
    if result.heldout_error_mm > 5:
        print("WARNING: above 5 mm. Check the board is flat and still, and --square-mm is right.")
    print(f"saved {out}")


app = cyclopts.App(help=__doc__)


@app.default
async def main(
    *,
    camera: str = "wrist",
    poses: int = 24,
    square_mm: float = 25.0,
    marker_mm: float = 20.0,
    dictionary: str = "DICT_6X6_250",
    out: Path | None = None,
    print_board: bool = False,
    dry_run: bool = False,
    from_dir: Path | None = None,
) -> None:
    """
    Parameters
    ----------
    square_mm: Measured side of one printed square. Measure it; printers rescale.
    marker_mm: Side of the black marker inside a square (scale it with square_mm).
    out: Result file. Default: config/<camera>_camera.json
    """
    spec = BoardSpec(square_mm=square_mm, marker_mm=marker_mm, dictionary=dictionary)
    out = out or ROOT / "config" / f"{camera}_camera.json"
    if print_board:
        path = ROOT / "config" / "charuco_a4.pdf"
        path.parent.mkdir(exist_ok=True)
        write_printable_pdf(path, spec)
        print(f"wrote {path}\nPrint at 100% on A4 landscape, tape it flat to something stiff.")
        return
    if from_dir:
        spec, views, size = load_run(from_dir)
    else:
        async with Arm.connect("calibrate-wrist", wrist_camera=camera, speed=SPEED) as arm:
            if dry_run:
                reachable = [
                    p for p in candidate_poses()
                    if await arm.reachable(p.x, p.y, p.z, math.radians(p.yaw_degrees), math.radians(p.tilt_degrees))
                ]
                for p in spread(reachable, poses):
                    print(p)
                print(f"{len(reachable)} reachable. (The arm was enabled and lifted, no tour made.)")
                return
            await arm.frame(camera)  # fail early if the camera is missing
            directory = ROOT / "data" / "calibration" / f"{camera}-{time.strftime('%Y%m%d-%H%M%S')}"
            directory.mkdir(parents=True)
            await arm.home()
            views, size = await capture(arm, spec, poses, directory)
            print(f"captures in {directory}")
    result = solve(views, size)
    result.save(out, spec)
    report(result, out)


if __name__ == "__main__":
    app()
