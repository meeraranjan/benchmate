"""Calibrate the scene (phone) camera with a ChArUco board held by the gripper.

    uv run python scripts/calibrate_scene.py                    # real arm, camera phone_overhead
    uv run python scripts/calibrate_scene.py --from-dir data/calibration/<run>   # re-solve
    uv run python scripts/calibrate_scene.py --camera sim_overhead --sim         # simulator

Solves the phone's lens and where it is in the robot's coordinates (and, as a by-product,
how the board sits in the gripper). Nothing needs measuring: the board only has to stay
rigidly in the jaws.

Steps on the real arm:
 1. The arm moves to a start pose with the fingers level, pointing forward, and opens.
    Hold the board's near edge between the two fingers (one above, one below), flat and
    printed side up. Press Enter; the jaws close on it and the tour starts.
 2. The arm makes small joint moves around that pose, photographing the board.
 3. It returns to the start pose and waits for you to take the board before opening.

The station does not know about the board. Clear the space around the arm (about 25 cm in
every direction from the start pose), keep the power cutoff in reach, and use --first-few
to try only a few poses first. Do not move the phone afterwards.
"""

import asyncio
import json
import math
import time
from pathlib import Path

import cv2
import cyclopts
import numpy as np

from skills.arm import Arm
from skills.calibration import BoardSpec, View, detect, solve, tool_transform

ROOT = Path(__file__).resolve().parents[1]
SPEED = 0.5  # rad/s
SETTLE_SECONDS = 1.7  # the held board stops wobbling, and the phone video catches up
# Start pose, joint degrees (pan, lift, elbow, wrist flex, wrist roll): fingers level and
# pointing forward, about 15-20 cm up. Wrist roll 0 puts one finger above the other, so the
# board is clamped by its near edge and lies flat.
START_DEGREES = (0.0, -80.0, 69.0, 11.0, 0.0)
# Joint offset limits (degrees) around the start: pan, lift, elbow, wrist flex, wrist roll.
# Roll is one-sided: the slanted camera sees a positively rolled board edge-on.
LOW_DEGREES = (-28.0, -10.0, -12.0, -20.0, -30.0)
HIGH_DEGREES = (28.0, 10.0, 12.0, 20.0, 0.0)
# The board reaches well past the fingers: limit how far a pose tips it down (positive) or
# up, which is the sum of the lift, elbow and wrist flex offsets.
PITCH_DEGREES = (-35.0, 8.0)
MIN_TOOL_Z = 0.07  # a pose that ends lower than this is not used again


def offsets(count: int, seed: int = 3) -> np.ndarray:
    """Well-spread joint offsets (radians), starting at zero, ordered to keep moves short."""
    rng = np.random.default_rng(seed)
    low, high = np.array(LOW_DEGREES), np.array(HIGH_DEGREES)
    middle, half = (low + high) / 2, (high - low) / 2
    pool = rng.uniform(-1, 1, (3000, 5))  # -1..1 spans low..high
    pitch = (middle + pool * half)[:, 1:4].sum(axis=1)
    pool = pool[(pitch >= PITCH_DEGREES[0]) & (pitch <= PITCH_DEGREES[1])]
    chosen = [-middle / half]  # the start pose
    while len(chosen) < count:
        distance = np.min([np.linalg.norm(pool - c, axis=1) for c in chosen], axis=0)
        chosen.append(pool[int(np.argmax(distance))])
    ordered = [chosen.pop(0)]
    while chosen:
        nearest = min(range(len(chosen)), key=lambda i: np.linalg.norm(chosen[i] - ordered[-1]))
        ordered.append(chosen.pop(nearest))
    return np.radians(middle + np.array(ordered) * half)


def as_view(found, position, quaternion) -> View:
    # A fixed camera watching a moving board is the wrist-camera problem with the arm pose
    # inverted, so the same solver applies: "T_tool_camera" becomes the camera in the base
    # frame, and "T_base_board" the board in the tool frame.
    return View(*found, np.linalg.inv(tool_transform(position, quaternion)))


async def capture(arm: Arm, camera: str, spec: BoardSpec, poses: int, directory: Path):
    centre = np.array((await arm.station.arm(arm.name).state()).measured_joints)
    views, records, size = [], [], (0, 0)
    for number, delta in enumerate(offsets(poses)):
        # A pose past a joint limit is retried mirrored, then smaller.
        for variant in (delta, delta * np.array([1, 1, -1, 1, 1]), delta * np.array([0.5, 0.5, -0.3, 0.5, 0.8])):
            moved = await arm.lease.arm(arm.name).move_to_joints(
                list(centre + variant), max_joint_speed=SPEED
            )
            if moved.outcome.value != "rejected":
                break
        if not moved.completed:
            if moved.outcome.value == "rejected":
                print(f"pose {number + 1:2d}: refused by the station ({moved.detail}); skipped")
                continue
            raise RuntimeError(f"move failed, stopping: {moved.outcome} {moved.detail}")
        await asyncio.sleep(SETTLE_SECONDS)
        state = await arm.station.arm(arm.name).state()
        if state.tool.position[2] < MIN_TOOL_Z:
            print(f"pose {number + 1:2d}: ends too low; skipped")
            continue
        image = await arm.frame(camera)
        size = (image.shape[1], image.shape[0])
        name = f"view{number:02d}.png"
        cv2.imwrite(str(directory / name), image)
        records.append({"image": name, "position": state.tool.position, "quaternion": state.tool.quaternion})
        (directory / "poses.json").write_text(json.dumps({"board": vars(spec), "views": records}, indent=2))
        found = detect(image, spec)
        print(f"pose {number + 1:2d}: " + (f"{len(found[1])} corners" if found else "board not seen"))
        if found:
            views.append(as_view(found, state.tool.position, state.tool.quaternion))
    await arm.lease.arm(arm.name).move_to_joints(list(centre), max_joint_speed=SPEED)
    return views, size


def load_run(directory: Path):
    data = json.loads((directory / "poses.json").read_text())
    spec = BoardSpec(**data["board"])
    views, size = [], (0, 0)
    for record in data["views"]:
        image = cv2.imread(str(directory / record["image"]))
        size = (image.shape[1], image.shape[0])
        found = detect(image, spec)
        if found:
            views.append(as_view(found, record["position"], record["quaternion"]))
    return spec, views, size


def finish(spec: BoardSpec, views, size, camera: str, out: Path) -> None:
    result = solve(views, size)
    T = result.T_tool_camera  # the camera in the robot base frame (see as_view)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "camera": camera,
        "image_size": list(size),
        "camera_matrix": result.K.tolist(),
        "distortion": result.distortion.tolist(),
        "T_base_camera": T.tolist(),
        "T_tool_board": result.T_base_board.tolist(),
        "lens_error_px": result.lens_error_px,
        "fit_error_px": result.fit_error_px,
        "heldout_error_mm": result.heldout_error_mm,
        "views_used": result.views_used,
        "board": vars(spec),
    }, indent=2))
    position = T[:3, 3] * 1000
    print(f"\nviews used        {result.views_used}")
    print(f"focal length      {result.K[0, 0]:.1f}, {result.K[1, 1]:.1f} px")
    print(f"camera position   ({position[0]:.0f}, {position[1]:.0f}, {position[2]:.0f}) mm in the robot frame")
    print(f"fit error         {result.fit_error_px:.2f} px")
    print(f"held-out error    {result.heldout_error_mm:.1f} mm on the board (median)")
    if result.heldout_error_mm > 6:
        print("WARNING: above 6 mm. Check the board did not slip, the square size, and that the"
              " phone did not move or refocus.")
    print("Check the camera position against a tape measure.")
    print(f"saved {out}")


app = cyclopts.App(help=__doc__)


@app.default
async def main(
    *,
    camera: str = "phone_overhead",
    poses: int = 28,
    first_few: int | None = None,
    square_mm: float = 25.0,
    marker_mm: float = 20.0,
    dictionary: str = "DICT_6X6_250",
    out: Path | None = None,
    from_dir: Path | None = None,
    sim: bool = False,
    list_poses: bool = False,
) -> None:
    """
    Parameters
    ----------
    list_poses: Print the joint poses of the tour and exit.
    first_few: Visit only this many poses (a clearance check); nothing is solved if under 10.
    square_mm: Measured side of one printed square.
    sim: Simulator: no prompts, and the held board is attached for you.
    """
    spec = BoardSpec(square_mm=square_mm, marker_mm=marker_mm, dictionary=dictionary)
    if list_poses:  # no robot needed
        print("joint degrees: pan, lift, elbow, wrist flex, wrist roll")
        for number, delta in enumerate(offsets(first_few or poses)):
            print(f"{number + 1:2d}", (np.array(START_DEGREES) + np.degrees(delta)).round(1).tolist())
        return
    out = out or ROOT / "config" / ("sim_scene_camera.json" if sim else "scene_camera.json")
    if from_dir:
        spec, views, size = load_run(from_dir)
        finish(spec, views, size, camera, out)
        return
    async with Arm.connect("calibrate-scene", speed=SPEED, park_on_exit=False) as arm:
        await arm.frame(camera)  # fail before moving if the phone is not streaming
        parked = await arm.home()  # clear of the table first
        if not parked.ok:
            raise SystemExit(f"cannot reach the parking pose: {parked}")
        start = await arm.lease.arm(arm.name).move_to_joints(
            list(np.radians(START_DEGREES)), max_joint_speed=SPEED
        )
        if not start.completed:
            raise SystemExit(f"cannot reach the start pose: {start.outcome} {start.detail}")
        pose = await arm.pose()
        print(f"start pose: {pose}")
        await arm.open(0.4)
        if sim:
            (Path("/tmp/bm-sim") / "attach_board").write_text(
                json.dumps({"position": [pose.x, pose.y, pose.z], "approach": list(pose.approach)})
            )
            await asyncio.sleep(0.5)
            await arm.close()  # fingers shut on the (drawn) board, as on the real arm
        else:
            await asyncio.to_thread(
                input,
                "Hold the board's near edge between the fingers (one above, one below), flat,"
                " printed side up. Clear the space around the arm. Press Enter: the jaws close"
                " and the tour starts (Ctrl+C to cancel). ",
            )
            await arm.close()
        directory = ROOT / "data" / "calibration" / f"scene-{time.strftime('%Y%m%d-%H%M%S')}"
        directory.mkdir(parents=True)
        views, size = await capture(arm, camera, spec, first_few or poses, directory)
        print(f"captures in {directory}")
        if not sim:
            await asyncio.to_thread(input, "Hold the board, then press Enter to open the jaws. ")
            await arm.open(0.5)
    if len(views) >= 10:
        finish(spec, views, size, camera, out)
    else:
        print(f"only {len(views)} usable views; need 10 to solve")


if __name__ == "__main__":
    app()
