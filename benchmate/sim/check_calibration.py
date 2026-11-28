"""Compare a sim calibration with the simulator's true camera (needs the sim running).

    uv run --project ../rua/examples/mujoco_sim python sim/check_calibration.py config/sim_wrist_camera.json
"""

import json
import math
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rua/examples/mujoco_sim"))

import numpy as np  # noqa: E402
from arm_config import load_station_arms  # noqa: E402
from mujoco_runtime import mujoco  # noqa: E402
from scene import FRAME_HEIGHT, FRAME_WIDTH, WRIST_CAMERA_FIELD_OF_VIEW_DEGREES, build_scene  # noqa: E402
from settings import MujocoSettings  # noqa: E402


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def main(path: Path, socket_directory: Path = Path("/tmp/bm-sim")) -> None:
    result = json.loads(path.read_text())
    state = json.load(urllib.request.urlopen("http://127.0.0.1:8792/state"))["arms"][0]
    configs = load_station_arms(socket_directory)
    model, data = build_scene(configs, MujocoSettings(environment=Path(__file__).with_name("scene.xml")))
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    for name, angle in zip(names, state["measured_joints"]):
        data.qpos[model.joint(f"arm_{name}").qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    camera = model.camera("arm_wrist").id
    # MuJoCo cameras look along -Z with +Y up; OpenCV along +Z with +Y down.
    R_camera = data.cam_xmat[camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    R_tool = quaternion_matrix(*state["tool"]["quaternion"])
    true_t = R_tool.T @ (data.cam_xpos[camera] - np.array(state["tool"]["position"]))
    true_R = R_tool.T @ R_camera

    estimate = np.array(result["T_tool_camera"])
    K = np.array(result["camera_matrix"])
    focal = FRAME_HEIGHT / 2 / math.tan(math.radians(WRIST_CAMERA_FIELD_OF_VIEW_DEGREES) / 2)
    angle = math.degrees(math.acos(np.clip((np.trace(true_R.T @ estimate[:3, :3]) - 1) / 2, -1, 1)))
    print(f"                    estimated            true")
    print(f"focal (px)          {K[0, 0]:7.1f} {K[1, 1]:7.1f}      {focal:7.1f}")
    print(f"centre (px)         {K[0, 2]:7.1f} {K[1, 2]:7.1f}      {FRAME_WIDTH / 2:.1f} {FRAME_HEIGHT / 2:.1f}")
    print(f"camera offset (mm)  {(estimate[:3, 3] * 1000).round(1)}   {(true_t * 1000).round(1)}")
    print(f"offset error        {np.linalg.norm(estimate[:3, 3] - true_t) * 1000:.1f} mm")
    print(f"rotation error      {angle:.2f} deg")
    board = np.array(result["T_base_board"])
    print(f"board height        {board[2, 3] * 1000:.1f} mm at its corner (true 0.5)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
