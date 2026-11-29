"""Run the BenchMate test bench in MuJoCo against a RUA station.

Wraps RUA's examples/mujoco_sim fixture with benchmate's scene (sim/scene.xml), adds the
scene's fixed cameras (e.g. "overhead"), and exposes two test-only hooks in the socket
directory:

  objects.json  ground-truth part poses, rewritten ~10x per simulated second
  reset         touch this file to put every part back at its start pose
  hand.json     {"position": [x, y, z]} places the stand-in hand (bowl); z is its base

Skills never read these; only tests do.

    uv run --project ../rua/examples/mujoco_sim python sim/run_sim.py /tmp/bm-sim
"""

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "rua/examples/mujoco_sim"
sys.path.insert(0, str(FIXTURE))

import cyclopts  # noqa: E402
import numpy as np  # noqa: E402
from arm_config import load_station_arms  # noqa: E402
from camera_server import CAMERA_SOCKET_NAME, CameraServer  # noqa: E402
from mujoco_runtime import mujoco  # noqa: E402
from PIL import Image  # noqa: E402
from scene import (  # noqa: E402
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from settings import MujocoSettings  # noqa: E402
from sim_plant import PlantArm, serve_plants  # noqa: E402

SCENE = Path(__file__).with_name("scene.xml")
GROUND_TRUTH_PERIOD_SECONDS = 0.1
BOARD_DEPTH = 0.153  # the sim board's short side, with its white margin
# Grip contact tuning (sim only). The fingers' collision shapes are convex hulls of the
# finger meshes, so a pinched part touches them at only a few points; with the stock
# soft contacts it slowly slides out. These settings hold a grasped part still.
NOSLIP_ITERATIONS = 10
FINGER_FRICTION = (2.0, 0.05, 0.0005)  # sliding, torsional, rolling
FINGER_SOLREF = (0.005, 1.0)
GRIPPER_BODIES = ("gripper_link", "moving_jaw")


# Firm contacts for everything that is not the arm (table, trays, parts, the hand).
SCENE_SOLREF = (0.004, 1.0)  # needs a timestep of 2 ms or less, or MuJoCo softens it
SCENE_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
TIMESTEP_SECONDS = 0.002
SOLVER_ITERATIONS = 100


def tune_scene_contacts(model) -> int:
    """Firm, non-penetrating contacts for the scene; returns geoms changed."""
    model.opt.iterations = max(model.opt.iterations, SOLVER_ITERATIONS)
    model.opt.ls_iterations = max(model.opt.ls_iterations, 50)
    changed = 0
    for geom in range(model.ngeom):
        if model.body(model.geom_bodyid[geom]).name.startswith("arm_"):
            continue
        model.geom_solref[geom] = SCENE_SOLREF
        model.geom_solimp[geom] = SCENE_SOLIMP
        changed += 1
    return changed


def tune_grip_contacts(model) -> int:
    """Grippy, firm finger contacts and the no-slip solver; returns geoms changed."""
    model.opt.noslip_iterations = NOSLIP_ITERATIONS
    changed = 0
    for geom in range(model.ngeom):
        body = model.body(model.geom_bodyid[geom]).name
        if any(name in body for name in GRIPPER_BODIES) and (
            model.geom_contype[geom] or model.geom_conaffinity[geom]
        ):
            model.geom_friction[geom] = FINGER_FRICTION
            model.geom_condim[geom] = 4
            model.geom_solref[geom] = FINGER_SOLREF
            changed += 1
    return changed

app = cyclopts.App(help=__doc__)


@app.default
def main(
    socket_directory: Path,
    *,
    viewer: bool = False,
    scene: Path = SCENE,
    grip_tuning: bool = True,
) -> None:
    configs = load_station_arms(socket_directory)
    settings = MujocoSettings(
        environment=scene.resolve(),
        **({"timestep_seconds": TIMESTEP_SECONDS} if grip_tuning else {}),
    )
    model, data = build_scene(configs, settings)
    if grip_tuning:
        print(
            f"contact tuning: {tune_grip_contacts(model)} finger geoms, noslip on,"
            f" {tune_scene_contacts(model)} scene geoms firm, timestep {model.opt.timestep * 1000:g} ms",
            flush=True,
        )

    free_bodies = {
        model.body(model.jnt_bodyid[j]).name: int(model.jnt_qposadr[j])
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    }
    free_dofs = [
        int(model.jnt_dofadr[j])
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    start_qpos = data.qpos.copy()

    wrist_cameras = {
        WRIST_CAMERA_NAME
        if len(configs) == 1
        else scene_name(arm, WRIST_CAMERA_NAME): scene_name(arm, WRIST_CAMERA_NAME)
        for arm in configs
    }
    scene_cameras = {
        model.camera(i).name: model.camera(i).name
        for i in range(model.ncam)
        if model.camera(i).name not in wrist_cameras.values()
    }
    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": overview_camera(configs),
        **wrist_cameras,
        **scene_cameras,
    }
    renderers: dict[tuple[int, int], mujoco.Renderer] = {}
    # Scene cameras may render larger when the scene allows it (<global offwidth=...>), like
    # a phone does; the wrist and overview stay at the fixture's size.
    large = (int(model.vis.global_.offheight), int(model.vis.global_.offwidth))

    def render(camera: str) -> bytes:
        size = (FRAME_HEIGHT, FRAME_WIDTH)
        if camera in scene_cameras and large[1] > FRAME_WIDTH:
            size = large
        if size not in renderers:
            renderers[size] = mujoco.Renderer(model, *size)
        renderer = renderers[size]
        renderer.update_scene(data, camera=camera_views[camera])
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=90)
        return encoded.getvalue()

    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME, sorted(camera_views), render
    )

    truth_path = socket_directory / "objects.json"
    hand_path = socket_directory / "hand.json"
    hand_mocap = int(model.body_mocapid[model.body("hand").id]) if model.nmocap else -1
    hand_stamp = 0.0
    reset_path = socket_directory / "reset"
    last_truth = -1.0

    window = None
    if viewer:
        # WHY: GLFW aborts the whole process if the X server refuses the connection, so
        # ask first with a throwaway process.
        probe = subprocess.run(
            [sys.executable, "-c", "import glfw, sys; sys.exit(0 if glfw.init() else 1)"],
            capture_output=True,
            check=False,
        )
        if probe.returncode:
            print("viewer: cannot open the display; running headless", flush=True)
        else:
            from mujoco import viewer as mujoco_viewer

            # Passive: this loop keeps stepping the physics; the window only displays it.
            window = mujoco_viewer.launch_passive(model, data)
            window.cam.lookat[:] = (0.22, 0.02, 0.04)
            window.cam.distance, window.cam.azimuth, window.cam.elevation = 0.8, 145, -30
    last_sync = 0.0

    # Held calibration board (sim/calib_scene.py --held): a mocap body that follows the
    # gripper, placed flat at the tool when "attach_board" is touched.
    board_path = socket_directory / "attach_board"
    board = next((i for i in range(model.nbody) if model.body(i).name == "held_board"), -1)
    gripper_body = next(
        (i for i in range(model.nbody) if model.body(i).name.endswith("gripper_link")), -1
    )
    board_offset: tuple[np.ndarray, np.ndarray] | None = None

    def follow_gripper() -> None:
        nonlocal board_offset
        if board < 0 or gripper_body < 0:
            return
        # Copies: these arrays are live views that change with every step.
        position = data.xpos[gripper_body].copy()
        rotation = data.xmat[gripper_body].reshape(3, 3).copy()
        if board_path.exists():
            try:
                grip = json.loads(board_path.read_text())
            except ValueError:
                return  # half-written; the next step retries
            board_path.unlink(missing_ok=True)
            forward = np.array([grip["approach"][0], grip["approach"][1], 0.0])
            forward /= np.linalg.norm(forward)
            # Clamped by its near edge (15 mm between the fingers), lying flat.
            centre = np.array(grip["position"]) + forward * (BOARD_DEPTH / 2 - 0.015)
            board_offset = (rotation.T @ (centre - position), rotation.T)  # flat in the world
        if board_offset is None:
            return
        offset, relative = board_offset
        mocap = model.body_mocapid[board]
        data.mocap_pos[mocap] = position + rotation @ offset
        quaternion = np.zeros(4)
        mujoco.mju_mat2Quat(quaternion, (rotation @ relative).flatten())
        data.mocap_quat[mocap] = quaternion

    def after_step() -> None:
        nonlocal last_truth, last_sync, hand_stamp
        if hand_mocap >= 0 and hand_path.exists() and hand_path.stat().st_mtime != hand_stamp:
            hand_stamp = hand_path.stat().st_mtime
            try:
                data.mocap_pos[hand_mocap] = json.loads(hand_path.read_text())["position"]
            except (ValueError, KeyError):
                pass  # half-written; the next step retries
        if window is not None and time.monotonic() - last_sync >= 1 / 30:
            last_sync = time.monotonic()
            if window.is_running():
                window.sync()
        follow_gripper()
        if reset_path.exists():
            reset_path.unlink(missing_ok=True)
            for address in free_bodies.values():
                data.qpos[address : address + 7] = start_qpos[address : address + 7]
            for dof in free_dofs:
                data.qvel[dof : dof + 6] = 0.0
            mujoco.mj_forward(model, data)
        if data.time - last_truth >= GROUND_TRUTH_PERIOD_SECONDS:
            last_truth = data.time
            truth = {
                "sim_time": float(data.time),
                "objects": {
                    name: {
                        "position": [float(v) for v in data.qpos[a : a + 3]],
                        "quaternion_wxyz": [float(v) for v in data.qpos[a + 3 : a + 7]],
                    }
                    for name, a in free_bodies.items()
                },
                "hand": [float(v) for v in data.mocap_pos[hand_mocap]] if hand_mocap >= 0 else None,
            }
            temporary = truth_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(truth))
            os.replace(temporary, truth_path)
        cameras.serve_pending()

    arms = {}
    for arm, config in configs.items():
        if config.sim_plant is None:
            raise ValueError(f"{arm}: station did not configure a simulator plant")
        scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
        gripper = (
            scene_name(arm, settings.gripper_joint)
            if config.simulation_model.gripper_force_fraction is not None
            else None
        )
        arms[arm] = PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )
    print(f"cameras: {sorted(camera_views)}  parts: {sorted(free_bodies)}", flush=True)
    try:
        serve_plants(model, data, arms, socket_directory, after_step=after_step)
    finally:
        cameras.close()
        if window is not None:
            window.close()
        for renderer in renderers.values():
            renderer.close()


if __name__ == "__main__":
    app()
