"""Partly automated picking: the skill gets close, the agent finishes by looking.

    approach(pixel)      point at an object in the scene image; the arm opens its jaws, goes
                         above it, refines with the wrist camera, turns across it and lowers
                         to a staging height
    nudge(...)           small corrections and the last lowering / rotating, relative
    grab()               close, lift, report whether something is held
    save_bin(name, pixel)  remember a bin's position, when told to
    place(name)            carry the held part above a saved bin and drop it in

Every step returns plain numbers from both calibrated cameras (robot frame, millimetres) and
fresh annotated images, so the agent never has to do the geometry itself.
"""

import asyncio
import json
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np

from hebbian_rua import StationClient
from skills import phone_feed
from skills.arm import PAN_AXIS_XY, Arm, wrap_angle
from skills.calibration import Calibration, tool_transform
from skills.scene_map import CalibratedScene
from skills.scene_pick import OPENING, WRIST_SATURATION, measure_from_scene, see_from_wrist
from skills.servo import Located
from skills.vision import colour_detector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/assist"
SPEED = 0.4  # rad/s
HOVER_Z = 0.10
STAGE_ABOVE_TOP = 0.012
MIN_Z = 0.008
LIFT_Z = 0.09
TOLERANCE = 0.002  # the real arm sags several millimetres: correct until this close
CORRECTIONS = 4
# Releasing over a far bin: lean the fingers further forward, and stop short of the centre.
PLACE_TILTS_DEGREES = (10, 25, 40, 50, 60, 70)
PLACE_SHORT = (0.0, 0.01, 0.02, 0.03)  # metres short of the bin centre, toward the base


# The phone streams the scene sideways. What the agent sees and points at is turned 90
# degrees counter-clockwise; the calibration stays in the raw frame.
def upright(image: np.ndarray) -> np.ndarray:
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def raw_pixel(pixel: tuple[float, float], raw_width: int) -> tuple[float, float]:
    """A pixel of the upright scene image -> the same spot in the raw frame."""
    u, v = pixel
    return raw_width - 1 - v, u


def load_bins(path: Path) -> dict[str, dict]:
    """Saved bin name -> {x, y, rim} in metres."""
    return json.loads(path.read_text()) if path.exists() else {}


def _mm(values) -> list[int]:
    return [int(round(float(v) * 1000)) for v in values]


class Assist:
    def __init__(
        self, arm: Arm, scene: CalibratedScene, wrist: Calibration, *, bins_file: Path, log=print
    ) -> None:
        self.arm, self.scene, self.wrist, self.log = arm, scene, wrist, log
        self.bins_file = bins_file

    @classmethod
    @asynccontextmanager
    async def connect(cls, *, config: Path = ROOT / "config", log=print) -> AsyncIterator["Assist"]:
        """Lease the arm where it is: unlike `Arm.connect`, nothing moves on entry or exit."""
        scene = CalibratedScene.from_camera(config / "scene_camera.json")
        wrist = Calibration.load(config / "wrist_camera.json")
        async with StationClient() as station:
            name = await station.resolve_arm_name(None)
            async with station.holding_lease("assist") as lease:
                yield cls(
                    Arm(station, lease, name, speed=SPEED), scene, wrist, bins_file=config / "bins.json", log=log
                )

    async def scene_frame(self) -> np.ndarray:
        """The phone frame from the station, or from the room named in BM_PHONE_ROOM."""
        room = os.environ.get("BM_PHONE_ROOM")
        if room:
            return await phone_feed.grab(room, self.scene.image_size)
        return await self.arm.frame(self.scene.camera)

    # ---- geometry ------------------------------------------------------------------------

    async def _tool(self) -> np.ndarray:
        state = await self.arm.station.arm(self.arm.name).state()
        return tool_transform(state.tool.position, state.tool.quaternion)

    async def where(self, camera: str, pixel: tuple[float, float], height: float = 0.0) -> list[int]:
        """Robot [x, y] mm where the line of sight through a pixel crosses `height` (metres)."""
        if camera == "wrist":
            origin, direction = self.wrist.ray(await self._tool(), np.array(pixel, float))
        else:
            pixel = raw_pixel(pixel, self.scene.image_size[0])
            u = cv2.undistortPoints(np.float64(pixel).reshape(1, 1, 2), self.scene.K, self.scene.distortion).ravel()
            origin = self.scene.position
            direction = self.scene.T_base_camera[:3, :3] @ [u[0], u[1], 1.0]
        return _mm((origin + direction * (height - origin[2]) / direction[2])[:2])

    async def locate(self, pixel: tuple[float, float]) -> tuple[Located, str]:
        """The pointed object from the scene camera alone: position, height, size, heading."""
        pixel = raw_pixel(pixel, self.scene.image_size[0])
        fit = measure_from_scene(await self.scene_frame(), self.scene, pixel)
        return fit.part, fit.colour

    # ---- motion --------------------------------------------------------------------------

    async def goto(self, x: float, y: float, z: float, yaw: float, tilt: float | None = None) -> str:
        """Move, then re-command until the measured tool is within TOLERANCE of the target."""
        want = np.array([x, y, max(z, MIN_Z)])
        command = want.copy()
        for attempt in range(CORRECTIONS):
            moved = await self.arm.move_to(*command, yaw, tilt=tilt, allow_flip=False)
            if moved.outcome == "unreachable" and tilt is not None:
                moved = await self.arm.move_to(*command, yaw, allow_flip=False)
            if not moved.ok:
                if attempt and moved.outcome == "unreachable":
                    break
                return f"{moved.outcome}: {moved.detail}"
            await asyncio.sleep(0.5)
            here = await self.arm.pose()
            error = want - [here.x, here.y, here.z]
            if np.linalg.norm(error) < TOLERANCE:
                return "ok"
            command = command + np.clip(error, -0.008, 0.008)
        here = await self.arm.pose()
        short = np.linalg.norm(want - [here.x, here.y, here.z]) * 1000
        return f"ok, {short:.0f} mm short"

    async def snapshot(self, grasp_z: float | None = None) -> dict:
        """Save both views. The wrist image marks where the tool is (red) and where it would
        be if lowered straight down to `grasp_z` (green)."""
        OUT.mkdir(parents=True, exist_ok=True)
        wrist = await self.arm.wrist_frame()
        T = await self._tool()
        camera = np.linalg.inv(T @ self.wrist.T_tool_camera)
        marks = [(T[:3, 3], (0, 0, 255))]
        if grasp_z is not None:
            marks.append((np.array([T[0, 3], T[1, 3], grasp_z]), (0, 255, 0)))
        for point, colour in marks:
            pixel = cv2.projectPoints(
                point.reshape(1, 3), cv2.Rodrigues(camera[:3, :3])[0], camera[:3, 3],
                self.wrist.K, self.wrist.distortion,
            )[0].ravel()
            cv2.drawMarker(wrist, (int(pixel[0]), int(pixel[1])), colour, cv2.MARKER_CROSS, 40, 2)
        cv2.imwrite(str(OUT / "wrist.jpg"), wrist)
        cv2.imwrite(str(OUT / "scene.jpg"), upright(await self.scene_frame()))
        pose = await self.arm.pose()
        return {
            "tool_mm": _mm([pose.x, pose.y, pose.z]),
            "jaw_yaw_deg": round(math.degrees(pose.yaw)),
            "opening": None if pose.opening is None else round(pose.opening, 2),
            "wrist_image": str(OUT / "wrist.jpg"),
            "scene_image": str(OUT / "scene.jpg"),
        }

    async def approach(self, pixel: tuple[float, float]) -> dict:
        part, colour = await self.locate(pixel)
        detector = colour_detector(colour, min_saturation=WRIST_SATURATION)
        report = {"scene": {"colour": colour, "position_mm": _mm([part.x, part.y]), "height_mm": round(part.top_z * 1000)}}
        # Jaws close across the long side; the fixed finger stays on the robot's left (+y).
        yaw = lambda p: (p.axis_yaw + math.pi / 2) % math.pi
        await self.arm.gripper(OPENING)
        status = await self.goto(part.x, part.y, HOVER_Z, yaw(part))
        if not status.startswith("ok"):
            return {**report, "status": f"hover {status}"}
        await asyncio.sleep(0.5)
        try:
            part, clipped = see_from_wrist(await self.arm.wrist_frame(), await self._tool(), self.wrist, part, detector)
            report["wrist"] = {
                "position_mm": _mm([part.x, part.y]), "width_mm": round(part.width * 1000),
                "length_mm": round(part.length * 1000), "long_axis_deg": round(math.degrees(wrap_angle(part.axis_yaw))),
                "cut_off": clipped,
            }
        except ValueError as error:
            report["wrist"] = {"error": str(error)}
        stage = part.top_z + STAGE_ABOVE_TOP
        grasp_z = max(MIN_Z, part.top_z / 2)
        pose = await self._grasp_pose(part, yaw(part), (stage, grasp_z))
        if pose is None:
            return {**report, "status": "no reachable jaw angle: move the part", **await self.snapshot()}
        (x, y), jaw, tilt = pose
        status = await self.goto(x, y, stage, jaw, tilt)
        report["suggested_grasp"] = {"tool_mm": _mm([x, y, grasp_z]), "jaw_yaw_deg": round(math.degrees(jaw))}
        return {**report, "status": f"staged: {status}", **await self.snapshot(grasp_z)}

    async def _grasp_pose(self, part: Located, across: float, heights: tuple[float, ...]):
        """((x, y), jaw yaw, tilt) closing across the part that the wrist can actually reach.

        The same closing line works from either side (yaw + 180), and a few degrees off is
        fine; the wrist's roll limit often rules out one of them.
        """
        for off in (0, 180, 15, -15, 195, 165, 30, -30, 210, 150):
            jaw = wrap_angle(across + math.radians(off))
            # The tool point sits half a part width toward the fixed finger from the centre.
            x, y = np.array([part.x, part.y]) + part.width / 2 * np.array([math.cos(jaw), math.sin(jaw)])
            for tilt in (math.radians(t) for t in (10, 0, 20, 30, 40)):
                if all([await self.arm.reachable(float(x), float(y), z, jaw, tilt) for z in heights]):
                    return (float(x), float(y)), jaw, tilt
        return None

    async def move(self, x: float, y: float, z: float, yaw: float, opening: float | None = None) -> dict:
        """Millimetres and degrees, absolute: for objects `approach` cannot measure."""
        if opening is not None:
            await self.arm.gripper(opening)
        jaw = math.radians(yaw)
        for tilt in (math.radians(t) for t in (10, 0, 20, 30, 40)):
            if await self.arm.reachable(x / 1000, y / 1000, z / 1000, jaw, tilt):
                status = await self.goto(x / 1000, y / 1000, z / 1000, jaw, tilt)
                return {"status": status, **await self.snapshot()}
        return {"status": "unreachable: try another jaw angle or height", **await self.snapshot()}

    async def nudge(self, forward: float = 0, left: float = 0, up: float = 0, turn: float = 0) -> dict:
        """Millimetres in the robot frame and degrees of jaw rotation, relative to now."""
        here = await self.arm.pose()
        status = await self.goto(
            here.x + forward / 1000, here.y + left / 1000, here.z + up / 1000,
            wrap_angle(here.yaw + math.radians(turn)), here.tilt,
        )
        return {"status": status, **await self.snapshot()}

    async def grab(self) -> dict:
        closed = await self.arm.close()
        here = await self.arm.pose()
        status = await self.goto(here.x, here.y, LIFT_Z, here.yaw)
        report = await self.snapshot()
        holding = closed.jaw_blocked and (report["opening"] or 0) > 0.015
        return {"holding": holding, "status": f"lift {status}; confirm in the images", **report}

    # ---- bins ----------------------------------------------------------------------------

    async def save_bin(self, name: str, pixel: tuple[float, float], rim_mm: float = 40) -> dict:
        """Remember where a bin is, from the centre of its rim in the scene image.

        Saved only if the arm can release over it. Save again whenever the bin is moved.
        """
        centre = np.array(await self.where("scene", pixel, rim_mm / 1000)) / 1000
        pose = await self._release_pose(centre, self._drop_height(rim_mm / 1000))
        report = {"bin": name, "position_mm": _mm(centre), "rim_mm": rim_mm}
        if pose is None:
            return {**report, "status": "not saved: the arm cannot reach it, move it closer to the base"}
        bins = load_bins(self.bins_file)
        bins[name] = {"x": float(centre[0]), "y": float(centre[1]), "rim": rim_mm / 1000}
        self.bins_file.write_text(json.dumps(bins, indent=2))
        return {**report, "release_tilt_deg": round(math.degrees(pose[2])), "status": "saved"}

    async def place(self, name: str, held_offset: tuple[float, float] = (0.0, 0.0)) -> dict:
        """Carry the held part above a saved bin and drop it in.

        `held_offset` is where the part's centre hangs relative to the tool, [forward, left]
        mm (e.g. a wheel held by its rim): the tool stops that far the other way.
        """
        bins = load_bins(self.bins_file)
        if name not in bins:
            return {"status": f"no saved bin {name!r}; saved: {sorted(bins)}"}
        spot = bins[name]
        height = self._drop_height(spot["rim"])
        target = np.array([spot["x"], spot["y"]]) - np.array(held_offset) / 1000
        pose = await self._release_pose(target, height)
        if pose is None:
            return {"status": "unreachable: still holding", **await self.snapshot()}
        (x, y), yaw, tilt = pose
        here = await self.arm.pose()
        if here.z < height - 0.01:
            await self.goto(here.x, here.y, height, here.yaw, here.tilt)
        status = await self.goto(x, y, height, yaw, tilt)
        if not status.startswith("ok"):
            return {"status": f"cannot get above {name} ({status}); still holding", **await self.snapshot()}
        await self.arm.gripper(OPENING)
        await asyncio.sleep(0.8)
        return {"status": f"dropped over {name}; confirm in the images that it is in", **await self.snapshot()}

    @staticmethod
    def _drop_height(rim: float) -> float:
        return max(LIFT_Z, rim + 0.06)

    async def _release_pose(self, centre: np.ndarray, height: float):
        """((x, y), jaw yaw, tilt) nearest the bin centre that is reachable.

        Prefers little tilt, and the jaw yaw the arm already has: turning the wrist far
        while carrying can shake the part loose.
        """
        outward = centre - PAN_AXIS_XY
        radial = wrap_angle(math.atan2(outward[1], outward[0]) + math.pi / 2)
        yaws = [(await self.arm.pose()).yaw, radial]
        outward = outward / np.linalg.norm(outward)
        for short in PLACE_SHORT:
            x, y = (float(v) for v in centre - short * outward)
            for tilt in (math.radians(t) for t in PLACE_TILTS_DEGREES):
                for yaw in yaws:
                    if await self.arm.reachable(x, y, height, yaw, tilt):
                        return (x, y), yaw, tilt
        return None
