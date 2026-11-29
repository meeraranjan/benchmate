"""Motion primitives: the only layer that talks to RUA.

Every higher skill (pick, place, deliver, hold) is built from these calls. They go through
the RUA station under a lease, so the station's motion admission, table guard and
self-collision checks apply to every move. Nothing here touches serial ports or servos.

Conventions (RUA world frame): metres and radians, +X forward from the arm base, +Y left,
+Z up, table surface at Z=0. Jaw yaw is measured from world +X. The fingers point down,
tipped away from the base ("tilt") where the arm cannot reach straight down.
"""

import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import cv2
import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import CommandResult, ResultOutcome

# Outcomes that mean "something physically blocked the motion". For a descend that is
# usually the information we wanted (contact).
CONTACT_OUTCOMES = {ResultOutcome.STOPPED_SHORT, ResultOutcome.TRIPPED}

# Horizontal position of the shoulder_pan axis in the world frame (from the SO-101 model).
# The arm bends in the vertical plane through this axis, so tool tilt is always radial.
PAN_AXIS_XY = (0.039, 0.0)
# Tilts tried, in order, when a move does not fix one. 0 = straight down; positive tips the
# fingers away from the base, which the SO-101 needs for height and reach.
AUTO_TILTS = tuple(math.radians(d) for d in (0, 10, 20, 30, 40))
# Below this height, parts may be hit by a joint-space move; lift before travelling.
SAFE_Z = 0.085
# A tool point lower than this is treated as resting on the table.
TABLE_CONTACT_Z = 0.015
WRIST_FLEX = 3  # joint index
PARK_XYZ = (0.19, 0.0, 0.075)
# Slow on purpose: RUA calls the jaw blocked if it moves under 0.03 rad within
# max(0.2 s, 0.06 / speed), after which it ignores further closing.
CLOSE_SPEED = 0.2  # rad/s
# Joint speed for ordinary moves: a little under the SO-101 profile's 2.5 rad/s maximum.
DEFAULT_SPEED = 2.0  # rad/s
# Fixed rotation per camera, applied to every frame before anything uses it (skills, scene
# map, planner, safety gate, HUD), so pixels everywhere refer to the same upright image.
# The phone overhead streams sideways. Cameras not listed here are used as they arrive.
CAMERA_ROTATIONS: dict[str, int] = {"phone_overhead": cv2.ROTATE_90_CLOCKWISE}


def decode_frame(camera: str, jpeg: bytes) -> np.ndarray:
    """A station JPEG from `camera` -> upright BGR image (rotated per CAMERA_ROTATIONS)."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"camera {camera} returned an undecodable frame")
    rotation = CAMERA_ROTATIONS.get(camera)
    return image if rotation is None else cv2.rotate(image, rotation)


def radial_approach(x: float, y: float, tilt: float) -> list[float]:
    """Unit finger direction tipped `tilt` radians from straight down, away from the base."""
    dx, dy = x - PAN_AXIS_XY[0], y - PAN_AXIS_XY[1]
    norm = math.hypot(dx, dy) or 1.0
    return [math.sin(tilt) * dx / norm, math.sin(tilt) * dy / norm, -math.cos(tilt)]


@dataclass(frozen=True)
class ToolPose:
    x: float
    y: float
    z: float
    yaw: float  # jaw yaw from world +X, radians
    tilt: float  # radians away from pointing straight down
    opening: float | None  # gripper, 0 closed .. 1 open
    approach: tuple[float, float, float] = (0.0, 0.0, -1.0)  # unit finger direction

    def __str__(self) -> str:
        opening = "-" if self.opening is None else f"{self.opening:.2f}"
        return (
            f"({self.x * 1000:.1f}, {self.y * 1000:.1f}, {self.z * 1000:.1f}) mm"
            f" yaw {math.degrees(self.yaw):.1f}° tilt {math.degrees(self.tilt):.1f}°"
            f" grip {opening}"
        )


@dataclass(frozen=True)
class Outcome:
    """What a primitive did. `ok` means the motion finished as planned."""

    ok: bool
    outcome: str
    detail: str | None
    pose: ToolPose | None
    # Gripper commands only: the jaw stopped before its target (holding or blocked). RUA
    # reports the command itself as "completed" in that case.
    jaw_blocked: bool = False

    @property
    def contact(self) -> bool:
        """The motion was blocked before reaching its target (contact or obstruction)."""
        return self.jaw_blocked or self.outcome in CONTACT_OUTCOMES

    def __str__(self) -> str:
        return f"{self.outcome} {self.pose or ''}" + (
            f" ({self.detail})" if self.detail and not self.ok else ""
        )


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Arm:
    """One leased arm with down-pointing move/rotate/grip primitives and camera access."""

    def __init__(
        self,
        station: StationClient,
        lease: Lease,
        name: str,
        *,
        wrist_camera: str = "wrist",
        speed: float = DEFAULT_SPEED,
    ) -> None:
        self.station = station
        self.lease = lease
        self.name = name
        self.wrist_camera = wrist_camera
        self.speed = speed  # max joint speed for moves without their own, rad/s

    # ---- session -------------------------------------------------------------------------

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        label: str = "benchmate",
        *,
        wrist_camera: str = "wrist",
        arm: str | None = None,
        speed: float = DEFAULT_SPEED,
        park_on_exit: bool = True,
    ) -> AsyncIterator["Arm"]:
        """Lease the arm, enable it and lift it off the table.

        On exit the arm parks above the table (still holding, torque on) and the lease is
        released. The pose it was enabled at is what `rest()` returns to.
        """
        async with StationClient() as station:
            name = await station.resolve_arm_name(arm)
            async with station.holding_lease(label) as lease:
                if (await station.arm(name).state()).mode != ArmMode.holding:
                    result = await station.arm(name).enable()
                    if not result.completed:
                        raise RuntimeError(f"enable failed: {result.outcome} {result.detail}")
                arm_ = cls(station, lease, name, wrist_camera=wrist_camera, speed=speed)
                await arm_.unstick()
                try:
                    yield arm_
                finally:
                    if park_on_exit:
                        await arm_.home()

    # ---- state ---------------------------------------------------------------------------

    async def pose(self) -> ToolPose:
        state = await self.station.arm(self.name).state()
        if state.tool is None:
            raise RuntimeError("arm has no tool pose yet (is it enabled?)")
        orientation = state.tool.orientation
        return ToolPose(
            *state.tool.position,
            yaw=orientation.jaw_yaw_radians if orientation.jaw_yaw_radians is not None else 0.0,
            tilt=orientation.radians_from_down,
            opening=state.gripper_opening,
            approach=tuple(orientation.approach),
        )

    # ---- motion --------------------------------------------------------------------------

    async def move_to(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float | None = None,
        *,
        tilt: float | None = None,
        approach: list[float] | None = None,
        speed: float | None = None,
        allow_flip: bool = True,
    ) -> Outcome:
        """Move the tool point to (x, y, z), jaws pointing down or tipped outward.

        `yaw=None` keeps the current jaw yaw. The orientation is, in priority order: an
        explicit `approach` vector; a radial `tilt` in radians; otherwise the smallest
        tilt in AUTO_TILTS that reaches the point. With `allow_flip`, yaw+180° (the same
        closing line) is used if `yaw` itself is unreachable. Nothing moves unless the
        station's preview reaches the pose within tolerance.
        """
        if yaw is None:
            yaw = (await self.pose()).yaw
        yaws = [yaw, wrap_angle(yaw + math.pi)] if allow_flip else [yaw]
        if approach is not None:
            approaches = [approach]
        else:
            approaches = [
                radial_approach(x, y, t) for t in (AUTO_TILTS if tilt is None else (tilt,))
            ]
        position = [x, y, z]
        reason = "unreachable"
        for direction in approaches:
            for candidate in yaws:
                orientation = GraspOrientation(
                    approach=list(direction), jaw_yaw_radians=candidate
                )
                preview = await self.station.arm(self.name).preview_pose(position, orientation)
                projected = getattr(preview, "outcome", None)
                if isinstance(projected, ProjectedPoseOutcome) and projected.within_tolerance:
                    result = await self.lease.arm(self.name).move_to_pose(
                        position, orientation, max_joint_speed=speed or self.speed
                    )
                    return await self._outcome(result)
                reason = getattr(projected, "reason", None) or getattr(preview, "detail", reason)
        return Outcome(False, "unreachable", str(reason), await self.pose())

    async def reachable(self, x: float, y: float, z: float, yaw: float, tilt: float) -> bool:
        """Whether this exact pose can be reached. Moves nothing."""
        orientation = GraspOrientation(
            approach=radial_approach(x, y, tilt), jaw_yaw_radians=yaw
        )
        preview = await self.station.arm(self.name).preview_pose([x, y, z], orientation)
        projected = getattr(preview, "outcome", None)
        return isinstance(projected, ProjectedPoseOutcome) and projected.within_tolerance

    async def move_delta(
        self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, *, speed: float | None = None
    ) -> Outcome:
        """Translate the tool by a world-frame offset, keeping its orientation exactly."""
        here = await self.pose()
        return await self.move_to(
            here.x + dx,
            here.y + dy,
            here.z + dz,
            here.yaw,
            approach=list(here.approach),
            speed=speed,
            allow_flip=False,
        )

    async def move_along_tool(self, distance: float, *, speed: float | None = None) -> Outcome:
        """Advance (+) or retract (-) along the finger direction, in metres."""
        here = await self.pose()
        ax, ay, az = here.approach
        return await self.move_delta(
            ax * distance, ay * distance, az * distance, speed=speed
        )

    async def rotate_delta(
        self, dyaw: float = 0.0, dtilt: float = 0.0, *, speed: float | None = None
    ) -> Outcome:
        """Rotate about the tool point: `dyaw` turns the jaws, `dtilt` tips them outward."""
        here = await self.pose()
        yaw = wrap_angle(here.yaw + dyaw)
        approach = (
            list(here.approach)
            if dtilt == 0.0
            else radial_approach(here.x, here.y, here.tilt + dtilt)
        )
        return await self.move_to(
            here.x, here.y, here.z, yaw, approach=approach, speed=speed, allow_flip=False
        )

    async def lift(self, z: float = SAFE_Z, *, speed: float | None = None) -> Outcome:
        """Raise the tool to at least `z`, staying over the same spot if reachable."""
        here = await self.pose()
        if here.z < 0.04 <= z:
            # Back straight out along the fingers first, so they leave the way they came.
            back = min((0.04 - here.z) / max(-here.approach[2], 0.5), 0.05)
            await self.move_along_tool(-back, speed=speed)
            here = await self.pose()
        if here.z >= z - 0.003:
            return Outcome(True, "completed", None, here)
        result = await self.move_to(here.x, here.y, z, here.yaw, speed=speed)
        if result.outcome == "unreachable":
            # Near the edge of reach: pull in toward the base while rising.
            x = PAN_AXIS_XY[0] + 0.2
            result = await self.move_to(x, here.y * 0.7, z, here.yaw, speed=speed)
        return result

    async def unstick(self) -> Outcome:
        """Leave the table-resting pose by flexing the wrist up (no-op once clear).

        From rest the fingers touch the table, so a straight Cartesian move drags them and
        trips the tracking guard, and an opening jaw can wedge.
        """
        here = await self.pose()
        if here.z >= TABLE_CONTACT_Z:
            return Outcome(True, "completed", None, here)
        state = await self.station.arm(self.name).state()
        joints = list(state.measured_joints)
        joints[WRIST_FLEX] -= 0.35
        result = await self.lease.arm(self.name).move_to_joints(joints, max_joint_speed=0.5)
        return await self._outcome(result)

    async def gripper(self, opening: float, *, speed: float | None = None) -> Outcome:
        """Set the gripper, 0 closed .. 1 open. Closing on an object sets `jaw_blocked`.

        Lift clear of the table first: an opening jaw that touches it can stay wedged.
        """
        result = await self.lease.arm(self.name).set_gripper(
            float(np.clip(opening, 0.0, 1.0)), max_joint_speed=speed
        )
        return await self._outcome(result)

    async def open(self, opening: float = 1.0) -> Outcome:
        return await self.gripper(opening)

    async def close(self) -> Outcome:
        # WHY: At the default jaw speed the weak simulated servo can lag far enough to be
        # reported as blocked before touching anything.
        return await self.gripper(0.0, speed=CLOSE_SPEED)

    async def home(self) -> Outcome:
        """Return to the parking pose: back near the base, above all parts."""
        await self.lift()
        return await self.move_to(*PARK_XYZ, math.pi / 2)

    async def rest(self) -> Outcome:
        """Return to the pose the arm was enabled at (lowers onto the table)."""
        await self.lift()
        return await self._outcome(await self.lease.arm(self.name).rehome())

    async def stop(self) -> Outcome:
        """Brake and hold with torque on. Needs no lease; safe to call from a safety gate."""
        return await self._outcome(await self.station.arm(self.name).stop())

    # ---- cameras -------------------------------------------------------------------------

    async def frame(self, camera: str) -> np.ndarray:
        """Latest JPEG from a station camera, decoded to an upright BGR image.

        With BM_PHONE_ROOM set, `phone_overhead` is read straight from that LiveKit room
        instead (skills/phone_feed.py), as the raw frame its calibration was made on.
        """
        room = os.environ.get("BM_PHONE_ROOM")
        if camera == "phone_overhead" and room:
            from skills import phone_feed

            return await phone_feed.feed(room).latest()
        return decode_frame(camera, (await self.station.camera_jpeg(camera)).jpeg)

    async def wrist_frame(self) -> np.ndarray:
        return await self.frame(self.wrist_camera)

    # ---- internals -----------------------------------------------------------------------

    async def _outcome(self, result: CommandResult) -> Outcome:
        try:
            pose = await self.pose()
        except RuntimeError:
            pose = None
        phase = getattr(result.record, "phase", None)
        gripper = getattr(getattr(phase, "completion", None), "gripper", None)
        blocked = gripper is not None and gripper.kind == "stopped_short"
        return Outcome(result.completed, result.outcome.value, result.detail, pose, blocked)
