"""BenchMate's robot skills: the one interface the planner, HUD and memory streams use.

    async with BenchMate.connect(sim=True) as bench:
        result = await bench.pick({"box_2d": [400, 520, 470, 600]}, label="motor_01")
        print(result.to_agent())                 # what to send back to the model
        if result.success:
            await bench.place("motors")

Inputs and outputs are defined in skills/results.py; tool schemas for a model are in
skills/tools.py. No skill raises for an ordinary failure; `stop()` needs no lease and is
safe to call from a safety gate at any time. stubs/mock_robot.py has the same interface.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np

from skills.arm import DEFAULT_SPEED, Arm
from skills.calibration import Calibration
from skills.deliver import deliver_part
from skills.pick import PickResult
from skills.place import place_in_bin
from skills.point_pick import pick_at
from skills.results import SkillResult, Target, classify, target_pixel
from skills.scene_map import CalibratedScene, SceneMap, to_pixel
from skills.scene_pick import pick_from_scene
from skills.vision import find_blob, skin_detector

ROOT = Path(__file__).resolve().parents[1]


def _part(pick: PickResult, scene: SceneMap) -> dict | None:
    part = pick.part
    if part is None:
        return None
    container = scene.bin_containing(part.x, part.y)
    return {
        "position_mm": [round(part.x * 1000), round(part.y * 1000), round(part.top_z * 1000)],
        "width_mm": round(part.width * 1000),
        "length_mm": round(part.length * 1000),
        "in_bin": container.name if container else None,
    }


class BenchMate:
    def __init__(self, arm: Arm, calibration: Calibration | None, scene: SceneMap, *, log=print) -> None:
        self.arm = arm
        self.calibration = calibration
        self.scene = scene
        self.log = log
        self.held: PickResult | None = None  # the current grasp, while holding
        self.held_label: str | None = None

    @classmethod
    @asynccontextmanager
    async def connect(
        cls, *, sim: bool = False, config: Path = ROOT / "config", speed: float = DEFAULT_SPEED, log=print
    ) -> AsyncIterator["BenchMate"]:
        """Lease the arm and load the calibration files (sim_* ones with `sim=True`)."""
        prefix = "sim_" if sim else ""
        wrist = config / f"{prefix}wrist_camera.json"
        markers = config / f"{prefix}scene_map.json"
        # Table markers (and bins) if mapped; otherwise the fixed camera's own calibration.
        scene = (
            SceneMap.load(markers)
            if markers.exists()
            else CalibratedScene.from_camera(config / f"{prefix}scene_camera.json")
        )
        # A calibrated scene camera can pick on its own; a marker map needs the wrist one.
        calibration = None
        if wrist.exists() or not isinstance(scene, CalibratedScene):
            calibration = Calibration.load(wrist)
        camera = "sim_wrist" if sim else "wrist"
        async with Arm.connect("benchmate", wrist_camera=camera, speed=speed) as arm:
            yield cls(arm, calibration, scene, log=log)

    @property
    def holding(self) -> bool:
        return self.held is not None

    def _result(self, success: bool, detail: str, part: dict | None = None) -> SkillResult:
        return SkillResult(
            success, "ok" if success else classify(detail), detail, self.held_label if self.held else None, part
        )

    async def _pixel(self, target: Target) -> tuple[float, float] | SkillResult:
        image = await self.scene_frame()
        try:
            H = self.scene.homography(image)
            return target_pixel(target, (image.shape[1], image.shape[0]), lambda xy: to_pixel(H, xy))
        except ValueError as error:
            return SkillResult(False, "bad_target", str(error), self.held_label if self.held else None)

    # ---- skills --------------------------------------------------------------------------

    async def pick(self, target: Target, *, label: str | None = None) -> SkillResult:
        """Pick the part at `target`, from the open table or out of a bin."""
        if self.held:
            return self._result(False, "already holding a part")
        pixel = await self._pixel(target)
        if isinstance(pixel, SkillResult):
            return pixel
        if isinstance(self.scene, CalibratedScene):
            result = await pick_from_scene(
                self.arm, self.scene, pixel, calibration=self.calibration, log=self.log
            )
        else:
            result = await pick_at(self.arm, self.calibration, self.scene, pixel, log=self.log)
        part = _part(result, self.scene)
        detail = result.reason
        if result.success:
            self.held, self.held_label = result, label or "a part"
            where = f"out of the {part['in_bin']} bin" if part and part["in_bin"] else "from the table"
            size = f" ({part['width_mm']} x {part['length_mm']} mm)" if part else ""
            detail = f"picked {self.held_label}{size} {where}"
        return self._result(result.success, detail, part)

    async def place(self, bin_name: str) -> SkillResult:
        """Put the held part into a mapped bin, e.g. "motors"."""
        if not self.held:
            return self._result(False, "not holding a part")
        try:
            target = self.scene.bin(bin_name)
        except KeyError:
            return self._result(False, f"no bin {bin_name!r}; bins are {self.bins()}")
        label = self.held_label
        placed = await place_in_bin(self.arm, target, log=self.log)
        if placed:
            self.held = self.held_label = None
        await self.arm.home()
        detail = f"put {label} in {bin_name}" if placed else f"cannot reach {bin_name}"
        return self._result(placed, detail, {"in_bin": bin_name} if placed else None)

    async def deliver(
        self, target: Target | None = None, hand: Target | None = None, *, label: str | None = None
    ) -> SkillResult:
        """Put a part in the person's open hand.

        `target` is the part to pick; omit it to hand over what the gripper already holds.
        `hand` is where the hand is; by default the scene camera looks for it. On any doubt
        about the hand the arm keeps holding the part.
        """
        if target is not None and self.held:
            return self._result(False, "already holding a part; omit the target to hand it over")
        if target is None and not self.held:
            return self._result(False, "not holding a part and no target given")
        if self.calibration is None:
            return self._result(False, "handover needs the wrist camera calibration (config/wrist_camera.json)")
        part_pixel = None
        if target is not None:
            part_pixel = await self._pixel(target)
            if isinstance(part_pixel, SkillResult):
                return part_pixel
        if hand is None:
            blob = find_blob(await self.scene_frame(), skin_detector, min_area=200)
            if blob is None:
                if target is not None:
                    return self._result(False, "no open hand seen by the scene camera")
                return self._result(False, "hand: no open hand seen by the scene camera")
            hand_pixel = (float(blob.centre[0]), float(blob.centre[1]))
        else:
            hand_pixel = await self._pixel(hand)
            if isinstance(hand_pixel, SkillResult):
                return hand_pixel
        result = await deliver_part(
            self.arm, self.calibration, self.scene, part_pixel, hand_pixel, held=self.held, log=self.log
        )
        if target is not None and result.part is not None and (result.success or result.reason.startswith("holding")):
            self.held, self.held_label = result, label or "a part"
        given = self.held_label
        if result.success or result.reason.startswith("released"):
            self.held = self.held_label = None
        detail = f"put {given} into the person's hand" if result.success else result.reason
        return self._result(result.success, detail, _part(result, self.scene))

    async def home(self) -> SkillResult:
        """Park above the table (keeps holding anything in the gripper)."""
        moved = await self.arm.home()
        return self._result(moved.ok, "parked above the table" if moved.ok else f"park: {moved.outcome}")

    async def stop(self) -> SkillResult:
        """Brake now and hold. Needs no lease; does not wait for a model."""
        stopped = await self.arm.stop()
        return SkillResult(True, "ok", f"stopped ({stopped.outcome})", self.held_label if self.held else None)

    # ---- observation ---------------------------------------------------------------------

    async def scene_frame(self) -> np.ndarray:
        return await self.arm.frame(self.scene.camera)

    async def wrist_frame(self) -> np.ndarray:
        return await self.arm.wrist_frame()

    def bins(self) -> list[str]:
        return [b.name for b in self.scene.bins]

    async def state(self) -> dict:
        """Tool pose, gripper, and what the skills believe the gripper holds."""
        pose = await self.arm.pose()
        return {
            "tool_mm": [round(pose.x * 1000), round(pose.y * 1000), round(pose.z * 1000)],
            "gripper_opening": None if pose.opening is None else round(pose.opening, 2),
            "holding": self.held_label if self.held else None,
            "bins": self.bins(),
        }
