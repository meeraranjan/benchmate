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

import asyncio
import json
import math
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np

from skills.arm import DEFAULT_SPEED, Arm
from skills.calibration import Calibration
from skills.deliver import SURVEY_TILT, SURVEY_X, SURVEY_Z, deliver_part
from skills.pick import PickResult
from skills.place import place_in_bin
from skills.point_pick import pick_at
from skills.results import SkillResult, Target, classify, target_pixel
from skills.scene_map import Bin, CalibratedScene, SceneMap, to_pixel
from skills.scene_pick import pick_from_scene
from skills.vision import find_blob, skin_detector

ROOT = Path(__file__).resolve().parents[1]
# Assisted pick (measured on the real arm): narrow the jaws to the part's width plus this
# before lowering, and grip just below the top; lower, the moving finger drags on the table.
JAW_SPARE, JAW_GAP_MIN, JAW_GAP_MAX = 12, 20, 65  # mm
GRIP_BELOW_TOP, GRIP_MIN_Z = 0.004, 0.012  # metres
HELD_OPENING = (0.03, 0.35)  # jaw opening after closing on a part
# Assumed part heights (metres) for picking from the model's box when colour finds nothing.
BOX_PICK_HEIGHT = {"plug": 0.028, "default": 0.020}
JOG_MAX_MM, JOG_MAX_DEG, JOG_MIN_Z = 80.0, 45.0, 0.03  # per jog call
LOOK_AROUND_Y = (0.12, 0.0, -0.12)  # metres: left, centre, right of the work area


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
        self.last_view: np.ndarray | None = None  # latest look_around() wrist image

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
        bins_file = config / f"{prefix}bins.json"  # saved by scripts/assist.py save-bin
        if isinstance(scene, CalibratedScene) and bins_file.exists():
            for name, b in json.loads(bins_file.read_text()).items():
                scene = scene.with_bin(Bin(name, b["x"], b["y"], b["rim"]))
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
        if isinstance(self.scene, CalibratedScene) and self.calibration is not None:
            try:
                result = await self._assisted_pick(pixel)
            except ValueError as error:
                # Colour measuring found nothing (a white plug on the white sheet): use the
                # model's box instead, if it gave one.
                box = target.get("box_2d") if isinstance(target, dict) else None
                if box is None:
                    return self._result(False, f"could not see a part there: {error}")
                self.log(f"pick: {error}; picking from the box instead")
                result = await self._box_pick(box, label)
        elif isinstance(self.scene, CalibratedScene):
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

    async def _box_pick(self, box: list[float], label: str | None) -> PickResult:
        """Pick from the model's box alone, for parts with no clear colour.

        Centre and size from the box on the table (the phone calibration), jaws across its
        narrow side, an assumed height per kind (BOX_PICK_HEIGHT); then as _assisted_pick:
        narrow the jaws in the air, lower to just below the top, close, lift, check the grip.
        """
        from skills.assist import Assist
        from skills.grasp_plan import jaw_opening

        image = await self.scene_frame()
        height_px, width_px = image.shape[:2]
        ymin, xmin, ymax, xmax = (float(v) / 1000 for v in box)
        corners = [(xmin * width_px, ymin * height_px), (xmax * width_px, ymin * height_px),
                   (xmax * width_px, ymax * height_px), (xmin * width_px, ymax * height_px)]
        kind = (label or "").split("_", 1)[0]
        top = BOX_PICK_HEIGHT.get(kind, BOX_PICK_HEIGHT["default"])
        from skills.handover import on_plane, scene_ray

        table = np.array([on_plane(*scene_ray(self.scene, c), top / 2)[:2] for c in corners])
        centre = table.mean(axis=0)
        across_x = np.linalg.norm((table[1] + table[2]) / 2 - (table[0] + table[3]) / 2)  # image-x sides
        across_y = np.linalg.norm((table[2] + table[3]) / 2 - (table[0] + table[1]) / 2)
        if across_x <= across_y:  # jaws close along the narrow direction
            axis = (table[1] + table[2]) / 2 - (table[0] + table[3]) / 2
        else:
            axis = (table[2] + table[3]) / 2 - (table[0] + table[1]) / 2
        width = min(across_x, across_y)
        yaw = math.atan2(axis[1], axis[0])
        gap = min(JAW_GAP_MAX, max(JAW_GAP_MIN, width * 1000 + JAW_SPARE)) / 1000
        grip_z = max(GRIP_MIN_Z, top - GRIP_BELOW_TOP)
        self.log(f"box pick: {kind or 'part'} at ({centre[0] * 1000:.0f}, {centre[1] * 1000:.0f}) mm,"
                 f" {width * 1000:.0f} mm across, top ~{top * 1000:.0f} mm (assumed); jaws {gap * 1000:.0f} mm,"
                 f" grip at {grip_z * 1000:.0f} mm")
        assist = Assist(self.arm, self.scene, self.calibration, bins_file=ROOT / "config/bins.json", log=self.log)
        await self.arm.lift()
        status = await assist.goto(float(centre[0]), float(centre[1]), 0.08, yaw)
        if not status.startswith("ok"):
            status = await assist.goto(float(centre[0]), float(centre[1]), 0.08, yaw + math.pi / 2)
            if not status.startswith("ok"):
                return PickResult(False, f"could not get above the part: {status}")
        await self.arm.gripper(jaw_opening(gap))
        here = await self.arm.pose()
        status = await assist.goto(here.x, here.y, grip_z, here.yaw, here.tilt)
        if not status.startswith("ok"):
            await self.arm.lift()
            return PickResult(False, f"could not lower to the grip height: {status}")
        grabbed = await assist.grab()
        opening = grabbed.get("opening") or 0.0
        if not HELD_OPENING[0] < opening < HELD_OPENING[1]:
            await self.arm.open(0.5)
            return PickResult(False, f"jaws closed on nothing (opening {opening:.2f})")
        return PickResult(True, "holding", None, grip_z)

    async def _assisted_pick(self, pixel: tuple[float, float]) -> PickResult:
        """skills/assist.py's steps, run in code: the model only points at the part.

        Approach (scene, then wrist refinement), narrow the jaws in the air to the measured
        width + JAW_SPARE, lower to just below the part's top, close, lift, and check the
        grip by how far the jaws closed.
        """
        from skills.assist import Assist
        from skills.grasp_plan import jaw_opening

        assist = Assist(self.arm, self.scene, self.calibration, bins_file=ROOT / "config/bins.json", log=self.log)
        assist.scene_frame = self.scene_frame
        # Assist takes pixels of the upright (counter-clockwise) scene image; ours are raw.
        raw_width = self.scene.image_size[0]
        staged = await assist.approach((pixel[1], raw_width - 1 - pixel[0]))
        if not staged.get("status", "").startswith("staged"):
            await self.arm.lift()
            return PickResult(False, f"could not get to the part: {staged.get('status')}")
        width = (staged.get("wrist") or {}).get("width_mm") or 40
        gap = min(JAW_GAP_MAX, max(JAW_GAP_MIN, width + JAW_SPARE)) / 1000
        await self.arm.gripper(jaw_opening(gap))
        height = staged["scene"]["height_mm"] / 1000
        grip_z = max(GRIP_MIN_Z, height - GRIP_BELOW_TOP)
        here = await self.arm.pose()
        self.log(f"assisted pick: part {width} mm wide, top {height * 1000:.0f} mm; jaws {gap * 1000:.0f} mm,"
                 f" grip at {grip_z * 1000:.0f} mm")
        status = await assist.goto(here.x, here.y, grip_z, here.yaw, here.tilt)
        if not status.startswith("ok"):
            await self.arm.lift()
            return PickResult(False, f"could not lower to the grip height: {status}")
        grabbed = await assist.grab()
        opening = grabbed.get("opening") or 0.0
        if not HELD_OPENING[0] < opening < HELD_OPENING[1]:
            await self.arm.open(0.5)
            return PickResult(False, f"jaws closed on nothing (opening {opening:.2f})")
        return PickResult(True, "holding", None, grip_z)

    async def _handover(self, room: str) -> SkillResult:
        """skills/handover.py: palm in 3D from both cameras, the interaction gate in its own
        thread, then above the palm, lower and release. On any doubt it keeps holding."""
        from skills import handover

        given = self.held_label
        if os.environ.get("BM_HANDOVER", "simple") == "simple":
            # First sighting of the hand by the phone, then Gemini confirms over the palm and
            # it drops. (BM_HANDOVER=measured: the 3D-palm path below.)
            status = await handover.simple_handover(
                self.arm, self.scene, self.scene_frame, self.held.grip_height, self.log)
            if status == "released":
                self.held = self.held_label = None
            await self.arm.home()  # away from the hand before the bubble gate comes back on
            if status != "released":
                return self._result(False, f"holding the part; hand: {status}")
            return self._result(True, f"put {given} into the person's hand")
        try:
            palm = await handover.measure_palm(self.arm, self.scene, self.calibration, self.scene_frame, self.log)
        except LookupError as error:
            # Move away from the hand before reporting: the bubble gate comes back on as soon
            # as this skill returns, and a hand right under the arm would trip it at once.
            await self.arm.home()
            return self._result(False, f"holding the part; hand: {error}")
        gate = handover.HandoverGate(palm, self.scene, self.held.grip_height, self.arm.name, room, self.log)
        gate.start()
        try:
            await asyncio.sleep(0.5)  # let the gate see the hand before moving near it
            status = await handover.give(self.arm, gate, self.log)
        finally:
            gate.stop()
            if gate.state.trips:
                self.log(f"handover gate trips: {gate.state.trips}")
        if status != "released":
            await self.arm.home()
            return self._result(False, f"holding the part; {status}")
        self.held = self.held_label = None
        await self.arm.home()
        return self._result(True, f"put {given} into the person's hand")

    async def jog(self, forward_mm: float = 0, left_mm: float = 0, up_mm: float = 0, turn_deg: float = 0) -> SkillResult:
        """A free relative move of the tool, for looking or lining up: at most JOG_MAX_MM per
        axis and JOG_MAX_DEG of jaw turn, never below JOG_MIN_Z (the table guard still applies)."""
        clip = lambda v, m: max(-m, min(m, float(v)))
        here = await self.arm.pose()
        x = here.x + clip(forward_mm, JOG_MAX_MM) / 1000
        y = here.y + clip(left_mm, JOG_MAX_MM) / 1000
        z = max(JOG_MIN_Z, here.z + clip(up_mm, JOG_MAX_MM) / 1000)
        yaw = here.yaw + math.radians(clip(turn_deg, JOG_MAX_DEG))
        moved = await self.arm.move_to(x, y, z, yaw)
        now = await self.arm.pose()
        where = f"tool at ({now.x * 1000:.0f}, {now.y * 1000:.0f}, {now.z * 1000:.0f}) mm"
        return self._result(moved.ok, f"jogged; {where}" if moved.ok else f"jog {moved.outcome}; {where}")

    async def look_around(self) -> SkillResult:
        """Sweep the work area with the wrist camera from the high look pose (left, centre,
        right) and keep one stitched image (`last_view`) for the planner's next turn."""
        views = []
        await self.arm.lift(SURVEY_Z)
        for y in LOOK_AROUND_Y:
            moved = await self.arm.move_to(SURVEY_X, y, SURVEY_Z, math.pi / 2, tilt=SURVEY_TILT)
            if not moved.ok:
                continue
            await asyncio.sleep(0.3)
            image = await self.arm.wrist_frame()
            scale = 360 / image.shape[0]
            views.append(cv2.resize(image, None, fx=scale, fy=scale))
        if not views:
            return self._result(False, "look_around: no look pose reachable")
        # Left of the robot first, so the strip reads left-to-right as seen from the base.
        self.last_view = np.hstack(views)
        return self._result(True, f"looked around the work area from {len(views)} poses; the wrist view is attached")

    async def hold_board(self, tilt_deg: float = 45) -> SkillResult:
        """Take the board the person offers by its edge and hold it tilted `tilt_deg`, the
        gripped edge (away from the person) high. skills/board.py."""
        from skills import board

        if self.held:
            return self._result(False, "already holding a part; put it away first")
        if not isinstance(self.scene, CalibratedScene):
            return self._result(False, "holding a board needs the calibrated scene camera")
        await self.look_around()
        view, self.last_view = self.last_view, None
        await self.survey()
        where = await board.find_board(self.scene, await self.scene_frame(), view)
        if where is None:
            return self._result(False, "board: not found; hold it up near the arm")
        self.log(f"board: near ({where[0] * 1000:.0f}, {where[1] * 1000:.0f}) mm")
        if not await board.present_gripper(self.arm, where, tilt_deg, self.log):
            await self.arm.home()
            return self._result(False, "board: cannot reach it; bring it closer to the arm")
        status = await board.wait_and_grip(self.arm, self.log)
        if status != "held":
            await self.arm.open(0.5)
            await self.arm.home()
            return self._result(False, f"board: {status}")
        self.held_board = True
        held = await board.tilt_to(self.arm, where, tilt_deg, self.log)
        note = "" if abs(held - tilt_deg) < 3 else f" ({tilt_deg:.0f} is out of reach there)"
        return self._result(True, f"holding the board at {held:.0f} degrees{note}")

    async def set_down(self) -> SkillResult:
        """Let go of the board (the person takes it back), back away and park."""
        await self.arm.open(1.0)
        await asyncio.sleep(1.0)
        here = await self.arm.pose()
        await self.arm.move_to(here.x - 0.05 * math.cos(math.atan2(here.y, here.x)),
                               here.y - 0.05 * math.sin(math.atan2(here.y, here.x)), here.z + 0.03, here.yaw)
        self.held_board = False
        await self.arm.home()
        return self._result(True, "let go of the board")

    async def survey(self) -> SkillResult:
        """Rise to the high look pose over the work area (clears the phone's view, and the
        wrist camera sees the table). Keeps holding anything in the gripper."""
        await self.arm.lift(SURVEY_Z)
        moved = await self.arm.move_to(SURVEY_X, 0.0, SURVEY_Z, math.pi / 2, tilt=SURVEY_TILT)
        if not moved.ok:
            moved = await self.arm.home()
        return self._result(moved.ok, "looking over the table" if moved.ok else f"survey: {moved.outcome}")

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
        room = os.environ.get("BM_PHONE_ROOM")
        if target is None and isinstance(self.scene, CalibratedScene) and room:
            return await self._handover(room)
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
