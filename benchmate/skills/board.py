"""Hold a person's board for them: they offer it, the arm takes its edge and holds it tilted.

1. Find the board: Gemini points at it on the phone image (a wrist look-around helps).
2. Present the open gripper short of it: fingers toward the board, tipped `tilt_deg` down,
   the jaw line vertical (one finger above, one below), so the board slides in edge first.
3. Gemini watches the wrist camera until the board's edge is between the fingers; close, and
   check the jaws stopped on something.
4. Hold still. Gripped by its edge, the board sticks out past the fingertips toward the
   person, sloping down at `tilt_deg`: the gripped edge (away from the person) is the high one.
`release()`: open so the person can take it back, back away, park.
"""

import asyncio
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from skills.arm import PAN_AXIS_XY, Arm, wrap_angle
from skills.handover import _jpeg_part, on_plane, scene_ray
from skills.scene_map import CalibratedScene

BOARD_Z_GUESS = 0.10  # a board held up by the person, for the phone's line of sight
PRESENT_SHORT = 0.06  # stop the tool this far short of the board, toward the base
PRESENT_MIN_Z, PRESENT_MAX_Z = 0.06, 0.18
WAIT_S = 25.0  # for the person to slide the board in

ROOT = Path(__file__).resolve().parents[1]


async def _gemini_json(prompt: str, images: list, schema: dict) -> dict:
    import yaml
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv(ROOT / ".env")
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
    response = await genai.Client().aio.models.generate_content(
        model=settings["model"],
        contents=[prompt, *[_jpeg_part(types, image) for image in images]],
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_json_schema=schema, max_output_tokens=4096,
            thinking_config=types.ThinkingConfig(thinking_level="low")),
    )
    return json.loads(response.text or "{}")


FIND_PROMPT = """Image 1 is a fixed overhead camera of a workbench with a robot arm. Image 2, if
present, is the robot's wrist camera looking around the work area. Find the circuit board
(e.g. a small green perfboard) that the person wants the robot to hold. Give its centre as
[y, x] on a 0-1000 scale of IMAGE 1, and say whether a person is holding it up."""
FIND_SCHEMA = {"type": "object", "properties": {
    "found": {"type": "boolean"}, "point": {"type": "array", "items": {"type": "number"}},
    "held_up_by_person": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["found", "point", "held_up_by_person", "why"]}

READY_PROMPT = """This is the robot's wrist camera: the two white gripper fingers are at the
bottom/sides of the image, open. A person is offering a circuit board. Is the board's EDGE
now between the two open fingers, so that closing the jaws would grip the board?"""
READY_SCHEMA = {"type": "object", "properties": {
    "board_between_fingers": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["board_between_fingers", "why"]}


async def find_board(scene: CalibratedScene, scene_image, wrist_view=None) -> np.ndarray | None:
    """The board's position (x, y) on the table plane at BOARD_Z_GUESS, or None."""
    images = [scene_image] + ([wrist_view] if wrist_view is not None else [])
    answer = await _gemini_json(FIND_PROMPT, images, FIND_SCHEMA)
    if not answer.get("found") or len(answer.get("point") or []) != 2:
        return None
    y, x = answer["point"]
    height, width = scene_image.shape[:2]
    pixel = (x / 1000 * width, y / 1000 * height)
    z = BOARD_Z_GUESS if answer.get("held_up_by_person", True) else 0.0
    return on_plane(*scene_ray(scene, pixel), z)[:2]


async def present_gripper(arm: Arm, board_xy: np.ndarray, tilt_deg: float, log=print) -> bool:
    """Tool short of the board, fingers toward it tipped `tilt_deg` down, jaws vertical, open."""
    outward = board_xy - PAN_AXIS_XY
    outward = outward / np.linalg.norm(outward)
    radial = math.atan2(outward[1], outward[0])
    # Search with the station's preview (moves nothing): wanted tilt first, then nearby ones.
    # Jaw yaw along the reach direction: with the fingers tipped forward the closing line then
    # stands in the vertical plane, one finger above the board and one below.
    tilts = [tilt_deg] + [t for t in (35, 55, 25, 65, 15) if t != tilt_deg]
    for tilt in tilts:
        for short in (PRESENT_SHORT, 0.09, 0.12):
            x, y = (float(v) for v in board_xy - outward * short)
            for z in (0.12, 0.10, 0.14, 0.08, 0.16, PRESENT_MIN_Z, PRESENT_MAX_Z):
                for yaw in (radial, wrap_angle(radial + math.pi)):
                    if not await arm.reachable(x, y, z, yaw, math.radians(tilt)):
                        continue
                    await arm.open(1.0)
                    moved = await arm.move_to(x, y, z, yaw, tilt=math.radians(tilt), allow_flip=False, speed=0.5)
                    if moved.ok:
                        log(f"board: gripper open at ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm,"
                            f" {short * 100:.0f} cm short of the board, tipped {tilt:.0f}°")
                        return True
    log(f"board: no reachable presenting pose near ({board_xy[0] * 1000:.0f}, {board_xy[1] * 1000:.0f}) mm")
    return False


async def wait_and_grip(arm: Arm, log=print) -> str:
    """Close once Gemini sees the board's edge between the fingers. "held" or why not."""
    end = time.monotonic() + WAIT_S
    while time.monotonic() < end:
        verdict = await _gemini_json(READY_PROMPT, [await arm.wrist_frame()], READY_SCHEMA)
        log(f"board: {verdict}")
        if verdict.get("board_between_fingers"):
            # Close fully and keep it closed: no second guessing. A perfboard is ~1.6 mm thick,
            # so jaws on it read almost fully closed; reopening on that dropped the board.
            closed = await arm.close()
            opening = (await arm.pose()).opening or 0.0
            log(f"board: gripped (jaws at {opening:.2f}, {closed.outcome})")
            return "held"
        await asyncio.sleep(0.5)
    return "the board was not offered between the fingers in time"


async def tilt_to(arm: Arm, board_xy: np.ndarray, tilt_deg: float, log=print) -> float:
    """After gripping: hold the board at `tilt_deg`, moving it toward the arm if that tilt is
    out of reach where it was taken. Returns the tilt actually held."""
    here = await arm.pose()
    if abs(math.degrees(here.tilt) - tilt_deg) < 3:
        return tilt_deg
    outward = board_xy - PAN_AXIS_XY
    outward = outward / np.linalg.norm(outward)
    for short in (0.06, 0.09, 0.12, 0.15, 0.18, 0.21):
        x, y = (float(v) for v in board_xy - outward * short)
        for z in (here.z, here.z + 0.02, here.z - 0.02, here.z + 0.04):
            if await arm.reachable(x, y, z, here.yaw, math.radians(tilt_deg)):
                moved = await arm.move_to(x, y, z, here.yaw, tilt=math.radians(tilt_deg), allow_flip=False, speed=0.4)
                if moved.ok:
                    log(f"board: holding at {tilt_deg:.0f}° at ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm")
                    return tilt_deg
    held = math.degrees(here.tilt)
    log(f"board: {tilt_deg:.0f}° is out of reach here; holding at {held:.0f}°")
    return held
