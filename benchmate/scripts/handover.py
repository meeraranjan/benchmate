"""Hand a part to a person: code finds the palm in 3D, Gemini makes the last approach.

    BM_PHONE_ROOM=<room> uv run --with livekit --with livekit-api python scripts/handover.py --holding
    ... --pick              # pick the yellow part on the table first

Hold your hand open, palm up and still, near the arm. The interaction gate (skills/handover.py)
runs in its own thread the whole time the arm is near the hand.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import cv2
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from skills import handover  # noqa: E402
from skills.api import BenchMate  # noqa: E402
from skills.pick import PickResult  # noqa: E402

SYSTEM = """You are finishing a handover: a robot arm holds a small part above a person's open palm
and must lower it into the palm and let go, gently. Each turn you see the WRIST camera (looking
down past the two white fingers holding the part) and the overhead SCENE, plus measurements:
gap_mm (held part's bottom above the palm) and offset_mm (gripper's sideways distance from the
palm centre, with the direction to move).

Tools: move(forward_mm, left_mm, down_mm) for small moves (at most 30 mm each; the arm never
goes closer than 10 mm to the palm), release() to open the jaws (only accepted when gap_mm <= 30
and offset_mm <= 25), give_up(note).
Aim for 2-3 calls: centre over the palm, lower to about gap 15 mm, release. If the palm is not
clearly under the part in the wrist image, centre first. Call exactly one tool per turn."""


def tool(name, description, properties=None, required=None):
    return types.FunctionDeclaration(name=name, description=description, parameters_json_schema={
        "type": "object", "properties": properties or {}, "required": required or []})


TOOLS = [types.Tool(function_declarations=[
    tool("move", "Small relative move in mm (forward = away from the arm base).",
         {"forward_mm": {"type": "number"}, "left_mm": {"type": "number"}, "down_mm": {"type": "number"}}),
    tool("release", "Open the jaws and back away."),
    tool("give_up", "Stop and keep holding.", {"note": {"type": "string"}}, ["note"]),
])]


def log(text: str) -> None:
    print(time.strftime("%T"), text, flush=True)


def jpeg(image, max_px: int = 768) -> types.Part:
    scale = max_px / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return types.Part.from_bytes(data=cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(),
                                 mime_type="image/jpeg")


async def main(pick: bool, grip_mm: float, max_calls: int = 6) -> None:
    load_dotenv(ROOT / ".env")
    settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
    client = genai.Client()
    room = os.environ["BM_PHONE_ROOM"]
    async with BenchMate.connect(speed=0.5, log=log) as bench:
        if pick:
            from pick_test import find

            image = await bench.scene_frame()
            _, _, blob = find(image, bench.scene, "yellow")
            if blob is None:
                raise SystemExit("no yellow part on the table area")
            result = await bench.pick({"pixel": [float(blob.centre[0]), float(blob.centre[1])]}, label="part")
            log(f"pick: {result.to_agent()['message']}")
            if not result.success:
                return
        else:
            bench.held, bench.held_label = PickResult(True, "holding", None, grip_mm / 1000), "part"
        grip = bench.held.grip_height

        log("Hold your hand open, palm up and still, near the arm.")
        try:
            palm = await handover.measure_palm(bench.arm, bench.scene, bench.calibration, bench.scene_frame, log)
        except LookupError as error:
            log(f"no handover: {error}; still holding")
            return
        gate = handover.HandoverGate(palm, bench.scene, grip, bench.arm.name, room, log)
        gate.start()
        try:
            await asyncio.sleep(0.5)
            log(f"above the palm: {await handover.move_above_palm(bench.arm, gate)}")
            for call_no in range(1, max_calls + 1):
                await asyncio.sleep(0.3)
                here = await bench.arm.pose()
                dx, dy = (palm.xyz[0] - here.x) * 1000, (palm.xyz[1] - here.y) * 1000
                facts = {"gap_mm": round(gate.state.gap * 1000), "offset_mm": round(gate.state.xy_offset * 1000),
                         "palm_is": f"{dx:+.0f} mm forward, {dy:+.0f} mm left of the gripper",
                         "gate": gate.state.reason if gate.state.held else "clear"}
                began = time.monotonic()
                response = client.models.generate_content(
                    model=settings["model"],
                    contents=[json.dumps(facts), jpeg(await bench.wrist_frame()),
                              jpeg(cv2.rotate(await bench.scene_frame(), cv2.ROTATE_90_COUNTERCLOCKWISE))],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM, tools=TOOLS, max_output_tokens=8192,
                        thinking_config=types.ThinkingConfig(thinking_level="low"),
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY"))),
                )
                call = (response.function_calls or [None])[0]
                if call is None:
                    log("gemini returned no tool call; asking again")
                    continue
                args = dict(call.args or {})
                log(f"[gemini {call_no}, {time.monotonic() - began:.1f} s] {facts} -> {call.name} {args}")
                if call.name == "give_up":
                    log(f"gave up: {args.get('note')}; still holding")
                    break
                if call.name == "move":
                    status = await handover.move_near_palm(
                        bench.arm, gate, float(args.get("forward_mm", 0)) / 1000,
                        float(args.get("left_mm", 0)) / 1000, float(args.get("down_mm", 0)) / 1000)
                else:
                    status = await handover.release(bench.arm, gate)
                log(f"   -> {status}")
                if status == "released":
                    bench.held = bench.held_label = None
                    break
            log(f"gate trips: {gate.state.trips or 'none'}")
        finally:
            gate.stop()
        await bench.home()


if __name__ == "__main__":
    grip = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--grip-mm=")), 17.0)
    asyncio.run(main("--pick" in sys.argv, grip_mm=grip))
