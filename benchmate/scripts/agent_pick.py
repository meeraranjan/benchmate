"""Gemini in the loop for partly automated pick and place (skills/assist.py steps).

    uv run python scripts/agent_pick.py "put the wheel in the wheels bin"

Code does the routine steps; Gemini makes only the judgement calls:
1. Gemini (1 call): which part, as a scene point and its kind.
2. Code: approach it, then narrow the jaws in the air (motor: its width + 12 mm; wheel: a
   rim-sized gap).
3. Gemini (about 3 calls, at most --max-calls): nudge to centre, lower_to a height, grab.
4. Code: check the grip from the jaw opening, then place into the kind's bin.

Talks to an assist server on 127.0.0.1:8803 that holds the arm and runs the safety gate.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
SERVER = "http://127.0.0.1:8803"
SCENE_W, SCENE_H = 1280, 720  # data/assist/scene.jpg, upright
KIND_TO_BIN = {"motor": "motors", "wheel": "wheels", "tool": "tools"}
RIM_GAP_MM = 30  # jaw gap for gripping a wheel's tire wall
MIN_Z_MM = 12  # lower than this the moving finger drags on the table
HELD_OPENING = (0.03, 0.35)  # jaw opening after closing on a part

CHOOSE = """You see the overhead SCENE image of a workbench with a robot arm and three bins
(motors, wheels, tools). Choose ONE part lying on the table (not in a bin) that fits the goal.
Give its centre as [y, x] on a 0-1000 scale of the image, and its kind."""

GRASP = """You are finishing a grasp with a small robot arm. The arm is already above the part with
the jaws open to the right width. You see the WRIST camera image: the two white fingers are at the
bottom; the red cross is the tool point. The fixed finger is the one beside the red cross; the
other finger swings toward it when the jaws close. The SCENE image is the overhead view.

Finish in about 3 calls: ONE nudge to line up (combine forward/left/turn in one call), then
lower_to, then grab. Only nudge again if the part is clearly not between the fingers.
- nudge(forward, left, turn): mm in the robot frame (forward = away from the arm base) and
  degrees of jaw rotation.
- lower_to(z_mm): absolute tool height above the table. Never below 12 mm (the finger drags).
- grab(): close and lift. give_up(note) if it cannot work.
{hint}"""

HINTS = {
    "motor": "MOTOR: the motor body must sit between the two fingers, the jaws closing across its "
             "narrow side. Lower to about (part height - 4) mm.",
    "wheel": "WHEEL: grip it by the RIM, not the hub. Move so the tire wall on one side of the wheel is "
             "between the fingers, with the jaws closing across the wall (the closing line pointing "
             "toward the wheel's centre; use turn if needed). Lower to about (part height - 8) mm.",
}


def tool(name, description, properties=None, required=None):
    return types.FunctionDeclaration(
        name=name, description=description,
        parameters_json_schema={"type": "object", "properties": properties or {}, "required": required or []},
    )


CHOOSE_TOOLS = [types.Tool(function_declarations=[tool("choose", "The part to pick.", {
    "point": {"type": "array", "items": {"type": "number"}, "description": "[y, x], 0-1000"},
    "kind": {"type": "string", "enum": ["motor", "wheel", "tool"]}}, ["point", "kind"])])]
GRASP_TOOLS = [types.Tool(function_declarations=[
    tool("nudge", "Relative move: mm and jaw degrees.",
         {"forward": {"type": "number"}, "left": {"type": "number"}, "turn": {"type": "number"}}),
    tool("lower_to", "Lower the tool to this height above the table, mm (>= 12).",
         {"z_mm": {"type": "number"}}, ["z_mm"]),
    tool("grab", "Close the jaws and lift."),
    tool("give_up", "Stop: this grasp cannot work.", {"note": {"type": "string"}}, ["note"]),
])]


def server(op: str, args=None, kwargs=None) -> dict:
    body = json.dumps({"op": op, "args": args or [], "kwargs": kwargs or {}}).encode()
    with urllib.request.urlopen(urllib.request.Request(SERVER, body), timeout=300) as reply:
        return json.loads(reply.read())


def jpeg(name: str, max_px: int = 768) -> types.Part:
    image = cv2.imread(str(ROOT / "data/assist" / name))
    scale = max_px / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return types.Part.from_bytes(data=data, mime_type="image/jpeg")


def brief(result: dict) -> dict:
    keep = ("status", "holding", "tool_mm", "opening", "scene", "wrist", "suggested_grasp", "safety")
    return {k: result[k] for k in keep if k in result}


class Gemini:
    def __init__(self) -> None:
        load_dotenv(ROOT / ".env")
        self.settings = yaml.safe_load((ROOT / "config/settings.yaml").read_text())
        self.client = genai.Client()
        self.calls = 0

    def ask(self, system: str, tools, contents) -> tuple[str, dict]:
        config = types.GenerateContentConfig(
            system_instruction=system, tools=tools, max_output_tokens=8192,  # thinking counts too
            thinking_config=types.ThinkingConfig(thinking_level=self.settings.get("thinking_level", "low"),
                                                 include_thoughts=True),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
        )
        began = time.monotonic()
        for attempt in range(2):  # a reply that used up its tokens thinking has no tool call
            response = self.client.models.generate_content(model=self.settings["model"], contents=contents, config=config)
            self.calls += 1
            if response.function_calls:
                break
            print("  (no tool call in the reply; asking again)", flush=True)
        for part in (response.candidates[0].content.parts if response.candidates else None) or []:
            if part.text:
                print(f"  gemini {'thinks' if part.thought else 'says'}: {part.text.strip()}", flush=True)
        call = (response.function_calls or [None])[0]
        if call is None:
            raise RuntimeError(f"no tool call: {response.text!r}")
        args = dict(call.args or {})
        print(f"[gemini call {self.calls}, {time.monotonic() - began:.1f} s] {call.name} {json.dumps(args)}", flush=True)
        return call.name, args


def main(goal: str, max_calls: int = 5) -> None:
    gemini = Gemini()
    server("look")

    # 1. Gemini chooses the part.
    _, choice = gemini.ask(CHOOSE, CHOOSE_TOOLS, [f"GOAL: {goal}", jpeg("scene.jpg")])
    kind = choice["kind"]
    y, x = choice["point"]
    pixel = [x / 1000 * SCENE_W, y / 1000 * SCENE_H]

    # 2. Code: approach, then narrow the jaws while still in the air.
    staged = server("approach", pixel)
    print(f"[code] approach -> {json.dumps(brief(staged))}", flush=True)
    if not staged.get("status", "").startswith("staged"):
        print("stopped: approach failed")
        return
    height = staged.get("scene", {}).get("height_mm", 20)
    width = staged.get("wrist", {}).get("width_mm") or staged.get("scene", {}).get("width_mm", 40)
    gap = RIM_GAP_MM if kind == "wheel" else min(65, max(20, width + 12))
    print(f"[code] jaw -> {server('jaw', kwargs={'gap_mm': gap})['status']}", flush=True)

    # 3. Gemini finishes the grasp.
    system = GRASP.format(hint=HINTS.get(kind, HINTS["motor"]))
    steps: list[str] = []
    result: dict = {}
    for _ in range(max_calls):
        pose = server("look")
        text = (f"GOAL: {goal}\nPart: {kind}, top {height} mm above the table, width {width} mm.\n"
                f"Tool now at {pose['tool_mm']} mm, jaw opening {pose['opening']}.\n"
                f"Steps so far: {'; '.join(steps) or 'none'}\nImages: WRIST, then SCENE. Next step?")
        name, args = gemini.ask(system, GRASP_TOOLS, [text, jpeg("wrist.jpg"), jpeg("scene.jpg")])
        if name == "give_up":
            print(f"stopped: gemini gave up: {args.get('note')}")
            return
        if name == "nudge":
            result = server("nudge", kwargs={k: float(args.get(k, 0)) for k in ("forward", "left", "turn")})
        elif name == "lower_to":
            z = max(MIN_Z_MM, float(args["z_mm"]))
            result = server("nudge", kwargs={"up": z - pose["tool_mm"][2]})
        elif name == "grab":
            result = server("grab")
        print(f"[code] {name} -> {json.dumps(brief(result))}", flush=True)
        steps.append(f"{name}({json.dumps(args)}) -> {result.get('status')}, tool {result.get('tool_mm')}")
        if name == "grab":
            break
    else:
        print(f"stopped: no grab within {max_calls} Gemini calls")
        return

    # 4. Code: check the grip, then place.
    opening = result.get("opening") or 0.0
    if not HELD_OPENING[0] < opening < HELD_OPENING[1]:
        print(f"stopped: grab missed (jaw opening {opening}); not placing")
        return
    placed = server("place", kwargs={"name": KIND_TO_BIN[kind]})
    print(f"[code] place {KIND_TO_BIN[kind]} -> {placed.get('status')}")
    print(f"done in {gemini.calls} Gemini calls")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "Pick one part lying on the table and put it in its bin.")
