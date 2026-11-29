"""The skills as model tools: JSON-schema declarations plus one dispatcher.

Provider-neutral: each declaration is {name, description, parameters}. For Gemini wrap them
as `types.Tool(function_declarations=[types.FunctionDeclaration(name=..., description=...,
parameters_json_schema=...)])`. Route a call with `await call(bench, name, args)`; the
returned dict is the tool response to send back (see SkillResult.to_agent).

Works with the real `BenchMate` and with `stubs.mock_robot.MockBenchMate`.
"""

TARGET_SCHEMA = {
    "type": "object",
    "description": (
        "Where the thing is in the latest scene-camera image. Give exactly one of: box_2d "
        "[ymin, xmin, ymax, xmax] or point [y, x], both on a 0-1000 scale; pixel [u, v]; "
        "or table_mm [x, y] in the robot frame."
    ),
    "properties": {
        "box_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "pixel": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "table_mm": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
    },
}
LABEL_SCHEMA = {
    "type": "string",
    "description": "Your name for the part, e.g. motor_01. Echoed back as `holding`.",
}

DECLARATIONS = [
    {
        "name": "pick_part",
        "description": (
            "Pick up one rigid part (15-60 mm wide) from the table or out of a bin. The arm "
            "must be empty. Returns what it holds and the part's measured position and size."
        ),
        "parameters": {
            "type": "object",
            "properties": {"target": TARGET_SCHEMA, "label": LABEL_SCHEMA},
            "required": ["target"],
        },
    },
    {
        "name": "place_in_bin",
        "description": "Put the part the gripper holds into a named bin.",
        "parameters": {
            "type": "object",
            "properties": {"bin": {"type": "string", "description": "Bin name, from get_state."}},
            "required": ["bin"],
        },
    },
    {
        "name": "deliver_to_hand",
        "description": (
            "Put a part into the person's open hand. Give `target` to pick a part first, or "
            "omit it to hand over the part already held. The hand must be open, still, at "
            "most ~5 cm above the table and near the arm. If the hand is not usable, the arm "
            "keeps holding the part."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": TARGET_SCHEMA,
                "hand": {**TARGET_SCHEMA, "description": "Where the open hand is (optional; found automatically)."},
                "label": LABEL_SCHEMA,
            },
        },
    },
    {
        "name": "stop_arm",
        "description": "Stop all arm motion immediately and hold position.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "park_arm",
        "description": "Move the arm to its parking pose above the table, out of the way.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "jog_arm",
        "description": (
            "Move the gripper freely by a small relative amount, to look somewhere or line up: "
            "forward = away from the arm base, left, up, in mm (each at most 80), and turn the jaws "
            "in degrees (at most 45). Never goes below 30 mm above the table."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "forward_mm": {"type": "number"}, "left_mm": {"type": "number"},
                "up_mm": {"type": "number"}, "turn_deg": {"type": "number"},
            },
        },
    },
    {
        "name": "look_around",
        "description": (
            "Sweep the whole work area with the wrist camera from above (left, centre, right). "
            "The stitched wrist view is shown to you on your next turn, next to the overhead "
            "camera: use it when a part or a bin is hidden or unclear in the overhead view."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_state",
        "description": "What the gripper holds, the tool position, and the available bins.",
        "parameters": {"type": "object", "properties": {}},
    },
]


async def call(bench, name: str, args: dict) -> dict:
    """Run one tool call against a BenchMate (or mock); returns the tool response."""
    match name:
        case "pick_part":
            result = await bench.pick(args["target"], label=args.get("label"))
        case "place_in_bin":
            result = await bench.place(args["bin"])
        case "deliver_to_hand":
            result = await bench.deliver(args.get("target"), args.get("hand"), label=args.get("label"))
        case "stop_arm":
            result = await bench.stop()
        case "park_arm":
            result = await bench.home()
        case "jog_arm":
            result = await bench.jog(**{k: float(args.get(k, 0)) for k in ("forward_mm", "left_mm", "up_mm", "turn_deg")})
        case "look_around":
            result = await bench.look_around()
        case "get_state":
            return await bench.state()
        case _:
            return {"success": False, "code": "error", "message": f"Unknown tool {name}."}
    return result.to_agent()
