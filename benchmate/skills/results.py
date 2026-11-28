"""What skills take and what they give back, shared by the real skills and the mock.

Inputs: a `Target` says where something is. Several forms are accepted because the source
will change with the real setup (Gemini boxes today, maybe a tracker or a click tomorrow):

    {"box_2d": [ymin, xmin, ymax, xmax]}   Gemini box on the scene image, 0-1000 scale
    {"point": [y, x]}                       Gemini point on the scene image, 0-1000 scale
    {"pixel": [u, v]}                       scene-camera pixel
    {"table_mm": [x, y]}                    robot frame, on the table
    (u, v)                                  a bare tuple is a pixel

Add a new form in `target_pixel` only; the skills take pixels from there.

Outputs: a `SkillResult`. `code` is one of CODES; `message` is written for the model and
says what happened, what the arm holds now, and what to do next.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

Target = dict | tuple | list

CODES = {
    "ok": "done",
    "not_found": "nothing found where pointed",
    "unreachable": "outside the arm's reach",
    "blocked": "no grasp: part too wide or neighbours too close",
    "grasp_failed": "the grasp did not hold the part",
    "no_hand": "no open, still hand found",
    "not_delivered": "released, but the part was not seen in the hand",
    "not_holding": "nothing in the gripper",
    "already_holding": "the gripper is full",
    "unknown_bin": "no such bin",
    "bad_target": "target not understood",
    "error": "unexpected failure",
}
RETRY_HELPS = {"not_found", "grasp_failed", "no_hand"}
ADVICE = {
    "ok": "",
    "not_found": "Look at the scene image again and point at the part's centre.",
    "unreachable": "Ask the person to move it closer to the arm.",
    "blocked": "Pick a neighbouring part first, or ask the person to spread the parts out.",
    "grasp_failed": "The part may have moved: point at it again and retry once; then ask the person.",
    "no_hand": "Still holding the part. Ask the person for an open, still hand near the arm, then"
    " call deliver_to_hand again, or put the part in a bin.",
    "not_delivered": "Check the scene image: the part may be in the hand or have fallen nearby.",
    "not_holding": "Pick a part first.",
    "already_holding": "Place the held part in a bin or deliver it first.",
    "unknown_bin": "Use one of the listed bins.",
    "bad_target": "Give box_2d, point, pixel or table_mm.",
    "error": "Stop and tell the person what happened.",
}


@dataclass(frozen=True)
class SkillResult:
    success: bool
    code: str
    detail: str  # the skill's own words, for logs
    holding: str | None = None  # label of what the gripper holds now, if anything
    part: dict | None = None  # what was measured: position_mm, width_mm, length_mm, in_bin
    extra: dict = field(default_factory=dict)

    @property
    def retry_helps(self) -> bool:
        return self.code in RETRY_HELPS

    @property
    def message(self) -> str:
        """One or two sentences for the model."""
        head = f"{self.detail[:1].upper()}{self.detail[1:]}." if self.success else f"Failed: {CODES[self.code]} ({self.detail})."
        held = f" Holding: {self.holding}." if self.holding else " Holding: nothing."
        advice = ADVICE[self.code]
        return f"{head}{held}{' ' + advice if advice else ''}"

    def to_agent(self) -> dict:
        """The tool response sent back to the model: small, factual, actionable."""
        response = {
            "success": self.success,
            "code": self.code,
            "message": self.message,
            "holding": self.holding,
            "retry_helps": self.retry_helps,
        }
        if self.part:
            response["part"] = self.part
        return response

    def to_dict(self) -> dict:
        return {**asdict(self), "message": self.message, "retry_helps": self.retry_helps}


def classify(detail: str) -> str:
    """Map a skill's failure words to a code."""
    text = detail.lower()
    rules = [
        (("hand:", "hand is moving", "hand did not", "no open hand"), "no_hand"),
        (("not seen in the hand",), "not_delivered"),
        (("out of reach", "unreachable", "no reachable grasp", "cannot reach", "cannot lower", "cannot get"), "unreachable"),
        (("neighbours block", "too wide"), "blocked"),
        (("closed on nothing", "did not come along", "pre-grasp", "descend"), "grasp_failed"),
        (("could not see a part", "no part", "not seen", "views disagree", "lost the target"), "not_found"),
        (("not holding",), "not_holding"),
        (("already holding",), "already_holding"),
        (("no bin",), "unknown_bin"),
    ]
    for words, code in rules:
        if any(word in text for word in words):
            return code
    return "error"


def target_pixel(target: Target, image_size: tuple[int, int], table_to_pixel=None) -> tuple[float, float]:
    """Any accepted target form -> scene-camera pixel (u, v). Raises ValueError otherwise."""
    width, height = image_size
    if isinstance(target, (tuple, list)) and len(target) == 2:
        return float(target[0]), float(target[1])
    if not isinstance(target, dict):
        raise ValueError(f"unrecognised target {target!r}")
    if "box_2d" in target:
        ymin, xmin, ymax, xmax = target["box_2d"]
        return (xmin + xmax) / 2 / 1000 * width, (ymin + ymax) / 2 / 1000 * height
    if "point" in target:
        y, x = target["point"]
        return x / 1000 * width, y / 1000 * height
    if "pixel" in target:
        u, v = target["pixel"]
        return float(u), float(v)
    if "table_mm" in target:
        if table_to_pixel is None:
            raise ValueError("table_mm needs the scene mapping")
        u, v = table_to_pixel(np.array(target["table_mm"], float) / 1000)
        return float(u), float(v)
    raise ValueError(f"target needs one of box_2d, point, pixel, table_mm: {target!r}")
