"""Hand a held part to a person: find the palm in 3D, then let an agent finish the approach.

    palm = await measure_palm(arm, scene, wrist, scene_frame)   # phone + wrist, triangulated
    gate = HandoverGate(palm, ...); gate.start()                 # its own thread
    ... agent moves closer with `approach_step`, then `release` ...

1. The phone (MediaPipe) finds an open hand and waits for it to be still.
2. The arm turns toward it and goes to a look pose short of it, fingers tilted toward the
   hand, so the wrist camera sees the hand ahead of the held part.
3. The same palm landmarks in both calibrated cameras give the palm in 3D.
4. The interaction gate (not the bubble gate) runs in its own thread while the arm is near
   the hand: it brakes if the held part gets within GAP_TRIP of the palm, and holds if the
   palm drifts or disappears, or a second hand comes near the gripper.
"""

import asyncio
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from skills.arm import PAN_AXIS_XY, Arm
from skills.calibration import Calibration, tool_transform
from skills.hand_tracker import PALM_LANDMARKS, HandTracker
from skills.scene_map import CalibratedScene

STILL_FRAMES, STILL_PX = 4, 12  # phone frames the palm must stay within STILL_PX for
GUESS_PALM_Z = 0.03  # for aiming the look pose only
# Far enough back that the hand is AHEAD of the held part in the wrist image, not under it
# (MediaPipe needs to see the palm). Second entry: further back still, if the first fails.
LOOK_POSES = ((0.15, 0.18), (0.20, 0.20))  # (metres short of the hand, height)
LOOK_TILTS = (35, 25, 45, 15)  # degrees
WRIST_TRIES_S = 2.0  # keep trying MediaPipe on wrist frames this long per look pose
MAX_MISSED = 3  # phone frames the hand may drop out of while we check it is still
MAX_RAY_MISS = 0.060  # landmark rays from the two cameras must pass this close (25 mm was too strict live)
PALM_Z_RANGE = (-0.01, 0.15)
ABOVE_GAP = 0.06  # part bottom above the palm when the agent takes over
MIN_GAP = 0.010  # moves never take the part bottom closer than this to the palm
GAP_TRIP = 0.003  # the gate brakes below this
RELEASE_GAP, RELEASE_XY = 0.030, 0.025  # release only this close above the palm, and centred
DRIFT_HOLD = 0.020  # the palm moved this far sideways: hold
LOST_HOLD_S = 0.5
OTHER_HAND_NEAR = 0.15  # another hand this close to the tool (table distance): hold
SLOW = 0.3  # rad/s near the hand


@dataclass
class Palm:
    xyz: np.ndarray  # metres, robot frame
    scene_pixel: np.ndarray  # palm centre in the raw phone frame
    miss: float  # mean distance between paired rays, metres


def _palm_pixels(hand) -> np.ndarray:
    return hand.landmarks[list(PALM_LANDMARKS)]


def scene_ray(scene: CalibratedScene, pixel) -> tuple[np.ndarray, np.ndarray]:
    u, v = cv2.undistortPoints(np.float64(pixel).reshape(1, 1, 2), scene.K, scene.distortion).ravel()
    d = scene.T_base_camera[:3, :3] @ [u, v, 1.0]
    return scene.position.copy(), d / np.linalg.norm(d)


def on_plane(origin, direction, z: float) -> np.ndarray:
    return origin + direction * (z - origin[2]) / direction[2]


def closest_point(o1, d1, o2, d2) -> tuple[np.ndarray, float]:
    """Midpoint of the shortest segment between two rays, and its length."""
    w, b = o1 - o2, float(d1 @ d2)
    denom = 1 - b * b
    if denom < 1e-9:
        return (o1 + o2) / 2, float(np.linalg.norm(w))
    t1 = (b * float(d2 @ w) - float(d1 @ w)) / denom
    t2 = (float(d2 @ w) - b * float(d1 @ w)) / denom
    p1, p2 = o1 + t1 * d1, o2 + t2 * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


REACH = (0.12, 0.47)  # metres from the arm base: a hand offered for a handover is in here
REACH_PALM_Z = 0.06  # palm height assumed for the reach test (a hand held out, not resting)
nearest_out_of_reach: float | None = None  # last distance of a hand seen but out of reach, metres


def offered(scene: CalibratedScene, hands: list) -> list:
    """Hands whose palm is within the arm's reach: ignores people typing or working elsewhere."""
    global nearest_out_of_reach
    keep, outside = [], []
    for hand in hands:
        xy = on_plane(*scene_ray(scene, _palm_pixels(hand).mean(axis=0)), REACH_PALM_Z)[:2]
        distance = float(np.linalg.norm(xy))
        (keep if REACH[0] <= distance <= REACH[1] else outside).append((hand, distance))
    nearest_out_of_reach = min((d for _, d in outside), default=None)
    return [hand for hand, _ in keep]


def no_hand_reason() -> str:
    if nearest_out_of_reach is not None and nearest_out_of_reach > REACH[1]:
        return (f"hand seen {nearest_out_of_reach * 1000:.0f} mm from the arm base, beyond its reach"
                f" ({REACH[1] * 1000:.0f} mm): bring it closer")
    return "no open hand within reach seen by the phone"


def _table_xy(scene: CalibratedScene, hand) -> np.ndarray:
    return on_plane(*scene_ray(scene, _palm_pixels(hand).mean(axis=0)), GUESS_PALM_Z)[:2]


async def still_hand(scene_frame, tracker: HandTracker, scene: CalibratedScene, near_xy=None,
                     log=print, timeout: float = 30.0):
    """The offered hand (the one nearest `near_xy`, usually the gripper, if several are within
    reach), once it has stayed still: (its landmarks, the frame it was seen in)."""
    end, history, said, missed = time.monotonic() + timeout, [], None, 0
    while time.monotonic() < end:
        frame = await scene_frame()
        hands = offered(scene, await asyncio.to_thread(tracker.detect, frame))
        if said != len(hands):
            said = len(hands)
            log(f"handover: {len(hands)} hand(s) within reach")
        if not hands:
            missed += 1
            if missed > MAX_MISSED:  # a dropout of a frame or two does not restart the check
                history.clear()
            await asyncio.sleep(0.1)
            continue
        missed = 0
        if near_xy is not None:
            hands.sort(key=lambda h: float(np.linalg.norm(_table_xy(scene, h) - near_xy)))
        history = (history + [hands[0]])[-STILL_FRAMES:]
        centres = np.array([_palm_pixels(h).mean(axis=0) for h in history])
        if len(history) == STILL_FRAMES and np.ptp(centres, axis=0).max() < STILL_PX:
            return history[-1], frame
        await asyncio.sleep(0.15)
    raise LookupError(no_hand_reason())


async def look_at(arm: Arm, target_xy: np.ndarray, back: float, height: float, log=print) -> bool:
    """Turn toward the hand and stop `back` short of it, fingers tilted toward it."""
    outward = target_xy - PAN_AXIS_XY
    distance = float(np.linalg.norm(outward))
    outward /= distance
    x, y = PAN_AXIS_XY + outward * max(0.10, distance - back)
    yaw = (await arm.pose()).yaw  # keep the wrist roll: turning it can shake the part loose
    for z in (height, height - 0.03):
        for tilt in LOOK_TILTS:
            moved = await arm.move_to(float(x), float(y), z, yaw, tilt=math.radians(tilt), speed=0.5)
            if moved.ok:
                log(f"handover: looking from ({x * 1000:.0f}, {y * 1000:.0f}, {z * 1000:.0f}) mm, tilt {tilt}°")
                return True
    return False


PAIR_MISS = 0.04  # a landmark pair whose rays pass farther apart than this is dropped
MIN_PAIRS = 4
DEBUG_DIR = Path(__file__).resolve().parents[1] / "data" / "handover"


def _save(name: str, image: np.ndarray, landmarks: np.ndarray | None) -> None:
    out = image.copy()
    if landmarks is not None:
        for i, (u, v) in enumerate(landmarks):
            colour = (0, 0, 255) if i in PALM_LANDMARKS else (0, 255, 255)
            cv2.circle(out, (int(u), int(v)), 5, colour, -1)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_DIR / f"{time.strftime('%H%M%S')}_{name}.jpg"), out)


async def measure_palm(arm: Arm, scene: CalibratedScene, wrist: Calibration, scene_frame, log=print) -> Palm:
    """The palm in 3D, from the phone and the wrist camera together.

    The phone's landmarks are taken BEFORE the arm moves: from the look pose the arm itself
    stands between the phone and the hand. All 21 landmarks are paired and badly matched
    pairs dropped, so one misplaced fingertip cannot spoil the result.
    """
    here = await arm.pose()
    with HandTracker(video=False, max_hands=2) as tracker:
        hand, frame = await still_hand(scene_frame, tracker, scene, np.array([here.x, here.y]), log)
        _save("scene", frame, hand.landmarks)
        guess = _table_xy(scene, hand)
        log(f"handover: phone sees a still hand near ({guess[0] * 1000:.0f}, {guess[1] * 1000:.0f}) mm")
    wrist_hand = tool = None
    # The wrist camera: a lower threshold (the held part hides some of the hand), several
    # frames per pose, and a second pose further back if the first sees nothing.
    with HandTracker(video=False, max_hands=2, min_confidence=0.3) as wrist_tracker:
        for back, height in LOOK_POSES:
            if not await look_at(arm, guess, back, height, log):
                continue
            await asyncio.sleep(0.4)  # let the arm settle
            end = time.monotonic() + WRIST_TRIES_S
            while time.monotonic() < end and wrist_hand is None:
                image = await arm.wrist_frame()
                found = await asyncio.to_thread(wrist_tracker.detect, image)
                if found:
                    wrist_hand = found[0]
                    state = await arm.station.arm(arm.name).state()
                    tool = tool_transform(state.tool.position, state.tool.quaternion)
            _save("wrist", image, wrist_hand.landmarks if wrist_hand else None)
            if wrist_hand is not None:
                break
            log(f"handover: wrist camera sees no hand from {back * 100:.0f} cm back; trying further back")
    if wrist_hand is None:
        raise LookupError("the wrist camera does not see the hand")
    pairs = []
    for i, (a, b) in enumerate(zip(hand.landmarks, wrist_hand.landmarks)):
        point, miss = closest_point(*scene_ray(scene, a), *wrist.ray(tool, b))
        pairs.append((i, point, miss))
    good = [(i, p, m) for i, p, m in pairs if m < PAIR_MISS]
    log(f"handover: {len(good)}/21 landmark pairs agree within {PAIR_MISS * 1000:.0f} mm"
        f" (median miss of all {np.median([m for _, _, m in pairs]) * 1000:.0f} mm)")
    if len(good) >= MIN_PAIRS:
        palm = [p for i, p, _ in good if i in PALM_LANDMARKS] or [p for _, p, _ in good]
        xyz = np.median(palm, axis=0)
        miss = float(np.median([m for _, _, m in good]))
    else:
        # Landmarks too unlike between the views (fingers misplaced): the palm centres alone.
        xyz, miss = closest_point(*scene_ray(scene, _palm_pixels(hand).mean(axis=0)),
                                  *wrist.ray(tool, _palm_pixels(wrist_hand).mean(axis=0)))
        log(f"handover: using the palm centres only (rays {miss * 1000:.0f} mm apart)")
        if miss > MAX_RAY_MISS:
            raise LookupError(f"the two cameras disagree about the hand ({miss * 1000:.0f} mm)")
    log(f"handover: palm at ({xyz[0] * 1000:.0f}, {xyz[1] * 1000:.0f}, {xyz[2] * 1000:.0f}) mm,"
        f" rays meet within {miss * 1000:.0f} mm")
    if not PALM_Z_RANGE[0] <= xyz[2] <= PALM_Z_RANGE[1]:
        raise LookupError(f"palm height {xyz[2] * 1000:.0f} mm is implausible")
    return Palm(xyz, _palm_pixels(hand).mean(axis=0), miss)


@dataclass
class GateState:
    held: bool = False
    reason: str = ""
    gap: float = float("nan")  # held part bottom above the palm, metres
    xy_offset: float = float("nan")  # tool from above the palm, metres
    drift: float = 0.0
    trips: list = field(default_factory=list)


class HandoverGate:
    """The interaction gate for a handover, in its own thread (own loop, phone feed, station
    client) so slow work in the caller's loop never blinds it.

    `held` blocks the caller's motion (it waits before every move). A part closer than
    GAP_TRIP to the palm brakes at once; palm drift, a lost hand or a second hand near the
    gripper also hold until the hand is back and still.
    """

    def __init__(self, palm: Palm, scene: CalibratedScene, grip_height: float, arm_name: str,
                 room: str, log=print) -> None:
        self.palm, self.scene, self.grip_height = palm, scene, grip_height
        self.arm_name, self.room, self.log = arm_name, room, log
        self.state = GateState()
        self.enforce = os.environ.get("BM_HANDOVER_GATE", "on").lower() != "off"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    async def wait_clear(self) -> None:
        """Called by the caller before each move."""
        while self.state.held:
            await asyncio.sleep(0.05)

    def _trip(self, reason: str) -> bool:
        if not self.enforce:  # BM_HANDOVER_GATE=off: measure and log only, never hold or brake
            if reason != self.state.reason:
                self.state.reason = reason
                self.state.trips.append((time.strftime("%T"), f"(not enforced) {reason}"))
                self.log(f"handover gate (off) would hold: {reason}")
            return False
        if not self.state.held:
            self.state.held, self.state.reason = True, reason
            self.state.trips.append((time.strftime("%T"), reason))
            self.log(f"########## HANDOVER GATE: {reason} ##########")
            return True
        return False

    async def _run(self) -> None:
        from hebbian_rua import StationClient
        from skills import phone_feed

        feed = phone_feed.Feed(self.room, self.scene.image_size)
        tracker = HandTracker(max_hands=2)
        palm_xy = self.palm.xyz[:2]
        last_seen, calm_since = time.monotonic(), None
        async with StationClient() as station:
            arm = station.arm(self.arm_name)

            async def watch_gap():  # the arm's own position, fast
                while not self._stop.is_set():
                    tool = np.array((await arm.state()).tool.position)
                    self.state.gap = tool[2] - self.grip_height - self.palm.xyz[2]
                    self.state.xy_offset = float(np.linalg.norm(tool[:2] - palm_xy))
                    if self.state.gap < GAP_TRIP and self._trip(f"part {self.state.gap * 1000:.0f} mm from the palm"):
                        began = time.monotonic()
                        await arm.stop()
                        self.log(f"brake confirmed in {(time.monotonic() - began) * 1000:.0f} ms")
                    await asyncio.sleep(0.04)

            gap_task = asyncio.ensure_future(watch_gap())
            try:
                while not self._stop.is_set():
                    frame = await feed.latest()
                    hands = await asyncio.to_thread(tracker.detect, frame)
                    now = time.monotonic()
                    tool_xy = np.array((await arm.state()).tool.position[:2])
                    reason = None
                    mine = None
                    for hand in hands:
                        xy = on_plane(*scene_ray(self.scene, _palm_pixels(hand).mean(axis=0)), self.palm.xyz[2])[:2]
                        if np.linalg.norm(xy - palm_xy) < 0.08 and mine is None:
                            mine = xy
                        elif np.linalg.norm(xy - tool_xy) < OTHER_HAND_NEAR:
                            reason = "another hand near the gripper"
                    if mine is not None:
                        last_seen = now
                        self.state.drift = float(np.linalg.norm(mine - palm_xy))
                        if self.state.drift > DRIFT_HOLD:
                            reason = reason or f"hand moved {self.state.drift * 1000:.0f} mm"
                    elif now - last_seen > LOST_HOLD_S:
                        reason = reason or "hand lost"
                    if reason:
                        calm_since = None
                        if self._trip(reason):
                            await arm.stop()
                    elif self.state.held and self.state.gap >= GAP_TRIP:
                        calm_since = calm_since or now
                        if now - calm_since > 1.0:
                            self.state.held = False
                            self.log("handover gate: clear")
                    await asyncio.sleep(0.03)
            finally:
                gap_task.cancel()
                tracker.close()


async def move_near_palm(arm: Arm, gate: HandoverGate, forward: float = 0, left: float = 0, down: float = 0) -> str:
    """A small relative move (metres) for the agent, kept above MIN_GAP and gated."""
    await gate.wait_clear()
    here = await arm.pose()
    floor = gate.palm.xyz[2] + gate.grip_height + MIN_GAP
    z = max(floor, here.z - down)
    note = "" if here.z - down >= floor else f" (stopped at the {MIN_GAP * 1000:.0f} mm minimum gap)"
    # Free tilt (not move_delta's fixed orientation): lower over the hand often needs a
    # different lean than the pose above it.
    moved = await arm.move_to(here.x + forward, here.y + left, z, here.yaw, speed=SLOW)
    return f"{moved.outcome}{note}"


async def give(arm: Arm, gate: HandoverGate, log=print) -> str:
    """Code-only finish: above the palm, lower to the release gap, release."""
    status = await move_above_palm(arm, gate)
    if status != "ok":
        return status
    await asyncio.sleep(0.3)
    target_gap = (RELEASE_GAP + MIN_GAP) / 2
    status = await move_near_palm(arm, gate, down=max(0.0, gate.state.gap - target_gap))
    log(f"handover: lowered ({status}); part {gate.state.gap * 1000:.0f} mm above the palm,"
        f" {gate.state.xy_offset * 1000:.0f} mm off centre")
    await asyncio.sleep(0.2)
    return await release(arm, gate)


async def move_above_palm(arm: Arm, gate: HandoverGate) -> str:
    await gate.wait_clear()
    x, y, palm_z = gate.palm.xyz
    z = palm_z + gate.grip_height + ABOVE_GAP
    here = await arm.pose()
    for tilt in (None, math.radians(15), math.radians(30)):
        moved = await arm.move_to(float(x), float(y), z, here.yaw, tilt=tilt, speed=0.5)
        if moved.ok:
            return "ok"
    return f"cannot reach above the palm: {moved.outcome}"


async def release(arm: Arm, gate: HandoverGate) -> str:
    """Open only when the part is low over the palm and centred; then back away."""
    if not gate.state.gap <= RELEASE_GAP + 0.002:
        return f"not released: part is {gate.state.gap * 1000:.0f} mm above the palm (need <= {RELEASE_GAP * 1000:.0f})"
    if not gate.state.xy_offset <= RELEASE_XY:
        return f"not released: {gate.state.xy_offset * 1000:.0f} mm off the palm centre (need <= {RELEASE_XY * 1000:.0f})"
    await gate.wait_clear()
    opening = (await arm.pose()).opening or 0.0
    await arm.open(min(1.0, opening + 0.3))
    await asyncio.sleep(0.6)
    here = await arm.pose()
    await arm.move_to(here.x, here.y, here.z + 0.05, here.yaw, speed=SLOW)
    return "released"


# ---- simple handover: first sighting, then Gemini confirms over the palm and drops ----------

SIMPLE_PALM_Z = 0.06  # assumed palm height for the phone's line of sight (a hand held out)
SIMPLE_DROP_ABOVE = 0.05  # held part's bottom this far above the assumed palm
MAX_CHECKS = 3

CHECK_PROMPT = """A robot arm holds a small part and should drop it into a person's open palm.
Image 1 is the WRIST camera, looking down past the two white fingers (and the held part) at
what is below the gripper. Image 2 is the overhead SCENE camera (the arm's base is the white
column at the left; 'forward' is away from the base, 'left' is toward the top of the image).
Is the held part directly above the person's open palm, so that letting go drops it into the
palm? If not, say how far to move the gripper (forward_mm, left_mm, each within +-60)."""


def _jpeg_part(types, image, max_px: int = 768):
    scale = max_px / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return types.Part.from_bytes(data=data, mime_type="image/jpeg")


async def gemini_over_palm(wrist_image, scene_image) -> dict:
    """Gemini's look: {"above_palm": bool, "forward_mm": float, "left_mm": float, "why": str}."""
    import json as _json

    import yaml
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    settings = yaml.safe_load((root / "config/settings.yaml").read_text())
    schema = {"type": "object", "properties": {
        "above_palm": {"type": "boolean"}, "forward_mm": {"type": "number"},
        "left_mm": {"type": "number"}, "why": {"type": "string"}},
        "required": ["above_palm", "forward_mm", "left_mm", "why"]}
    response = await genai.Client().aio.models.generate_content(
        model=settings["model"],
        contents=[CHECK_PROMPT, _jpeg_part(types, wrist_image),
                  _jpeg_part(types, cv2.rotate(scene_image, cv2.ROTATE_90_COUNTERCLOCKWISE))],
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_json_schema=schema, max_output_tokens=4096,
            thinking_config=types.ThinkingConfig(thinking_level="low")),
    )
    return _json.loads(response.text or "{}")


async def simple_handover(arm: Arm, scene: CalibratedScene, scene_frame, grip_height: float, log=print) -> str:
    """Go to where the phone first sees an offered hand, let Gemini confirm the part is over
    the palm (correcting up to MAX_CHECKS times), then drop. Returns "released" or why not."""
    here = await arm.pose()
    with HandTracker(video=False, max_hands=2) as tracker:
        end = time.monotonic() + 30.0
        hand = frame = None
        while time.monotonic() < end and hand is None:
            frame = await scene_frame()
            hands = offered(scene, await asyncio.to_thread(tracker.detect, frame))
            if hands:
                hands.sort(key=lambda h: float(np.linalg.norm(_table_xy(scene, h) - [here.x, here.y])))
                hand = hands[0]
            else:
                await asyncio.sleep(0.1)
    if hand is None:
        return no_hand_reason()
    _save("scene", frame, hand.landmarks)
    x, y = on_plane(*scene_ray(scene, _palm_pixels(hand).mean(axis=0)), SIMPLE_PALM_Z)[:2]
    z = SIMPLE_PALM_Z + grip_height + SIMPLE_DROP_ABOVE
    log(f"handover: hand first seen near ({x * 1000:.0f}, {y * 1000:.0f}) mm; going above it at {z * 1000:.0f} mm")
    for check in range(1, MAX_CHECKS + 1):
        moved = None
        for tilt in (None, math.radians(20), math.radians(35)):
            moved = await arm.move_to(float(x), float(y), z, here.yaw, tilt=tilt, speed=0.5)
            if moved.ok:
                break
        if not moved.ok:
            return f"cannot reach above the hand ({moved.outcome})"
        await asyncio.sleep(0.4)
        wrist_image = await arm.wrist_frame()
        _save(f"wrist_check{check}", wrist_image, None)
        began = time.monotonic()
        try:
            verdict = await gemini_over_palm(wrist_image, await scene_frame())
        except Exception as error:
            return f"could not ask Gemini: {type(error).__name__}: {error}"
        log(f"handover: Gemini check {check} ({time.monotonic() - began:.1f} s): {verdict}")
        if verdict.get("above_palm"):
            opening = (await arm.pose()).opening or 0.0
            await arm.open(min(1.0, opening + 0.3))
            await asyncio.sleep(0.6)
            await arm.move_to(float(x), float(y), z + 0.04, here.yaw, speed=SLOW)
            return "released"
        x += float(np.clip(verdict.get("forward_mm", 0), -60, 60)) / 1000
        y += float(np.clip(verdict.get("left_mm", 0), -60, 60)) / 1000
    return f"Gemini did not confirm the part was over the palm after {MAX_CHECKS} checks"
