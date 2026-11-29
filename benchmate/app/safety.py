"""The safety gate: a hand near the moving arm holds motion, fast, without the model.

This is the reflex of the system. It runs its own ~12 fps loop, independent of Gemini: a hand
near the arm must stop it within 300 ms (AGENTS.md 5.9). It never drives servos itself; it asks
the robot to hold via `bench.hold_motion()` / `release_motion()`, which W1's motion gate turns
into an immediate brake.

Moving bubbles (the default):

- **Robot bubble:** a capsule (a thick line) from the arm base (0, 0) to the tool's table
  position `tool_mm[:2]` from `bench.state()`, radius `robot_radius_mm` (70).
- **Hand bubble:** one circle per detected hand, centred on its landmarks in table mm. The radius
  is `hand_radius_mm` (100), or larger if the hand's own landmarks spread wider. It is generous
  because the camera sits ~60 cm up at a side angle: a hand hovering above the table projects
  several cm away from where it really is.
- **Trip** when any hand circle overlaps the capsule for `trip_frames` frames in a row, so a hand
  far from the arm (typing at the side of the bench) never trips, even inside the old fixed zone.

`bench.state()` is read in its own light loop (`state_hz`, 5 Hz), never once per frame. The loop
keeps at most one call in flight and never cancels it. When the last good reading is older than
`state_stale_s` (state() failing, slow, or not there), the gate **falls back** to the fixed
`arm_zone` from `config/zones.json`, so safety never stops working.

Close work (`handover_allowed`: a hand-over, hold-board or set-down, where the person's hand is
meant to be at the gripper). The gate does NOT switch off; it guards differently:

- **Gripper end free:** a hand may be within `close_tool_free_mm` (180) of the tool, along the arm.
- **Arm body guarded:** a hand bubble (at least `close_hand_radius_mm`, 40) touching the capsule
  from the base to `close_tool_free_mm` short of the tool trips, as in normal work.
- **No fast moves near a hand:** a hand within `close_near_tool_mm` (80) of the tool trips when
  the tool moves faster than `close_max_speed_mm_s` (150). Hand-over moves run at ~0.3 rad/s
  (~75 mm/s at the gripper) and pass; a full-speed move (~2 rad/s, ~500 mm/s) is held.
- **Arm position unknown** (stale `state()`): any hand trips, since the gate can't tell where the
  arm is.

Tool speed comes from the `state()` readings: displacement over the last `speed_window_s` (0.25).

Everything else follows AGENTS.md 5.9: `hold_motion("hand")`, SAFETY trip/clear events, a trip
JPEG in `data/safety/`, `world.needs_reconcile = True` on clear, and release only while
`state.motion_allowed`.

Testing without hands: `inject(hand_in_zone)` forces the gate (mock and sim only; it is wired to
`POST /debug/hand`). `latest_jpeg()` is the frame with the capsule, hand circles, inventory and
gate badge drawn on it, which is what the HUD's `/video` shows.

Frames: the `bench` source reads **only** `bench.scene_frame()`, never the raw `camera_jpeg()`,
because `phone_overhead` is rotated 90° clockwise on decode (AGENTS.md 4).

Units: table **mm** in the robot frame. `scene_map` homographies map pixels to **metres**, so we
multiply by 1000 one way and divide the other way.

Webcam demo (no robot, no markers; a fake arm sweeps back and forth):
    uv run python -m app.safety --source local:0
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import cv2
import numpy as np

from app.contracts import EventBus, EventType, SafetyState
from skills import scene_map as sm

# Landmarks used by the fixed-zone fallback: wrist and the five fingertips (AGENTS.md 5.9).
HAND_POINTS = (0, 4, 8, 12, 16, 20)
ARM_BASE_MM = (0.0, 0.0)
_GREEN, _AMBER, _RED, _WHITE, _CYAN = (90, 200, 90), (40, 180, 240), (60, 60, 230), (235, 235, 235), (230, 200, 60)


# ---- geometry (table mm) -----------------------------------------------------------------


def segment_distance(p, a, b) -> float:
    """Distance from point p to the segment a-b (all 2-D)."""
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0.0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def hand_circle(points_mm: np.ndarray, min_radius_mm: float) -> tuple[float, float, float]:
    """(cx, cy, r): a circle around a hand's landmarks, at least `min_radius_mm` wide."""
    pts = np.asarray(points_mm, float).reshape(-1, 2)
    centre = pts.mean(axis=0)
    spread = float(np.linalg.norm(pts - centre, axis=1).max()) if len(pts) else 0.0
    return float(centre[0]), float(centre[1]), max(float(min_radius_mm), spread)


def circle_hits_capsule(circle, tool_xy, robot_radius_mm: float, base_xy=ARM_BASE_MM) -> bool:
    cx, cy, r = circle
    return segment_distance((cx, cy), base_xy, tool_xy) < r + robot_radius_mm


def capsule_outline(base_xy, tool_xy, radius: float, n: int = 16) -> np.ndarray:
    """A closed polygon (mm) for the capsule base-tool with the given radius."""
    a, b = np.asarray(base_xy, float), np.asarray(tool_xy, float)
    heading = math.atan2(*(b - a)[::-1]) if np.any(b != a) else 0.0
    pts = []
    for centre, start in ((b, heading - math.pi / 2), (a, heading + math.pi / 2)):
        for i in range(n + 1):
            ang = start + math.pi * i / n
            pts.append(centre + radius * np.array([math.cos(ang), math.sin(ang)]))
    return np.array(pts)


def circle_outline(cx: float, cy: float, r: float, n: int = 32) -> np.ndarray:
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)


def _px_to_mm(H: np.ndarray, pixels) -> np.ndarray:
    pts = np.asarray(pixels, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2) * 1000.0


def _mm_to_px(H: np.ndarray, points_mm) -> np.ndarray:
    pts = (np.asarray(points_mm, np.float64) / 1000.0).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.linalg.inv(H)).reshape(-1, 2)


# ---- the gate ----------------------------------------------------------------------------


class SafetyGate:
    def __init__(self, bench, bus: EventBus, world, zones: dict, settings: dict) -> None:
        # `world` is any object with the WorldState surface this gate uses (AGENTS.md 5.12):
        # `needs_reconcile: bool` and `annotate(frame_bgr)`. It stays duck-typed so this module
        # does not depend on world_state.py, which is owned by someone else.
        self.bench = bench
        self.bus = bus
        self.world = world
        self.zones = zones
        self.state = SafetyState()

        safety = settings.get("safety", settings)  # accept the whole config or just its safety block
        self.fps = float(safety.get("fps", 12))
        self.trip_frames = int(safety.get("trip_frames", 2))
        self.clear_seconds = float(safety.get("clear_seconds", 1.0))
        self.zone_margin_mm = float(safety.get("zone_margin_mm", 40))
        self.robot_radius_mm = float(safety.get("robot_radius_mm", 70))
        self.hand_radius_mm = float(safety.get("hand_radius_mm", 100))
        self.state_hz = float(safety.get("state_hz", 5))
        self.state_timeout_s = float(safety.get("state_timeout_s", 0.2))
        self.state_stale_s = float(safety.get("state_stale_s", 0.6))
        self.hand_model = safety.get("hand_model", "models/hand_landmarker.task")
        # Close work (handover_allowed): see the module docstring.
        self.close_tool_free_mm = float(safety.get("close_tool_free_mm", 180))
        self.close_hand_radius_mm = float(safety.get("close_hand_radius_mm", 40))
        self.close_near_tool_mm = float(safety.get("close_near_tool_mm", 80))
        self.close_max_speed_mm_s = float(safety.get("close_max_speed_mm_s", 150))
        self.speed_window_s = float(safety.get("speed_window_s", 0.25))
        self.source = str(settings.get("frame_source", safety.get("frame_source", "bench")))
        self.safety_dir = Path(settings.get("safety_dir", "data/safety"))

        # Scene homography, recomputed per frame so a bumped camera corrects itself.
        # `_fixed_H`, when set, overrides it (the markerless webcam demo and unit tests).
        self._scene: sm.SceneMap | None = self._load_scene_map(settings)
        self._fixed_H: np.ndarray | None = None

        # Latest arm reading from the state loop: tool (x, y) in mm and when it arrived.
        self._tool_xy: tuple[float, float] | None = None
        self._tool_ts = 0.0
        self._tool_track: list[tuple[float, float, float]] = []   # (t, x, y) readings, for speed
        self._last_reasons: list[str] = []                        # why each hand tripped (close work)
        self._state_call: asyncio.Task | None = None   # the one bench.state() call in flight
        self._mode_logged: str | None = None
        self._state_failing = False

        self._injected: bool | None = None   # not None => force the gate, skip real detection
        self._stopped = False
        self._last_frame: np.ndarray | None = None
        self._last_hands: list[np.ndarray] = []                      # landmark pixels per hand
        self._last_circles: list[tuple[float, float, float]] = []    # hand bubbles, mm
        self._last_hits: list[bool] = []                             # which hands tripped
        self._last_tripping = False
        self._tracker = None                  # skills.hand_tracker.HandTracker, built lazily
        self.detection_error: str | None = None   # set once if hand detection can't start
        self._capture: cv2.VideoCapture | None = None
        self._trip_run = 0                    # consecutive tripping frames (trip hysteresis)
        self._last_trip_ts = 0.0              # last time a frame tripped (clear hysteresis)

    def _load_scene_map(self, settings: dict) -> "sm.SceneMap | None":
        path = Path(settings.get("scene_map_path", "config/scene_map.json"))
        try:
            return sm.SceneMap.load(path)
        except Exception:
            pass
        # No table-marker map: the calibrated phone camera gives the same pixel -> table
        # mapping (config/scene_camera.json, made by scripts/calibrate_scene.py).
        try:
            return sm.CalibratedScene.from_camera(path.with_name(path.name.replace("scene_map", "scene_camera")))
        except Exception:
            return None  # no map yet (mock / native dev): real geometry is skipped, inject() works

    # ---- public surface (AGENTS.md 5.12) -------------------------------------------------

    def set_handover(self, allowed: bool) -> None:
        """While True (a hand-over / hold-board / set-down), close-work rules apply: hands may be
        at the gripper, but not on the arm body, and the arm may not move fast near them."""
        self.state.handover_allowed = allowed

    def inject(self, hand_in_zone: bool) -> None:
        """Force the gate as if a hand were / were not present (mock & sim; `POST /debug/hand`).

        Applies immediately (no hysteresis) and latches: the loop stops real detection until the
        opposite value is injected. Safe whether or not `run()` is going, as long as an event
        loop is running.
        """
        self._injected = hand_in_zone
        self._last_tripping = hand_in_zone
        try:
            asyncio.get_running_loop().create_task(self._apply(hand_in_zone, reason="injected"))
        except RuntimeError:
            pass  # no running loop (sync context): the run() loop will apply it

    def latest_jpeg(self) -> bytes | None:
        """The most recent frame, annotated (robot capsule or fallback zone, hand circles,
        inventory, gate badge)."""
        if self._last_frame is None:
            return None
        frame = self._annotate(self._last_frame.copy())
        if isinstance(self._scene, sm.CalibratedScene) and frame.shape[0] > frame.shape[1]:
            # The phone streams sideways and its calibration is on that raw frame: turn only
            # the picture shown on the HUD upright.
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None

    @property
    def tool_xy(self) -> tuple[float, float] | None:
        """The arm's tool (x, y) in mm if the last reading is fresh, else None (fallback)."""
        if self._tool_xy is None or time.monotonic() - self._tool_ts > self.state_stale_s:
            return None
        return self._tool_xy

    @property
    def tool_speed_mm_s(self) -> float | None:
        """Tool speed over the last `speed_window_s`, from state() readings; None if unknown."""
        if self.tool_xy is None or len(self._tool_track) < 2:
            return None
        t1, x1, y1 = self._tool_track[-1]
        t0, x0, y0 = self._tool_track[0]
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0) if t1 > t0 else None

    @property
    def mode(self) -> str:
        """'bubbles' while arm state is fresh, 'zones' while falling back to arm_zone."""
        return "bubbles" if self.tool_xy is not None else "zones"

    def stop(self) -> None:
        """Ask the loops to exit after their current step."""
        self._stopped = True

    # ---- the loops -----------------------------------------------------------------------

    async def run(self) -> None:
        """The ~12 fps hand gate (plus the arm-state loop). Never raises."""
        arm_loop = asyncio.create_task(self._arm_state_loop())
        period = 1.0 / self.fps
        loop = asyncio.get_running_loop()
        try:
            while not self._stopped:
                t0 = loop.time()
                try:
                    frame = await self._read_frame()
                    if frame is not None:
                        self._last_frame = frame
                    if self._injected is not None:
                        self._last_tripping = self._injected   # injection is authoritative
                        await self._apply(self._injected, reason="injected")
                    elif frame is not None:
                        await self._step(frame)
                except Exception as exc:  # the safety loop must never die
                    self._log("error", f"safety frame skipped: {exc!r}")
                await asyncio.sleep(max(0.0, period - (loop.time() - t0)))
        finally:
            arm_loop.cancel()   # our own polling loop only; an in-flight state() is left alone
            self._release_capture()

    async def _arm_state_loop(self) -> None:
        period = 1.0 / self.state_hz
        while not self._stopped:
            await self.poll_arm_state()
            await asyncio.sleep(period)

    async def poll_arm_state(self) -> None:
        """One bench.state() read. Never cancels the call and never starts a second one while
        the first is still running; a failure or slow call just leaves the reading to go stale."""
        try:
            if self._state_call is None:
                self._state_call = asyncio.ensure_future(self.bench.state())
            call = self._state_call   # may be a slow call from an earlier poll, now finished
            done, _ = await asyncio.wait({call}, timeout=self.state_timeout_s)
            if call in done:
                self._state_call = None
                tool = call.result()["tool_mm"]
                x, y = float(tool[0]), float(tool[1])
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError(f"bad tool_mm {tool!r}")
                self._tool_xy, self._tool_ts = (x, y), time.monotonic()
                now = self._tool_ts
                if self._tool_track and now - self._tool_track[-1][0] > self.state_stale_s:
                    self._tool_track.clear()   # a gap in readings: a speed across it would read low
                self._tool_track.append((now, x, y))
                # Keep the newest reading plus those inside the window (at least two, for a speed).
                while len(self._tool_track) > 2 and now - self._tool_track[1][0] >= self.speed_window_s:
                    self._tool_track.pop(0)
                self._state_failing = False
        except Exception as exc:
            if not self._state_failing:   # log the first failure, not every 200 ms
                self._log("warn", f"arm state read failed: {exc!r}")
            self._state_failing = True
        self._log_mode_change()

    async def _step(self, frame: np.ndarray) -> None:
        """One real-detection frame: find hands, test the bubbles, apply hysteresis."""
        await self._ensure_tracker()
        hands = await asyncio.to_thread(self._detect_hands, frame)
        tripping = self._hands_trip(frame, hands)
        self._last_hands = hands
        self._last_tripping = tripping

        now = time.time()
        if tripping:
            self._trip_run += 1
            self._last_trip_ts = now
        else:
            self._trip_run = 0

        if not self.state.hand_in_zone and self._trip_run >= self.trip_frames:
            reason = "hand near arm" if self.mode == "bubbles" else "hand in arm zone (no arm state)"
            close = [r for r in self._last_reasons if r]
            if self.state.handover_allowed and close:
                reason = f"close work: {close[0]}"
            await self._apply(True, reason=reason)
        elif self.state.hand_in_zone and not tripping and (now - self._last_trip_ts) >= self.clear_seconds:
            await self._apply(False, reason="hand left")

    async def _apply(self, tripping: bool, *, reason: str) -> None:
        """Enter or leave the tripped state. Idempotent, so inject() and the loop may both call it."""
        if tripping and not self.state.hand_in_zone:
            await self.bench.hold_motion("hand")     # brake first, then record (budget < 300 ms)
            self.state.hand_in_zone = True
            self.state.trips += 1
            self.bus.publish(EventType.SAFETY, "safety",
                             {"state": "trip", "reason": reason, "snapshot_jpeg": self._save_trip_jpeg()})
        elif not tripping and self.state.hand_in_zone:
            self.state.hand_in_zone = False
            if self.state.motion_allowed:            # a user pause or e-stop still holds the arm
                self.bench.release_motion()
            self.world.needs_reconcile = True        # a part may have moved while the hand was in
            self.bus.publish(EventType.SAFETY, "safety",
                             {"state": "clear", "reason": reason, "snapshot_jpeg": None})

    def _save_trip_jpeg(self) -> str | None:
        jpeg = self.latest_jpeg()
        if jpeg is None:
            return None
        self.safety_dir.mkdir(parents=True, exist_ok=True)
        name = f"trip_{self.state.trips:03d}_{int(time.time() * 1000)}.jpg"
        (self.safety_dir / name).write_bytes(jpeg)
        return f"/data/safety/{name}"

    def _log(self, level: str, text: str) -> None:
        self.bus.publish(EventType.LOG, "safety", {"level": level, "text": text})

    def _log_mode_change(self) -> None:
        mode = self.mode
        if mode != self._mode_logged:
            if mode == "zones":
                self._log("warn", "no fresh arm state: safety falling back to fixed arm_zone")
            elif self._mode_logged is not None:
                self._log("info", "arm state back: safety using moving bubbles")
            self._mode_logged = mode

    # ---- detection and the trip test -----------------------------------------------------

    def _detect_hands(self, frame: np.ndarray) -> list[np.ndarray]:
        """All 21 landmark pixels for each detected hand (up to two). [] without a tracker."""
        if self._tracker is None:
            return []
        return [np.asarray(hand.landmarks, float) for hand in self._tracker.detect(frame)]

    async def _ensure_tracker(self) -> None:
        """Build the HandTracker once. If it can't be built (skills/hand_tracker.py not merged,
        mediapipe broken, model file missing), log it ONCE and run without hand detection; the
        overlay says so. The model loads in a thread; the log is published here, on the loop."""
        if self._tracker is not None or self.detection_error is not None:
            return
        try:
            self._tracker = await asyncio.to_thread(self._build_tracker)
        except Exception as exc:
            self.detection_error = f"{type(exc).__name__}: {exc}"
            self._log("error", f"NO HAND DETECTION: {self.detection_error}. "
                               "The gate only reacts to inject() until this is fixed and the app restarts.")

    def _build_tracker(self):
        model = Path(self.hand_model) if self.hand_model else None
        if model is None or not model.is_file():
            raise FileNotFoundError(f"hand model {self.hand_model!r} not found (scripts/get_hand_model.sh)")
        from skills.hand_tracker import HandTracker  # lazy: only W1's branch has it until merged

        return HandTracker(model=model, max_hands=2, video=True)

    def _hands_trip(self, frame: np.ndarray, hands: list[np.ndarray]) -> bool:
        """True if a hand is near the arm: bubble overlap, or arm_zone when state is stale."""
        H = self._homography(frame)
        self._last_circles, self._last_hits = [], []
        if H is None or not hands:
            return False
        hands_mm = [_px_to_mm(H, h) for h in hands]
        self._last_circles = [hand_circle(h, self.hand_radius_mm) for h in hands_mm]
        tool = self.tool_xy
        self._last_reasons = []
        if self.state.handover_allowed:
            # Close work: hands are meant to be at the gripper, so use the close-work rules.
            self._last_circles = [hand_circle(h, self.close_hand_radius_mm) for h in hands_mm]
            hits = []
            for circle in self._last_circles:
                why = self._close_work_hit(circle, tool)
                hits.append(why is not None)
                self._last_reasons.append(why or "")
        elif tool is not None:
            hits = [circle_hits_capsule(c, tool, self.robot_radius_mm) for c in self._last_circles]
        else:
            # Fallback: no fresh arm position, so use the fixed arm_zone (wrist + fingertips).
            hits = [any(self._in_arm_zone(x, y) for (x, y) in h[list(HAND_POINTS)]) for h in hands_mm]
        self._last_hits = hits
        return any(hits)

    def close_body_end(self, tool) -> tuple[float, float] | None:
        """Where the guarded arm body ends in close work: `close_tool_free_mm` short of the tool
        along the base-tool line. None when the tool is closer to the base than that."""
        length = math.hypot(tool[0] - ARM_BASE_MM[0], tool[1] - ARM_BASE_MM[1])
        if length <= self.close_tool_free_mm:
            return None
        k = (length - self.close_tool_free_mm) / length
        return ARM_BASE_MM[0] + k * (tool[0] - ARM_BASE_MM[0]), ARM_BASE_MM[1] + k * (tool[1] - ARM_BASE_MM[1])

    def _close_work_hit(self, circle, tool) -> str | None:
        """Why this hand trips the gate in close work, or None if it may stay."""
        cx, cy, r = circle
        if tool is None:
            return "hand near the arm, arm position unknown"
        body_end = self.close_body_end(tool)
        if body_end is not None and circle_hits_capsule(circle, body_end, self.robot_radius_mm):
            return "hand on the arm body"
        if body_end is None and math.hypot(cx - ARM_BASE_MM[0], cy - ARM_BASE_MM[1]) < r + self.robot_radius_mm:
            return "hand at the arm base"
        speed = self.tool_speed_mm_s
        near = math.hypot(cx - tool[0], cy - tool[1]) - r < self.close_near_tool_mm
        if near and speed is not None and speed > self.close_max_speed_mm_s:
            return f"arm moving fast ({speed:.0f} mm/s) near a hand"
        return None

    def _homography(self, frame: np.ndarray) -> np.ndarray | None:
        if self._fixed_H is not None:
            return self._fixed_H
        if self._scene is None:
            return None
        try:
            return self._scene.homography(frame)
        except Exception:
            return None  # markers not visible this frame

    def _in_arm_zone(self, x_mm: float, y_mm: float) -> bool:
        poly = self.zones.get("arm_zone")
        if not poly:
            return False
        contour = np.array(poly, dtype=np.float32)
        # Signed distance >= -margin: inside, or within the margin outside (hands float above).
        return cv2.pointPolygonTest(contour, (float(x_mm), float(y_mm)), True) >= -self.zone_margin_mm

    # ---- frame sources (bench | local:<index> | file:<path>) -----------------------------

    async def _read_frame(self) -> np.ndarray | None:
        if self.source == "bench":
            return await self.bench.scene_frame()   # never raw camera_jpeg(): phone is rotated
        if self.source.startswith(("local:", "file:")):
            return await asyncio.to_thread(self._read_capture)
        return None

    def _read_capture(self) -> np.ndarray | None:
        if self._capture is None:
            kind, _, rest = self.source.partition(":")
            self._capture = cv2.VideoCapture(int(rest) if kind == "local" else rest)
        ok, frame = self._capture.read()
        if not ok and self.source.startswith("file:"):   # loop a video file
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
        if ok and self.source.startswith("local:"):
            frame = cv2.flip(frame, 1)   # mirror the webcam so moving a hand feels natural
        return frame if ok else None

    def _release_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    # ---- overlay -------------------------------------------------------------------------

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        """Draw inventory boxes, the robot bubble (or fallback zone), hand bubbles and the badge."""
        self.world.annotate(frame)
        H = self._homography(frame)
        hot = _RED if self._last_tripping else None
        if H is not None:
            tool = self.tool_xy
            if tool is not None and self.state.handover_allowed:
                # Close work: the guarded body capsule, and the free zone round the gripper.
                body_end = self.close_body_end(tool)
                if body_end is not None:
                    self._poly(frame, H, capsule_outline(ARM_BASE_MM, body_end, self.robot_radius_mm), hot or _AMBER, 2)
                self._poly(frame, H, circle_outline(tool[0], tool[1], self.close_near_tool_mm), _CYAN, 1)
                cv2.circle(frame, tuple(_mm_to_px(H, [tool]).astype(int)[0]), 4, _CYAN, -1)
            elif tool is not None:
                outline = capsule_outline(ARM_BASE_MM, tool, self.robot_radius_mm)
                self._poly(frame, H, outline, hot or _AMBER, 2)
                base_px, tool_px = _mm_to_px(H, [ARM_BASE_MM, tool]).astype(int)
                cv2.line(frame, tuple(base_px), tuple(tool_px), hot or _AMBER, 1)
                cv2.circle(frame, tuple(tool_px), 4, hot or _AMBER, -1)
            elif self.zones.get("arm_zone"):
                self._poly(frame, H, np.array(self.zones["arm_zone"], float), hot or _AMBER, 2)
            for i, (cx, cy, r) in enumerate(self._last_circles):
                self._poly(frame, H, circle_outline(cx, cy, r), self._hand_colour(i), 2)
        for i, hand in enumerate(self._last_hands):
            for idx in HAND_POINTS:
                u, v = hand[idx]
                cv2.circle(frame, (int(u), int(v)), 4, self._hand_colour(i), -1)
        self._draw_badge(frame)
        return frame

    def _hand_colour(self, i: int):
        if self.state.handover_allowed and not (i < len(self._last_hits) and self._last_hits[i]):
            return _CYAN
        return _RED if i < len(self._last_hits) and self._last_hits[i] else _GREEN

    @staticmethod
    def _poly(frame, H, points_mm, colour, thickness) -> None:
        pts = _mm_to_px(H, points_mm)
        if not np.all(np.isfinite(pts)):
            return
        cv2.polylines(frame, [pts.astype(np.int32)], True, colour, thickness)

    def _draw_badge(self, frame: np.ndarray) -> None:
        if self.state.estop:
            text, colour = "E-STOP", _RED
        elif self.state.hand_in_zone:
            text, colour = "HAND DETECTED - RUA HELD", _AMBER
        elif self.state.user_paused:
            text, colour = "PAUSED", _AMBER
        elif self.state.handover_allowed:
            text, colour = "CLOSE WORK - ARM BODY GUARDED", _CYAN
        else:
            text, colour = "CLEAR", _GREEN
        cv2.rectangle(frame, (6, 6), (6 + 13 * len(text), 34), (30, 30, 30), -1)
        cv2.putText(frame, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        sub = "moving bubbles" if self.mode == "bubbles" else "FALLBACK: fixed arm zone"
        cv2.putText(frame, sub, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    _WHITE if self.mode == "bubbles" else _AMBER, 1)
        if self.detection_error is not None:
            cv2.putText(frame, "NO HAND DETECTION", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _RED, 2)


# ---- webcam demo ( uv run python -m app.safety --source local:0 ) -------------------------

DEMO_X_RANGE_MM = (-60.0, 460.0)   # bottom of the image = just behind the arm base, top = far


def _demo_homography(frame_shape: tuple) -> np.ndarray:
    """A stand-in pixel->metres homography so the demo works WITHOUT markers.

    The webcam frame becomes a top-down view of the bench: the arm base (0, 0) sits near the
    bottom centre, +x (forward) runs up the image and +y (left) runs to the left, at the same
    mm-per-pixel both ways. Real runs use the scene map (ArUco markers) instead.
    """
    h, w = frame_shape[:2]
    x0, x1 = DEMO_X_RANGE_MM
    half_y = (x1 - x0) * w / h / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x1, half_y], [x1, -half_y], [x0, -half_y], [x0, half_y]]) / 1000.0
    return cv2.getPerspectiveTransform(src, dst)


class _DemoBench:
    """A fake arm for the webcam demo: the gripper sweeps slowly left and right in front of the
    base, and the motion gate is just a flag. Sweeping pauses while motion is held."""

    REACH_MM, SWEEP_DEG, PERIOD_S = 300.0, 55.0, 8.0

    def __init__(self) -> None:
        self.held = False
        self.fail_state = False   # toggle with 'f' in the demo to see the zones fallback
        self._phase = 0.0
        self._last = time.monotonic()

    def _advance(self) -> None:
        now = time.monotonic()
        if not self.held:
            self._phase += (now - self._last) / self.PERIOD_S
        self._last = now

    async def state(self) -> dict:
        if self.fail_state:
            raise ConnectionError("demo: state() switched off")
        self._advance()
        ang = math.radians(self.SWEEP_DEG) * math.sin(2 * math.pi * self._phase)
        x, y = self.REACH_MM * math.cos(ang), self.REACH_MM * math.sin(ang)
        return {"tool_mm": [round(x), round(y), 80], "gripper_opening": 0.6, "holding": None, "bins": []}

    async def scene_frame(self) -> np.ndarray:
        return np.zeros((480, 640, 3), np.uint8)

    async def hold_motion(self, reason: str):
        self._advance()
        self.held = True

    def release_motion(self) -> None:
        self._advance()
        self.held = False

    @property
    def motion_held(self) -> bool:
        return self.held


async def _demo(source: str) -> None:
    import json

    here = Path(__file__).resolve().parents[1]
    zones = json.loads((here / "config" / "zones.json").read_text())

    class _DemoWorld:
        needs_reconcile = False

        def annotate(self, frame: np.ndarray) -> None:
            pass

    bench, bus = _DemoBench(), EventBus()
    gate = SafetyGate(bench, bus, _DemoWorld(), zones,
                      {"frame_source": source, "scene_map_path": "",
                       "safety": {"fps": 12, "hand_model": str(here / "models" / "hand_landmarker.task")}})

    async def narrate() -> None:
        async for ev in bus.subscribe():
            if ev.type == EventType.SAFETY:
                print(f"  >> {ev.payload['state'].upper():5}  ({ev.payload['reason']})", flush=True)
            elif ev.type == EventType.LOG and "arm state read failed" not in ev.payload["text"]:
                print(f"  .. {ev.payload['text']}", flush=True)

    runner = asyncio.create_task(gate.run())
    teller = asyncio.create_task(narrate())
    print("BenchMate safety demo: the amber capsule is a fake arm sweeping left and right.")
    print("Move a hand close to it to trip (it freezes); move away to clear.")
    print("Keys: f = toggle state() failure (fixed-zone fallback), h = toggle handover, ESC = quit.\n")
    try:
        while True:
            await asyncio.sleep(1 / 30)
            if gate._fixed_H is None and gate._last_frame is not None:
                gate._fixed_H = _demo_homography(gate._last_frame.shape)  # markerless demo mapping
            jpeg = gate.latest_jpeg()
            if jpeg is not None:
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                cv2.imshow("BenchMate safety (ESC to quit)", img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord("f"):
                bench.fail_state = not bench.fail_state
                print(f"  .. state() {'FAILING' if bench.fail_state else 'working'}", flush=True)
            if key == ord("h"):
                gate.set_handover(not gate.state.handover_allowed)
                print(f"  .. handover_allowed = {gate.state.handover_allowed}", flush=True)
    finally:
        gate.stop()
        teller.cancel()
        await runner
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="BenchMate safety-gate webcam demo")
    parser.add_argument("--source", default="local:0",
                        help="frame source: local:<index> (webcam) or file:<path.mp4>")
    asyncio.run(_demo(parser.parse_args().source))
