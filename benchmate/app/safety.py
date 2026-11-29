"""The safety gate: a hand in the arm's work area holds motion, fast, without the model.

This is the reflex of the system. It runs its own ~12 fps loop, independent of Gemini: a hand
in the arm zone must stop the arm within 300 ms (AGENTS.md 5.9). It never drives servos itself;
it asks the robot to hold via `bench.hold_motion()` / `release_motion()`, which W1's motion gate
turns into an immediate brake.

Pipeline per frame:
    scene frame -> hand landmarks (pixels, via skills.hand_tracker.HandTracker)
    -> table mm through the scene homography -> point-in-zone test (with a margin, since hands
    float above the table) -> trip / clear with hysteresis -> hold / release.

Two things make this testable without hands or a robot (AGENTS.md 5.9, "first hour" provides):

- `inject(hand_in_zone)` forces the gate as if a hand were / were not present (mock & sim only;
  wired to `POST /debug/hand`). While an injection is in force the loop skips real detection,
  so the camera and HandTracker are never touched.
- `latest_jpeg()` returns the most recent frame annotated with the zones, any hand points, the
  inventory boxes and a gate badge -- what the HUD's `/video` shows.

Frames: the `bench` source reads **only** `bench.scene_frame()`, never the station's raw
`camera_jpeg()`. `phone_overhead` is rotated 90° clockwise on decode (AGENTS.md 4, arm.py), and
every zone / box / homography is in that upright frame; a raw JPEG would be mis-rotated.

Units: `config/zones.json` polygons are in table **mm** (robot frame). `scene_map` stores marker
positions in **metres**, so its homography maps pixels to metres; we multiply by 1000 to compare
against the zones, and divide by 1000 when projecting a zone back to pixels. Zones are expanded by
`zone_margin_mm` because a hand sits above the table plane, where the on-table homography shifts it.

Run the webcam demo (no robot, no markers needed):  uv run python -m app.safety --source local:0
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import numpy as np

from app.contracts import EventBus, EventType, SafetyState
from skills import scene_map as sm

# Hand landmarks we check: wrist + the five fingertips (AGENTS.md 5.9).
HAND_POINTS = (0, 4, 8, 12, 16, 20)
_GREEN, _AMBER, _RED, _WHITE = (90, 200, 90), (40, 180, 240), (60, 60, 230), (235, 235, 235)
_ZONE_BGR = {"arm_zone": _RED, "handoff_zone": _AMBER, "build_zone": _GREEN, "input_mat": _WHITE}


class SafetyGate:
    def __init__(self, bench, bus: EventBus, world, zones: dict, settings: dict) -> None:
        # `world` is any object with the WorldState surface this gate uses (AGENTS.md 5.12):
        # `needs_reconcile: bool` and `annotate(frame_bgr)`. Kept duck-typed so this module
        # does not depend on stream B's implementation (owned by another work stream).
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
        self.hand_model = safety.get("hand_model", "models/hand_landmarker.task")
        self.source = str(settings.get("frame_source", safety.get("frame_source", "bench")))
        self.safety_dir = Path(settings.get("safety_dir", "data/safety"))

        # Scene homography. The loop recomputes it per frame so a bumped camera self-corrects.
        # `_fixed_H`, when set, overrides it (markerless webcam demo and unit tests).
        self._scene: sm.SceneMap | None = self._load_scene_map(settings)
        self._fixed_H: np.ndarray | None = None

        self._injected: bool | None = None   # not None => force the gate, skip real detection
        self._stopped = False
        self._last_frame: np.ndarray | None = None
        self._last_points: list[tuple[float, float]] = []   # last hand pixels, for the overlay
        self._last_tripping = False
        self._tracker = None                  # skills.hand_tracker.HandTracker, built lazily
        self._capture: cv2.VideoCapture | None = None
        self._trip_run = 0                    # consecutive tripping frames (trip hysteresis)
        self._last_trip_ts = 0.0              # last time a landmark tripped (clear hysteresis)

    def _load_scene_map(self, settings: dict) -> "sm.SceneMap | None":
        path = settings.get("scene_map_path", "config/scene_map.json")
        try:
            return sm.SceneMap.load(Path(path))
        except Exception:
            return None  # no map yet (mock / native dev): real geometry is skipped, inject() works

    # ---- public surface (AGENTS.md 5.12) -------------------------------------------------

    def set_handover(self, allowed: bool) -> None:
        """Let hands into the handoff zone while a deliver / hold-board runs."""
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
        """The most recent frame, annotated (zones, hand points, inventory, gate badge)."""
        if self._last_frame is None:
            return None
        frame = self._annotate(self._last_frame.copy())
        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None

    # ---- the loop ------------------------------------------------------------------------

    async def run(self) -> None:
        """The ~12 fps hand gate. Never raises: any per-frame error is logged and skipped."""
        period = 1.0 / self.fps
        loop = asyncio.get_running_loop()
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
                self.bus.publish(EventType.LOG, "safety",
                                 {"level": "error", "text": f"safety frame skipped: {exc!r}"})
            await asyncio.sleep(max(0.0, period - (loop.time() - t0)))
        self._release_capture()

    async def _step(self, frame: np.ndarray) -> None:
        """One real-detection frame: find hands, test the zones, apply hysteresis."""
        points = await asyncio.to_thread(self._detect_hands, frame)
        tripping = self._points_trip(frame, points)
        self._last_points = points
        self._last_tripping = tripping

        now = time.time()
        if tripping:
            self._trip_run += 1
            self._last_trip_ts = now
        else:
            self._trip_run = 0

        if not self.state.hand_in_zone and self._trip_run >= self.trip_frames:
            await self._apply(True, reason="hand in zone")
        elif self.state.hand_in_zone and not tripping and (now - self._last_trip_ts) >= self.clear_seconds:
            await self._apply(False, reason="hand left zone")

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

    def stop(self) -> None:
        """Ask the loop to exit after its current frame."""
        self._stopped = True

    # ---- detection (via skills.hand_tracker, AGENTS.md W2) -------------------------------

    def _detect_hands(self, frame: np.ndarray) -> list[tuple[float, float]]:
        """Checked landmark pixels (0,4,8,12,16,20) across both hands. [] if no model yet."""
        tracker = self._ensure_tracker()
        if tracker is None:
            return []
        points: list[tuple[float, float]] = []
        for hand in tracker.detect(frame):
            for idx in HAND_POINTS:
                u, v = hand.landmarks[idx]
                points.append((float(u), float(v)))
        return points

    def _ensure_tracker(self):
        if self._tracker is None and self.hand_model and Path(self.hand_model).is_file():
            from skills.hand_tracker import HandTracker  # lazy: tests using inject() need no model

            self._tracker = HandTracker(model=Path(self.hand_model), max_hands=2, video=True)
        return self._tracker

    def _points_trip(self, frame: np.ndarray, points: list[tuple[float, float]]) -> bool:
        """True if any checked landmark falls in a trip zone (margin-expanded)."""
        H = self._homography(frame)
        if H is None or not points:
            return False
        for px in points:
            x_mm, y_mm = sm.to_table(H, px) * 1000.0   # scene_map is in metres -> mm
            if self._in_trip_zone(x_mm, y_mm):
                return True
        return False

    def _homography(self, frame: np.ndarray) -> np.ndarray | None:
        if self._fixed_H is not None:
            return self._fixed_H
        if self._scene is None:
            return None
        try:
            return self._scene.homography(frame)
        except Exception:
            return None  # markers not visible this frame

    def _in_trip_zone(self, x_mm: float, y_mm: float) -> bool:
        if self._in_zone("arm_zone", x_mm, y_mm):
            return True
        return not self.state.handover_allowed and self._in_zone("handoff_zone", x_mm, y_mm)

    def _in_zone(self, name: str, x_mm: float, y_mm: float) -> bool:
        poly = self.zones.get(name)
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
        return frame if ok else None

    def _release_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    # ---- overlay -------------------------------------------------------------------------

    def _annotate(self, frame: np.ndarray) -> np.ndarray:
        """Draw inventory boxes, zones, hand points and the gate badge onto `frame`, in place."""
        self.world.annotate(frame)
        self._draw_zones(frame)
        colour = _RED if self._last_tripping else _GREEN
        for (u, v) in self._last_points:
            cv2.circle(frame, (int(u), int(v)), 5, colour, -1)
        self._draw_badge(frame)
        return frame

    def _draw_zones(self, frame: np.ndarray) -> None:
        """Project each table-mm zone polygon to pixels (needs a homography) and draw it."""
        H = self._homography(frame)
        if H is None:
            return
        for name, poly in self.zones.items():
            pts = [sm.to_pixel(H, (x_mm / 1000.0, y_mm / 1000.0)) for (x_mm, y_mm) in poly]
            pts = np.array([[int(u), int(v)] for (u, v) in pts], np.int32)
            cv2.polylines(frame, [pts], True, _ZONE_BGR.get(name, _WHITE), 2)

    def _draw_badge(self, frame: np.ndarray) -> None:
        if self.state.estop:
            text, colour = "E-STOP", _RED
        elif self.state.hand_in_zone:
            text, colour = "HAND DETECTED - RUA HELD", _AMBER
        elif self.state.user_paused:
            text, colour = "PAUSED", _AMBER
        else:
            text, colour = "CLEAR", _GREEN
        cv2.rectangle(frame, (6, 6), (6 + 13 * len(text), 34), (30, 30, 30), -1)
        cv2.putText(frame, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)


# ---- webcam demo ( uv run python -m app.safety --source local:0 ) -------------------------

def _demo_homography(frame_shape: tuple, zones: dict) -> np.ndarray:
    """A stand-in pixel->metres homography so the demo shows zones and trips WITHOUT markers.

    It maps the whole webcam frame onto the table-mm bounding box of all zones, so the zones fill
    the view and a hand waved in front of the camera moves through them. Real runs use the scene
    map (ArUco markers) instead; this only exists for `__main__`.
    """
    h, w = frame_shape[:2]
    xs = [p[0] for poly in zones.values() for p in poly]
    ys = [p[1] for poly in zones.values() for p in poly]
    pad = 60.0
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x0, y1], [x1, y1], [x1, y0], [x0, y0]]) / 1000.0  # metres (safety convention)
    return cv2.getPerspectiveTransform(src, dst)


async def _demo(source: str) -> None:
    import json

    here = Path(__file__).resolve().parents[1]
    zones = json.loads((here / "config" / "zones.json").read_text())

    class _DemoBench:  # minimal stand-in for W1's motion gate, so holds are visible
        def __init__(self) -> None:
            self.held = False

        async def scene_frame(self) -> np.ndarray:
            return np.zeros((480, 640, 3), np.uint8)

        async def hold_motion(self, reason: str):
            self.held = True

        def release_motion(self) -> None:
            self.held = False

        @property
        def motion_held(self) -> bool:
            return self.held

    class _DemoWorld:
        needs_reconcile = False

        def annotate(self, frame: np.ndarray) -> None:
            pass

    bus = EventBus()
    gate = SafetyGate(_DemoBench(), bus, _DemoWorld(), zones,
                      {"frame_source": source, "safety": {"fps": 12, "hand_model": str(here / "models" / "hand_landmarker.task")}})

    async def narrate() -> None:
        async for ev in bus.subscribe():
            if ev.type == EventType.SAFETY:
                print(f"  >> {ev.payload['state'].upper():5}  ({ev.payload['reason']})", flush=True)

    runner = asyncio.create_task(gate.run())
    teller = asyncio.create_task(narrate())
    print("BenchMate safety demo. Wave a hand into the red ARM zone to trip; remove it to clear.")
    print("Press ESC in the window (or Ctrl-C) to quit.\n")
    try:
        while True:
            await asyncio.sleep(1 / 30)
            if gate._fixed_H is None and gate._last_frame is not None:
                gate._fixed_H = _demo_homography(gate._last_frame.shape, zones)  # markerless demo mapping
            jpeg = gate.latest_jpeg()
            if jpeg is not None:
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                cv2.imshow("BenchMate safety (ESC to quit)", img)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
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
