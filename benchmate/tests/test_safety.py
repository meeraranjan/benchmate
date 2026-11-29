"""Fast tests for the safety gate (W2): no robot, no camera, no MediaPipe.

`inject()` drives the trip/clear path directly. The geometry tests feed table-mm hand positions
through a fixed pixel<->mm homography (the webcam demo's), so they exercise the real
pixel -> mm -> bubble path. We build against interfaces W2 uses but does not own:

- the robot's motion gate (AGENTS.md 5.3) and a **moving** `state()["tool_mm"]`: `MovingMockBench`
  layers those onto `MockBenchMate`, keeping its synthetic scene frame. Its state() can also be
  made to fail or hang, to check the fixed-zone fallback.
- WorldState (AGENTS.md 5.12): only `needs_reconcile` and `annotate()` are used, faked here.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.contracts import EventBus, EventType
from app.safety import SafetyGate, _demo_homography, _mm_to_px
from stubs.mock_robot import MockBenchMate

ZONES = json.loads((Path(__file__).resolve().parents[1] / "config" / "zones.json").read_text())
FRAME = np.zeros((480, 640, 3), np.uint8)


class MovingMockBench(MockBenchMate):
    """MockBenchMate plus W1's motion gate, with a tool position the test can move."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._gate = asyncio.Event()
        self._gate.set()
        self.hold_reasons: list[str] = []
        self.release_count = 0
        self.tool_mm = [300, 0, 80]
        self.state_error: Exception | None = None   # raise this from state()
        self.state_delay = 0.0                       # or answer this slowly
        self.state_calls = 0

    async def state(self) -> dict:
        self.state_calls += 1
        if self.state_delay:
            await asyncio.sleep(self.state_delay)
        if self.state_error is not None:
            raise self.state_error
        return {**await super().state(), "tool_mm": list(self.tool_mm)}

    async def hold_motion(self, reason: str):
        self._gate.clear()
        self.hold_reasons.append(reason)
        return await self.stop()

    def release_motion(self) -> None:
        self.release_count += 1
        self._gate.set()

    @property
    def motion_held(self) -> bool:
        return not self._gate.is_set()


class FakeWorld:
    def __init__(self) -> None:
        self.needs_reconcile = False
        self.annotate_calls = 0

    def annotate(self, frame) -> None:
        self.annotate_calls += 1


def make_gate(tmp_path=None, **safety):
    bench, bus, world = MovingMockBench(), EventBus(), FakeWorld()
    base = {"scene_map_path": "",
            "safety": {"fps": 50, "trip_frames": 1, "clear_seconds": 0.0, "state_hz": 50,
                       "state_timeout_s": 0.05, "state_stale_s": 0.3, **safety}}
    if tmp_path is not None:
        base["safety_dir"] = str(tmp_path / "safety")
    gate = SafetyGate(bench, bus, world, ZONES, base)
    gate._fixed_H = _demo_homography(FRAME.shape)   # markerless pixel<->mm mapping
    return gate, bench, bus, world


def hand_at(gate, x_mm, y_mm, spread_mm=30):
    """A fake hand: 21 landmark pixels in a small cluster around (x_mm, y_mm) on the table."""
    offsets = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] * 3)[:21] * spread_mm
    return _mm_to_px(gate._fixed_H, np.array([x_mm, y_mm]) + offsets)


def safety_events(bus: EventBus):
    return list(bus.recent(types={EventType.SAFETY}))


# ---- inject(): the fast testing path -----------------------------------------------------


async def test_inject_trip_holds_motion():
    gate, bench, bus, _ = make_gate()
    gate.inject(True)
    await asyncio.sleep(0.02)

    assert gate.state.hand_in_zone is True
    assert gate.state.trips == 1
    assert bench.hold_reasons == ["hand"]
    assert bench.motion_held is True
    trips = [e for e in safety_events(bus) if e.payload["state"] == "trip"]
    assert len(trips) == 1 and trips[0].payload["reason"] == "injected"


async def test_inject_clear_releases_and_requests_reconcile():
    gate, bench, bus, world = make_gate()
    gate.inject(True)
    await asyncio.sleep(0.02)
    gate.inject(False)
    await asyncio.sleep(0.02)

    assert gate.state.hand_in_zone is False
    assert bench.motion_held is False
    assert bench.release_count == 1
    assert world.needs_reconcile is True
    assert any(e.payload["state"] == "clear" for e in safety_events(bus))


async def test_inject_is_idempotent():
    """A second identical inject must not double-count trips or re-hold."""
    gate, bench, _, _ = make_gate()
    gate.inject(True)
    await asyncio.sleep(0.02)
    gate.inject(True)
    await asyncio.sleep(0.02)
    assert gate.state.trips == 1
    assert bench.hold_reasons == ["hand"]


async def test_clear_blocked_while_user_paused():
    """If the user paused, a hand leaving must NOT release the arm (motion still disallowed)."""
    gate, bench, _, _ = make_gate()
    gate.inject(True)
    await asyncio.sleep(0.02)
    gate.state.user_paused = True      # as the orchestrator would, on a STOP

    gate.inject(False)
    await asyncio.sleep(0.02)
    assert gate.state.hand_in_zone is False   # the hand did leave
    assert bench.release_count == 0           # but the arm stays held
    assert bench.motion_held is True


async def test_set_handover():
    gate, _, _, _ = make_gate()
    assert gate.state.handover_allowed is False
    gate.set_handover(True)
    assert gate.state.handover_allowed is True


# ---- latest_jpeg() -----------------------------------------------------------------------


def test_latest_jpeg_is_none_before_any_frame():
    gate, _, _, _ = make_gate()
    assert gate.latest_jpeg() is None


async def test_latest_jpeg_returns_annotated_jpeg(tmp_path):
    gate, _, _, world = make_gate(tmp_path)
    runner = asyncio.create_task(gate.run())   # bench source -> MockBenchMate.scene_frame()
    try:
        await asyncio.sleep(0.05)
        gate._last_hands = [hand_at(gate, 300, 0)]
        gate._hands_trip(FRAME, gate._last_hands)   # fills the hand circles to draw
        jpeg = gate.latest_jpeg()
    finally:
        gate.stop()
        await runner
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"   # JPEG magic
    assert world.annotate_calls > 0                        # the inventory overlay was invoked


# ---- the run() loop with injection (no hand model needed) --------------------------------


async def test_run_loop_applies_injection(tmp_path):
    gate, bench, bus, world = make_gate(tmp_path)
    runner = asyncio.create_task(gate.run())
    try:
        gate.inject(True)
        await asyncio.sleep(0.05)
        assert gate.state.hand_in_zone is True and bench.motion_held is True

        gate.inject(False)
        await asyncio.sleep(0.05)
        assert gate.state.hand_in_zone is False and bench.motion_held is False
    finally:
        gate.stop()
        await runner
    assert world.needs_reconcile is True
    saved = list((tmp_path / "safety").glob("trip_*.jpg"))   # a trip snapshot was saved
    assert len(saved) == 1


# ---- moving bubbles ----------------------------------------------------------------------


async def test_hand_near_arm_trips():
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [250, 150, 80]
    await gate.poll_arm_state()
    assert gate.mode == "bubbles" and gate.tool_xy == (250.0, 150.0)
    assert gate._hands_trip(FRAME, [hand_at(gate, 260, 230)]) is True    # just past the gripper
    assert gate._hands_trip(FRAME, [hand_at(gate, 120, 140)]) is True    # beside the forearm


async def test_hand_far_from_arm_does_not_trip():
    """Someone typing at the side must not trip, even inside the old fixed arm_zone."""
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [300, 200, 80]                 # arm reaching to the left
    await gate.poll_arm_state()
    assert gate._hands_trip(FRAME, [hand_at(gate, 200, -350)]) is False   # typing off to the right
    assert gate._hands_trip(FRAME, [hand_at(gate, 300, -120)]) is False   # in arm_zone, but far
    assert gate._in_arm_zone(300, -120)                                  # (old gate tripped here)


async def test_bubble_follows_the_moving_arm():
    gate, bench, _, _ = make_gate()
    hand = [hand_at(gate, 300, -200)]
    bench.tool_mm = [300, 200, 80]
    await gate.poll_arm_state()
    assert gate._hands_trip(FRAME, hand) is False   # arm on the far side
    bench.tool_mm = [300, -180, 80]                 # arm swings over to the hand
    await gate.poll_arm_state()
    assert gate._hands_trip(FRAME, hand) is True


async def test_two_hands_any_one_trips():
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [300, 0, 80]
    await gate.poll_arm_state()
    far, near = hand_at(gate, 150, -400), hand_at(gate, 320, 20)
    assert gate._hands_trip(FRAME, [far]) is False
    assert gate._hands_trip(FRAME, [far, near]) is True


def moving(gate, speed_mm_s, tool=(250.0, 0.0)):
    """Pretend the last state() readings show the tool moving at this speed, ending at `tool`."""
    import time as _time
    now = _time.monotonic()
    gate._tool_xy, gate._tool_ts = tool, now
    gate._tool_track = [(now - 0.2, tool[0] - speed_mm_s * 0.2, tool[1]), (now, *tool)]


async def test_handover_lets_a_hand_be_at_the_gripper():
    """Close work: a hand right at the gripper is allowed while the arm holds still or moves
    slowly (a hand-over runs at ~75 mm/s)."""
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [250, 0, 80]
    await gate.poll_arm_state()
    hand = [hand_at(gate, 260, 0)]                  # right on the gripper
    assert gate._hands_trip(FRAME, hand) is True     # normal work: trips
    gate.set_handover(True)
    moving(gate, 0)
    assert gate._hands_trip(FRAME, hand) is False   # holding still: the hand may be there
    moving(gate, 75)
    assert gate._hands_trip(FRAME, hand) is False   # slow hand-over approach


async def test_handover_still_guards_the_arm_body():
    gate, bench, _, _ = make_gate()
    gate.set_handover(True)
    moving(gate, 0, tool=(300.0, 0.0))
    assert gate._hands_trip(FRAME, [hand_at(gate, 70, 40)]) is True      # on the upper arm, by the base
    assert gate._last_reasons == ["hand on the arm body"]
    assert gate._hands_trip(FRAME, [hand_at(gate, 300, -350)]) is False  # working off to the side


async def test_handover_holds_a_fast_move_near_a_hand():
    gate, bench, _, _ = make_gate()
    gate.set_handover(True)
    hand = [hand_at(gate, 280, 0)]
    moving(gate, 500, tool=(250.0, 0.0))                                # a full-speed move
    assert gate._hands_trip(FRAME, hand) is True
    assert gate._last_reasons[0].startswith("arm moving fast")
    assert gate._hands_trip(FRAME, [hand_at(gate, 200, -350)]) is False  # fast, but the hand is far


async def test_handover_with_unknown_arm_position_trips_on_any_hand():
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [250, 0, 80]
    await gate.poll_arm_state()
    gate.set_handover(True)
    bench.state_error = ConnectionError("down")
    gate._tool_ts -= 10
    assert gate.mode == "zones"
    assert gate._hands_trip(FRAME, [hand_at(gate, 260, 0)]) is True


async def test_tool_speed_from_state_readings():
    gate, bench, _, _ = make_gate()
    for x in (200, 210, 220):
        bench.tool_mm = [x, 0, 80]
        await gate.poll_arm_state()
        await asyncio.sleep(0.05)
    assert 50 < gate.tool_speed_mm_s < 400   # ~20 mm over ~0.1 s


async def test_close_work_trip_holds_motion_with_its_reason(tmp_path):
    gate, bench, bus, _ = make_gate(tmp_path)
    gate.set_handover(True)
    moving(gate, 0, tool=(300.0, 0.0))
    gate._ensure_tracker = _noop
    gate._detect_hands = lambda frame: [hand_at(gate, 70, 40)]
    await gate._step(FRAME)
    assert bench.motion_held and bench.hold_reasons == ["hand"]
    assert safety_events(bus)[-1].payload["reason"] == "close work: hand on the arm body"


async def _noop():
    return None


# ---- state() failure -> fixed-zone fallback ----------------------------------------------


async def test_state_failure_falls_back_to_arm_zone():
    gate, bench, bus, _ = make_gate()
    bench.state_error = ConnectionError("station down")
    await gate.poll_arm_state()
    assert gate.mode == "zones" and gate.tool_xy is None
    assert gate._hands_trip(FRAME, [hand_at(gate, 300, -120)]) is True    # inside arm_zone
    assert gate._hands_trip(FRAME, [hand_at(gate, 200, -400)]) is False   # build zone
    logs = [e.payload["text"] for e in bus.recent(types={EventType.LOG})]
    assert any("falling back" in t for t in logs)


async def test_stale_state_falls_back_then_recovers():
    gate, bench, _, _ = make_gate()
    bench.tool_mm = [300, 200, 80]
    await gate.poll_arm_state()
    hand = [hand_at(gate, 300, -120)]               # in arm_zone, far from the arm
    assert gate._hands_trip(FRAME, hand) is False

    bench.state_error = RuntimeError("boom")
    await gate.poll_arm_state()
    assert gate.mode == "bubbles"                   # one failure: last reading still fresh
    gate._tool_ts -= 10                             # ...until it goes stale
    assert gate.mode == "zones" and gate._hands_trip(FRAME, hand) is True

    bench.state_error = None
    await gate.poll_arm_state()
    assert gate.mode == "bubbles" and gate._hands_trip(FRAME, hand) is False


async def test_slow_state_is_not_stacked_or_cancelled():
    """A hanging state() times out the poll, but is never cancelled or called twice at once."""
    gate, bench, _, _ = make_gate()
    bench.state_delay = 0.2
    await gate.poll_arm_state()
    await gate.poll_arm_state()
    assert gate.tool_xy is None and gate.mode == "zones"
    assert bench.state_calls == 1                   # still the first call in flight
    await asyncio.sleep(0.25)
    await gate.poll_arm_state()                     # the slow call has now answered
    assert gate.tool_xy == (300.0, 0.0)


# ---- end to end through run(), with a fake hand tracker ----------------------------------


class FakeTracker:
    def __init__(self) -> None:
        self.hands: list[np.ndarray] = []

    def detect(self, frame):
        return [SimpleNamespace(landmarks=h) for h in self.hands]


async def test_run_loop_trips_and_clears_with_moving_arm(tmp_path):
    gate, bench, bus, world = make_gate(tmp_path)
    gate._tracker = tracker = FakeTracker()
    tracker.hands = [hand_at(gate, 300, -280)]      # outside arm_zone too (startup = fallback)
    bench.tool_mm = [300, 200, 80]
    runner = asyncio.create_task(gate.run())
    try:
        await asyncio.sleep(0.1)
        assert gate.state.hand_in_zone is False      # hand far from the arm

        bench.tool_mm = [300, -220, 80]              # the arm sweeps toward the hand
        await asyncio.sleep(0.1)
        assert gate.state.hand_in_zone is True and bench.hold_reasons == ["hand"]

        tracker.hands = []                           # hand leaves
        await asyncio.sleep(0.1)
        assert gate.state.hand_in_zone is False and bench.motion_held is False
    finally:
        gate.stop()
        await runner
    states = [e.payload["state"] for e in safety_events(bus)]
    assert states == ["trip", "clear"]
    assert world.needs_reconcile is True
    assert safety_events(bus)[0].payload["reason"] == "hand near arm"


# ---- hand detection unavailable: log once, keep running ------------------------------------


def detection_errors(bus: EventBus):
    return [e for e in bus.recent(500, types={EventType.LOG})
            if e.payload["level"] == "error" and "NO HAND DETECTION" in e.payload["text"]]


async def run_briefly(gate, seconds=0.15):
    runner = asyncio.create_task(gate.run())
    await asyncio.sleep(seconds)
    gate.stop()
    await runner


async def test_missing_model_logs_once_and_skips_detection(tmp_path):
    gate, bench, bus, _ = make_gate(tmp_path, hand_model=str(tmp_path / "nope.task"))
    await run_briefly(gate)                         # ~7 frames at 50 fps
    assert len(detection_errors(bus)) == 1
    assert "FileNotFoundError" in gate.detection_error
    assert not any(e.payload["level"] == "error" and "frame skipped" in e.payload["text"]
                   for e in bus.recent(500, types={EventType.LOG}))
    jpeg = gate.latest_jpeg()                       # the overlay still renders
    assert jpeg is not None and jpeg[:2] == b"\xff\xd8"
    gate.inject(True)                               # and inject() still works
    await asyncio.sleep(0.02)
    assert bench.motion_held is True


async def test_hand_tracker_import_failure_logs_once(tmp_path, monkeypatch):
    model = tmp_path / "hand_landmarker.task"
    model.write_bytes(b"not a real model")
    monkeypatch.setitem(__import__("sys").modules, "skills.hand_tracker", None)   # import fails
    gate, _, bus, _ = make_gate(tmp_path, hand_model=str(model))
    await run_briefly(gate)
    assert len(detection_errors(bus)) == 1
    assert "ModuleNotFoundError" in gate.detection_error or "ImportError" in gate.detection_error
