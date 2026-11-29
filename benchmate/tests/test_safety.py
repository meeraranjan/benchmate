"""Fast tests for the safety gate (W2), no robot, no camera, no MediaPipe.

`inject()` drives the trip/clear path directly, so these never need a hand model. The one
geometry test feeds pixels through a fixed homography to check the zone maths. We build against
the interfaces W2 depends on but does not own:

- the robot's motion gate (AGENTS.md 5.3): `MockBenchMate` does not carry it yet (W1 is adding
  it), so `GatedMockBench` layers the four methods on, keeping the mock's synthetic scene frame.
- WorldState (AGENTS.md 5.12): only `needs_reconcile` and `annotate()` are used, faked here.
"""

import asyncio
import json
from pathlib import Path

import numpy as np

from app.contracts import EventBus, EventType
from app.safety import SafetyGate, _demo_homography
from skills import scene_map as sm
from stubs.mock_robot import MockBenchMate

ZONES = json.loads((Path(__file__).resolve().parents[1] / "config" / "zones.json").read_text())


class GatedMockBench(MockBenchMate):
    """MockBenchMate plus W1's motion gate (AGENTS.md 5.3), so holds/releases are observable."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._gate = asyncio.Event()
        self._gate.set()
        self.hold_reasons: list[str] = []
        self.release_count = 0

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


def make_gate(tmp_path=None, **settings):
    bench, bus, world = GatedMockBench(), EventBus(), FakeWorld()
    base = {"safety": {"fps": 50, "trip_frames": 1, "clear_seconds": 0.0}}
    if tmp_path is not None:
        base["safety_dir"] = str(tmp_path / "safety")
    base.update(settings)
    return SafetyGate(bench, bus, world, ZONES, base), bench, bus, world


def safety_events(bus: EventBus):
    return [e for e in bus.recent(types={EventType.SAFETY})]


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
    # A trip snapshot was saved because a real frame was present during run().
    saved = list((tmp_path / "safety").glob("trip_*.jpg"))
    assert len(saved) == 1


# ---- zone geometry (pixel -> table mm -> point-in-zone) ----------------------------------


def test_points_trip_uses_zone_geometry():
    """A landmark over the arm zone trips; one over the (non-trip) build zone does not."""
    gate, _, _, _ = make_gate()
    frame = np.zeros((480, 640, 3), np.uint8)
    gate._fixed_H = _demo_homography(frame.shape, ZONES)   # markerless pixel<->mm mapping

    def pixel_for(x_mm, y_mm):
        u, v = sm.to_pixel(gate._fixed_H, (x_mm / 1000.0, y_mm / 1000.0))
        return (float(u), float(v))

    in_arm = pixel_for(255, 40)     # inside arm_zone [x110..400, y-150..230]
    in_build = pixel_for(260, -380)  # inside build_zone, which is NOT a trip zone
    assert gate._points_trip(frame, [in_arm]) is True
    assert gate._points_trip(frame, [in_build]) is False


def test_handoff_zone_respects_handover_flag():
    gate, _, _, _ = make_gate()
    frame = np.zeros((480, 640, 3), np.uint8)
    gate._fixed_H = _demo_homography(frame.shape, ZONES)
    u, v = sm.to_pixel(gate._fixed_H, (225 / 1000.0, -210 / 1000.0))  # inside handoff_zone
    hand = [(float(u), float(v))]

    assert gate._points_trip(frame, hand) is True    # handover not allowed -> trips
    gate.set_handover(True)
    assert gate._points_trip(frame, hand) is False   # handover in progress -> allowed
