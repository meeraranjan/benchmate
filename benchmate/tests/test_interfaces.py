"""Do other streams' modules fit the calls Stream A makes? (AGENTS.md §5.12, §5.15)

Each check binds the exact calls the orchestrator / main.py make against the real module, so a
renamed method or a changed signature fails here, with the call that would break. A module that
doesn't exist yet is skipped: its app/standins.py stand-in is in use, and is checked too.

    uv run pytest tests/test_interfaces.py -v
"""

import inspect
from dataclasses import fields

import pytest

from app.contracts import EventBus, SafetyState
from app.main import optional
from app.standins import NullSafety, SimpleWorld

# The calls Stream A makes, as (method, positional args, keyword args).
WORLD_CALLS = [
    ("init_from_detections", ([],), {}),
    ("reconcile", ([],), {"hand_trip_since_last": True}),
    ("apply_skill_result", ("pick_part", {}, {}), {}),
    ("set_status", ("motor_01", "missing", "why"), {}),
    ("items", (), {}),
    ("items", ("unsorted",), {}),
    ("get", ("motor_01",), {}),
    ("annotate", (None,), {}),
]
SAFETY_CALLS = [("run", (), {}), ("inject", (True,), {}), ("latest_jpeg", (), {}), ("set_handover", (True,), {})]
BRIDGE_FIELDS = {"get_state_fn", "get_frame_fn", "on_command_fn", "on_resume_fn", "on_estop_fn", "on_reset_fn", "on_debug_hand_fn"}


def bindable(cls, calls):
    problems = []
    for name, args, kwargs in calls:
        method = getattr(cls, name, None)
        if method is None:
            problems.append(f"{cls.__name__}.{name} is missing")
            continue
        try:
            inspect.signature(method).bind(object(), *args, **kwargs)
        except TypeError as error:
            problems.append(f"{cls.__name__}.{name}{inspect.signature(method)} can't take {args} {kwargs}: {error}")
    return problems


def world_classes():
    real = optional("app.world_state", "WorldState")
    return [SimpleWorld] + ([real] if real else [pytest.param(None, marks=pytest.mark.skip("app/world_state.py not written yet (W2)"))])


def safety_classes():
    real = optional("app.safety", "SafetyGate")
    return [NullSafety] + ([real] if real else [pytest.param(None, marks=pytest.mark.skip("app/safety.py not written yet (W2)"))])


@pytest.mark.parametrize("cls", world_classes())
def test_world_state_fits_stream_a(cls, tmp_path):
    assert bindable(cls, WORLD_CALLS) == []
    world = cls(EventBus(), tmp_path / "world_state.json")  # main.py: WorldState(bus, path)
    assert isinstance(world.needs_reconcile, bool)
    items = world.init_from_detections([{"kind": "motor", "box_2d": [10, 10, 60, 60]}])
    assert [i.id for i in items] == ["motor_01"] and world.get("motor_01").status == "unsorted"
    # label == inventory id round-trips through holding (§5.15)
    world.apply_skill_result("pick_part", {"target": {"box_2d": [10, 10, 60, 60]}, "label": "motor_01"},
                             {"success": True, "code": "ok", "holding": "motor_01", "retry_helps": False})
    assert world.get("motor_01").status == "held_by_gripper"
    world.apply_skill_result("place_in_bin", {"bin": "motors"},
                             {"success": True, "code": "ok", "holding": None, "part": {"in_bin": "motors"}, "retry_helps": False})
    assert world.get("motor_01").status == "sorted:motors"
    with pytest.raises((KeyError, ValueError)):  # the orchestrator reports these back to the model
        world.set_status("nope_99", "missing", "test")


@pytest.mark.parametrize("cls", safety_classes())
async def test_safety_gate_fits_stream_a(cls, tmp_path):
    from app.main import load_settings, safety_settings
    from app.standins import ensure_motion_gate
    from stubs.mock_robot import MockBenchMate

    assert bindable(cls, SAFETY_CALLS) == []
    bench = MockBenchMate()
    ensure_motion_gate(bench, log=lambda _: None)
    world = SimpleWorld(EventBus(), tmp_path / "w.json")
    gate = cls(bench, EventBus(), world, {}, safety_settings(load_settings(), "mock", tmp_path))
    state = gate.state
    for name in ("hand_in_zone", "estop", "user_paused", "handover_allowed", "trips", "motion_allowed"):
        assert hasattr(state, name), f"state.{name} is read or written by the orchestrator"
    assert isinstance(state, SafetyState)
    gate.set_handover(True)
    assert state.handover_allowed
    assert inspect.iscoroutinefunction(cls.run)
    # trip and clear through inject(): hold, count, release only if allowed, ask for a reconcile
    import asyncio

    gate.inject(True)
    await asyncio.sleep(0.05)
    assert state.hand_in_zone and state.trips == 1 and bench.motion_held
    state.user_paused = True  # the user said stop meanwhile: the clear must not release
    gate.inject(False)
    await asyncio.sleep(0.05)
    assert not state.hand_in_zone and bench.motion_held and world.needs_reconcile


def test_hud_bridge_fits_main():
    Bridge = optional("app.hud", "Bridge")
    create_app = optional("app.hud", "create_app")
    if Bridge is None or create_app is None:
        pytest.skip("app/hud.py not written yet (W4)")
    assert {f.name for f in fields(Bridge)} == BRIDGE_FIELDS
    inspect.signature(create_app).bind(object(), EventBus())


@pytest.mark.parametrize("path", ["stubs.mock_robot.MockBenchMate", "skills.api.BenchMate"])
def test_motion_gate_fits_stream_a(path):
    module, _, name = path.rpartition(".")
    try:
        cls = getattr(__import__(module, fromlist=[name]), name)
    except ImportError as error:
        pytest.skip(f"{path}: {error}")
    if not hasattr(cls, "hold_motion"):
        pytest.skip(f"{name} has no hold_motion yet (W1): the app/standins.py fallback is used")
    for method in ("hold_motion", "revision"):
        assert inspect.iscoroutinefunction(getattr(cls, method)), f"{name}.{method} must be async"
    inspect.signature(cls.hold_motion).bind(object(), "user")
    inspect.signature(cls.release_motion).bind(object())
    assert hasattr(cls, "motion_held")
