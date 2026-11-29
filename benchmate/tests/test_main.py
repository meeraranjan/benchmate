"""app.main wiring: W4's HUD plugs in through the §5.11 Bridge; stand-ins fill missing modules."""

import sys
import types
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields

from app.contracts import EventBus
from app.main import load_settings, make_server, optional, session


@dataclass
class Bridge:  # copied from AGENTS.md §5.11
    get_state_fn: Callable[[], dict]
    get_frame_fn: Callable[[], bytes | None]
    on_command_fn: Callable[[str, str], Awaitable[dict]]
    on_resume_fn: Callable[[], Awaitable[None]]
    on_estop_fn: Callable[[], Awaitable[None]]
    on_reset_fn: Callable[[], Awaitable[None]]
    on_debug_hand_fn: Callable[[bool], None] | None = None


async def test_bridge_is_wired_to_the_orchestrator(tmp_path, monkeypatch):
    made = {}

    def create_app(bridge, bus):
        from fastapi import FastAPI

        made["bridge"], made["bus"] = bridge, bus
        return FastAPI()

    fake = types.ModuleType("app.hud")
    fake.Bridge, fake.create_app = Bridge, create_app
    monkeypatch.setitem(sys.modules, "app.hud", fake)
    settings = load_settings()
    async with session(settings, "mock", "fake", data_dir=tmp_path, delay=0.0) as s:
        server = make_server(s, settings, "mock", port=8123)
        assert server is not None and server.config.port == 8123
        bridge = made["bridge"]
        assert {f.name for f in fields(bridge)} == {f.name for f in fields(Bridge)}
        assert made["bus"] is s.bus
        assert bridge.get_state_fn()["phase"] == "IDLE"
        assert (await bridge.on_command_fn("stop", "button"))["kind"] == "stop"
        assert bridge.on_debug_hand_fn is not None
        assert make_server(s, settings, "real", port=8124) is not None
        assert made["bridge"].on_debug_hand_fn is None  # never fake a hand on the real arm


async def test_stand_ins_are_used_and_reported(tmp_path):
    async with session(load_settings(), "mock", "fake", data_dir=tmp_path, delay=0.0) as s:
        from stubs.mock_robot import MockBenchMate

        assert ("motion gate (W1)" in s.fallbacks) == (not hasattr(MockBenchMate, "hold_motion"))
        assert ("WorldState (W2)" in s.fallbacks) == (optional("app.world_state", "WorldState") is None)
        assert any(f.startswith("SafetyGate (W2)") for f in s.fallbacks) == (optional("app.safety", "SafetyGate") is None)
        assert hasattr(s.bench, "hold_motion") and hasattr(s.bench, "release_motion")
        assert isinstance(s.bus, EventBus)


def test_optional_returns_none_only_for_a_missing_module():
    assert optional("app.does_not_exist", "X") is None
    assert optional("app.contracts", "EventBus") is EventBus


def test_safety_settings_pick_the_scene_map_for_the_mode(tmp_path):
    from app.main import ROOT, safety_settings

    settings = load_settings()
    sim = safety_settings(settings, "sim", tmp_path)
    real = safety_settings(settings, "real", tmp_path)
    assert sim["scene_map_path"].endswith("config/sim_scene_map.json")
    assert real["scene_map_path"].endswith("config/scene_map.json")
    assert sim["safety"]["hand_model"].startswith(str(ROOT)) and sim["safety_dir"] == str(tmp_path / "safety")
    assert settings["safety"]["hand_model"] == "models/hand_landmarker.task"  # the shared settings are not changed
    assert safety_settings(settings, "mock", tmp_path)["safety"]["hand_model"] == ""  # no MediaPipe on the mock
