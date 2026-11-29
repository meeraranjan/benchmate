"""HOLD_BOARD: the person hands the board over; the arm holds it in the air at an angle.
skills/board.py geometry, and the whole flow on the mock robot (no sim, no API)."""

import asyncio
import json
import math
import tempfile
import time
from pathlib import Path

import pytest

from app.contracts import EventType, Phase
from app.main import load_settings, session
from skills import board


# ---- geometry ------------------------------------------------------------------------------


def test_board_angle():
    x, y = 0.25, -0.10
    radial = board.arm_direction(x, y)
    assert board.board_angle(x, y, radial, 0.0) == pytest.approx(90)  # fingers straight down: upright
    assert board.board_angle(x, y, radial, math.radians(45)) == pytest.approx(45)
    assert board.board_angle(x, y, radial + math.pi / 2, math.radians(45)) == pytest.approx(90)  # only swivels
    assert board.board_angle(x, y, radial + math.radians(25), math.radians(52)) == pytest.approx(44.4, abs=0.5)


def test_config_loads_mm_and_degrees(tmp_path):
    path = tmp_path / "board.json"
    path.write_text(json.dumps({"hold_mm": [210, -140, 160], "default_angle_deg": 50}))
    cfg = board.BoardConfig.load(path)
    assert (cfg.hold_x, cfg.hold_y, cfg.hold_z) == pytest.approx((0.21, -0.14, 0.16)) and cfg.default_angle == 50


class FakeArm:
    """reachable(): jaws at least 25 deg off the arm's direction and tilt <= 60, like the SO-101."""

    async def reachable(self, x, y, z, yaw, tilt):
        off = abs(math.degrees(math.remainder(yaw - board.arm_direction(x, y), math.pi)))
        return off >= 25 and math.degrees(tilt) <= 60


async def test_choose_hold_gets_the_nearest_reachable_angle():
    cfg = board.BoardConfig()
    yaw, tilt, achieved = await board.choose_hold(FakeArm(), cfg, 45)
    assert achieved == pytest.approx(45, abs=3) and await FakeArm().reachable(cfg.hold_x, cfg.hold_y, cfg.hold_z, yaw, tilt)
    *_, flattest = await board.choose_hold(FakeArm(), cfg, 10)  # too flat for this arm: the closest it can do
    assert 30 < flattest < 45


# ---- the flow on the mock --------------------------------------------------------------------


async def until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.01)


class Run:
    async def __aenter__(self):
        self.cm = session(load_settings(), "mock", "fake", data_dir=Path(tempfile.mkdtemp()), delay=0.05)
        s = self.s = await self.cm.__aenter__()
        s.orchestrator.tick = 0.02
        self.seen = []  # (skill, handover_allowed while it ran)
        for name in ("reach_for_board", "grab_board", "release_board", "home"):
            original = getattr(s.bench, name)

            async def wrapped(*a, _n=name, _o=original, **k):
                self.seen.append((_n, s.safety.state.handover_allowed))
                return await _o(*a, **k)

            setattr(s.bench, name, wrapped)
        self.tasks = [asyncio.create_task(s.orchestrator.run()), asyncio.create_task(s.safety.run())]
        await until(lambda: s.orchestrator.contract["robot_scope"])
        await s.orchestrator.on_command("agree", "button")
        await until(lambda: s.orchestrator.stack.top().cursor.get("done", 0) >= 1)
        return self

    async def __aexit__(self, *exc):
        self.s.orchestrator.stop_loop()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.cm.__aexit__(None, None, None)

    def says(self):
        return [e.payload["text"] for e in self.s.bus.history if e.type == EventType.CHAT and e.payload["role"] == "robot"]

    def stage(self):
        top = self.s.orchestrator.stack.top()
        return top.cursor.get("stage") if top is not None and top.kind == "HOLD_BOARD" else None


async def test_the_board_is_handed_over_held_and_handed_back():
    async with Run() as r:
        o, s = r.s.orchestrator, r.s
        sort_id = o.stack.frames()[-1].id
        await o.on_command("hold my circuit board at 45 degrees", "voice")
        await until(lambda: o.question is not None and r.stage() == "offered")
        assert o.question["text"] == "Slide the board's edge between my fingers, then say ready."
        assert s.safety.state.handover_allowed  # the person's hand comes right up to the still arm
        await o.on_command("ready", "button")
        await until(lambda: r.stage() == "holding" and o.stack.top().status == "waiting_user")
        assert s.bench.board_held and o.get_state()["holding"] == "board" and o.phase == Phase.ASSISTING
        assert "Got it. Holding it at 45 degrees, you can let go. Say done when you're finished." in r.says()
        await asyncio.sleep(0.3)
        assert s.bench.board_held and r.stage() == "holding"  # held in the air while they work
        await o.on_command("done", "voice")
        assert r.stage() == "returning" and s.bench.board_held  # not let go yet
        assert "Hold the board, then say let go." in r.says()
        await o.on_command("let go", "voice")
        await until(lambda: o.stack.top().id == sort_id and o.stack.top().status == "active")
        assert not s.bench.board_held and not s.safety.state.handover_allowed
        board_steps = [x for x in r.seen if x[0] != "home" or x[1] is not None]
        assert ("reach_for_board", False) in board_steps  # the arm moves out with the gate on
        assert ("grab_board", True) in board_steps and ("release_board", True) in board_steps
        assert r.seen[-1] == ("home", False)  # and parks with the gate on again
        await until(lambda: o.phase == Phase.DONE)


async def test_never_mind_while_holding_hands_it_back_first():
    async with Run() as r:
        o, s = r.s.orchestrator, r.s
        await o.on_command("hold the board", "text")
        await until(lambda: r.stage() == "offered" and o.question is not None)
        await o.on_command("ready", "button")
        await until(lambda: r.stage() == "holding")
        await o.on_command("never mind", "text")
        assert r.stage() == "returning" and s.bench.board_held  # never dropped
        await o.on_command("let go", "text")
        await until(lambda: o.stack.top().kind == "SORT_KIT")
        assert not s.bench.board_held


async def test_no_board_in_the_fingers_asks_again_and_never_mind_cancels():
    async with Run() as r:
        o, s = r.s.orchestrator, r.s
        work = s.bench._work

        async def empty_jaws(label):  # closing finds nothing; everything else works
            return False if label == "grab the board" else await work(label)

        s.bench._work = empty_jaws
        await o.on_command("hold my board", "text")
        await until(lambda: r.stage() == "offered" and o.question is not None)
        await o.on_command("ready", "button")
        await until(lambda: o.question is not None and "don't feel the board" in o.question["text"])
        assert o.question["choices"] == ["ready", "never mind"] and not s.bench.board_held
        await o.on_command("never mind", "button")
        await until(lambda: o.stack.top().kind == "SORT_KIT")
        assert not s.safety.state.handover_allowed
