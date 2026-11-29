"""Turn 0 when detect_items fails or finds nothing: say why in the chat and ask, never propose
an empty split. Mock robot, rules planner, no API."""

import asyncio
import time
from contextlib import asynccontextmanager

import pytest

from app.contracts import EventType, Phase
from app.main import load_settings, session
from app.orchestrator import DETECT_RETRY, DETECT_SKIP, detect_failure_reason
from app.planner import PlannerError

QUOTA = PlannerError("detect_items: ClientError: 429 RESOURCE_EXHAUSTED. You exceeded your current quota")


async def until(predicate, timeout=10.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(step)
    raise AssertionError("timed out waiting")


@asynccontextmanager
async def running(tmp_path, detect):
    """Run the orchestrator with planner.detect_items replaced by `detect` (async callable)."""
    async with session(load_settings(), "mock", "fake", data_dir=tmp_path, delay=0.0) as s:
        real = s.planner.detect_items
        s.planner.detect_items = detect
        s.orchestrator.tick = 0.02
        tasks = [asyncio.create_task(s.orchestrator.run()), asyncio.create_task(s.safety.run())]
        try:
            yield s, real
        finally:
            s.orchestrator.stop_loop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def robot_chat(s):
    return [e.payload["text"] for e in s.bus.history if e.type == EventType.CHAT and e.payload["role"] == "robot"]


async def failing(_jpeg):
    raise QUOTA


async def test_failure_asks_with_reason_and_retry_recovers(tmp_path):
    async with running(tmp_path, failing) as (s, real):
        o = s.orchestrator
        await until(lambda: o.question is not None)
        assert o.question["choices"] == [DETECT_RETRY, DETECT_SKIP]
        assert "quota" in o.question["text"] and o.phase == Phase.AWAITING_USER
        assert any("couldn't see the parts" in t for t in robot_chat(s))
        assert not o.contract["robot_scope"]  # no empty split was proposed
        assert not any(e.type == EventType.CONTRACT for e in s.bus.history)

        s.planner.detect_items = real  # the quota is back
        reply = await o.on_command(DETECT_RETRY, "button")
        assert reply["kind"] == "answer"
        await until(lambda: o.contract["robot_scope"])
        assert o.phase == Phase.NEGOTIATING and len(s.world.items("unsorted")) == 5
        assert "Looking at the table again." in robot_chat(s)


async def test_failure_then_start_without_parts(tmp_path):
    async with running(tmp_path, failing) as (s, _):
        o = s.orchestrator
        await until(lambda: o.question is not None)
        await o.on_command(DETECT_SKIP, "button")
        await until(lambda: any(e.type == EventType.CONTRACT for e in s.bus.history))
        assert o.phase == Phase.NEGOTIATING and s.world.items() == []
        assert any("empty inventory" in t for t in robot_chat(s))


async def test_nothing_found_asks_too(tmp_path):
    async def empty(_jpeg):
        return []

    async with running(tmp_path, empty) as (s, _):
        o = s.orchestrator
        await until(lambda: o.question is not None)
        assert "don't see any parts" in o.question["text"]
        assert not any(e.type == EventType.CONTRACT for e in s.bus.history)


async def test_reconcile_failure_is_said_in_chat(tmp_path):
    async with running(tmp_path, None) as (s, real):
        s.planner.detect_items = real
        o = s.orchestrator
        await until(lambda: o.contract["robot_scope"])
        s.planner.detect_items = failing
        await o.on_command("agree", "button")
        s.world.needs_reconcile = True
        await until(lambda: any("re-check the table" in t for t in robot_chat(s)))


@pytest.mark.parametrize("message, reason", [
    ("detect_items: ClientError: 429 RESOURCE_EXHAUSTED", "quota"),
    ("detect_items: ClientError: 403 PERMISSION_DENIED", "API key was refused"),
    ("detect_items: no answer within 20 s", "took too long"),
    ("detect_items: bad JSON: Expecting value", "unreadable"),
    ("the rules planner has no detector in this mode", "no part detector"),
    ("detect_items: ConnectError: nodename nor servname provided", "couldn't reach"),
    ("detect_items: ValueError: something odd", "vision model failed"),
])
def test_failure_reasons(message, reason):
    assert reason in detect_failure_reason(PlannerError(message))
