"""The terminal console: what it prints and what typed lines do (mock, rules planner, no API)."""

import asyncio

from app.console import Console
from app.contracts import EventType, Phase
from app.main import load_settings, session


async def make(tmp_path):
    return session(load_settings(), "mock", "fake", data_dir=tmp_path, delay=0.0)


async def test_format_shows_the_useful_events(tmp_path):
    async with await make(tmp_path) as s:
        c = Console(s, "mock", colour=False)
        pub = s.bus.publish
        assert c.format(pub(EventType.CHAT, "orchestrator", {"role": "robot", "text": "hi", "source": None})) == "robot> hi"
        q = c.format(pub(EventType.QUESTION, "orchestrator", {"id": "q1", "text": "Try?", "choices": ["try again", "skip this part"]}))
        assert q == "[question] Try?   1) try again  2) skip this part"
        assert c.format(pub(EventType.QUESTION, "orchestrator", {"id": "q1", "resolved": True})) is None
        result = {"phase": "result", "tool": "pick_part", "args": {"label": "motor_01"}, "ms": 1500,
                  "result": {"success": False, "code": "grasp_failed"}, "interrupted": True}
        assert c.format(pub(EventType.SKILL, "orchestrator", result)) == "[skill] pick_part motor_01 -> grasp_failed (1.5 s)  INTERRUPTED"
        assert c.format(pub(EventType.LOG, "skills", {"level": "info", "text": "[mock] pick"})) is None  # quiet unless --verbose
        assert c.format(pub(EventType.LOG, "planner", {"level": "info", "text": "gemini turn: 9 s"})).endswith("gemini turn: 9 s")
        frame = {"id": "f1", "label": "SORT_KIT (1/5)", "status": "active"}
        assert c.format(pub(EventType.TASK, "orchestrator", {"op": "update", "frame": frame})) is not None
        assert c.format(pub(EventType.TASK, "orchestrator", {"op": "update", "frame": frame})) is None  # unchanged label


async def test_typed_lines_drive_the_orchestrator(tmp_path):
    async with await make(tmp_path) as s:
        c = Console(s, "mock", colour=False)
        o = s.orchestrator
        assert await c.handle("stop") is True
        assert o.phase == Phase.PAUSED and s.bench.motion_held
        user_chats = [e for e in s.bus.history if e.type == EventType.CHAT and e.payload["role"] == "user"]
        assert [e.payload["text"] for e in user_chats] == ["stop"]  # the console publishes it, as the HUD would
        assert c.format(user_chats[0]) is None  # but doesn't echo what you just typed
        await c.handle("continue")
        o._open_question("Try again?", ["try again", "skip this part"])
        await c.handle("2")
        assert o.question is None and o.inbox[-1]["text"] == "skip this part"
        assert await c.handle("/quit") is False


async def test_hand_command_injects_and_is_refused_on_the_real_arm(tmp_path, capsys):
    async with await make(tmp_path) as s:
        await Console(s, "mock", colour=False).handle("/hand on")
        await asyncio.sleep(0.05)
        assert s.safety.state.hand_in_zone and s.bench.motion_held
        await Console(s, "real", colour=False).handle("/hand off")
        await asyncio.sleep(0.05)
        assert s.safety.state.hand_in_zone  # refused
        assert "mock and sim only" in capsys.readouterr().out


async def test_state_summary(tmp_path):
    async with await make(tmp_path) as s:
        summary = Console(s, "mock", colour=False).state_summary()
        assert summary.startswith("phase IDLE") and "model calls 0" in summary


async def test_lines_that_arrive_together_are_all_handled(tmp_path, monkeypatch):
    import os
    import sys

    read_end, write_end = os.pipe()
    monkeypatch.setattr(sys, "stdin", os.fdopen(read_end, "r"))
    async with await make(tmp_path) as s:
        c = Console(s, "mock", colour=False)
        seen = []

        async def record(line):
            seen.append(line.strip())
            return line.strip() != "/quit"

        c.handle = record
        os.write(write_end, b"/state\n/hand off\nagree\n/quit\n")  # one chunk, as when pasted or piped
        await asyncio.wait_for(c.read_input(), 2)
        assert seen == ["/state", "/hand off", "agree", "/quit"]
    os.close(write_end)
