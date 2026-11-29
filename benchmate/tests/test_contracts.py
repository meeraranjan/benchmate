"""Shared contracts (app/contracts.py) behave as AGENTS.md section 5 says."""

import asyncio
import json

import pytest

from app.contracts import (
    EventBus, EventType, InventoryItem, MessageKind, SafetyState, TaskFrame, classify_message,
)

@pytest.mark.parametrize("text,q,kind,verb", [
    ("stop", False, MessageKind.STOP, None), ("STOP!", True, MessageKind.STOP, None),
    ("wait a sec", False, MessageKind.STOP, None), ("hold on", False, MessageKind.STOP, None),
    ("done", False, MessageKind.CONTROL, "done"), ("done, thanks", False, MessageKind.CONTROL, "done"),
    ("go on", False, MessageKind.CONTROL, "continue"), ("never mind", True, MessageKind.CONTROL, "cancel"),
    ("pass me a yellow motor", False, MessageKind.REQUEST, None),
    ("the left one", True, MessageKind.ANSWER, None),
    ("wait until I finish soldering this connector then pass the wheel", False, MessageKind.REQUEST, None),
    ("can you stop sorting wheels and give me one", False, MessageKind.REQUEST, None),
])
def test_classify(text, q, kind, verb):
    assert classify_message(text, question_open=q) == (kind, verb)

def test_item_and_frame():
    InventoryItem("motor_01", "motor", "sorted:motors")
    with pytest.raises(ValueError): InventoryItem("x", "motor", "sorted:")
    f = TaskFrame("SORT_KIT", cursor={"done": 3, "total": 5})
    assert f.label() == "SORT_KIT (3/5)"
    assert TaskFrame("DELIVER_PART", {"kind": "motor"}).label() == "DELIVER_PART(motor)"
    json.dumps(f.to_dict()); json.dumps(SafetyState().to_dict())

async def test_bus():
    bus = EventBus()
    got = []
    async def sub():
        async for e in bus.subscribe():
            got.append(e.to_dict())
            if len(got) == 2: return
    t = asyncio.create_task(sub()); await asyncio.sleep(0)
    bus.publish(EventType.CHAT, "hud", {"role": "user", "text": "hi", "source": "text"})
    bus.publish("safety", "safety", {"state": "trip", "reason": "hand", "snapshot_jpeg": None})
    await asyncio.wait_for(t, 1)
    assert [g["type"] for g in got] == ["chat", "safety"]
    json.dumps(got)
    assert len(bus.recent(types={EventType.SAFETY})) == 1

@pytest.mark.parametrize("text,kind,verb", [
    ("Agreed, start", MessageKind.CONTROL, "agree"), ("let's go", MessageKind.CONTROL, "agree"),
    ("hold my board at 45 degrees", MessageKind.REQUEST, None), ("cancel that", MessageKind.CONTROL, "cancel"),
    ("start with the wheels please", MessageKind.REQUEST, None),
])
def test_more(text, kind, verb):
    assert classify_message(text, question_open=False) == (kind, verb)
