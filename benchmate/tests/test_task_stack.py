import json

import pytest

from app.contracts import EventBus, EventType, TaskFrame
from app.task_stack import TaskStack


@pytest.fixture
def stack(tmp_path):
    return TaskStack(EventBus(), tmp_path / "task_stack.json")


def sort_kit(done=2, total=5, current="wheel_02"):
    return TaskFrame("SORT_KIT", cursor={"done": done, "total": total, "current": current})


def test_push_pauses_below_and_pop_restores_cursor(stack):
    base = stack.push(sort_kit())
    deliver = stack.push(TaskFrame("DELIVER_PART", {"kind": "motor"}, "pass me a motor"))
    assert base.status == "paused" and deliver.status == "active"
    assert [f.id for f in stack.frames()] == [deliver.id, base.id]  # top first

    popped = stack.pop("done")
    assert popped is deliver and popped.status == "done"
    assert stack.top() is base and base.status == "active"
    assert base.cursor == {"done": 2, "total": 5, "current": "wheel_02"}


def test_pop_empty_and_bad_status(stack):
    assert stack.pop() is None
    stack.push(sort_kit())
    with pytest.raises(ValueError):
        stack.pop("paused")


def test_top_interrupt_never_returns_sort_kit(stack):
    stack.push(sort_kit())
    assert stack.top_interrupt() is None
    hold = stack.push(TaskFrame("HOLD_BOARD", {"tilt_deg": 45}))
    assert stack.top_interrupt() is hold


def test_find_update_clear(stack):
    base = stack.push(sort_kit())
    assert stack.find(base.id) is base and stack.find("nope") is None
    base.cursor["done"] = 3
    stack.update(base)
    assert stack.top().label() == "SORT_KIT (3/5)"
    stack.clear()
    assert stack.top() is None and stack.frames() == []


def test_persists_top_first(stack):
    base = stack.push(sort_kit())
    deliver = stack.push(TaskFrame("DELIVER_PART", {"kind": "motor"}))
    saved = json.loads(stack.path.read_text())
    assert [f["id"] for f in saved] == [deliver.id, base.id]
    assert saved[0]["label"] == "DELIVER_PART(motor)"
    assert saved[1]["status"] == "paused"


def test_every_change_is_published(stack):
    stack.push(sort_kit())
    stack.push(TaskFrame("DELIVER_PART", {"kind": "motor"}))
    stack.pop("cancelled")
    ops = [e.payload["op"] for e in stack.bus.recent(types={EventType.TASK})]
    assert ops == ["push", "update", "push", "cancelled", "update"]
