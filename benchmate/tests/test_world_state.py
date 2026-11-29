"""Fast tests for Stream B's WorldState (W2): every row of AGENTS.md 5.5, plus the 5.15 call rules.

Skill results are `SkillResult.to_agent()` dicts, built by hand or taken from MockBenchMate.
"""

import json

import numpy as np
import pytest

from app.contracts import EventBus, EventType
from app.world_state import MATCH_RADIUS, WorldState
from stubs.mock_robot import MockBenchMate

# Three parts on the 0-1000 scale: two motors and a wheel.
M1 = {"kind": "motor", "box_2d": [100, 100, 160, 160]}
M2 = {"kind": "motor", "box_2d": [300, 300, 360, 360]}
W1 = {"kind": "wheel", "box_2d": [500, 500, 560, 560]}


def ok(holding=None, part=None, code="ok"):
    res = {"success": True, "code": code, "message": "", "holding": holding, "retry_helps": False}
    if part:
        res["part"] = part
    return res


def fail(code, holding=None, retry=True):
    return {"success": False, "code": code, "message": code, "holding": holding, "retry_helps": retry}


def shifted(det, dy=0, dx=0):
    y0, x0, y1, x1 = det["box_2d"]
    return {"kind": det["kind"], "box_2d": [y0 + dy, x0 + dx, y1 + dy, x1 + dx]}


@pytest.fixture
def world(tmp_path):
    w = WorldState(EventBus(), tmp_path / "world_state.json")
    w.init_from_detections([M1, M2, W1])
    return w


def status(world, item_id):
    return world.get(item_id).status


def inventory_events(world):
    return [e.payload for e in world.bus.recent(500, types={EventType.INVENTORY})]


def pick(world, label, position=(250, 10, 20)):
    world.apply_skill_result("pick_part", {"target": {"box_2d": world.get(label).box_2d}, "label": label},
                             ok(holding=label, part={"position_mm": list(position)}))


# ---- (new) -> unsorted ---------------------------------------------------------------------


def test_init_from_detections_creates_unsorted_items_with_kind_ids(world):
    assert [i.id for i in world.items()] == ["motor_01", "motor_02", "wheel_01"]
    assert all(i.status == "unsorted" for i in world.items())
    assert world.get("motor_02").box_2d == M2["box_2d"]
    assert [i.id for i in world.items("unsorted", kind="motor")] == ["motor_01", "motor_02"]
    events = inventory_events(world)
    assert len(events) == 3 and all(e["from"] is None for e in events)


def test_reconcile_new_detection_becomes_new_unsorted_item(world):
    tool = {"kind": "tool", "box_2d": [700, 700, 760, 900]}
    changed = world.reconcile([M1, M2, W1, tool], hand_trip_since_last=False)
    assert [i.id for i in changed] == ["tool_01"]
    assert status(world, "tool_01") == "unsorted"


def test_ids_are_never_reused(world):
    world.init_from_detections([M1])              # /reset: a new session, same object
    assert [i.id for i in world.items()] == ["motor_03"]
    world.reconcile([], hand_trip_since_last=False)
    world.reconcile([M1], hand_trip_since_last=False)
    assert world.get("motor_04") is not None and world.get("motor_03").status == "missing"


def test_bad_detections_are_dropped_not_fatal(tmp_path):
    w = WorldState(EventBus(), tmp_path / "w.json")
    items = w.init_from_detections([M1, {"kind": "banana", "box_2d": [1, 2, 3, 4]},
                                    {"kind": "motor"}, {"kind": "wheel", "box_2d": [1, 2]}])
    assert [i.id for i in items] == ["motor_01"]
    assert any("ignored detection" in e.payload["text"] for e in w.bus.recent(types={EventType.LOG}))


# ---- unsorted / sorted -> held_by_gripper ---------------------------------------------------


def test_pick_success_marks_held_and_records_position(world):
    pick(world, "motor_01", position=(251.4, -12.6, 20))
    item = world.get("motor_01")
    assert item.status == "held_by_gripper" and item.table_mm == [251, -13]
    assert inventory_events(world)[-1] == {"item": item.to_dict(), "from": "unsorted", "reason": "picked"}


def test_pick_from_a_bin_marks_held(world):
    pick(world, "motor_01")
    world.apply_skill_result("place_in_bin", {"bin": "motors"}, ok(part={"in_bin": "motors"}))
    pick(world, "motor_01")                         # e.g. a delivery taken back out of the bin
    assert status(world, "motor_01") == "held_by_gripper"
    assert inventory_events(world)[-1]["from"] == "sorted:motors"


def test_failed_pick_with_nothing_held_changes_nothing(world):
    world.apply_skill_result("pick_part", {"target": {"box_2d": M1["box_2d"]}, "label": "motor_01"},
                             fail("grasp_failed"))
    assert status(world, "motor_01") == "unsorted"
    assert len(inventory_events(world)) == 3        # only the three creations


# ---- held_by_gripper -> sorted:<bin> --------------------------------------------------------


def test_place_acts_on_the_held_item(world):
    pick(world, "wheel_01")
    world.apply_skill_result("place_in_bin", {"bin": "wheels"}, ok(part={"in_bin": "wheels"}))
    assert status(world, "wheel_01") == "sorted:wheels"
    assert world.held() is None


def test_place_uses_args_bin_when_result_has_no_part(world):
    pick(world, "wheel_01")
    world.apply_skill_result("place_in_bin", {"bin": "wheels"}, ok())
    assert status(world, "wheel_01") == "sorted:wheels"


# ---- held_by_gripper -> handed_to_human -----------------------------------------------------


def test_deliver_without_target_hands_over_the_held_item(world):
    pick(world, "motor_02")
    world.apply_skill_result("deliver_to_hand", {}, ok())
    assert status(world, "motor_02") == "handed_to_human"


def test_deliver_with_target_uses_the_label(world):
    world.apply_skill_result("deliver_to_hand", {"target": {"box_2d": M1["box_2d"]}, "label": "motor_01"}, ok())
    assert status(world, "motor_01") == "handed_to_human"


def test_deliver_no_hand_keeps_holding(world):
    pick(world, "motor_02")
    world.apply_skill_result("deliver_to_hand", {}, fail("no_hand", holding="motor_02"))
    assert status(world, "motor_02") == "held_by_gripper"


def test_deliver_with_target_that_grasped_but_did_not_hand_over(world):
    world.apply_skill_result("deliver_to_hand", {"target": {"box_2d": M1["box_2d"]}, "label": "motor_01"},
                             fail("no_hand", holding="motor_01"))
    assert status(world, "motor_01") == "held_by_gripper"


# ---- held_by_gripper -> unsorted (a failure that leaves nothing held) ------------------------


def test_deliver_failure_with_nothing_held_returns_item_to_unsorted(world):
    pick(world, "motor_02")
    world.apply_skill_result("deliver_to_hand", {}, fail("not_delivered", holding=None, retry=False))
    assert status(world, "motor_02") == "unsorted"
    assert inventory_events(world)[-1]["from"] == "held_by_gripper"


def test_pick_failure_after_holding_returns_item_to_unsorted(world):
    pick(world, "motor_01")
    world.apply_skill_result("pick_part", {"target": {"box_2d": M2["box_2d"]}, "label": "motor_02"},
                             fail("grasp_failed", holding=None))
    assert status(world, "motor_01") == "unsorted" and status(world, "motor_02") == "unsorted"


def test_place_failure_with_nothing_held_returns_item_to_unsorted(world):
    pick(world, "wheel_01")
    world.apply_skill_result("place_in_bin", {"bin": "wheels"}, fail("error", holding=None, retry=False))
    assert status(world, "wheel_01") == "unsorted"


# ---- unsorted -> taken_by_human / missing (reconcile) ---------------------------------------


def test_motor_02_vanishes_after_a_trip_is_taken_by_human(world):
    changed = world.reconcile([M1, W1], hand_trip_since_last=True)
    assert [(i.id, i.status) for i in changed] == [("motor_02", "taken_by_human")]
    assert status(world, "motor_01") == "unsorted" and status(world, "wheel_01") == "unsorted"
    assert inventory_events(world)[-1]["from"] == "unsorted"


def test_part_vanishes_without_a_trip_is_missing(world):
    changed = world.reconcile([M1, W1], hand_trip_since_last=False)
    assert [(i.id, i.status) for i in changed] == [("motor_02", "missing")]


def test_reconcile_never_marks_sorted_held_or_handed_items_missing(world):
    pick(world, "motor_01")
    world.apply_skill_result("place_in_bin", {"bin": "motors"}, ok(part={"in_bin": "motors"}))
    pick(world, "wheel_01")
    world.apply_skill_result("deliver_to_hand", {}, ok())
    pick(world, "motor_02")
    changed = world.reconcile([], hand_trip_since_last=True)
    assert changed == []
    assert [status(world, i) for i in ("motor_01", "wheel_01", "motor_02")] == [
        "sorted:motors", "handed_to_human", "held_by_gripper"]


def test_reconcile_match_radius(world):
    near = shifted(M1, dy=MATCH_RADIUS - 1)
    world.reconcile([near, M2, W1], hand_trip_since_last=False)
    assert status(world, "motor_01") == "unsorted" and world.get("motor_01").box_2d == near["box_2d"]

    far = shifted(near, dx=MATCH_RADIUS + 1)
    changed = world.reconcile([far, M2, W1], hand_trip_since_last=False)
    assert [(i.id, i.status) for i in changed] == [("motor_01", "missing"), ("motor_03", "unsorted")]


def test_reconcile_matches_kind_only(world):
    wheel_where_motor_was = {"kind": "wheel", "box_2d": M1["box_2d"]}
    changed = world.reconcile([wheel_where_motor_was, M2, W1], hand_trip_since_last=True)
    assert [(i.id, i.status) for i in changed] == [("motor_01", "taken_by_human"), ("wheel_02", "unsorted")]


def test_reconcile_pairs_nearest_first(world):
    # One motor left, slightly closer to motor_02 than to motor_01: motor_02 keeps it.
    between = shifted(M2, dy=-30, dx=-30)
    world.reconcile([between, W1], hand_trip_since_last=True)
    assert status(world, "motor_02") == "unsorted" and status(world, "motor_01") == "taken_by_human"


def test_reconcile_clears_needs_reconcile(world):
    world.needs_reconcile = True
    world.reconcile([M1, M2, W1], hand_trip_since_last=False)
    assert world.needs_reconcile is False


# ---- any -> any (set_status, Gemini's update_item) -----------------------------------------


def test_set_status_any_to_any_with_reason(world):
    world.set_status("motor_01", "sorted:motors", "I can see it in the bin")
    assert status(world, "motor_01") == "sorted:motors"
    world.set_status("motor_01", "missing", "not in the bin after all")
    item = world.get("motor_01")
    assert item.status == "missing" and item.note == "not in the bin after all"
    assert inventory_events(world)[-1]["reason"] == "not in the bin after all"


def test_set_status_rejects_bad_input(world):
    with pytest.raises(KeyError):
        world.set_status("nope_99", "missing", "x")
    with pytest.raises(ValueError):
        world.set_status("motor_01", "on_the_moon", "x")
    with pytest.raises(ValueError):
        world.set_status("motor_01", "sorted:", "x")
    assert status(world, "motor_01") == "unsorted"


# ---- events, persistence, overlay -----------------------------------------------------------


def test_every_change_publishes_and_persists(world, tmp_path):
    pick(world, "motor_01")
    world.apply_skill_result("place_in_bin", {"bin": "motors"}, ok(part={"in_bin": "motors"}))
    world.reconcile([M2], hand_trip_since_last=True)
    events = inventory_events(world)
    assert [(e["item"]["id"], e["from"], e["item"]["status"]) for e in events[3:]] == [
        ("motor_01", "unsorted", "held_by_gripper"),
        ("motor_01", "held_by_gripper", "sorted:motors"),
        ("wheel_01", "unsorted", "taken_by_human"),
    ]
    saved = json.loads((tmp_path / "world_state.json").read_text())
    assert {i["id"]: i["status"] for i in saved["items"]} == {
        "motor_01": "sorted:motors", "motor_02": "unsorted", "wheel_01": "taken_by_human"}
    assert saved["last_id"] == {"motor": 2, "wheel": 1}


def test_unwritable_path_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    w = WorldState(EventBus(), blocker / "world_state.json")   # parent is a file: can't save
    w.init_from_detections([M1])
    assert w.get("motor_01") is not None


def test_annotate_draws_unsorted_and_held_items_only(world):
    pick(world, "motor_02")
    world.set_status("wheel_01", "sorted:wheels", "test")
    frame = np.zeros((1000, 1000, 3), np.uint8)
    world.annotate(frame)
    assert frame[100, 130].any()     # motor_01 (unsorted): top edge of its box
    assert frame[300, 330].any()     # motor_02 (held)
    assert not frame[500, 530].any()  # wheel_01 (sorted): not drawn
    world.annotate(None)             # tolerated


# ---- with MockBenchMate's real to_agent() results -----------------------------------------


async def test_mock_pick_place_deliver_round_trip(tmp_path):
    from app.standins import mock_detections

    bench = MockBenchMate(seed=1)
    world = WorldState(EventBus(), tmp_path / "w.json")
    world.init_from_detections(mock_detections(bench))
    first, second = world.items("unsorted", kind="motor")[:2]

    result = (await bench.pick({"box_2d": first.box_2d}, label=first.id)).to_agent()
    world.apply_skill_result("pick_part", {"target": {"box_2d": first.box_2d}, "label": first.id}, result)
    assert status(world, first.id) == "held_by_gripper"

    result = (await bench.place("motors")).to_agent()
    world.apply_skill_result("place_in_bin", {"bin": "motors"}, result)
    assert status(world, first.id) == "sorted:motors"

    result = (await bench.pick({"box_2d": second.box_2d}, label=second.id)).to_agent()
    world.apply_skill_result("pick_part", {"target": {"box_2d": second.box_2d}, "label": second.id}, result)
    result = (await bench.deliver(None)).to_agent()
    world.apply_skill_result("deliver_to_hand", {}, result)
    assert status(world, second.id) == "handed_to_human"
