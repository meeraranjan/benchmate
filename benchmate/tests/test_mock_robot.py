"""The mock and the tool layer follow the skills' contract."""

import pytest

from skills.results import CODES, SkillResult, classify, target_pixel
from skills.tools import DECLARATIONS, call
from stubs.mock_robot import MockBenchMate


def quiet(**options):
    return MockBenchMate.connect(log=lambda _: None, **options)


async def test_pick_place_updates_inventory():
    async with quiet() as bench:
        motor = bench.items[0]
        picked = await bench.pick({"pixel": motor.pixel}, label="motor_01")
        assert picked.success and picked.holding == "motor_01" and motor.status == "held_by_gripper"
        full = await bench.pick({"pixel": bench.items[1].pixel})
        assert full.code == "already_holding"
        placed = await bench.place("motors")
        assert placed.success and placed.holding is None and motor.status == "sorted:motors"
        assert (await bench.place("motors")).code == "not_holding"


async def test_deliver_from_a_bin_and_hand_over_held():
    async with quiet() as bench:
        motor = bench.items[0]
        await bench.pick(motor.pixel)
        await bench.place("motors")
        delivered = await bench.deliver({"pixel": bench.bin_pixels["motors"]})
        assert delivered.success and motor.status == "handed_to_human"
        wheel = bench.items[2]
        await bench.pick(wheel.pixel)
        assert (await bench.deliver()).success  # no target: hand over what is held


async def test_no_hand_keeps_holding():
    async with quiet() as bench:
        await bench.pick(bench.items[0].pixel)
        bench.hand_pixel = None
        result = await bench.deliver()
        assert result.code == "no_hand" and result.holding and "Holding:" in result.message


async def test_failures_are_coded_with_advice():
    async with quiet() as bench:
        missing = await bench.pick({"pixel": [10, 10]})
        assert missing.code == "not_found" and missing.retry_helps
        assert (await bench.pick({"colour": "red"})).code == "bad_target"
    async with quiet(failure_rate=1.0) as bench:
        failed = await bench.pick(bench.items[0].pixel)
        assert failed.code in ("grasp_failed", "blocked") and bench.items[0].status == "unsorted"


def test_target_forms_agree():
    size = (640, 480)
    assert target_pixel({"point": [500, 250]}, size) == (160.0, 240.0)
    assert target_pixel({"box_2d": [400, 200, 600, 300]}, size) == (160.0, 240.0)
    assert target_pixel({"pixel": [160, 240]}, size) == (160.0, 240.0)
    assert target_pixel((160, 240), size) == (160.0, 240.0)
    with pytest.raises(ValueError):
        target_pixel({"table_mm": [250, 0]}, size)  # needs a scene mapping


def test_every_detail_gets_a_known_code():
    details = [
        "holding the part; hand: no open hand seen near that point",
        "jaws closed on nothing", "no reachable grasp: x", "could not see a part near that point",
        "no grasp: too wide, or neighbours block every angle", "released, but the part is not seen in the hand",
    ]
    for detail in details:
        assert classify(detail) in CODES and classify(detail) != "error", detail
    result = SkillResult(False, classify(details[1]), details[1], None)
    assert set(result.to_agent()) == {"success", "code", "message", "holding", "retry_helps"}


async def test_tools_dispatch_on_the_mock():
    assert {d["name"] for d in DECLARATIONS} >= {"pick_part", "place_in_bin", "deliver_to_hand", "stop_arm"}
    async with quiet() as bench:
        picked = await call(bench, "pick_part", {"target": {"pixel": list(bench.items[0].pixel)}, "label": "m1"})
        assert picked["success"] and picked["holding"] == "m1"
        state = await call(bench, "get_state", {})
        assert state["holding"] == "m1" and "motors" in state["bins"]
        placed = await call(bench, "place_in_bin", {"bin": "garage"})
        assert placed["code"] == "unknown_bin" and "bins" in placed["message"].lower() or placed["code"] == "unknown_bin"
