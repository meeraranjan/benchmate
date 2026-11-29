"""The orchestrator end to end on the mock robot with the rules planner: no sim, no API."""

import asyncio
import time
from contextlib import asynccontextmanager

import pytest

from app.contracts import EventType, Phase
from app.main import load_settings, session


async def until(predicate, timeout=10.0, step=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(step)
    raise AssertionError("timed out waiting")


@asynccontextmanager
async def running(tmp_path, *, failure_rate=0.0, delay=0.0, seed=1, prepare=None):
    settings = load_settings()
    async with session(settings, "mock", "fake", data_dir=tmp_path, failure_rate=failure_rate, delay=delay, seed=seed) as s:
        s.orchestrator.tick = 0.02
        if prepare is not None:
            prepare(s)  # before turn 0
        tasks = [asyncio.create_task(s.orchestrator.run()), asyncio.create_task(s.safety.run())]
        await until(lambda: s.orchestrator.contract["robot_scope"])
        try:
            yield s
        finally:
            s.orchestrator.stop_loop()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def skill_starts(s):
    return [e for e in s.bus.history if e.type == EventType.SKILL and e.payload["phase"] == "start"]


async def test_turn_zero_and_sort_everything(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        assert o.phase == Phase.NEGOTIATING
        assert len(s.world.items("unsorted")) == 5
        assert any(e.type == EventType.CONTRACT for e in s.bus.history)
        reply = await o.on_command("Agree and start", "button")
        assert reply == {"accepted": True, "kind": "control", "verb": "agree"}
        await until(lambda: o.phase == Phase.DONE)
        assert all(i.status.startswith("sorted:") for i in s.world.items())
        assert all(i.status == f"sorted:{i.kind}s" for i in s.bench.items)
        assert o.metrics["parts_sorted"] == 5 and o.stack.top() is None
        assert o.planner.calls == 0  # the rules planner makes no model calls
        # every place went through the fast path: one planner decision (the pick) per part
        tools = [e.payload["tool"] for e in skill_starts(s)]
        assert tools.count("pick_part") == 5 and tools.count("place_in_bin") == 5


async def test_random_failures_finish_or_ask_never_hang(tmp_path):
    async with running(tmp_path, failure_rate=0.3, seed=7) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        deadline = time.monotonic() + 20
        while o.phase != Phase.DONE:
            assert time.monotonic() < deadline, f"hung in {o.phase}"
            if o.question:
                await o.on_command("try again", "button")
            await asyncio.sleep(0.02)
        assert len(s.world.items("unsorted")) == 0


async def test_stop_is_fast_holds_motion_and_continue_resumes(tmp_path):
    async with running(tmp_path, delay=0.6) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await until(lambda: o.bench_lock.locked())  # a skill is running
        started = time.monotonic()
        reply = await o.on_command("stop!", "voice")
        assert time.monotonic() - started < 0.5
        assert reply["kind"] == "stop"
        assert s.bench.motion_held and s.safety.state.user_paused and o.phase == Phase.PAUSED
        # the in-flight skill was not cancelled: it returns, and nothing new starts while paused
        await until(lambda: not o.bench_lock.locked(), timeout=3)
        starts = len(skill_starts(s))
        await asyncio.sleep(1.0)
        assert len(skill_starts(s)) == starts
        await o.on_command("continue", "button")
        assert not s.bench.motion_held and o.phase == Phase.SORTING
        await until(lambda: o.phase == Phase.DONE, timeout=20)
        interrupted = [e for e in s.bus.history if e.type == EventType.SKILL and e.payload.get("interrupted")]
        assert interrupted, "the result that overlapped the stop is flagged interrupted"


async def test_interrupt_delivers_then_resumes_sorting(tmp_path):
    async with running(tmp_path, delay=0.05) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        sort_id = o.stack.top().id
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 2)
        reply = await o.on_command("pass me the screwdriver please", "text")
        assert reply["kind"] == "request"
        await until(lambda: any(f.kind == "DELIVER_PART" for f in o.stack.frames()))
        assert o.phase == Phase.ASSISTING
        assert o.stack.frames()[1].id == sort_id and o.stack.frames()[1].status == "paused"
        await until(lambda: o.stack.top() is not None and o.stack.top().kind == "SORT_KIT")
        resumed = o.stack.top()
        assert resumed.id == sort_id and resumed.status == "active" and resumed.cursor["done"] >= 2
        await until(lambda: o.phase == Phase.DONE)
        assert s.world.get("tool_01").status == "handed_to_human"
        done = [e.payload["frame"] for e in s.bus.history if e.type == EventType.TASK and e.payload["op"] == "done"]
        assert [f["kind"] for f in done] == ["DELIVER_PART", "SORT_KIT"]
        assert done[-1]["cursor"]["done"] == 4 and done[-1]["cursor"]["total"] == 4


async def test_hand_trip_then_reconcile_marks_taken(tmp_path):
    async with running(tmp_path, delay=0.2) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 1)
        s.safety.inject(True)
        await until(lambda: s.bench.motion_held)
        assert s.safety.state.trips == 1 and not s.safety.state.motion_allowed
        next(i for i in s.bench.items if i.id == "wheel_02").status = "taken"  # the person takes it
        await asyncio.sleep(0.3)
        s.safety.inject(False)
        await until(lambda: s.world.get("wheel_02").status == "taken_by_human")
        await until(lambda: o.phase == Phase.DONE, timeout=20)
        done = [e.payload["frame"] for e in s.bus.history if e.type == EventType.TASK and e.payload["op"] == "done"]
        assert done[-1]["cursor"] == {"done": 4, "total": 4, "current": None}


async def test_estop_returns_after_stop_and_continue_clears(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        stopped = []
        original = s.bench.stop

        async def slow_stop():
            await asyncio.sleep(0.2)
            stopped.append(True)
            return await original()

        s.bench.stop = slow_stop
        await o.on_estop()
        assert stopped and o.phase == Phase.ESTOPPED and s.safety.state.estop and s.bench.motion_held
        await o.on_command("agree", "button")
        assert o.phase == Phase.ESTOPPED  # nothing but continue/reset leaves it
        await o.on_resume()
        assert not s.safety.state.estop and o.phase == Phase.NEGOTIATING and not s.bench.motion_held


async def test_cancel_never_pops_sort_kit_and_done_needs_a_waiting_frame(tmp_path):
    async with running(tmp_path, delay=0.3) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await o.on_command("never mind", "text")
        assert o.stack.top().kind == "SORT_KIT"
        await o.on_command("done", "text")
        assert o.stack.top().kind == "SORT_KIT"
        chats = [e.payload["text"] for e in s.bus.history if e.type == EventType.CHAT]
        assert "Nothing to cancel." in chats and "Nothing to finish." in chats


async def test_reset_starts_a_new_session(tmp_path):
    async with running(tmp_path, delay=0.05) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 1)
        await o.on_reset()
        assert o.phase == Phase.NEGOTIATING and o.stack.top() is None
        await until(lambda: o.contract["robot_scope"] and not o._need_turn0)
        assert not o.contract["agreed"]


async def test_negotiating_request_reproposes_the_contract(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        await o.on_command("Sort these please. I'm wiring on the green perfboard", "voice")
        await until(lambda: "perfboard" in o.contract["human_scope"])
        assert o.phase == Phase.NEGOTIATING


async def test_get_state_matches_the_hud_contract(tmp_path):
    async with running(tmp_path, delay=0.05) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top() is not None and o.stack.top().cursor.get("current"))
        state = o.get_state()
        assert set(state) == {"phase", "rua_revision", "latency_ms", "safety", "contract", "task_stack", "inventory",
                              "holding", "question", "metrics", "logs"}
        assert set(state["safety"]) == {"hand_in_zone", "estop", "user_paused", "handover_allowed", "trips", "motion_allowed"}
        assert set(state["contract"]) == {"agreed", "robot_scope", "human_scope", "hooks"}
        assert {"parts_sorted", "tasks_done", "safety_trips", "reply_ms_last", "reply_ms_avg", "model_calls"} <= set(state["metrics"])
        frame = state["task_stack"][0]
        assert {"id", "kind", "label", "status", "args", "cursor", "attempts", "source_text", "created_ts"} <= set(frame)
        item = state["inventory"][0]
        assert set(item) == {"id", "kind", "status", "box_2d", "table_mm", "updated_ts", "note"}
        assert isinstance(state["rua_revision"], int) and isinstance(state["logs"], list)
        assert s.safety.latest_jpeg() is None or s.safety.latest_jpeg()[:2] == b"\xff\xd8"


@pytest.mark.parametrize("text", ["stop", "wait a sec", "hold on", "freeze"])
async def test_stop_words_pause(tmp_path, text):
    async with running(tmp_path) as s:
        await s.orchestrator.on_command(text, "text")
        assert s.orchestrator.phase == Phase.PAUSED and s.bench.motion_held


async def test_message_arriving_while_the_turn_is_built_is_not_dropped(tmp_path):
    settings = load_settings()
    async with session(settings, "mock", "fake", data_dir=tmp_path, delay=0.0) as s:
        o = s.orchestrator
        o.phase = Phase.SORTING
        build = o._context

        async def slow_context():
            ctx = await build()
            o.inbox.append({"text": "pass me a wheel", "source": "voice"})  # arrives during the await
            return ctx

        o._context = slow_context
        o.inbox.append({"text": "pass me a motor", "source": "text"})
        await o._planner_turn()
        assert [m["text"] for m in o.inbox] == ["pass me a wheel"]  # seen-by-planner one consumed, late one kept


def record_handover(s, *methods):
    """Wrap bench methods to record whether handover was allowed when each one ran."""
    seen = []
    for name in methods:
        original = getattr(s.bench, name)

        async def wrapped(*args, _name=name, _original=original, **kwargs):
            seen.append((_name, s.safety.state.handover_allowed))
            return await _original(*args, **kwargs)

        setattr(s.bench, name, wrapped)
    return seen


async def test_delivery_picks_with_the_gate_fully_on_then_hands_over(tmp_path):
    async with running(tmp_path, delay=0.05) as s:
        o = s.orchestrator
        seen = record_handover(s, "pick", "deliver", "place")
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 1)
        await o.on_command("pass me the screwdriver", "text")
        await until(lambda: o.phase == Phase.DONE)
        assert ("deliver", True) in seen  # the hand-over itself runs with handover on
        assert all(not allowed for name, allowed in seen if name != "deliver"), seen  # every pick and place: gate on
        assert not s.safety.state.handover_allowed
        tools = [(e.payload["tool"], e.payload["args"].get("target") is None)
                 for e in s.bus.history if e.type == EventType.SKILL and e.payload["phase"] == "start"]
        assert ("deliver_to_hand", True) in tools  # always with the part already held
        assert ("deliver_to_hand", False) not in tools


async def test_a_planner_delivery_with_a_target_is_split_into_pick_then_hand_over(tmp_path):
    from app.contracts import TaskFrame
    from app.planner import ToolCall

    async with running(tmp_path) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await o.on_command("stop", "text")  # freeze the loop so this test drives the steps
        o.phase = Phase.ASSISTING
        s.safety.state.user_paused = False
        s.bench.release_motion()
        o.stack.push(TaskFrame("DELIVER_PART", {"kind": "tool"}, "pass me the screwdriver"))
        seen = record_handover(s, "pick", "deliver")
        box = s.world.get("tool_01").box_2d
        await o._execute([ToolCall("deliver_to_hand", {"target": {"box_2d": box}, "label": "tool_01"})])
        assert seen == [("pick", False)] and o._holding() == "tool_01"
        call = o._code_step(o.stack.top())
        assert call == ToolCall("deliver_to_hand", {"label": "tool_01"})
        await o._execute([call])
        assert seen[-1] == ("deliver", True) and s.world.get("tool_01").status == "handed_to_human"


async def test_a_delivery_pick_of_the_wrong_kind_is_rejected(tmp_path):
    from app.contracts import TaskFrame
    from app.planner import ToolCall

    async with running(tmp_path) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await o.on_command("stop", "text")
        o.stack.push(TaskFrame("DELIVER_PART", {"kind": "tool"}, "pass me the screwdriver"))
        problem = o._validate(ToolCall("pick_part", {"target": {"box_2d": [1, 2, 3, 4]}, "label": "motor_01"}))
        assert problem == "motor_01 is a motor, but the person asked for a tool"


async def test_hold_board_handover_only_while_the_arm_waits(tmp_path):
    from skills.results import SkillResult

    async with running(tmp_path, delay=0.05) as s:
        o = s.orchestrator
        calls = []

        async def hold_board(tilt_deg):
            calls.append(("hold_board", s.safety.state.handover_allowed))
            return SkillResult(True, "ok", "holding the board")

        async def set_down():
            calls.append(("set_down", s.safety.state.handover_allowed))
            return SkillResult(True, "ok", "set the board down")

        s.bench.hold_board, s.bench.set_down = hold_board, set_down
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 1)
        await o.on_command("hold my board at 30 degrees", "text")
        await until(lambda: o.stack.top() is not None and o.stack.top().status == "waiting_user")
        assert s.safety.state.handover_allowed  # the person works next to a still arm
        await o.on_command("done", "text")
        await until(lambda: o.stack.top() is not None and o.stack.top().kind == "SORT_KIT")
        assert calls == [("hold_board", False), ("set_down", False)]  # the arm never moves with hand checks off
        assert not s.safety.state.handover_allowed



# ---- keeping the inventory up to date, and not nagging -------------------------------------


def chats(s, text):
    return [e for e in s.bus.history if e.type == EventType.CHAT and e.payload["role"] == "robot" and text in e.payload["text"]]


async def test_a_part_hidden_at_turn_zero_is_found_and_sorted(tmp_path):
    def hide(s):
        next(i for i in s.bench.items if i.id == "wheel_02").status = "hidden"  # e.g. under the arm
        s.orchestrator.refresh_s = 0.3

    async with running(tmp_path, delay=0.05, prepare=hide) as s:
        o = s.orchestrator
        assert len(s.world.items()) == 4  # turn 0 couldn't see it
        await o.on_command("agree", "button")
        next(i for i in s.bench.items if i.id == "wheel_02").status = "unsorted"  # the arm moved away
        await until(lambda: o.phase == Phase.DONE, timeout=20)
        assert len(s.world.items()) == 5 and all(i.status.startswith("sorted:") for i in s.world.items())
        assert all(i.status.startswith("sorted:") for i in s.bench.items)
        assert chats(s, "I see new parts")


async def test_new_parts_after_done_restart_sorting(tmp_path):
    from stubs.mock_robot import MockItem

    async with running(tmp_path, delay=0.02) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await until(lambda: o.phase == Phase.DONE)
        o.refresh_idle_s = 0.2
        s.bench.items.append(MockItem("extra", "motor", (480, 400), (30, 200, 240)))  # someone adds a motor
        await until(lambda: o.phase == Phase.SORTING, timeout=5)
        await until(lambda: o.phase == Phase.DONE, timeout=10)
        assert s.bench.items[-1].status == "sorted:motors"
        assert len(s.world.items(status="sorted:motors")) == 3 and chats(s, "Sorting them too")


async def test_a_missing_part_seen_again_keeps_its_id(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        s.world.set_status("motor_01", "missing", "test: not seen once")
        await o._reconcile("routine check")
        assert s.world.get("motor_01").status == "unsorted"
        assert len(s.world.items(kind="motor")) == 2  # no duplicate motor_03
        assert chats(s, "Found motor_01 again")


async def test_the_hand_prompt_is_said_once_per_delivery(tmp_path, monkeypatch):
    import app.orchestrator as orchestrator_module

    monkeypatch.setattr(orchestrator_module, "REPEAT_WINDOW_S", 0.0)  # test the once-per-delivery rule alone
    async with running(tmp_path, delay=0.02) as s:
        o = s.orchestrator
        s.bench.hand_pixel = None  # no hand found: every hand-over attempt fails with no_hand
        await o.on_command("agree", "button")
        await until(lambda: o.stack.top().cursor.get("done", 0) >= 1)
        await o.on_command("pass me the screwdriver", "text")
        await until(lambda: o.question is not None, timeout=10)  # first try, one retry, then it asks
        await o.on_command("ready, my hand is open", "button")  # the choice button's text -> another attempt
        await until(lambda: o.question is not None, timeout=10)
        assert len(chats(s, "Hold your open hand out")) == 1
        s.bench.hand_pixel = (520, 330)
        await o.on_command("ready, my hand is open", "button")
        await until(lambda: s.world.get("tool_01").status == "handed_to_human", timeout=10)
        assert len(chats(s, "Hold your open hand out")) == 1


async def test_the_robot_never_repeats_a_sentence_within_seconds(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        o._say("Same thing.")
        o._say("Same thing.")
        o._say("Something else.")
        assert len(chats(s, "Same thing.")) == 1 and len(chats(s, "Something else.")) == 1


async def test_interrupted_again_and_again_counts_as_a_failure(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await o.on_command("stop", "text")  # freeze the loop; drive _after_result directly
        frame = o.stack.top()
        failed = {"success": False, "code": "error", "message": "x", "holding": None, "retry_helps": False}
        args = {"target": {"box_2d": [1, 2, 3, 4]}, "label": "motor_01"}
        o._after_result(frame, "pick_part", args, failed, True, None)
        o._after_result(frame, "pick_part", args, failed, True, None)
        assert o.question is None and frame.attempts == 0  # twice: just re-check
        o._after_result(frame, "pick_part", args, failed, True, None)
        assert o.question is not None  # the third time it stops looping and asks



async def test_any_text_answers_an_open_question_and_numbers_pick_a_choice(tmp_path):
    async with running(tmp_path) as s:
        o = s.orchestrator
        await o.on_command("agree", "button")
        await o.on_command("stop", "text")
        o._open_question("Try again?", ["try again", "skip this part"])
        assert (await o.on_command("2", "text"))["kind"] == "answer"
        assert o.question is None and o.inbox[-1]["text"] == "skip this part"
        o._open_question("Which one?", ["the left one"])
        assert (await o.on_command("?", "text"))["kind"] == "answer" and o.question is None
