"""Planner pieces without the network: turn rules, the budget, Gemini parsing with a fake client."""

import asyncio
import json
import time
from pathlib import Path

import pytest
from google.genai import types

from app.contracts import EventBus
from app.planner import (
    Budget,
    BudgetExceeded,
    Planner,
    PlannerContext,
    PlannerError,
    ToolCall,
    enforce_turn_rules,
    parse_kind,
    rules_turn,
    state_text,
)

SETTINGS = {"model": "test-model", "thinking_level": "low", "max_output_tokens": 256, "demo": {"max_items": 5},
            "budget": {"price_in_per_m": 2.0, "price_out_per_m": 10.0, "session_usd": 1.0, "total_usd": 5.0,
                       "min_interval_s": 0.0, "max_calls_per_min": 100, "call_timeout_s": 2}}


def context(**overrides) -> PlannerContext:
    base = dict(phase="SORTING", top={"id": "f1", "kind": "SORT_KIT", "label": "SORT_KIT (0/2)", "status": "active",
                                      "args": {}, "cursor": {"done": 0, "total": 2}, "attempts": 0, "source_text": ""},
                paused=[], inventory=[{"id": "motor_01", "kind": "motor", "status": "unsorted", "box_2d": [10, 20, 30, 40]}],
                holding=None, bins=["motors", "wheels", "tools"], recent=[], inbox=[], question=None)
    base.update(overrides)
    return PlannerContext(**base)


# ---- turn rules ----------------------------------------------------------------------------


def test_one_motion_per_turn_app_tools_first():
    calls = enforce_turn_rules([
        ToolCall("pick_part", {"label": "a"}), ToolCall("say", {"text": "hi"}), ToolCall("place_in_bin", {"bin": "x"}),
        ToolCall("push_task", {}), ToolCall("say", {"text": "again"}),
    ])
    assert [c.name for c in calls] == ["say", "push_task", "pick_part", "place_in_bin"]
    assert calls[2].error is None and calls[3].error == "one motion per turn"


def test_stop_and_unknown_tools_are_rejected():
    calls = enforce_turn_rules([ToolCall("stop_arm"), ToolCall("get_state"), ToolCall("fly")])
    assert all(c.error for c in calls)


def test_model_never_gets_stop_arm():
    planner = Planner(SETTINGS, EventBus(), client=object(), budget=Budget(SETTINGS, Path("/nonexistent/u.json")))
    names = {d.name for d in planner.turn_config.tools[0].function_declarations}
    assert not names & {"stop_arm", "get_state", "deliver_to_hand"}  # hand-overs are code steps (§5.9)
    assert {"pick_part", "place_in_bin", "park_arm", "push_task", "complete_task", "ask_user", "say", "update_item"} <= names


# ---- state block ---------------------------------------------------------------------------


def test_state_text_has_every_section_and_flags_interrupts():
    text = state_text(context(
        recent=[{"tool": "pick_part", "args": {"label": "motor_01"}, "message": "Failed: x.", "interrupted": True}],
        inbox=[{"text": "pass me a motor", "source": "voice"}],
        question={"id": "q1", "text": "Try again?", "choices": ["try again"]},
    ))
    for heading in ("PHASE:", "TOP FRAME:", "HOLDING:", "BINS:", "INVENTORY", "RECENT RESULTS", "NEW MESSAGES:", "OPEN QUESTION:"):
        assert heading in text
    assert "motor_01 motor unsorted [10, 20, 30, 40]" in text
    assert "INTERRUPTED" in text and "pass me a motor" in text


# ---- rules planner -------------------------------------------------------------------------


def test_rules_pick_the_next_unsorted_part():
    calls = rules_turn(context())
    assert calls == [ToolCall("pick_part", {"target": {"box_2d": [10, 20, 30, 40]}, "label": "motor_01"})]


def test_rules_push_a_delivery_for_a_request():
    calls = rules_turn(context(inbox=[{"text": "Can you pass me the screwdriver?", "source": "voice"}]))
    assert calls[0].name == "push_task" and calls[0].args["args"] == {"kind": "tool"}


def test_rules_skip_answer_marks_the_item_missing():
    calls = rules_turn(context(inbox=[{"text": "skip this part", "answer_to": "I couldn't...", "context": {"item": "motor_01"}}]))
    assert calls == [ToolCall("update_item", {"id": "motor_01", "status": "missing", "reason": "skipped by the person"})]


def test_rules_request_typed_while_a_question_is_open_is_not_dropped():
    calls = rules_turn(context(inbox=[{"text": "pass me a wheel", "answer_to": "Try again?", "context": {}}]))
    assert calls[0].name == "push_task" and calls[0].args["args"] == {"kind": "wheel"}


@pytest.mark.parametrize("text,kind", [("pass me a yellow motor", "motor"), ("two wheels", "wheel"),
                                        ("the screwdriver", "tool"), ("a board", None)])
def test_parse_kind(text, kind):
    assert parse_kind(text) == kind


# ---- budget --------------------------------------------------------------------------------


def usage(prompt, out, thoughts=0):
    return types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt, candidates_token_count=out, thoughts_token_count=thoughts)


def test_budget_costs_caps_and_persists(tmp_path):
    path = tmp_path / "usage.json"
    budget = Budget(SETTINGS, path)
    cost = budget.record(usage(1_000_000, 50_000, 50_000))  # $2 in + $1 out
    assert cost == pytest.approx(3.0)
    assert budget.exhausted()  # over the $1 session cap
    with pytest.raises(BudgetExceeded):
        asyncio.run(budget.acquire())
    again = Budget({"budget": {**SETTINGS["budget"], "session_usd": 10}}, path)  # a new run on the same machine
    assert again.session_usd == 0 and again.total_usd == pytest.approx(3.0)
    again.record(usage(0, 250_000))  # +$2.50 -> $5.50 total, over the $5 total cap
    assert "total budget" in again.exhausted()


async def test_budget_spaces_calls(tmp_path):
    budget = Budget({"budget": {**SETTINGS["budget"], "min_interval_s": 0.2}}, tmp_path / "u.json")
    start = time.monotonic()
    await budget.acquire()
    await budget.acquire()
    assert time.monotonic() - start >= 0.19


# ---- Gemini planner with a fake client ------------------------------------------------------


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def generate_content(self, *, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)
        self.aio = self


def function_response(*calls, text=None, prompt=4000, out=300):
    parts = [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in calls]
    if text:
        parts.append(types.Part(text=text))
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
                                         usage_metadata=usage(prompt, out))


def json_response(data):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=json.dumps(data))]))],
                                         usage_metadata=usage(1500, 120))


def gemini(tmp_path, responses, **settings):
    client = FakeClient(responses)
    merged = {**SETTINGS, **settings}
    return Planner(merged, EventBus(), client=client, budget=Budget(merged, tmp_path / "usage.json")), client


async def test_turn_sends_state_and_image_and_enforces_rules(tmp_path):
    planner, client = gemini(tmp_path, [function_response(
        ("say", {"text": "Sorting the motor."}),
        ("pick_part", {"target": {"box_2d": [10, 20, 30, 40]}, "label": "motor_01"}),
        ("place_in_bin", {"bin": "motors"}),
    )])
    calls = await planner.turn(context(scene_jpeg=b"\xff\xd8fake"))
    assert [c.name for c in calls] == ["say", "pick_part", "place_in_bin"]
    assert calls[2].error == "one motion per turn"
    request = client.models.requests[0]
    parts = request["contents"][0].parts
    assert "TOP FRAME:" in parts[0].text and parts[1].inline_data.mime_type == "image/jpeg"
    assert parts[-1].text == "Decide the next step for the top frame."
    assert request["model"] == "test-model" and planner.calls == 1
    assert planner.budget.session_usd == pytest.approx(4000 * 2e-6 + 300 * 1e-5)


async def test_plain_text_reply_becomes_one_say(tmp_path):
    planner, _ = gemini(tmp_path, [function_response(text="All good here.")])
    assert await planner.turn(context()) == [ToolCall("say", {"text": "All good here."})]


async def test_api_error_raises_planner_error(tmp_path):
    planner, _ = gemini(tmp_path, [RuntimeError("503 overloaded")])
    with pytest.raises(PlannerError):
        await planner.turn(context())


async def test_budget_exhausted_falls_back_to_rules_without_calling(tmp_path):
    planner, client = gemini(tmp_path, [])
    planner.budget.session_usd = 99
    calls = await planner.turn(context())
    assert calls[0].name == "pick_part" and client.models.requests == []


async def test_hybrid_uses_rules_for_turns(tmp_path):
    planner, client = gemini(tmp_path, [])
    planner.mode = "hybrid"
    assert (await planner.turn(context()))[0].name == "pick_part" and client.models.requests == []


async def test_detect_items_cleans_boxes(tmp_path):
    planner, client = gemini(tmp_path, [json_response({"items": [
        {"kind": "motor", "box_2d": [100, 200, 150, 260]},
        {"kind": "wheel", "box_2d": [-5, 10, 1200, 90]},   # clamped to 0-1000
        {"kind": "cable", "box_2d": [1, 2, 3, 4]},          # not a kind we sort
        {"kind": "tool", "box_2d": [500, 500, 400, 600]},   # inverted
    ]})])
    items = await planner.detect_items(b"\xff\xd8")
    assert items == [{"kind": "motor", "box_2d": [100, 200, 150, 260]}, {"kind": "wheel", "box_2d": [0, 10, 1000, 90]}]
    assert client.models.requests[0]["config"].response_mime_type == "application/json"
    assert not client.models.requests[0]["config"].tools


async def test_propose_contract_falls_back_on_error(tmp_path):
    planner, _ = gemini(tmp_path, [RuntimeError("down")])
    contract = await planner.propose_contract(None, [], "I'm wiring on the right")
    assert contract["agreed"] is False and contract["robot_scope"] and contract["hooks"]


async def test_contract_hooks_come_from_code_not_the_model(tmp_path):
    from app.planner import HOOKS

    planner, _ = gemini(tmp_path, [json_response({"robot_scope": "Sort parts.", "human_scope": "Build", "hooks": ["juggle"]})])
    contract = await planner.propose_contract(None, [], "")
    assert contract["hooks"] == list(HOOKS) and contract["robot_scope"] == "Sort parts."


def test_rules_start_a_delivery_with_a_pick():
    deliver = {"id": "f2", "kind": "DELIVER_PART", "label": "DELIVER_PART(motor)", "status": "active",
               "args": {"kind": "motor"}, "cursor": {}, "attempts": 0, "source_text": "pass me a motor"}
    calls = rules_turn(context(top=deliver))
    assert calls == [ToolCall("pick_part", {"target": {"box_2d": [10, 20, 30, 40]}, "label": "motor_01"})]
