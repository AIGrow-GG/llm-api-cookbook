import pytest
from tool_loop import StopRule, Tool, run_chat, run_claude

CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def weather(run=lambda _: "12 degrees"):
    return Tool("weather", "Current weather in a city.", CITY, run)


def call(city: str, **more) -> dict:
    return {"tool_calls": [{"name": "weather", "input": {"city": city}}], **more}


def loop(stub, side: str, tools: list[Tool], rule: StopRule):
    if side == "claude":
        return run_claude(stub.anthropic, "claude-haiku-5-5", tools, "Weather?", rule)
    return run_chat(stub.openai, "gpt-6-luna", tools, "Weather?", rule)


both = pytest.mark.parametrize("side", ["claude", "chat"])


@both
def test_a_normal_run(stub, side):
    stub.script(call("Turin"), {"text": "12 degrees in Turin."})
    outcome = loop(stub, side, [weather()], StopRule())
    assert (outcome.text, outcome.stopped_by, outcome.requests) == ("12 degrees in Turin.", None, 2)


@both
def test_the_same_call_again_and_again(stub, side):
    ran = []
    stub.script(*[call("Turin")] * 3, {"text": "I could not find out."}, *[call("Turin")] * 50)
    outcome = loop(stub, side, [weather(lambda a: ran.append(a) or "Try again.")], StopRule())
    assert outcome.text == "I could not find out."
    assert "same call 3 times" in str(outcome.stopped_by)
    assert (outcome.requests, len(ran)) == (4, 2)
    last = stub.log()[-1]["body"]["tool_choice"]
    assert last == ({"type": "none"} if side == "claude" else "none")


@both
def test_different_calls_stop_at_the_request_limit(stub, side):
    stub.script(*[call(f"City {n}") for n in range(5)], {"text": "Enough."})
    outcome = loop(stub, side, [weather()], StopRule(max_requests=5))
    assert (outcome.text, outcome.stopped_by, outcome.requests) == ("Enough.", "5 requests", 6)


@both
def test_stops_at_the_token_limit(stub, side):
    stub.script(call("Turin", extra_prompt_tokens=900), {"text": "Enough."})
    outcome = loop(stub, side, [weather()], StopRule(max_tokens=500))
    assert (outcome.text, outcome.stopped_by, outcome.requests) == ("Enough.", "500 tokens", 2)


@both
def test_a_tool_that_fails_is_told_to_the_model(stub, side):
    def broken(_):
        raise ValueError("no such city")

    stub.script(call("Atlantis"), {"text": "That city does not exist."})
    assert loop(stub, side, [weather(broken)], StopRule()).stopped_by is None
    assert "ValueError: no such city" in str(stub.log()[1]["body"]["messages"])


@both
def test_parallel_calls_are_all_answered(stub, side):
    two = {"tool_calls": [{"name": "weather", "input": {"city": c}} for c in ("Turin", "Milan")]}
    stub.script(two, {"text": "Both 12."})
    loop(stub, side, [weather()], StopRule())
    messages = stub.log()[1]["body"]["messages"]
    if side == "claude":
        assert [block["type"] for block in messages[-1]["content"]] == ["tool_result", "tool_result"]
    else:
        assert [message["role"] for message in messages[-2:]] == ["tool", "tool"]


@both
def test_a_call_cut_at_max_tokens_is_not_run(stub, side):
    ran = []
    stub.script(call("Tur", stop="max_tokens" if side == "claude" else "length"))
    outcome = loop(stub, side, [weather(lambda a: ran.append(a) or "")], StopRule())
    assert ran == []
    assert outcome.stopped_by in ("max_tokens", "length")
