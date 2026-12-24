import json
from pathlib import Path

import pytest
from anthropic.types import Message
from openai_to_anthropic import to_anthropic, to_chat_completion

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())
WEATHER = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_request(case):
    before = json.dumps(case["openai"])
    assert to_anthropic(case["openai"]) == (case["anthropic"], case["lost"])
    assert json.dumps(case["openai"]) == before


def test_an_unknown_content_part_is_an_error_and_not_a_silent_loss():
    part = {"type": "input_audio", "input_audio": {"data": "", "format": "wav"}}
    with pytest.raises(ValueError, match="input_audio"):
        to_anthropic({"model": "m", "messages": [{"role": "user", "content": [part]}]})


def test_the_answer_reads_like_a_chat_completion(stub):
    stub.script({"text": "Let me look.", "tool_calls": [{"name": "weather", "input": {"city": "Turin"}}]})
    request, _ = to_anthropic(
        {"model": "claude-haiku-5-5", "tools": [WEATHER], "messages": [{"role": "user", "content": "Turin?"}]}
    )
    message = stub.anthropic.messages.create(**request)
    completion = to_chat_completion(message)
    choice = completion.choices[0]
    assert (choice.finish_reason, choice.message.content) == ("tool_calls", "Let me look.")
    assert choice.message.tool_calls and choice.message.tool_calls[0].type == "function"
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Turin"}


def answer(stop_reason: str) -> Message:
    return Message.model_validate(
        {
            "id": "x",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "stop_reason": stop_reason,
            "content": [{"type": "text", "text": "Hi"}],
            "usage": {
                "input_tokens": 50,
                "cache_read_input_tokens": 9000,
                "cache_creation_input_tokens": 100,
                "output_tokens": 5,
            },
        }
    )


def test_prompt_tokens_include_what_the_cache_handled():
    usage = to_chat_completion(answer("end_turn")).usage
    assert usage and usage.prompt_tokens_details
    assert (usage.prompt_tokens, usage.total_tokens) == (9150, 9155)
    assert usage.prompt_tokens_details.cached_tokens == 9000


@pytest.mark.parametrize(
    ("anthropic", "openai"),
    [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("schema_enforcement_failed", "length"),
        ("refusal", "content_filter"),
    ],
)
def test_endings(anthropic, openai):
    assert to_chat_completion(answer(anthropic)).choices[0].finish_reason == openai


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "weather"}}])
def test_a_forced_call_is_reported_where_the_model_refuses_it(stub, choice):
    chat = {"messages": [{"role": "user", "content": "Turin?"}], "tools": [WEATHER], "tool_choice": choice}
    for model, kept in (("claude-opus-5-6", False), ("claude-haiku-5-5", True)):
        request, lost = to_anthropic({"model": model, **chat})
        assert lost == ([] if kept else ["tool_choice"])
        assert (request["tool_choice"]["type"] == "auto") is not kept
        stub.anthropic.messages.create(**request)  # the stub answers 400 to the wrong one


def test_what_would_be_refused_is_an_error_or_reported():
    message = {"role": "function", "name": "weather", "content": "12"}
    with pytest.raises(ValueError, match="function"):
        to_anthropic({"model": "m", "messages": [message]})
    request, lost = to_anthropic({"model": "m", "messages": [], "stop": ["\n", "END"]})
    assert (request["stop_sequences"], lost) == (["END"], ["stop"])
