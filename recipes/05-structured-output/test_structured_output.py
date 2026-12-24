import json

import openai
import pytest
from pydantic import BaseModel, ValidationError
from structured_output import ELEMENTS, chat, claude, complete_items, extract_all

ALL = [{"number": n, "symbol": f"S{n}"} for n in range(1, 41)]


def as_json(items: list) -> str:
    return json.dumps({"elements": items})


def make(stub, side: str, max_tokens: int):
    if side == "claude":
        return claude(stub.anthropic, "claude-haiku-5-5", ELEMENTS, max_tokens)
    return chat(stub.openai, "gpt-6-luna", ELEMENTS, max_tokens)


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_a_cut_list_goes_on_from_the_last_whole_item(stub, side):
    # 40 items weigh 329 tokens and 200 are allowed: the first answer stops inside item 25.
    stub.script({"text": as_json(ALL)}, {"text": as_json(ALL[24:])})
    assert extract_all(make(stub, side, 200), "List them.", "elements") == ALL
    requests = [entry["body"]["messages"][0]["content"] for entry in stub.log()]
    assert len(requests) == 2
    assert '{"number": 24, "symbol": "S24"}' in requests[1]


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_a_refusal_is_not_an_empty_list(stub, side):
    no = "I cannot help with that."
    stub.script({"text": no, "stop": "refusal"} if side == "claude" else {"text": "", "refusal": no})
    with pytest.raises(RuntimeError, match="cannot help"):
        extract_all(make(stub, side, 200), "List them.", "elements")


@pytest.mark.parametrize("text", ["Here is your list: H, He, Li.", '{"items": []}', "[]"])
def test_a_server_that_ignores_the_schema_is_not_an_empty_list(stub, text):
    stub.script({"text": text})
    with pytest.raises((ValueError, KeyError, TypeError)):
        extract_all(make(stub, "chat", 200), "List them.", "elements")


def test_gives_up_when_not_one_item_fits(stub):
    stub.script({"text": as_json(ALL)})
    with pytest.raises(RuntimeError, match="Raise max_tokens"):
        extract_all(make(stub, "claude", 5), "List them.", "elements")
    assert len(stub.log()) == 1


@pytest.mark.parametrize(
    ("text", "whole"),
    [
        ('{"items": [{"a": 1}, {"a": 2}]}', 2),
        ('{"items": [{"a": 1}, {"a": 2', 1),
        ('{"items": [{"a": "}]{"}, {"a": {"b": [1, 2]}}, {"a"', 2),  # brackets inside strings, nesting
        ('{"items": [{"a": 1}], "other": [{"a": 2}]}', 1),  # stops where the array stops
        ('{"items": [', 0),
        ('{"it', 0),
        ("", 0),
    ],
)
def test_complete_items(text, whole):
    assert len(complete_items(text, "items")) == whole


# What the SDK helpers do with the same cut answer. The README quotes these tests.


class Element(BaseModel):
    number: int
    symbol: str


class Elements(BaseModel):
    elements: list[Element]


def test_anthropic_parse_raises_a_validation_error_that_does_not_say_cut(stub):
    stub.script({"text": as_json(ALL)})
    with pytest.raises(ValidationError) as caught:
        stub.anthropic.messages.parse(
            model="claude-haiku-5-5",
            max_tokens=200,
            messages=[{"role": "user", "content": "List them."}],
            output_format=Elements,
        )
    assert "max_tokens" not in str(caught.value)


def test_openai_parse_raises_length_finish_reason_error(stub):
    stub.script({"text": as_json(ALL)})
    with pytest.raises(openai.LengthFinishReasonError):
        stub.openai.chat.completions.parse(
            model="gpt-6-luna",
            max_completion_tokens=200,
            messages=[{"role": "user", "content": "List them."}],
            response_format=Elements,
        )
