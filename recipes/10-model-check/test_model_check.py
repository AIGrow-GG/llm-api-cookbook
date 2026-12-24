import pytest
from model_check import QUESTIONS, chat, claude, compare, profile, same_name

RIGHT = [{"text": answer} for answer in QUESTIONS.values()]
WRONG = [{"text": "7"} for _ in QUESTIONS]


def check(stub, steps: list[dict], side: str = "claude") -> list[str]:
    model = "claude-opus-5-6" if side == "claude" else "gpt-6.2-sol"
    ask = claude(stub.anthropic, model) if side == "claude" else chat(stub.openai, model)
    stub.script(*RIGHT)
    reference = profile(ask)
    stub.script(*steps)
    return compare(model, profile(ask), reference)


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_the_same_model_twice(stub, side):
    assert check(stub, RIGHT, side) == []


def test_another_name_in_the_answer(stub):
    found = check(stub, [{**step, "model": "claude-haiku-5-5"} for step in RIGHT])
    assert found == ["asked for claude-opus-5-6, answered by claude-haiku-5-5"]


def test_text_added_in_front_of_the_prompt(stub):
    found = check(stub, [{**step, "extra_prompt_tokens": 812} for step in RIGHT])
    assert found == ["+812 tokens on every prompt: text added or removed before the model"]


def test_another_tokenizer(stub):
    found = check(stub, [{**step, "extra_prompt_tokens": n} for n, step in enumerate(RIGHT)])
    assert "another tokenizer" in found[0]


def test_a_smaller_model_under_the_same_name_shows_only_in_the_answers(stub):
    found = check(stub, WRONG)
    assert len(found) == 1 and "0 right answers against 4" in found[0]


def test_without_a_reference_only_the_name_can_be_checked(stub):
    stub.script(*WRONG)
    assert compare("claude-opus-5-6", profile(claude(stub.anthropic, "claude-opus-5-6")), None) == []


@pytest.mark.parametrize(
    ("asked", "answered", "same"),
    [
        ("claude-opus-5.6", "claude-opus-5-6", True),
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001", True),
        ("gpt-6.2-sol", "openai/gpt-6.2-sol-2026-11-02", True),
        ("claude-opus-5-6", "claude-opus-5-5", False),
        ("gpt-6.2-sol", "gpt-6-luna", False),
    ],
)
def test_same_name(asked, answered, same):
    assert same_name(asked, answered) is same
