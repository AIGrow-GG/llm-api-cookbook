from typing import Any

import anthropic
import openai
import pytest
from stream_fallback import StreamCut, Switched, Text, chat, claude, stream_with_fallback, trim

QUESTION: Any = [{"role": "user", "content": "Count to six."}]


def run(stub, first="claude", second="chat"):
    sides = {
        "claude": claude(stub.anthropic, "claude-haiku-5-5"),
        "chat": chat(stub.openai, "gpt-6-luna"),
    }
    events = list(stream_with_fallback([("one", sides[first]), ("two", sides[second])], QUESTION))
    text = "".join(event.value for event in events if isinstance(event, Text))
    return text, [event for event in events if isinstance(event, Switched)]


@pytest.mark.parametrize("cut", ["clean", "broken"])
@pytest.mark.parametrize(("first", "second"), [("claude", "chat"), ("chat", "claude")])
def test_a_cut_answer_is_finished_by_the_other_provider(stub, first, second, cut):
    # The second model repeats three words before it goes on, as models do.
    stub.script(
        {"text": "one two three four five six", "cut_after": 5, "cut": cut},
        {"text": "two three four five six"},
    )
    text, switched = run(stub, first, second)
    assert text.startswith("one two three")
    assert text.count("three") == 1
    assert text.endswith("four five six")
    assert len(switched) == 1 and switched[0].kept > 0
    assert stub.log()[1]["body"]["messages"][1]["content"].startswith("one two three")


def test_an_error_before_the_first_word_sends_the_plain_question(stub):
    stub.script({"status": 529, "error": {"type": "overloaded_error"}}, {"text": "one two"})
    text, switched = run(stub)
    assert text == "one two"
    assert switched[0].kept == 0
    assert stub.log()[1]["body"]["messages"] == QUESTION


def test_an_error_inside_the_stream(stub):
    stub.script(
        {"text": "one two three four", "cut_after": 5, "stream_error": "overloaded_error"}, {"text": "four"}
    )
    text, switched = run(stub)
    assert text == "one two threefour"  # nothing repeated, so nothing to trim: the join is the model's
    assert "overloaded" in switched[0].reason


def test_a_spent_limit_moves_on_although_it_is_a_400(stub):
    message = "You have reached your specified API usage limits. You will regain access on 2027-01-01."
    stub.script(
        {"status": 400, "error": {"type": "invalid_request_error", "message": message}}, {"text": "one two"}
    )
    text, switched = run(stub)
    assert text == "one two"
    assert "usage limits" in switched[0].reason


def test_a_wrong_request_fails_at_both_and_the_error_comes_out(stub):
    wrong = {"status": 400, "error": {"type": "invalid_request_error"}}
    stub.script(wrong, wrong)
    with pytest.raises(anthropic.BadRequestError):
        run(stub, first="chat", second="claude")


def test_when_the_last_provider_fails_too_the_error_comes_out(stub):
    stub.script({"text": "one two three", "cut_after": 3}, {"text": "three four", "cut_after": 2})
    with pytest.raises(StreamCut):
        run(stub)


def test_trim_needs_a_real_overlap():
    assert trim("he said a", "a cat sat") == "a cat sat"  # one letter in common is chance
    assert trim("the quick brown fox", "brown fox jumps") == " jumps"


# What the SDKs do with a stream that stops early. The Python half of the table in the README.


def read_claude(stub) -> tuple[str, Any]:
    text, stop = "", None
    for event in stub.anthropic.messages.create(
        model="claude-haiku-5-5", max_tokens=99, messages=QUESTION, stream=True
    ):
        if event.type == "content_block_delta":
            text += event.delta.text
        elif event.type == "message_delta":
            stop = event.delta.stop_reason
    return text, stop


def read_claude_helper(stub) -> tuple[str, Any]:
    with stub.anthropic.messages.stream(model="claude-haiku-5-5", max_tokens=99, messages=QUESTION) as stream:
        message = stream.get_final_message()
    return message.content[0].text, message.stop_reason


def read_chat(stub) -> tuple[str, Any]:
    text, stop = "", None
    for chunk in stub.openai.chat.completions.create(model="gpt-6-luna", messages=QUESTION, stream=True):
        text += chunk.choices[0].delta.content or ""
        stop = chunk.choices[0].finish_reason
    return text, stop


def read_chat_helper(stub) -> tuple[str, Any]:
    with stub.openai.chat.completions.stream(model="gpt-6-luna", messages=QUESTION) as stream:
        choice = stream.get_final_completion().choices[0]
    return choice.message.content, choice.finish_reason


readers = pytest.mark.parametrize("read", [read_claude, read_claude_helper, read_chat, read_chat_helper])
SIX = "one two three four five six"


@readers
def test_sdk_says_nothing_when_a_stream_closes_early(stub, read):
    stub.script({"text": SIX, "cut_after": 4, "cut": "clean"})
    text, stop = read(stub)
    assert text.startswith("one two") and "four" not in text and stop is None  # and no exception


@readers
def test_sdk_raises_when_the_connection_breaks(stub, read):
    stub.script({"text": SIX, "cut_after": 4, "cut": "broken"})
    with pytest.raises((anthropic.APIConnectionError, openai.APIConnectionError)):
        read(stub)


@readers
def test_sdk_raises_an_error_event_without_a_useful_status(stub, read):
    stub.script({"text": SIX, "cut_after": 4, "stream_error": "overloaded_error"})
    with pytest.raises((anthropic.APIError, openai.APIError)) as caught:
        read(stub)
    assert getattr(caught.value, "status_code", None) in (None, 200)
