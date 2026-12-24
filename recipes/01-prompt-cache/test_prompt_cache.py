import pytest
from openai.types import CompletionUsage
from prompt_cache import CacheMeter, Price, ask_chat, ask_claude, mark_history

OPUS_5_6 = Price(plain=4, write=5, read=0.20)  # list price, 24 December 2026
STABLE = "x" * 36_000  # 9,000 stub tokens


def clock(number: int) -> str:
    return f"It is 10:00:{number:02}. The user is Ada."


def test_marker_after_the_part_that_never_changes(stub):
    meter = CacheMeter()
    for number in range(10):
        meter.add(ask_claude(stub.anthropic, "claude-opus-5-6", STABLE, clock(number), "Hi?").usage)
    assert (meter.requests, meter.hits) == (10, 9)
    assert (meter.written, meter.read) == (9_000, 81_000)
    assert meter.cost(OPUS_5_6) == pytest.approx(0.0616, abs=5e-5)
    assert meter.cost_without_cache(OPUS_5_6) == pytest.approx(0.3604, abs=5e-5)


def test_marker_after_a_part_that_changes_costs_more_than_no_cache(stub):
    meter = CacheMeter()
    for number in range(10):
        meter.add(ask_claude(stub.anthropic, "claude-opus-5-6", clock(number) + STABLE, "", "Hi?").usage)
    assert (meter.hits, meter.written) == (0, 90_080)
    assert meter.cost(OPUS_5_6) == pytest.approx(0.4504, abs=5e-5)


def test_openai_breakpoint_and_what_happens_without_it(stub):
    marked, unmarked = CacheMeter(), CacheMeter()
    for number in range(10):
        marked.add(ask_chat(stub.openai, "gpt-6.2-sol", STABLE, clock(number), "Hi?").usage)
        messages = [
            {"role": "system", "content": STABLE},
            {"role": "user", "content": f"{clock(number)} Hi?"},
        ]
        unmarked.add(stub.openai.chat.completions.create(model="gpt-6.2-terra", messages=messages).usage)
    assert marked.hits == 9
    assert unmarked.hits == 0


def test_a_gateway_that_sends_both_kinds_of_usage():
    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 100,
            "completion_tokens": 1,
            "total_tokens": 101,
            "input_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 60},
        }
    )
    meter = CacheMeter()
    meter.add(usage)
    assert (meter.hits, meter.plain, meter.read) == (1, 40, 60)


def test_an_agent_that_adds_more_than_20_blocks(stub):
    def talk(blocks: int) -> list:
        return [{"role": "user", "content": f"note {n}: " + "y" * 400} for n in range(blocks)]

    def hit(messages: list) -> bool:
        message = stub.anthropic.messages.create(model="claude-opus-5-6", max_tokens=10, messages=messages)
        return message.usage.cache_read_input_tokens > 0

    assert not hit(mark_history(talk(10), already_sent=0))
    only_the_end = mark_history(talk(35), already_sent=0)
    assert not hit(only_the_end)

    stub.reset()
    assert not hit(mark_history(talk(10), already_sent=0))
    assert hit(mark_history(talk(35), already_sent=10))


def test_mark_history_leaves_the_original_alone():
    messages = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}]
    mark_history(messages, already_sent=1)
    assert messages == [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}]
