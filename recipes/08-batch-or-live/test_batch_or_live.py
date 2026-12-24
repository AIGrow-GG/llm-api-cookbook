import pytest
from batch_or_live import Job, Price, batch_chat, batch_claude, compare

OPUS_5_6 = Price(input=4, cache_write=5, cache_read=0.20, output=20)  # list price, 24 December 2026
PROMPTS = {name: "Hi" for name in "abcdef"}
OUTCOMES = {"b": "expired", "c": "errored", "d": "invalid", "e": "cut", "f": "refused"}


def test_a_long_shared_prompt_is_cheaper_live_with_a_cache():
    cost = compare(Job(requests=1000, shared=10_000, own=200, output=300), OPUS_5_6)
    assert {way: round(usd, 2) for way, usd in cost.items()} == {
        "live": 46.80,
        "live, cached": 8.85,
        "batch, no hit": 23.40,
        "batch, every hit": 4.42,
    }


def test_without_a_shared_part_the_batch_is_half():
    cost = compare(Job(requests=1000, shared=0, own=2_000, output=300), OPUS_5_6)
    assert cost["batch, no hit"] == cost["live"] / 2 == cost["live, cached"] / 2


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_results_are_matched_by_name_and_sorted_by_what_to_do_next(stub, side):
    stub.options(batch_outcomes=OUTCOMES)
    if side == "claude":
        out = batch_claude(stub.anthropic, "claude-haiku-5-5", PROMPTS, every=0.01)
    else:
        out = batch_chat(stub.openai, "gpt-6-luna", PROMPTS, every=0.01)
    assert out.done == {"a": "ok"}
    assert sorted(out.send_again) == ["b", "c"]
    assert out.fix_first["d"] == "invalid" and out.fix_first["e"] in (
        "ended with max_tokens",
        "ended with length",
    )
    assert out.fix_first["f"] in ("ended with refusal", "ended with content_filter")


def test_a_refused_file_is_an_error_and_not_a_list_to_send_again(stub):
    stub.options(batch_refused=True)
    with pytest.raises(ValueError, match="Line 1 is not JSON"):
        batch_chat(stub.openai, "gpt-6-luna", PROMPTS, every=0.01)
