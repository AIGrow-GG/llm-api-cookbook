import anthropic
import pytest
from count_tokens import Count, Counter, fits


@pytest.fixture
def counter(stub):
    return Counter(stub.anthropic, stub.openai)


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "gpt-6-luna"])
def test_asks_the_maker(stub, counter, model):
    assert counter.count(model, "s" * 40, "p" * 400) == Count(110, "maker")
    assert len(stub.log()) == 1


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "gpt-6-luna"])
def test_without_the_endpoint_it_guesses_then_learns(stub, counter, model):
    stub.options(count_endpoints=False)
    assert counter.count(model, "", "p" * 400) == Count(134, "guess")
    counter.learn(model, "", "p" * 400, billed=100)
    assert counter.count(model, "", "p" * 800) == Count(200, "learned")
    assert counter.count("another-model", "", "p" * 400).source == "guess"


def test_other_errors_are_not_swallowed(stub, counter):
    counter.anthropic = anthropic.Anthropic(base_url="http://127.0.0.1:1", api_key="stub", max_retries=0)
    with pytest.raises(anthropic.APIConnectionError):
        counter.count("claude-haiku-5-5", "", "hello")


def test_fits_leaves_more_room_for_a_guess():
    assert fits(Count(90_000, "maker"), 8_000, 100_000)
    assert not fits(Count(90_000, "learned"), 8_000, 100_000)
    assert not fits(Count(70_000, "guess"), 8_000, 100_000)
