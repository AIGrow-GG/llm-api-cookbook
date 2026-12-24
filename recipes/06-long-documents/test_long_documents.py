from concurrent.futures import ThreadPoolExecutor

import pytest
from long_documents import ask_all, chat, claude
from openai import BadRequestError

DOCUMENT = "word " * 16_000  # 20,000 stub tokens
QUESTIONS = [f"Question {n}?" for n in range(8)]
OPUS_5_6 = {"input": 4, "write": 5, "read": 0.20}  # USD per million tokens, 24 December 2026


def make(stub, side: str):
    if side == "claude":
        return claude(stub.anthropic, "claude-opus-5-6", DOCUMENT)
    return chat(stub.openai, "gpt-6.2-sol", DOCUMENT)


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_the_document_is_paid_in_full_once(stub, side):
    stub.options(delay=0.2)
    replies = ask_all(make(stub, side), QUESTIONS)
    assert [reply.from_cache > 19_000 for reply in replies] == [False] + [True] * 7


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_all_at_once_pays_for_it_every_time(stub, side):
    stub.options(delay=0.4)
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(make(stub, side), QUESTIONS))
    assert all(reply.from_cache == 0 for reply in replies)


def test_an_older_model_refuses_the_marker_and_caches_by_itself(stub):
    replies = ask_all(chat(stub.openai, "gpt-5.5", DOCUMENT), QUESTIONS)
    assert [reply.from_cache > 19_000 for reply in replies] == [False] + [True] * 7
    assert [entry["status"] for entry in stub.log()] == [400] + [200] * 8  # refused once, then left out


def test_a_server_that_refuses_the_marker_of_a_new_model(stub):
    """The answers arrive, and the numbers show that the document is not read from the cache."""
    stub.options(cache_breakpoints=False)
    ask = chat(stub.openai, "gpt-6-luna", DOCUMENT)
    with ThreadPoolExecutor(8) as pool:  # all at once: each one may be refused, none may fail
        replies = list(pool.map(ask, QUESTIONS))
    assert all(reply.whole and reply.from_cache == 0 for reply in [*replies, *ask_all(ask, ["Another?"])])


def test_another_refusal_is_an_error(stub):
    stub.script({"status": 400, "error": {"type": "invalid_request_error", "message": "Too long."}})
    with pytest.raises(BadRequestError, match="Too long"):
        chat(stub.openai, "gpt-6-luna", DOCUMENT)("Hi?")
    assert len(stub.log()) == 1


def test_no_questions_no_requests(stub):
    assert ask_all(make(stub, "claude"), []) == []
    assert stub.log() == []


@pytest.mark.parametrize("side", ["claude", "chat"])
def test_a_cut_answer_says_so(stub, side):
    stub.script({"text": "half an", "stop": "length"}, {"text": "a whole one"})
    assert [reply.whole for reply in ask_all(make(stub, side), QUESTIONS[:2])] == [False, True]


def test_the_bill_in_the_readme(stub):
    """Eight questions on 20,000 tokens, at the list price of Claude Opus 5.6."""
    stub.options(delay=0.2)

    def usd(plain: int, written: int, read: int) -> float:
        return (plain * OPUS_5_6["input"] + written * OPUS_5_6["write"] + read * OPUS_5_6["read"]) / 1e6

    ask_all(make(stub, "claude"), QUESTIONS)
    bill = sum(
        usd(u["input_tokens"], u["cache_creation_input_tokens"], u["cache_read_input_tokens"])
        for u in (entry["usage"] for entry in stub.log())
    )
    document = stub.log()[0]["usage"]["cache_creation_input_tokens"]
    no_cache = usd(8 * document, 0, 0)
    all_at_once = usd(0, 8 * document, 0)
    assert bill == pytest.approx(0.128, abs=0.001)
    assert no_cache == pytest.approx(0.641, abs=0.001)
    assert all_at_once == pytest.approx(0.801, abs=0.001)
