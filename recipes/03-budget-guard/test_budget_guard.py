from concurrent.futures import ThreadPoolExecutor

import pytest
from budget_guard import Budget, OverBudget, Price, ask, chat, claude

PRICE = Price(input=2, output=10)
PROMPT = "p" * 100  # worst case with max_tokens=100: 150 * 2 + 100 * 10 = 1,300 millionths of a dollar


def outcome(job) -> str:
    try:
        job()
        return "answered"
    except OverBudget:
        return "refused"


def test_twenty_requests_at_once_on_money_for_five(stub):
    stub.options(delay=0.4)
    budget, call = Budget(), claude(stub.anthropic, "claude-haiku-5-5")
    budget.allow("ada", usd=5 * 0.0013)
    with ThreadPoolExecutor(20) as pool:
        jobs = [lambda: ask(budget, "ada", call, PRICE, PROMPT, 100)] * 20
        results = list(pool.map(outcome, jobs))
    assert results.count("answered") == 5
    assert len(stub.log()) == 5
    assert budget.spent("ada") == pytest.approx(5 * 60e-6)  # 25 tokens in, 1 out: the rest went back


def test_the_usual_check_lets_all_twenty_through(stub):
    """Read the total, compare, call, add: what most guards do."""
    stub.options(delay=0.4)
    call, spent, cap = claude(stub.anthropic, "claude-haiku-5-5"), [0], 5 * 60

    def guarded() -> None:
        if spent[0] + 60 > cap:
            raise OverBudget
        call(PROMPT, 100)
        spent[0] += 60

    with ThreadPoolExecutor(20) as pool:
        results = list(pool.map(outcome, [guarded] * 20))
    assert results.count("answered") == 20
    assert spent[0] == 4 * cap


def test_the_hold_covers_a_prompt_in_chinese(stub):
    """A Chinese character can be two tokens: a guess made for English would hold too little."""
    budget, prompt = Budget(), "提示缓存" * 100
    budget.allow("ada", usd=1)
    held = []

    def call(prompt: str, max_tokens: int) -> tuple[str, int, int]:
        held.append(budget.run("SELECT held FROM budgets").fetchone()[0])
        return "ok", 2 * len(prompt), max_tokens

    ask(budget, "ada", call, PRICE, prompt, 100)
    assert held[0] >= budget.spent("ada") * 1e6 == 2 * 400 * 2 + 100 * 10


def test_users_do_not_share_money(stub):
    budget, call = Budget(), chat(stub.openai, "gpt-6-luna")
    budget.allow("ada", usd=0.0013)
    budget.allow("bob", usd=0.0001)
    assert ask(budget, "ada", call, PRICE, PROMPT, 100) == "ok"
    with pytest.raises(OverBudget):
        ask(budget, "bob", call, PRICE, PROMPT, 100)
    with pytest.raises(OverBudget):
        ask(budget, "a stranger", call, PRICE, PROMPT, 100)


def test_a_refused_request_costs_nothing_and_a_lost_one_costs_the_worst(stub):
    budget, call = Budget(), claude(stub.anthropic, "claude-haiku-5-5")
    budget.allow("ada", usd=1)
    stub.script({"status": 529, "error": {"type": "overloaded_error"}})
    with pytest.raises(Exception, match="overloaded"):
        ask(budget, "ada", call, PRICE, PROMPT, 100)
    assert budget.spent("ada") == 0

    def lost(prompt: str, max_tokens: int):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        ask(budget, "ada", lost, PRICE, PROMPT, 100)
    assert budget.spent("ada") == pytest.approx(0.0013)


@pytest.mark.parametrize("make", [claude, chat])
def test_a_gateway_timeout_costs_the_worst_and_is_sent_once(stub, make):
    client = stub.anthropic if make is claude else stub.openai
    budget, call = Budget(), make(client.with_options(max_retries=2), "claude-haiku-5-5")
    budget.allow("ada", usd=1)
    stub.script(*[{"status": 504, "error": {"type": "timeout_error"}}] * 3)
    with pytest.raises(Exception, match="504"):
        ask(budget, "ada", call, PRICE, PROMPT, 100)
    assert len(stub.log()) == 1
    assert budget.spent("ada") == pytest.approx(0.0013)
