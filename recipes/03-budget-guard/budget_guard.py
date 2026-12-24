"""A budget per user that holds when twenty requests arrive together.

LLM_BASE_URL=... LLM_API_KEY=... python budget_guard.py [model]
"""

import math
import os
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic
from openai import OpenAI

# Amounts are whole millionths of a dollar, because sums of floats drift.
# One statement checks and takes. Two statements would let two requests pass on the same money.
RESERVE = """
UPDATE budgets SET held = held + :amount
WHERE user_id = :user_id AND spent + held + :amount <= cap
"""
SETTLE = """
UPDATE budgets SET held = held - :held, spent = spent + :actual WHERE user_id = :user_id
"""


class OverBudget(Exception):
    pass


@dataclass(frozen=True)
class Price:
    """USD per million tokens, which is also millionths of a dollar per token."""

    input: float
    output: float

    def of(self, input_tokens: int, output_tokens: int) -> int:
        return math.ceil(input_tokens * self.input + output_tokens * self.output)


@dataclass
class Receipt:
    actual: int


class Budget:
    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()  # one connection cannot be used by two threads at once
        self.run(
            "CREATE TABLE IF NOT EXISTS budgets (user_id TEXT PRIMARY KEY, cap INTEGER NOT NULL,"
            " spent INTEGER NOT NULL DEFAULT 0, held INTEGER NOT NULL DEFAULT 0)"
        )

    def run(self, sql: str, **values: str | int) -> sqlite3.Cursor:
        with self.lock:
            return self.db.execute(sql, values)

    def allow(self, user_id: str, usd: float) -> None:
        self.run(
            "INSERT INTO budgets (user_id, cap) VALUES (:user_id, :cap)"
            " ON CONFLICT (user_id) DO UPDATE SET cap = excluded.cap",
            user_id=user_id,
            cap=round(usd * 1e6),
        )

    def spent(self, user_id: str) -> float:
        row = self.run("SELECT spent FROM budgets WHERE user_id = :user_id", user_id=user_id).fetchone()
        return row[0] / 1e6

    @contextmanager
    def spend(self, user_id: str, worst: int) -> Iterator[Receipt]:
        """Hold the worst case, run the request, then charge what it really cost."""
        if self.run(RESERVE, user_id=user_id, amount=worst).rowcount == 0:
            raise OverBudget(f"{user_id} cannot spend up to ${worst / 1e6:.6f} more")
        receipt = Receipt(actual=worst)  # no usage came back: assume the worst
        try:
            yield receipt
        except Exception as error:
            status = getattr(error, "status_code", None) or 0
            if 400 <= status < 500 or status == 529:
                receipt.actual = 0  # refused before an answer started. After a 500 or a 504, who knows
            raise
        finally:
            self.run(SETTLE, user_id=user_id, held=worst, actual=receipt.actual)


# A model call returns the text, the input tokens and the output tokens.
Call = Callable[[str, int], tuple[str, int, int]]


def claude(client: Anthropic, model: str) -> Call:
    client = client.with_options(max_retries=0)  # one hold pays for one request

    def call(prompt: str, max_tokens: int) -> tuple[str, int, int]:
        message = client.messages.create(
            model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return text, message.usage.input_tokens, message.usage.output_tokens

    return call


def chat(client: OpenAI, model: str) -> Call:
    client = client.with_options(max_retries=0)

    def call(prompt: str, max_tokens: int) -> tuple[str, int, int]:
        answer: Any = client.chat.completions.create(
            model=model, max_completion_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        return (
            answer.choices[0].message.content or "",
            answer.usage.prompt_tokens,
            answer.usage.completion_tokens,
        )

    return call


def ask(budget: Budget, user_id: str, call: Call, price: Price, prompt: str, max_tokens: int) -> str:
    # No token is shorter than a byte, so this is never too low, in any language. Recipe 09 comes closer.
    worst = price.of(len(prompt.encode()) + 50, max_tokens)
    with budget.spend(user_id, worst) as receipt:
        text, input_tokens, output_tokens = call(prompt, max_tokens)
        receipt.actual = price.of(input_tokens, output_tokens)
    return text


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    if "claude" in model:
        call = claude(Anthropic(base_url=base, api_key=key), model)
    else:
        call = chat(OpenAI(base_url=f"{base}/v1", api_key=key), model)
    budget, price = Budget(), Price(input=0.10, output=0.50)  # put your model's prices here
    budget.allow("ada", usd=0.0006)
    for number in range(1, 6):
        try:
            print(ask(budget, "ada", call, price, f"Name river number {number} of Europe by length.", 500))
        except OverBudget as refusal:
            print("Refused:", refusal)
        print(f"  spent ${budget.spent('ada'):.6f}")


if __name__ == "__main__":
    main()
