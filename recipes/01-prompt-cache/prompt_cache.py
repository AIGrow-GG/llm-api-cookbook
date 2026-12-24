"""Prompt caching that hits, and a meter that proves it.

LLM_BASE_URL=... LLM_API_KEY=... python prompt_cache.py [model]
"""

import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from anthropic import Anthropic
from openai import OpenAI


@dataclass(frozen=True)
class Price:
    """USD per million input tokens."""

    plain: float
    write: float
    read: float


@dataclass
class CacheMeter:
    """Adds up what the API says it did with each prompt."""

    requests: int = 0
    hits: int = 0
    plain: int = 0
    written: int = 0
    read: int = 0

    def add(self, usage: Any) -> None:
        if hasattr(usage, "prompt_tokens"):  # OpenAI: the total, and the details are parts of it
            details = usage.prompt_tokens_details
            read = (details and details.cached_tokens) or 0
            written = (details and details.cache_write_tokens) or 0
            plain = usage.prompt_tokens - read - written
        else:  # Anthropic: three separate counts
            read = usage.cache_read_input_tokens or 0
            written = usage.cache_creation_input_tokens or 0
            plain = usage.input_tokens
        self.requests += 1
        self.hits += read > 0
        self.plain += plain
        self.written += written
        self.read += read

    def cost(self, price: Price) -> float:
        return (self.plain * price.plain + self.written * price.write + self.read * price.read) / 1e6

    def cost_without_cache(self, price: Price) -> float:
        return (self.plain + self.written + self.read) * price.plain / 1e6


def ask_claude(client: Anthropic, model: str, stable: str, changing: str, question: str) -> Any:
    return client.messages.create(
        model=model,
        max_tokens=1000,
        system=[
            # The marker goes on the last block that is the same in every request.
            {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}},
            # Dates, names and anything else that changes come after it.
            {"type": "text", "text": changing},
        ],
        messages=[{"role": "user", "content": question}],
    )


def ask_chat(client: OpenAI, model: str, stable: str, changing: str, question: str) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": [
                    # GPT-5.6 and later. Leave the breakpoint out for a server that refuses it.
                    {"type": "text", "text": stable, "prompt_cache_breakpoint": {"mode": "explicit"}},
                    {"type": "text", "text": changing},
                ],
            },
            {"role": "user", "content": question},
        ],
    )


def mark_history(messages: list[Any], already_sent: int) -> list[Any]:
    """Mark the end of a Claude conversation, and the end of what the last request sent.

    The API looks back 20 blocks from a marker. An agent that adds more than that in one turn
    loses its cache, unless the previous end is marked too.
    """
    marked = deepcopy(messages)
    for index in {already_sent - 1, len(marked) - 1} - {-1}:
        message = marked[index]
        if isinstance(message["content"], str):
            message["content"] = [{"type": "text", "text": message["content"]}]
        message["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return marked


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    rules = "\n".join(f"Rule {n}: a ticket of type {n} goes to desk {n % 7}." for n in range(1, 400))
    meter = CacheMeter()
    for number in (12, 57, 208, 391):
        now, question = f"It is {datetime.now():%H:%M:%S}.", f"Which desk takes type {number}? One number."
        if "claude" in model:
            answer = ask_claude(Anthropic(base_url=base, api_key=key), model, rules, now, question)
        else:
            answer = ask_chat(OpenAI(base_url=f"{base}/v1", api_key=key), model, rules, now, question)
        meter.add(answer.usage)
        print(meter)
    if meter.hits == 0:
        sys.exit("No request read from the cache.")


if __name__ == "__main__":
    main()
