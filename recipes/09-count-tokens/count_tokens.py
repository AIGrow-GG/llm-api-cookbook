"""Count the tokens of a prompt before sending it, and say how far to trust the number.

LLM_BASE_URL=... LLM_API_KEY=... python count_tokens.py "some text" [model]
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

from anthropic import Anthropic, APIStatusError
from openai import APIStatusError as OpenAIStatusError
from openai import OpenAI


@dataclass(frozen=True)
class Count:
    tokens: int
    source: Literal["maker", "learned", "guess"]


@dataclass
class Counter:
    """Asks the maker's own endpoint. Without one, estimates from the answers already received."""

    anthropic: Anthropic
    openai: OpenAI
    tokens_per_byte: dict[str, float] = field(default_factory=dict)

    def count(self, model: str, system: str, prompt: str) -> Count:
        try:
            if "claude" in model:
                messages: Any = [{"role": "user", "content": prompt}]
                counted = self.anthropic.messages.count_tokens(model=model, system=system, messages=messages)
            else:
                counted = self.openai.responses.input_tokens.count(
                    model=model, instructions=system, input=prompt
                )
            return Count(counted.input_tokens, "maker")
        except (APIStatusError, OpenAIStatusError) as error:
            if error.status_code not in (404, 405, 501):  # a gateway without that endpoint
                raise
        # Bytes and not characters: a Chinese character is one or two tokens, and three bytes.
        size = len((system + prompt).encode())
        if model in self.tokens_per_byte:
            return Count(round(size * self.tokens_per_byte[model]), "learned")
        return Count(-(-size // 3), "guess")

    def learn(self, model: str, system: str, prompt: str, billed: int) -> None:
        """Call it with the prompt tokens of each answer: cache reads and writes included."""
        ratio = billed / len((system + prompt).encode())
        self.tokens_per_byte[model] = 0.7 * self.tokens_per_byte.get(model, ratio) + 0.3 * ratio


def fits(count: Count, max_tokens: int, window: int) -> bool:
    """Leave room for the answer, and more room when the count is an estimate."""
    margin = {"maker": 1.02, "learned": 1.15, "guess": 1.5}[count.source]
    return count.tokens * margin + max_tokens <= window


def main() -> None:
    text = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    counter = Counter(Anthropic(base_url=base, api_key=key), OpenAI(base_url=f"{base}/v1", api_key=key))
    print(counter.count(model, "Answer in one sentence.", text))


if __name__ == "__main__":
    main()
