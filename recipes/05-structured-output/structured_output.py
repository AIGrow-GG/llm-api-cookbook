"""A long list in JSON that survives an answer cut at max_tokens.

LLM_BASE_URL=... LLM_API_KEY=... python structured_output.py [model]
"""

import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from anthropic import Anthropic
from openai import OpenAI

Json = dict[str, Any]


@dataclass(frozen=True)
class Answer:
    text: str
    stop: Literal["done", "cut", "refused"]


Ask = Callable[[str], Answer]


def claude(client: Anthropic, model: str, schema: Json, max_tokens: int) -> Ask:
    stops = {"max_tokens": "cut", "model_context_window_exceeded": "cut", "end_turn": "done"}

    def ask(prompt: str) -> Answer:
        message: Any = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return Answer(text, stops.get(message.stop_reason, "refused"))  # type: ignore[arg-type]

    return ask


def chat(client: OpenAI, model: str, schema: Json, max_tokens: int) -> Ask:
    stops = {"length": "cut", "stop": "done"}

    def ask(prompt: str) -> Answer:
        completion: Any = client.chat.completions.create(
            model=model,
            max_completion_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
        )
        choice = completion.choices[0]
        stop = "refused" if choice.message.refusal else stops.get(choice.finish_reason, "refused")
        return Answer(choice.message.refusal or choice.message.content or "", stop)  # type: ignore[arg-type]

    return ask


def complete_items(text: str, key: str) -> list[Json]:
    """Every whole object of the array `key`, from JSON that may stop anywhere."""
    decoder, items = json.JSONDecoder(), []
    opening = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
    at = opening.end() if opening else len(text)
    while next_object := re.compile(r"[\s,]*(?=\{)").match(text, at):
        try:
            item, at = decoder.raw_decode(text, next_object.end())
        except json.JSONDecodeError:
            break  # this is the one that was cut
        items.append(item)
    return items


def extract_all(ask: Ask, prompt: str, key: str, rounds: int = 10) -> list[Json]:
    """Ask, keep the whole items, and ask again only for the ones after the last."""
    items: list[Json] = []
    for _ in range(rounds):
        question = prompt
        if items:
            question += f"\n\nThe list already ends with {json.dumps(items[-1])}. Give only what follows it."
        answer = ask(question)
        if answer.stop == "refused":
            raise RuntimeError(f"No usable answer after {len(items)} items: {answer.text[:200]}")
        if answer.stop == "done":
            return items + json.loads(answer.text)[key]  # raises when the server ignored the schema
        found = complete_items(answer.text, key)
        items += found
        if not found:
            raise RuntimeError("Not one item fits. Raise max_tokens: hidden reasoning counts towards it too.")
    raise RuntimeError(f"Still cut after {rounds} rounds and {len(items)} items")


ELEMENTS: Json = {
    "type": "object",
    "properties": {
        "elements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"number": {"type": "integer"}, "symbol": {"type": "string"}},
                "required": ["number", "symbol"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["elements"],
    "additionalProperties": False,
}


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    if "claude" in model:
        ask = claude(Anthropic(base_url=base, api_key=key), model, ELEMENTS, max_tokens=900)
    else:
        ask = chat(OpenAI(base_url=f"{base}/v1", api_key=key), model, ELEMENTS, max_tokens=900)
    items = extract_all(ask, "List chemical elements 1 to 118 in order.", "elements")
    print(f"{len(items)} items, from {items[0]} to {items[-1]}")


if __name__ == "__main__":
    main()
