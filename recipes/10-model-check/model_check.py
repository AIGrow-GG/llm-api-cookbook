"""Is the model that answers the one you asked for? Four signs, and what each one is worth.

LLM_BASE_URL=... LLM_API_KEY=... [LLM_REFERENCE_BASE_URL=... LLM_REFERENCE_API_KEY=...] \
    python model_check.py [model] [the same model's id at the reference]
"""

import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic
from openai import OpenAI

# Each has one right answer, and small models miss some of them. Write your own: a public list gets learned.
QUESTIONS = {
    "How many letters r are in 'strawberry refrigerator carrier'? Reply with the number only.": "10",
    "What is 48271 * 7919? Reply with the number only.": "382258049",
    "What day of the week was 14 March 1879? Reply with the day only.": "friday",
    "What is the determinant of [[2,7,1],[8,2,8],[1,8,2]]? Reply with the number only.": "-114",
}


@dataclass(frozen=True)
class Reply:
    model: str
    text: str
    prompt_tokens: int


Ask = Callable[[str], Reply]


@dataclass(frozen=True)
class Profile:
    names: frozenset[str]
    prompt_tokens: tuple[int, ...]
    right: int


def claude(client: Anthropic, model: str) -> Ask:
    def ask(prompt: str) -> Reply:
        message = client.messages.create(
            model=model, max_tokens=8000, messages=[{"role": "user", "content": prompt}]
        )
        usage = message.usage
        total = (
            usage.input_tokens
            + (usage.cache_creation_input_tokens or 0)
            + (usage.cache_read_input_tokens or 0)
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return Reply(message.model, text, total)

    return ask


def chat(client: OpenAI, model: str) -> Ask:
    def ask(prompt: str) -> Reply:
        completion: Any = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}]
        )
        text = completion.choices[0].message.content or ""
        return Reply(completion.model, text, completion.usage.prompt_tokens)

    return ask


def profile(ask: Ask) -> Profile:
    replies = {question: ask(question) for question in QUESTIONS}
    right = sum(
        QUESTIONS[question] in reply.text.lower().replace(",", "") for question, reply in replies.items()
    )
    return Profile(
        frozenset(reply.model for reply in replies.values()),
        tuple(reply.prompt_tokens for reply in replies.values()),
        right,
    )


def same_name(asked: str, answered: str) -> bool:
    """claude-opus-5.6, claude-opus-5-6 and vendor/claude-opus-5-6-20261020 are one model."""

    def plain(name: str) -> str:
        name = name.lower().split("/")[-1].replace(".", "-")
        return re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", name)

    return plain(asked) == plain(answered)


def compare(asked: str, tested: Profile, reference: Profile | None) -> list[str]:
    """What does not add up. An empty list means nothing was found, not that all is well."""
    found = [f"asked for {asked}, answered by {name}" for name in tested.names if not same_name(asked, name)]
    if reference is None:
        return found
    extra = [a - b for a, b in zip(tested.prompt_tokens, reference.prompt_tokens, strict=True)]
    if len(set(extra)) > 1:
        found.append(f"the same prompts weigh differently {extra}: another tokenizer, so another model")
    elif extra[0] != 0:
        found.append(f"{extra[0]:+} tokens on every prompt: text added or removed before the model")
    if tested.right < reference.right - 1:
        found.append(
            f"{tested.right} right answers against {reference.right}: run it again, then ask the seller"
        )
    return found


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"

    def connect(prefix: str, name: str) -> Ask:
        base = os.environ[f"{prefix}_BASE_URL"].rstrip("/").removesuffix("/v1")
        key = os.environ[f"{prefix}_API_KEY"]
        if "claude" in name:
            return claude(Anthropic(base_url=base, api_key=key), name)
        return chat(OpenAI(base_url=f"{base}/v1", api_key=key), name)

    tested, reference = profile(connect("LLM", model)), None
    print("tested   ", tested)
    if "LLM_REFERENCE_BASE_URL" in os.environ:
        reference = profile(connect("LLM_REFERENCE", sys.argv[2] if len(sys.argv) > 2 else model))
        print("reference", reference)
    problems = compare(model, tested, reference)
    print("\n".join(problems) or "Nothing found.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
