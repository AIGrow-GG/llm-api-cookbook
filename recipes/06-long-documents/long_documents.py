"""Many questions on one long document, with the document paid in full once.

LLM_BASE_URL=... LLM_API_KEY=... python long_documents.py document.txt [model]
"""

import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from openai import APIStatusError, OpenAI


@dataclass(frozen=True)
class Reply:
    text: str
    full_price: int  # input tokens billed at the input rate or at the cache write rate
    from_cache: int  # input tokens billed at the cache read rate
    whole: bool  # False when the answer stopped at a limit


Ask = Callable[[str], Reply]


def claude(client: Anthropic, model: str, document: str) -> Ask:
    def ask(question: str) -> Reply:
        message = client.messages.create(
            model=model,
            max_tokens=4000,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {  # the document first, with the marker on it
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": document},
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": question},  # what changes, after it
                    ],
                }
            ],
        )
        usage = message.usage
        text = "".join(block.text for block in message.content if block.type == "text")
        return Reply(
            text,
            usage.input_tokens + (usage.cache_creation_input_tokens or 0),
            usage.cache_read_input_tokens or 0,
            message.stop_reason == "end_turn",
        )

    return ask


def chat(client: OpenAI, model: str, document: str) -> Ask:
    marker: Any = {"prompt_cache_breakpoint": {"mode": "explicit"}}

    def ask(question: str) -> Reply:
        nonlocal marker
        sent = marker
        content: Any = [{"type": "text", "text": document, **sent}, {"type": "text", "text": question}]
        try:
            completion: Any = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": content}]
            )
        except APIStatusError as error:
            if not sent or "prompt_cache_breakpoint" not in str(error):
                raise
            marker = {}  # refused here, by an older model or by the server: what is left is its own cache
            return ask(question)
        usage = completion.usage
        cached = (usage.prompt_tokens_details and usage.prompt_tokens_details.cached_tokens) or 0
        choice = completion.choices[0]
        text = choice.message.content or ""
        return Reply(text, usage.prompt_tokens - cached, cached, choice.finish_reason == "stop")

    return ask


def ask_all(ask: Ask, questions: list[str], at_once: int = 8) -> list[Reply]:
    """One question alone, then the others together.

    The cache can be read only once the first answer has started. Send them all at the same
    moment and every one of them pays for the whole document.
    """
    if not questions:
        return []
    first = ask(questions[0])
    with ThreadPoolExecutor(at_once) as pool:
        return [first, *pool.map(ask, questions[1:])]


def main() -> None:
    document = Path(sys.argv[1]).read_text()
    model = sys.argv[2] if len(sys.argv) > 2 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    if "claude" in model:
        ask = claude(Anthropic(base_url=base, api_key=key), model, document)
    else:
        ask = chat(OpenAI(base_url=f"{base}/v1", api_key=key), model, document)
    questions = ["What is it about?", "Which dates does it name?", "Who is it for?", "What is missing?"]
    for question, reply in zip(questions, ask_all(ask, questions), strict=True):
        print(f"{question} [{reply.full_price} at full price, {reply.from_cache} from the cache]")
        print(f"  {reply.text}{'' if reply.whole else ' [cut]'}\n")


if __name__ == "__main__":
    main()
