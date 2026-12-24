"""Move to a second provider in the middle of a stream, and keep what the reader already has.

LLM_BASE_URL=... LLM_API_KEY=... LLM_FALLBACK_BASE_URL=... LLM_FALLBACK_API_KEY=... \
    python stream_fallback.py [model] [fallback model]
"""

import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from anthropic import Anthropic
from openai import OpenAI

CONTINUE = (
    "Your answer was cut off. Continue from the exact character where it stops. "
    "Do not repeat any of it and do not comment on the interruption."
)

Stream = Callable[[list[Any]], Iterator[str]]


@dataclass(frozen=True)
class Text:
    value: str


@dataclass(frozen=True)
class Switched:
    provider: str
    reason: str
    kept: int  # characters already delivered


class StreamCut(Exception):
    """The connection closed politely, but the answer never said it was finished."""


def claude(client: Anthropic, model: str, max_tokens: int = 4000) -> Stream:
    def stream(messages: list[Any]) -> Iterator[str]:
        finished = False
        with client.messages.create(
            model=model, max_tokens=max_tokens, messages=messages, stream=True
        ) as events:
            for event in events:
                if event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield event.delta.text
                finished = finished or event.type == "message_stop"
        if not finished:
            raise StreamCut("no message_stop")

    return stream


def chat(client: OpenAI, model: str) -> Stream:
    def stream(messages: list[Any]) -> Iterator[str]:
        finished = False
        with client.chat.completions.create(model=model, messages=messages, stream=True) as chunks:
            for chunk in chunks:
                for choice in chunk.choices:  # the usage chunk has none
                    if choice.delta.content:
                        yield choice.delta.content
                    finished = finished or choice.finish_reason is not None
        if not finished:
            raise StreamCut("no finish_reason")

    return stream


def stream_with_fallback(
    providers: Sequence[tuple[str, Stream]], messages: list[Any]
) -> Iterator[Text | Switched]:
    sent = ""
    for position, (_, stream) in enumerate(providers):
        try:
            if sent:
                resumed = [{"role": "assistant", "content": sent}, {"role": "user", "content": CONTINUE}]
                source = without_overlap(sent, stream([*messages, *resumed]))
            else:
                source = stream(messages)
            for piece in source:
                sent += piece
                yield Text(piece)
            return
        except Exception as error:
            # A 400 moves on too: a spent limit arrives as one, and so does a prompt too long for this model.
            if position == len(providers) - 1:
                raise
            yield Switched(providers[position + 1][0], f"{type(error).__name__}: {error}", len(sent))


def without_overlap(sent: str, source: Iterator[str], window: int = 80) -> Iterator[str]:
    """Models often repeat the last few words before going on. Drop them."""
    head, collecting = "", True
    for piece in source:
        if collecting:
            head += piece
            if len(head) < window:
                continue
            piece, collecting = trim(sent, head), False
        yield piece
    if collecting and head:
        yield trim(sent, head)


def trim(sent: str, head: str, shortest: int = 8) -> str:
    for size in range(min(len(sent), len(head)), shortest - 1, -1):
        if sent.endswith(head[:size]):
            return head[size:]
    return head


def main() -> None:
    def provider(prefix: str, model: str) -> tuple[str, Stream]:
        base = os.environ[f"{prefix}_BASE_URL"].rstrip("/").removesuffix("/v1")
        key = os.environ[f"{prefix}_API_KEY"]
        if "claude" in model:
            return model, claude(Anthropic(base_url=base, api_key=key, max_retries=0, timeout=30), model)
        return model, chat(OpenAI(base_url=f"{base}/v1", api_key=key, max_retries=0, timeout=30), model)

    first, second = (sys.argv[1:] + ["claude-haiku-5-5", "gpt-6-luna"][len(sys.argv) - 1 :])[:2]
    providers = [provider("LLM", first), provider("LLM_FALLBACK", second)]
    question = [{"role": "user", "content": "Explain how TCP slow start works, in 150 words."}]
    for event in stream_with_fallback(providers, question):
        print(event.value if isinstance(event, Text) else f"\n[{event}]\n", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
