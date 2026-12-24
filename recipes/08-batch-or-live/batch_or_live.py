"""What a job costs live, live with a cache, and in a batch. Then run the batch and sort its results.

LLM_BASE_URL=... LLM_API_KEY=... python batch_or_live.py [model]
"""

import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from anthropic import Anthropic
from openai import OpenAI

Json = dict[str, Any]


@dataclass(frozen=True)
class Price:
    """USD per million tokens, live."""

    input: float
    cache_write: float
    cache_read: float
    output: float
    batch: float = 0.5  # both makers charge half in a batch


@dataclass(frozen=True)
class Job:
    requests: int
    shared: int  # tokens at the start of every prompt, the same in all of them
    own: int  # tokens of the prompt that belong to one request
    output: int  # tokens of one answer


def compare(job: Job, price: Price) -> dict[str, float]:
    """USD for the whole job. The two batch lines are the ends of a range: cache hits in a batch are luck."""
    rest = job.requests * (job.own * price.input + job.output * price.output)
    shared_each_time = job.requests * job.shared * price.input
    shared_cached = job.shared * (price.cache_write + (job.requests - 1) * price.cache_read)
    return {
        "live": (rest + shared_each_time) / 1e6,
        "live, cached": (rest + shared_cached) / 1e6,
        "batch, no hit": (rest + shared_each_time) * price.batch / 1e6,
        "batch, every hit": (rest + shared_cached) * price.batch / 1e6,
    }


@dataclass
class Sorted:
    """Results come back in any order and not all of them are answers."""

    done: dict[str, str] = field(default_factory=dict)
    send_again: list[str] = field(default_factory=list)  # expired, canceled or failed on their side
    fix_first: dict[str, str] = field(default_factory=dict)  # refused or cut: it happens again


def batch_claude(
    client: Anthropic, model: str, prompts: dict[str, str], *, every: float = 30, max_tokens: int = 4000
) -> Sorted:
    requests: Any = [
        {
            "custom_id": name,
            "params": {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
        }
        for name, prompt in prompts.items()
    ]
    batch = client.messages.batches.create(requests=requests)
    wait_until(lambda: client.messages.batches.retrieve(batch.id).processing_status == "ended", every)
    out = Sorted()
    for line in client.messages.batches.results(batch.id):
        result = line.result
        if result.type == "succeeded" and result.message.stop_reason not in ("end_turn", "stop_sequence"):
            out.fix_first[line.custom_id] = f"ended with {result.message.stop_reason}"
        elif result.type == "succeeded":
            out.done[line.custom_id] = "".join(b.text for b in result.message.content if b.type == "text")
        elif result.type == "errored" and result.error.error.type == "invalid_request_error":
            out.fix_first[line.custom_id] = result.error.error.message
        else:
            out.send_again.append(line.custom_id)
    return out


def batch_chat(client: OpenAI, model: str, prompts: dict[str, str], *, every: float = 30) -> Sorted:
    lines = [
        json.dumps(
            {
                "custom_id": name,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": model, "messages": [{"role": "user", "content": prompt}]},
            }
        )
        for name, prompt in prompts.items()
    ]
    file = client.files.create(file=("batch.jsonl", "\n".join(lines).encode()), purpose="batch")
    batch_id = client.batches.create(
        input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
    ).id
    ended = ("completed", "failed", "expired", "cancelled")
    wait_until(lambda: client.batches.retrieve(batch_id).status in ended, every)
    batch: Any = client.batches.retrieve(batch_id)
    if batch.status == "failed":  # the file was refused, so not one request ran
        raise ValueError("; ".join(error.message for error in batch.errors.data))
    out = Sorted()
    for file_id in filter(None, (batch.output_file_id, batch.error_file_id)):  # two files, read both
        for line in map(json.loads, client.files.content(file_id).text.strip().split("\n")):
            response = line.get("response") or {"status_code": None, "body": {}}
            status, body = response["status_code"], response["body"]
            if status == 200 and body["choices"][0]["finish_reason"] != "stop":
                out.fix_first[line["custom_id"]] = f"ended with {body['choices'][0]['finish_reason']}"
            elif status == 200:
                out.done[line["custom_id"]] = body["choices"][0]["message"]["content"]
            elif status and 400 <= status < 500 and status != 429:
                out.fix_first[line["custom_id"]] = body.get("error", {}).get("message", "")
            else:
                out.send_again.append(line["custom_id"])
    missing = prompts.keys() - out.done.keys() - out.fix_first.keys() - set(out.send_again)
    out.send_again += sorted(missing)
    return out


def wait_until(ready: Callable[[], bool], every: float) -> None:
    while not ready():
        time.sleep(every)


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    opus_5_6 = Price(input=4, cache_write=5, cache_read=0.20, output=20)
    for way, usd in compare(Job(requests=1000, shared=10_000, own=200, output=300), opus_5_6).items():
        print(f"{way:18} ${usd:.2f}")
    prompts = {f"river-{n}": f"Name river number {n} of Europe by length." for n in range(1, 4)}
    if "claude" in model:
        print(batch_claude(Anthropic(base_url=base, api_key=key), model, prompts))
    else:
        print(batch_chat(OpenAI(base_url=f"{base}/v1", api_key=key), model, prompts))


if __name__ == "__main__":
    main()
