"""Read a 429, a 529 and an error inside a stream, then decide whether to wait.

LLM_BASE_URL=... LLM_API_KEY=... python rate_limits.py [model]
"""

import math
import os
import random
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal, TypeVar

import anthropic
import openai

T = TypeVar("T")
Kind = Literal["rate_limit", "ramp", "no_credit", "overloaded", "server", "auth", "request", "network"]

# These arrive as a 429 and stay until someone pays or raises a limit. Waiting does nothing.
NO_CREDIT = {
    "credit_balance_exhausted",
    "insufficient_quota",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded",
    "enforced_spend_limit_reached",
}
RAMP = {"slow_down", "ramp_limit_exceeded"}  # under the limit, but growing too fast
OVERLOADED = {"overloaded_error", "server_is_overloaded", "service_unavailable_error"}
SERVER = {"api_error", "server_error", "timeout_error"}
# Anthropic: the limit you set yourself arrives as a 400, and only its message says so.
OWN_LIMIT = "You have reached your specified"
WAITING_HELPS = {"rate_limit", "ramp", "overloaded", "server", "network"}


@dataclass(frozen=True)
class Verdict:
    kind: Kind
    retry: bool
    wait: float | None  # seconds the server asked for, None when it did not say


def read_error(status: int | None, headers: Mapping[str, str], body: Any) -> Verdict:
    error = body.get("error", body) if isinstance(body, dict) else {}
    error = error if isinstance(error, dict) else {}
    details = error.get("details")
    names = {error.get("code"), error.get("type")}
    if isinstance(details, dict):
        names.add(details.get("error_code"))
    message = str(error.get("message"))

    kind: Kind
    if names & NO_CREDIT or status == 402 or message.startswith(OWN_LIMIT):
        kind = "no_credit"
    elif names & RAMP:
        kind = "ramp"
    elif status == 429 or "rate_limit_error" in names:
        kind = "rate_limit"
    elif names & OVERLOADED or status in (503, 529):  # inside a stream the status is a useless 200
        kind = "overloaded"
    elif status in (401, 403):
        kind = "auth"
    elif status in (408, 409) or (status or 0) >= 500 or names & SERVER:
        kind = "server"
    elif status is None and not any(names):
        kind = "network"
    else:
        kind = "request"
    retry = kind in WAITING_HELPS and headers.get("x-should-retry") != "false"
    return Verdict(kind, retry, asked_wait(headers))


def asked_wait(headers: Mapping[str, str]) -> float | None:
    """retry-after-ms, then retry-after in seconds, then retry-after as a date."""
    for name, unit in (("retry-after-ms", 1000), ("retry-after", 1)):
        try:
            seconds = float(headers[name]) / unit
        except (KeyError, ValueError):
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    try:
        date = parsedate_to_datetime(headers["retry-after"])
    except (KeyError, ValueError):
        return None
    return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())


def verdict_of(error: Exception) -> Verdict:
    """The same for an exception of either SDK."""
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None)
    return read_error(status, response.headers if response is not None else {}, getattr(error, "body", None))


def call_with_retry(
    send: Callable[[], T],
    *,
    deadline: float = 60,
    attempts: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Use it with a client made with max_retries=0, or the SDK retries on its own underneath."""
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            return send()
        except (anthropic.APIError, openai.APIError) as error:
            verdict = verdict_of(error)
            backoff = min(8.0, 0.5 * 2 ** (attempt - 1)) * random.uniform(0.75, 1)
            wait = max(verdict.wait or 0, backoff)
            too_late = time.monotonic() - started + wait > deadline
            if not verdict.retry or too_late or attempt == attempts:
                raise
            sleep(wait)
    raise AssertionError("unreachable")


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    hello: Any = [{"role": "user", "content": "Say hello."}]

    def send() -> str | None:
        if "claude" in model:
            claude = anthropic.Anthropic(base_url=base, api_key=key, max_retries=0)
            return claude.messages.create(model=model, max_tokens=500, messages=hello).to_json()
        gpt = openai.OpenAI(base_url=f"{base}/v1", api_key=key, max_retries=0)
        return gpt.chat.completions.create(model=model, messages=hello).to_json()

    try:
        print(call_with_retry(send))
    except Exception as error:
        sys.exit(f"{verdict_of(error)}\n{error}")


if __name__ == "__main__":
    main()
