import threading
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import pytest
from anthropic import Anthropic
from openai import OpenAI
from rate_limits import Verdict, asked_wait, call_with_retry, read_error, verdict_of

HELLO: Any = [{"role": "user", "content": "Hi"}]


def body(type: str, code: str | None = None) -> dict:
    return {"error": {"type": type, "code": code}}


SPEND_CAP = {"error": {"type": "rate_limit_error", "details": {"error_code": "enforced_spend_limit_reached"}}}
OWN_LIMIT = {
    "error": {
        "type": "invalid_request_error",
        "message": "You have reached your specified API usage limits. You will regain access on 2027-01-01.",
    }
}
RAMP = {"error": {"type": "rate_limit_error", "details": {"error_code": "ramp_limit_exceeded"}}}


@pytest.mark.parametrize(
    ("status", "headers", "payload", "kind", "retry"),
    [
        (429, {"retry-after": "7"}, body("rate_limit_error"), "rate_limit", True),
        (429, {}, RAMP, "ramp", True),
        (429, {}, body("rate_limit_error", "slow_down"), "ramp", True),
        (429, {}, SPEND_CAP, "no_credit", False),
        (429, {}, body("insufficient_quota", "credit_balance_exhausted"), "no_credit", False),
        (402, {}, body("billing_error"), "no_credit", False),
        (400, {}, OWN_LIMIT, "no_credit", False),
        (429, {}, {"error": {"code": 429, "details": [{"reason": "x"}]}}, "rate_limit", True),
        (200, {}, body("timeout_error"), "server", True),  # inside a stream
        (529, {}, body("overloaded_error"), "overloaded", True),
        (503, {}, body("service_unavailable_error", "server_is_overloaded"), "overloaded", True),
        (503, {"x-should-retry": "false"}, body("service_unavailable_error"), "overloaded", False),
        (200, {}, body("overloaded_error"), "overloaded", True),  # inside a stream
        (500, {}, body("api_error"), "server", True),
        (400, {}, body("invalid_request_error"), "request", False),
        (401, {}, body("authentication_error"), "auth", False),
        (None, {}, None, "network", True),
        (502, {}, "<html>Bad gateway</html>", "server", True),
    ],
)
def test_read_error(status, headers, payload, kind, retry):
    verdict = read_error(status, headers, payload)
    assert (verdict.kind, verdict.retry) == (kind, retry)


def test_asked_wait():
    assert asked_wait({"retry-after": "7"}) == 7
    assert asked_wait({"retry-after-ms": "1500", "retry-after": "2"}) == 1.5
    assert asked_wait({"retry-after-ms": "soon", "retry-after": "2"}) == 2
    assert asked_wait({}) is None
    assert asked_wait({"retry-after": "later"}) is None
    date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert asked_wait({"retry-after": date}) == pytest.approx(30, abs=1.5)


def claude(stub, retries=0):
    client = Anthropic(base_url=stub.address, api_key="stub", max_retries=retries)
    return lambda: client.messages.create(model="claude-haiku-5-5", max_tokens=9, messages=HELLO)


def gpt(stub, retries=0):
    client = OpenAI(base_url=f"{stub.address}/v1", api_key="stub", max_retries=retries)
    return lambda: client.chat.completions.create(model="gpt-6-luna", messages=HELLO)


def test_gives_up_after_the_last_attempt_or_when_the_time_is_over(stub, monkeypatch):
    busy = {"status": 529, **body("overloaded_error")}
    stub.script(*[busy] * 9)
    with pytest.raises(Exception, match="529"):
        call_with_retry(claude(stub), attempts=3, sleep=lambda _: None)
    assert len(stub.log()) == 3

    stub.reset()
    stub.script(*[busy] * 9)
    clock = [0.0]
    monkeypatch.setattr("rate_limits.time.monotonic", lambda: clock[0])

    def sleep(_: float) -> None:
        clock[0] += 40

    with pytest.raises(Exception, match="529"):
        call_with_retry(claude(stub), deadline=60, sleep=sleep)
    assert len(stub.log()) == 3  # at 0, 40 and 80 seconds: past the deadline, no more


@pytest.mark.parametrize("send", [claude, gpt])
def test_waits_as_long_as_asked_then_succeeds(stub, send):
    stub.script({"status": 429, "headers": {"retry-after": "9"}, **body("rate_limit_error")})
    waits: list[float] = []
    call_with_retry(send(stub), sleep=waits.append)
    assert waits == [9]
    assert len(stub.log()) == 2


@pytest.mark.parametrize("send", [claude, gpt])
def test_does_not_wait_for_credit_or_past_the_deadline(stub, send):
    for step in (
        {"status": 429, **body("insufficient_quota", "credit_balance_exhausted")},
        {"status": 429, "headers": {"retry-after": "3600"}, **body("rate_limit_error")},
    ):
        stub.reset()
        stub.script(step)
        with pytest.raises(Exception, match="429"):
            call_with_retry(send(stub), sleep=lambda _: pytest.fail("it waited"))
        assert len(stub.log()) == 1


def test_an_overload_inside_a_stream_is_recognised(stub):
    stub.script({"text": "one two three", "cut_after": 3, "stream_error": "overloaded_error"})
    with pytest.raises(Exception) as caught:
        for _ in stub.anthropic.messages.create(
            model="claude-haiku-5-5", max_tokens=9, messages=HELLO, stream=True
        ):
            pass
    assert verdict_of(caught.value) == Verdict("overloaded", True, None)  # type: ignore[arg-type]


# What the SDK does alone, with its default of two retries. The table in the README is these tests.


@pytest.mark.parametrize("send", [claude, gpt])
def test_sdk_asks_three_times_when_there_is_no_credit(stub, send):
    stub.script(*[{"status": 429, **body("insufficient_quota", "credit_balance_exhausted")}] * 5)
    with pytest.raises(Exception, match="429"):
        send(stub, retries=2)()
    assert len(stub.log()) == 3


@pytest.mark.parametrize(("send", "sleeps"), [(claude, True), (gpt, False)])
def test_sdk_with_a_retry_after_of_one_hour(stub, send, sleeps):
    stub.script(*[{"status": 429, "headers": {"retry-after": "3600"}, **body("rate_limit_error")}] * 5)
    ended = threading.Event()

    def run() -> None:
        try:
            send(stub, retries=2)()
        except Exception:
            ended.set()

    threading.Thread(target=run, daemon=True).start()
    assert ended.wait(2) is not sleeps  # anthropic is still asleep, openai gave up at once
    assert len(stub.log()) == 1
