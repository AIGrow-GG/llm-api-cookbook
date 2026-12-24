import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
from browser_stream import ChatText, ClaudeText, make_server


@pytest.fixture(params=["claude", "chat"])
def address(request, stub):
    def open_answer(prompt: str):
        if request.param == "claude":
            return ClaudeText(stub.anthropic, "claude-haiku-5-5", prompt)
        return ChatText(stub.openai, "gpt-6-luna", prompt)

    server = make_server(open_answer, port=0, quiet=0.1)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    yield f"127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def ask(address: str, body: bytes = b'{"prompt": "Hi"}', headers: dict[str, str] | None = None):
    headers = {"content-type": "application/json", **(headers or {})}
    return urllib.request.urlopen(urllib.request.Request(f"http://{address}/", body, headers))


def events(raw: str) -> list[tuple[str, object]]:
    blocks = [block.split("\n") for block in raw.strip().split("\n\n") if block.startswith("event:")]
    return [
        (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: "))) for lines in blocks
    ]


def test_text_arrives_whole_with_its_line_breaks(stub, address):
    stub.script({"text": "one\n\ntwo three"})
    with ask(address) as response:
        assert response.headers["x-accel-buffering"] == "no"
        assert "no-transform" in response.headers["cache-control"]
        received = events(response.read().decode())
    assert "".join(str(data) for event, data in received if event == "text") == "one\n\ntwo three"
    assert received[-1] == ("done", None)


def test_a_silent_model_does_not_leave_the_line_silent(stub, address):
    stub.script({"text": "one two", "chunk_delay": 0.25})
    with ask(address) as response:
        assert ": still here" in response.read().decode()


def test_a_cut_answer_is_not_shown_as_finished(stub, address):
    stub.script({"text": "one two three four", "cut_after": 4})
    with ask(address) as response:
        received = events(response.read().decode())
    assert received[-1] == ("failed", "The answer stopped early (connection closed).")


def test_another_site_cannot_use_the_key(stub, address):
    for headers in ({"content-type": "text/plain"}, {"host": "evil.example"}):
        with pytest.raises(urllib.error.HTTPError, match="403"):
            ask(address, headers=headers)
    assert stub.log() == []


def test_neither_is_an_answer_that_ran_into_the_token_limit(stub, address):
    stub.script({"text": "one two", "stop": "length"})
    with ask(address) as response:
        event, message = events(response.read().decode())[-1]
    assert event == "failed" and ("max_tokens" in str(message) or "length" in str(message))


def test_the_line_is_not_silent_before_the_answer_starts_either(stub, address):
    stub.script({"text": "one", "delay": 1})
    started = time.monotonic()
    with ask(address) as response:
        assert response.read(5) == b": sti"
        assert time.monotonic() - started < 0.8
        assert events(response.read().decode())[-1] == ("done", None)


def test_an_error_before_the_first_word_reaches_the_page(stub, address):
    stub.script({"status": 529, "error": {"type": "overloaded_error"}})
    with ask(address) as response:
        assert events(response.read().decode()) == [("failed", "The answer stopped early. Try again.")]


@pytest.mark.parametrize("body", [b"not json", b"[]", b"{}", b""])
def test_a_bad_request_is_a_400_and_the_server_lives_on(stub, address, body):
    with pytest.raises(urllib.error.HTTPError, match="400"):
        ask(address, body)
    with ask(address) as response:
        assert events(response.read().decode())[-1] == ("done", None)


@pytest.mark.parametrize(
    "step", [{"chunk_delay": 0.03}, {"chunk_delay": 5}, {"delay": 0.6, "chunk_delay": 5}]
)
def test_closing_the_tab_hangs_up_on_the_model(stub, address, step):
    """While the model writes, while it is silent, and as soon as it starts when it had not yet."""
    stub.script({"text": "word " * 200, **step})
    host, port = address.split(":")
    tab = socket.create_connection((host, int(port)))
    head = ["POST / HTTP/1.1", "host: localhost", "content-type: application/json", "content-length: 16"]
    tab.sendall("\r\n".join([*head, "", '{"prompt": "Hi"}']).encode())
    tab.recv(1000)
    time.sleep(0.3)
    tab.close()
    deadline = time.monotonic() + 1.5
    while "client_left_after" not in stub.log()[0] and time.monotonic() < deadline:
        time.sleep(0.05)
    assert stub.log()[0]["client_left_after"] < 40  # of about 200 pieces
