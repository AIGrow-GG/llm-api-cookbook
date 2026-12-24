"""Stream an answer to a browser: key on the server, no buffering, and a closed tab hangs up on the model.

LLM_BASE_URL=... LLM_API_KEY=... python browser_stream.py [model]     then open http://127.0.0.1:8000
"""

import json
import os
import queue
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from anthropic import Anthropic
from openai import OpenAI

HEADERS = {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache, no-transform",  # no-transform stops a proxy from compressing, so buffering
    "x-accel-buffering": "no",  # nginx holds the whole answer back without it
}


# The names this server answers to. A page elsewhere can point a name of its own at your machine.
HOSTS = ("127.0.0.1", "localhost")
# The only endings of a whole answer. "max_tokens" is not one of them, and neither is silence.
WHOLE = ("end_turn", "stop_sequence", "stop")


class Unfinished(Exception):
    """The answer has no proper end. The message can be shown to the reader."""


class Upstream(Protocol):
    """An open answer: pieces of text to read, and a way to hang up."""

    def __iter__(self) -> Iterator[str]: ...
    def hang_up(self) -> None: ...


class ClaudeText:
    def __init__(self, client: Anthropic, model: str, prompt: str) -> None:
        self.events: Any = client.messages.create(
            model=model, max_tokens=4000, messages=[{"role": "user", "content": prompt}], stream=True
        )

    def __iter__(self) -> Iterator[str]:
        stop, ended = None, False
        for event in self.events:
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                yield event.delta.text
            elif event.type == "message_delta":
                stop = event.delta.stop_reason
            ended = ended or event.type == "message_stop"
        check_end(stop if ended else None)

    def hang_up(self) -> None:
        close_socket(self.events.response)


class ChatText:
    def __init__(self, client: OpenAI, model: str, prompt: str) -> None:
        self.chunks: Any = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], stream=True
        )

    def __iter__(self) -> Iterator[str]:
        stop = None
        for chunk in self.chunks:
            for choice in chunk.choices:
                if choice.delta.content:
                    yield choice.delta.content
                stop = choice.finish_reason or stop
        check_end(stop)

    def hang_up(self) -> None:
        close_socket(self.chunks.response)


def check_end(stop: str | None) -> None:
    if stop not in WHOLE:
        raise Unfinished(f"The answer stopped early ({stop or 'connection closed'}).")


def close_socket(response: Any) -> None:
    """End the request while another thread is waiting on it, which response.close() cannot do."""
    try:
        response.extensions["network_stream"].get_extra_info("socket").shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # it was over already


OpenAnswer = Callable[[str], Upstream]


def sse(event: str, data: Any) -> bytes:
    # JSON keeps a line break in the text from ending the event early.
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def relay(open_answer: OpenAnswer, prompt: str, write: Callable[[bytes], None], quiet: float = 15) -> None:
    """Copy an answer to a browser. `write` must raise OSError once the browser is gone.

    A model can think for a minute without a word. A comment every `quiet` seconds keeps proxies
    from closing the connection, and is how a closed tab is noticed during that minute.
    """
    pieces: queue.Queue[tuple[str, Any]] = queue.Queue()
    upstream: Upstream | None = None
    left = threading.Event()

    def read() -> None:
        nonlocal upstream
        try:
            upstream = open_answer(prompt)
            if left.is_set():  # the tab was closed while the request was on its way
                return upstream.hang_up()
            for piece in upstream:
                pieces.put(("text", piece))
            pieces.put(("done", None))
        except Unfinished as error:
            pieces.put(("failed", str(error)))
        except Exception as error:
            if not left.is_set():
                print(f"upstream: {error!r}", file=sys.stderr)  # the details stay here
            pieces.put(("failed", "The answer stopped early. Try again."))

    threading.Thread(target=read, daemon=True).start()
    event = ""
    try:
        while event not in ("done", "failed"):
            try:
                event, data = pieces.get(timeout=quiet)
                write(sse(event, data))
            except queue.Empty:
                write(b": still here\n\n")
    except OSError:  # the tab was closed: stop the model too
        left.set()
        if upstream:
            upstream.hang_up()


def make_server(open_answer: OpenAnswer, port: int = 8000, quiet: float = 15) -> ThreadingHTTPServer:
    page = Path(__file__).with_name("page.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.start({"content-type": "text/html; charset=utf-8"})
            self.wfile.write(page)

        def do_POST(self) -> None:
            # Another site cannot send JSON here without asking first, and nobody answers that question.
            own_page = self.headers["content-type"] == "application/json"
            if not own_page or (self.headers["host"] or "").split(":")[0] not in HOSTS:
                self.send_error(403)
                return
            # In a real application: check who is asking, and their budget (recipe 03), before this line.
            try:
                prompt = str(json.loads(self.rfile.read(int(self.headers["content-length"])))["prompt"])
            except (KeyError, TypeError, ValueError):
                self.send_error(400)
                return
            self.start(HEADERS)

            def write(data: bytes) -> None:
                self.wfile.write(data)
                self.wfile.flush()

            relay(open_answer, prompt, write, quiet)

        def start(self, headers: dict[str, str]) -> None:
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]

    def open_answer(prompt: str) -> Upstream:
        if "claude" in model:
            return ClaudeText(Anthropic(base_url=base, api_key=key), model, prompt)
        return ChatText(OpenAI(base_url=f"{base}/v1", api_key=key), model, prompt)

    print("http://127.0.0.1:8000")
    make_server(open_answer).serve_forever()


if __name__ == "__main__":
    main()
