"""A stand-in for an LLM API, so that every recipe can be tested offline.

    python stub/server.py          # any free port, printed on the first line
    python stub/server.py 8099     # a fixed port

It speaks Anthropic Messages and OpenAI Chat Completions, whole and streamed, over real HTTP, so
the official SDKs run against it unchanged. It has no model inside: a test says what to answer
with POST /_stub/script, and reads back what arrived with GET /_stub/log.

What it copies from the makers' documentation, read on 24 December 2026:
  - Anthropic prompt cache: writes only at `cache_control`, 20 positions of lookback, 512 tokens
    of minimum, at most 4 markers, an entry readable once the first answer has started.
  - The newest Claude models refuse a forced tool call.
  - OpenAI prompt cache for GPT-5.6 and later: one implicit write at the end of the last message,
    explicit breakpoints, 1,024 tokens of minimum. Earlier models have no explicit breakpoints,
    and save the prompt at intervals: here at the end of every block.
A token here is four characters of text. That is good enough to compare two ways of sending the
same prompt, and wrong for anything else.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import select
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Json = dict[str, Any]

LOOKBACK = 20
ANTHROPIC_MINIMUM = 512
OPENAI_MINIMUM = 1024
NO_BREAKPOINTS = re.compile(r"gpt-(4|5(\.[0-5])?(?![.\d]))")
NO_FORCED_TOOLS = re.compile(r"(opus|sonnet)-5[.-][56]|(fable|mythos)-5[.-][12]")
DEFAULT_OPTIONS: Json = {
    "delay": 0.0,  # seconds before an answer starts
    "chunk_delay": 0.0,  # seconds between two pieces of a stream
    "count_endpoints": True,  # False: the token count endpoints answer 404
    "cache_breakpoints": True,  # False: the server refuses prompt_cache_breakpoint for every model
    "batch_polls": 1,  # how many times a batch still says it is running
    "batch_refused": False,  # True: OpenAI refuses the file of the batch
    "batch_outcomes": {},  # custom_id -> "cut" | "refused" | "expired" | "canceled" | "errored" | "invalid"
}


def tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.script: list[Json] = []
        self.log: list[Json] = []
        self.options: Json = dict(DEFAULT_OPTIONS)
        self.cache: set[str] = set()
        self.files: dict[str, str] = {}
        self.batches: dict[str, Json] = {}
        self.serial = 0

    def next_id(self, prefix: str) -> str:
        with self.lock:
            self.serial += 1
            return f"{prefix}_{self.serial:04d}"

    def next_step(self) -> Json:
        with self.lock:
            return self.script.pop(0) if self.script else {}


# --- What a prompt weighs, and which part of it the cache already holds --------------------------


def text_of(content: Any) -> str:
    """The words of a block, without the marker that asks for caching."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(text_of(part) for part in content)
    if isinstance(content, dict):
        kept = {k: v for k, v in content.items() if k not in MARKERS}
        return kept["text"] if set(kept) == {"type", "text"} else json.dumps(kept)
    return ""


MARKERS = ("cache_control", "prompt_cache_breakpoint")


def as_blocks(content: Any) -> list[Any]:
    return content if isinstance(content, list) else [content]


def prefixes(model: str, blocks: list[tuple[str, Any]]) -> list[tuple[str, int]]:
    """For each block, the hash and the size of the prompt up to and including it."""
    digest, size, out = hashlib.sha256(model.encode()), 0, []
    for role, block in blocks:
        text = text_of(block)
        digest.update(f"|{role}|{text}".encode())
        size += tokens(text)
        out.append((digest.hexdigest(), size))
    return out


def anthropic_blocks(body: Json) -> list[tuple[str, Any]]:
    blocks: list[tuple[str, Any]] = [("tool", tool) for tool in body.get("tools") or []]
    blocks += [("system", block) for block in as_blocks(body["system"])] if body.get("system") else []
    for message in body["messages"]:
        blocks += [(message["role"], block) for block in as_blocks(message["content"])]
    return blocks


def positions(blocks: list[tuple[str, Any]]) -> list[int]:
    """A run of tool_use blocks, or of tool_result blocks, counts as one position."""
    out: list[int] = []
    previous = None
    for _, block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        same_run = kind in ("tool_use", "tool_result") and kind == previous
        out.append(out[-1] if same_run else (out[-1] + 1 if out else 0))
        previous = kind
    return out


def anthropic_usage(state: State, body: Json) -> tuple[Json, set[str]]:
    forced = (body.get("tool_choice") or {}).get("type") in ("any", "tool")
    if forced and NO_FORCED_TOOLS.search(body["model"]):
        raise ValueError('tool_choice: type "tool" and "any" are not supported for this model.')
    blocks = anthropic_blocks(body)
    known = prefixes(body["model"], blocks)
    place = positions(blocks)
    marked = [i for i, (_, b) in enumerate(blocks) if isinstance(b, dict) and b.get("cache_control")]
    if body.get("cache_control") and len(blocks) - 1 not in marked:
        marked.append(len(blocks) - 1)
    if len(marked) > 4:
        raise ValueError("A maximum of 4 blocks with cache_control may be provided.")

    read_at = -1
    for marker in marked:
        for i in range(marker, -1, -1):
            if place[marker] - place[i] >= LOOKBACK:
                break
            if known[i][0] in state.cache:
                read_at = max(read_at, i)
                break
    writes = [i for i in marked if known[i][1] >= ANTHROPIC_MINIMUM]
    read = known[read_at][1] if read_at >= 0 else 0
    written = max(0, known[writes[-1]][1] - read) if writes else 0
    total = known[-1][1] if known else 0
    usage = {
        "input_tokens": total - read - written,
        "cache_creation_input_tokens": written,
        "cache_read_input_tokens": read,
        "output_tokens": 0,
    }
    return usage, {known[i][0] for i in writes}


def openai_usage(state: State, body: Json) -> tuple[Json, set[str]]:
    blocks: list[tuple[str, Any]] = [("tool", tool) for tool in body.get("tools") or []]
    ends: list[int] = []
    leading = -1  # the end of the opening run of system or developer messages
    for index, message in enumerate(body["messages"]):
        blocks += [(message["role"], part) for part in as_blocks(message.get("content") or "")]
        if message.get("tool_calls"):
            blocks.append((message["role"], {"tool_calls": message["tool_calls"]}))
        ends.append(len(blocks) - 1)
        if message["role"] in ("system", "developer") and leading in (-1, ends[index - 1]):
            leading = ends[-1]
    known = prefixes(body["model"], blocks)
    explicit = [
        i for i, (_, b) in enumerate(blocks) if isinstance(b, dict) and b.get("prompt_cache_breakpoint")
    ]
    earlier = bool(NO_BREAKPOINTS.match(body["model"]))
    if explicit and (earlier or not state.options["cache_breakpoints"]):
        raise ValueError("prompt_cache_breakpoint is not supported on this model")
    only_explicit = (body.get("prompt_cache_options") or {}).get("mode") == "explicit"
    writes = explicit + ([] if only_explicit else [ends[-1]])
    lookup = explicit + ([] if only_explicit else ends[-21:] + ([leading] if leading >= 0 else []))
    if earlier:
        writes = lookup = list(range(len(blocks)))
    writes = [i for i in writes if known[i][1] >= OPENAI_MINIMUM]
    read = max((known[i][1] for i in lookup if known[i][0] in state.cache), default=0)
    written = max(0, max((known[i][1] for i in writes), default=0) - read)
    usage = {
        "prompt_tokens": known[-1][1],
        "completion_tokens": 0,
        "total_tokens": known[-1][1],
        "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
    }
    return usage, {known[i][0] for i in writes}


# --- The server ----------------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: State

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def reply(self, status: int, body: Any, headers: Json | None = None) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(data)

    def read_body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("content-length") or 0))

    def do_GET(self) -> None:
        state, path = self.state, self.path.split("?")[0]
        if path == "/_stub/log":
            return self.reply(200, state.log)
        if match := re.fullmatch(r"/v1/files/(\w+)/content", path):
            return self.reply(200, state.files[match[1]])
        if match := re.fullmatch(r"/v1/(messages/)?batches/(\w+)(/results)?", path):
            batch = state.batches[match[2]]
            return self.reply(200, batch["results"] if match[3] else self.poll(batch))
        self.reply(404, {"error": {"type": "not_found_error", "message": f"Unknown path {path}"}})

    def do_POST(self) -> None:
        state, path, raw = self.state, self.path.split("?")[0], self.read_body()
        if path == "/v1/files":
            return self.take_file(raw)
        body = json.loads(raw or b"{}")
        if path == "/_stub/reset":
            state.reset()
            return self.reply(200, {})
        if path == "/_stub/script":
            state.script.extend(body)
            return self.reply(200, {})
        if path == "/_stub/options":
            state.options.update(body)
            return self.reply(200, {})
        if not (self.headers.get("x-api-key") or self.headers.get("authorization")):
            return self.reply(401, {"error": {"type": "authentication_error", "message": "No API key"}})

        entry: Json = {"path": path, "at": time.monotonic(), "body": body, "sent": 0, "status": 200}
        with state.lock:
            state.log.append(entry)
        if path in ("/v1/messages", "/v1/chat/completions"):
            return self.answer(path == "/v1/messages", body, entry)
        if path in ("/v1/messages/count_tokens", "/v1/responses/input_tokens"):
            return self.count(path, body, entry)
        if path in ("/v1/messages/batches", "/v1/batches"):
            return self.create_batch(path == "/v1/messages/batches", body)
        self.reply(404, {"error": {"type": "not_found_error", "message": f"Unknown path {path}"}})

    # One answer, whole or streamed

    def answer(self, anthropic: bool, body: Json, entry: Json) -> None:
        state, step = self.state, self.state.next_step()
        if "status" in step:
            entry["status"] = step["status"]
            return self.reply(step["status"], {"error": step.get("error", {})}, step.get("headers"))
        try:
            usage, writes = (anthropic_usage if anthropic else openai_usage)(state, body)
        except ValueError as problem:
            entry["status"] = 400
            return self.reply(400, {"error": {"type": "invalid_request_error", "message": str(problem)}})
        try:
            self.pause(step.get("delay", state.options["delay"]))
        except ConnectionResetError:
            entry["client_left_after"] = 0
            self.close_connection = True
            return
        state.cache |= writes

        text: str = step.get("text", "" if step.get("tool_calls") else "ok")
        limit = body.get("max_tokens") or body.get("max_completion_tokens")
        stop = step.get("stop") or ("tool" if step.get("tool_calls") else "end")
        if limit and tokens(text) > limit:
            text, stop = text[: limit * 4], "length"
        calls = [
            {"id": state.next_id("call"), "name": call["name"], "input": call["input"]}
            for call in step.get("tool_calls", [])
        ]
        extra = step.get("extra_prompt_tokens", 0)
        output = tokens(text) + sum(tokens(json.dumps(call["input"])) for call in calls)
        if anthropic:
            usage["input_tokens"] += extra
            usage["output_tokens"] = output
        else:
            usage["prompt_tokens"] += extra
            usage["completion_tokens"] = output
            usage["total_tokens"] = usage["prompt_tokens"] + output
        model = step.get("model", body["model"])
        build = Messages if anthropic else ChatCompletions
        wire = build(state.next_id("msg"), model, text, calls, stop, usage, step.get("refusal"))
        entry["usage"] = usage
        if body.get("stream"):
            asked_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            self.stream(wire.events(asked_usage), wire.failure, step, entry)
        else:
            self.reply(200, wire.whole())

    def stream(self, events: list[str], failure: Any, step: Json, entry: Json) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        cut_after = step.get("cut_after")
        try:
            for number, event in enumerate(events):
                if number == cut_after:
                    if step.get("stream_error"):
                        self.write_chunk(failure(step["stream_error"]))
                    if step.get("cut") == "broken":
                        self.wfile.write(b"ffff\r\n")  # promises 65,535 bytes and hangs up
                        self.wfile.flush()
                        self.close_connection = True
                        return
                    break
                self.write_chunk(event)
                entry["sent"] += 1
                self.pause(step.get("chunk_delay", self.state.options["chunk_delay"]))
            self.wfile.write(b"0\r\n\r\n")
            entry["finished"] = True
        except (BrokenPipeError, ConnectionResetError):
            entry["client_left_after"] = entry["sent"]
            self.close_connection = True

    def pause(self, seconds: float) -> None:
        """Sleep, and wake up at once when the client hangs up."""
        if not seconds:
            return
        readable, _, _ = select.select([self.connection], [], [], seconds)
        if readable:
            raise ConnectionResetError

    def write_chunk(self, text: str) -> None:
        data = text.encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    # Token counts

    def count(self, path: str, body: Json, entry: Json) -> None:
        if not self.state.options["count_endpoints"]:
            entry["status"] = 404
            return self.reply(404, {"error": {"type": "not_found_error", "message": f"Unknown path {path}"}})
        if path.endswith("count_tokens"):
            total = sum(tokens(text_of(block)) for _, block in anthropic_blocks(body))
            return self.reply(200, {"input_tokens": total})
        parts = [body.get("instructions") or "", *(body.get("tools") or [])]
        parts += [m["content"] for m in body["input"]] if isinstance(body["input"], list) else [body["input"]]
        total = sum(tokens(text_of(part)) for part in parts)
        self.reply(200, {"object": "response.input_tokens", "input_tokens": total})

    # Batches

    def take_file(self, raw: bytes) -> None:
        boundary = b"--" + self.headers["content-type"].split("boundary=")[1].strip('"').encode()
        content = next(p for p in raw.split(boundary) if b"filename=" in p).split(b"\r\n\r\n", 1)[1]
        file_id = self.state.next_id("file")
        self.state.files[file_id] = content.removesuffix(b"\r\n").decode()
        self.reply(
            200,
            {
                "id": file_id,
                "object": "file",
                "bytes": len(content),
                "created_at": 0,
                "filename": "batch.jsonl",
                "purpose": "batch",
                "status": "processed",
            },
        )

    def create_batch(self, anthropic: bool, body: Json) -> None:
        state = self.state
        batch_id = state.next_id("batch")
        lines = (
            body["requests"]
            if anthropic
            else [json.loads(line) for line in state.files[body["input_file_id"]].splitlines()]
        )
        done, failed = [], []
        for line in reversed(lines):  # the makers do not promise the order of the results
            outcome = state.options["batch_outcomes"].get(line["custom_id"], "succeeded")
            request = line["params" if anthropic else "body"]
            result = (anthropic_result if anthropic else openai_result)(line["custom_id"], request, outcome)
            (done if anthropic or outcome in BATCH_ENDINGS else failed).append(json.dumps(result))
        batch: Json = {
            "id": batch_id,
            "anthropic": anthropic,
            "polls": 0,
            "count": len(lines),
            "results": "\n".join(done),
        }
        if not anthropic:
            for name, rows in (("output_file_id", done), ("error_file_id", failed)):
                if rows:
                    batch[name] = state.next_id("file")
                    state.files[batch[name]] = "\n".join(rows)
        state.batches[batch_id] = batch
        self.reply(200, self.describe(batch))

    def poll(self, batch: Json) -> Json:
        batch["polls"] += 1
        return self.describe(batch)

    def describe(self, batch: Json) -> Json:
        ended = batch["polls"] > self.state.options["batch_polls"]
        refused = self.state.options["batch_refused"]
        if batch["anthropic"]:
            host = f"http://{self.headers['host']}"
            return {
                "id": batch["id"],
                "type": "message_batch",
                "processing_status": "ended" if ended else "in_progress",
                "request_counts": {
                    "processing": 0 if ended else batch["count"],
                    "succeeded": 0,
                    "errored": 0,
                    "canceled": 0,
                    "expired": 0,
                },
                "created_at": "2026-12-24T00:00:00Z",
                "expires_at": "2026-12-25T00:00:00Z",
                "ended_at": "2026-12-24T00:01:00Z" if ended else None,
                "results_url": f"{host}/v1/messages/batches/{batch['id']}/results" if ended else None,
            }
        return {
            "id": batch["id"],
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "created_at": 0,
            "input_file_id": "file_in",
            "status": ("failed" if refused else "completed") if ended else "in_progress",
            "errors": {"data": [{"code": "invalid_json_line", "message": "Line 1 is not JSON."}]}
            if ended and refused
            else None,
            "output_file_id": batch.get("output_file_id") if ended and not refused else None,
            "error_file_id": batch.get("error_file_id") if ended and not refused else None,
        }


BATCH_ENDINGS = {"succeeded": "end", "cut": "length", "refused": "refusal"}  # answers, whole or not


def anthropic_result(custom_id: str, request: Json, outcome: str) -> Json:
    result: Json = {"type": outcome}
    if outcome in BATCH_ENDINGS:
        usage, stop = {"input_tokens": 10, "output_tokens": 1}, BATCH_ENDINGS[outcome]
        message = Messages("msg_batch", request["model"], "ok", [], stop, usage).whole()
        result = {"type": "succeeded", "message": message}
    elif outcome in ("errored", "invalid"):
        kind = "invalid_request_error" if outcome == "invalid" else "api_error"
        result = {"type": "errored", "error": {"type": "error", "error": {"type": kind, "message": outcome}}}
    return {"custom_id": custom_id, "result": result}


def openai_result(custom_id: str, request: Json, outcome: str) -> Json:
    if outcome in BATCH_ENDINGS:
        usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        stop = BATCH_ENDINGS[outcome]
        body = ChatCompletions("chatcmpl_batch", request["model"], "ok", [], stop, usage).whole()
        return {"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}
    if outcome in ("errored", "invalid"):
        status = 400 if outcome == "invalid" else 500
        return {
            "custom_id": custom_id,
            "error": None,
            "response": {"status_code": status, "body": {"error": {"message": outcome}}},
        }
    return {
        "custom_id": custom_id,
        "response": None,
        "error": {"code": "batch_expired", "message": "This request could not be executed in time."},
    }


# --- The two wire formats --------------------------------------------------------------------------


def pieces(text: str) -> list[str]:
    return re.findall(r"\s*\S+\s*$|\s*\S+", text) or ([text] if text else [])


class Messages:
    STOPS = {"end": "end_turn", "length": "max_tokens", "tool": "tool_use"}

    def __init__(
        self, id: str, model: str, text: str, calls: list[Json], stop: str, usage: Json, _: Any = None
    ) -> None:
        self.text, self.calls, self.usage = text, calls, usage
        self.stop = self.STOPS.get(stop, stop)
        self.base = {"id": id, "type": "message", "role": "assistant", "model": model}

    def whole(self) -> Json:
        content: list[Json] = [{"type": "text", "text": self.text}] if self.text else []
        content += [{"type": "tool_use", **call} for call in self.calls]
        return {
            **self.base,
            "content": content,
            "stop_reason": self.stop,
            "stop_sequence": None,
            "usage": self.usage,
        }

    def events(self, asked_usage: bool) -> list[str]:
        opening = {
            **self.base,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {**self.usage, "output_tokens": 1},
        }
        out: list[Json] = [{"type": "message_start", "message": opening}]
        index = 0
        if self.text:
            out.append(
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
            )
            for piece in pieces(self.text):
                out.append(
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": piece},
                    }
                )
            out.append({"type": "content_block_stop", "index": 0})
            index = 1
        for call in self.calls:
            out.append(
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": {},
                    },
                }
            )
            out.append(
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(call["input"])},
                }
            )
            out.append({"type": "content_block_stop", "index": index})
            index += 1
        out.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop, "stop_sequence": None},
                "usage": {"output_tokens": self.usage["output_tokens"]},
            }
        )
        out.append({"type": "message_stop"})
        return [f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in out]

    @staticmethod
    def failure(kind: str) -> str:
        error = {"type": "error", "error": {"type": kind, "message": kind}}
        return f"event: error\ndata: {json.dumps(error)}\n\n"


class ChatCompletions:
    STOPS = {"end": "stop", "length": "length", "tool": "tool_calls", "refusal": "content_filter"}

    def __init__(
        self, id: str, model: str, text: str, calls: list[Json], stop: str, usage: Json, refusal: Any = None
    ) -> None:
        self.text, self.usage, self.refusal = text, usage, refusal
        self.stop = self.STOPS.get(stop, stop)
        self.base = {"id": id, "created": 0, "model": model}
        self.calls = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["input"])},
            }
            for call in calls
        ]

    def whole(self) -> Json:
        message: Json = {"role": "assistant", "content": self.text or None, "refusal": self.refusal}
        if self.calls:
            message["tool_calls"] = self.calls
        choice = {"index": 0, "message": message, "finish_reason": self.stop, "logprobs": None}
        return {**self.base, "object": "chat.completion", "choices": [choice], "usage": self.usage}

    def events(self, asked_usage: bool) -> list[str]:
        def chunk(delta: Json, finish: str | None = None) -> Json:
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            return {**self.base, "object": "chat.completion.chunk", "choices": [choice]}

        out = [chunk({"role": "assistant", "content": ""})]
        out += [chunk({"content": piece}) for piece in pieces(self.text)]
        out += [chunk({"tool_calls": [{"index": i, **call}]}) for i, call in enumerate(self.calls)]
        out.append(chunk({}, self.stop))
        if asked_usage:
            out.append({**self.base, "object": "chat.completion.chunk", "choices": [], "usage": self.usage})
        return [f"data: {json.dumps(event)}\n\n" for event in out] + ["data: [DONE]\n\n"]

    @staticmethod
    def failure(kind: str) -> str:
        return f"data: {json.dumps({'error': {'type': kind, 'code': kind, 'message': kind}})}\n\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def serve(port: int = 0) -> tuple[Server, str]:
    """Start the stub on its own thread. Returns the server and its address."""
    handler = type("BoundHandler", (Handler,), {"state": State()})
    server = Server(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--with-parent"]
    running, address = serve(int(arguments[0]) if arguments else 0)
    print(address, flush=True)
    try:
        if "--with-parent" in sys.argv:
            sys.stdin.read()  # returns when the process that started the stub goes away
        else:
            threading.Event().wait()
    except KeyboardInterrupt:
        pass
    running.shutdown()
