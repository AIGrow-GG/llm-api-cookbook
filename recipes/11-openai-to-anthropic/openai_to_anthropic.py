"""Turn an OpenAI Chat Completions request into an Anthropic Messages request, and say what got lost.

LLM_BASE_URL=... LLM_API_KEY=... python openai_to_anthropic.py [claude model]
"""

import json
import os
import re
import sys
import time
from typing import Any

from anthropic import Anthropic
from anthropic.types import Message
from openai.types.chat import ChatCompletion

Json = dict[str, Any]

# These answer 400 to a forced tool call (Anthropic's list, December 2026). Others accept it.
NO_FORCED_TOOLS = re.compile(r"(opus|sonnet)-5[.-][56]|(fable|mythos)-5[.-][12]")
# Same meaning, same name.
KEPT = ("model", "stream")
# Handled below under another name or shape.
TRANSLATED = {
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "response_format",
    "stream_options",
}


def to_anthropic(request: Json, default_max_tokens: int = 4096) -> tuple[Json, list[str]]:
    """The Messages request, and the names of the parameters that have no place in it.

    temperature and top_p are among them on purpose: Claude 4.7 and later answer 400 to most values.
    """
    out: Json = {name: request[name] for name in KEPT if name in request}
    # Anthropic refuses a request without a limit.
    out["max_tokens"] = (
        request.get("max_completion_tokens") or request.get("max_tokens") or default_max_tokens
    )

    system: list[str] = []
    messages: list[Json] = []
    for message in request["messages"]:
        role, content = message["role"], message.get("content")
        if role in ("system", "developer"):
            system.append(text_of(content))
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": text_of(content),
            }
            previous = messages[-1]
            # Results of parallel calls are separate messages there, and one single message here.
            if previous["role"] == "user" and previous["content"][-1]["type"] == "tool_result":
                previous["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        elif role in ("user", "assistant"):
            blocks = [to_block(part) for part in as_parts(content)]
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = json.loads(function["arguments"] or "{}")  # a string there, an object here
                blocks.append(
                    {"type": "tool_use", "id": call["id"], "name": function["name"], "input": arguments}
                )
            messages.append({"role": role, "content": blocks})
        else:
            raise ValueError(f"No translation for a message with role {role}")
    if system:
        out["system"] = "\n\n".join(system)
    out["messages"] = messages

    lost = [name for name in request if name not in KEPT and name not in TRANSLATED]
    if request.get("tools"):
        out["tools"] = [to_tool(tool["function"]) for tool in request["tools"]]
        choice: Json = to_tool_choice(request.get("tool_choice", "auto"))
        if choice["type"] in ("any", "tool") and NO_FORCED_TOOLS.search(request["model"]):
            choice = {"type": "auto"}  # ask for the tool in the prompt, and check that it was called
            lost.append("tool_choice")
        if request.get("parallel_tool_calls") is False and choice["type"] != "none":
            choice["disable_parallel_tool_use"] = True
        out["tool_choice"] = choice
    if stop := request.get("stop"):
        stops = [stop] if isinstance(stop, str) else stop
        out["stop_sequences"] = [text for text in stops if text.strip()]  # white space alone is refused
        if len(out["stop_sequences"]) < len(stops):
            lost.append("stop")
    response_format: Json = request.get("response_format") or {"type": "text"}
    if response_format["type"] == "json_schema":
        schema = response_format["json_schema"]["schema"]
        out["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    elif response_format["type"] != "text":
        lost.append("response_format")  # json_object: give a schema instead
    return out, lost


def as_parts(content: Any) -> list[Json]:
    if not content:
        return []
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def text_of(content: Any) -> str:
    return "".join(part["text"] for part in as_parts(content))


def to_block(part: Json) -> Json:
    if part["type"] == "text":
        return {"type": "text", "text": part["text"]}
    if part["type"] == "image_url":
        url = part["image_url"]["url"]
        if inline := re.fullmatch(r"data:([^;]+);base64,(.+)", url, re.DOTALL):
            return {"type": "image", "source": {"type": "base64", "media_type": inline[1], "data": inline[2]}}
        return {"type": "image", "source": {"type": "url", "url": url}}
    raise ValueError(f"No translation for a content part of type {part['type']}")


def to_tool(function: Json) -> Json:
    tool: Json = {
        "name": function["name"],
        "input_schema": {"type": "object", "properties": {}} | (function.get("parameters") or {}),
    }
    return tool | {name: function[name] for name in ("description", "strict") if name in function}


def to_tool_choice(choice: Any) -> dict[str, Any]:
    if isinstance(choice, dict):
        return {"type": "tool", "name": choice["function"]["name"]}
    names: Json = {"auto": "auto", "required": "any", "none": "none"}
    return {"type": names[choice]}


# Any other ending becomes "length": max_tokens, a full window, a broken schema, a paused turn.
FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def to_chat_completion(message: Message) -> ChatCompletion:
    """A Messages answer as the object that code written for Chat Completions reads."""
    calls = [
        {
            "id": block.id,
            "type": "function",
            "function": {"name": block.name, "arguments": json.dumps(block.input)},
        }
        for block in message.content
        if block.type == "tool_use"
    ]
    usage = message.usage
    read, written = usage.cache_read_input_tokens or 0, usage.cache_creation_input_tokens or 0
    prompt = usage.input_tokens + read + written  # input_tokens leaves out what the cache handled
    reply: Json = {
        "role": "assistant",
        "content": "".join(block.text for block in message.content if block.type == "text") or None,
    }
    if calls:
        reply["tool_calls"] = calls
    finish = FINISH.get(message.stop_reason or "", "length")
    completion = {
        "id": message.id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": message.model,
        "choices": [{"index": 0, "message": reply, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": usage.output_tokens,
            "total_tokens": prompt + usage.output_tokens,
            "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": written},
        },
    }
    return ChatCompletion.model_validate(completion)


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    request, lost = to_anthropic(
        {
            "model": model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "Answer in five words at most."},
                {"role": "user", "content": "What is the capital of Slovenia?"},
            ],
        }
    )
    print("Left out:", lost)
    message = Anthropic(base_url=base, api_key=key).messages.create(**request)
    print(to_chat_completion(message).to_json())


if __name__ == "__main__":
    main()
