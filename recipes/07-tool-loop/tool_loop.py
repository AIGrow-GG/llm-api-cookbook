"""A tool loop that always ends, and ends with an answer.

LLM_BASE_URL=... LLM_API_KEY=... python tool_loop.py [model]
"""

import json
import os
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from anthropic import Anthropic
from openai import OpenAI

Json = dict[str, Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Json
    run: Callable[[Json], str]


@dataclass(frozen=True)
class Outcome:
    text: str
    stopped_by: str | None  # None when the model finished on its own
    requests: int
    tokens: int


@dataclass
class StopRule:
    max_requests: int = 12
    max_tokens: int = 100_000
    max_same_call: int = 2
    requests: int = 0
    tokens: int = 0
    seen: Counter[str] = field(default_factory=Counter)
    reason: str | None = None

    def count(self, tokens: int) -> None:
        self.requests += 1
        self.tokens += tokens
        if self.requests >= self.max_requests:
            self.reason = f"{self.max_requests} requests"
        elif self.tokens >= self.max_tokens:
            self.reason = f"{self.max_tokens} tokens"

    def run(self, tools: list[Tool], name: str, arguments: Json) -> tuple[str, bool]:
        """The result of a call, and whether it is an error. A failure goes back to the model as text."""
        call = f"{name} {json.dumps(arguments, sort_keys=True)}"
        self.seen[call] += 1
        if self.seen[call] > self.max_same_call:
            self.reason = self.reason or f"the same call {self.seen[call]} times: {call}"
            return "You already made this exact call. Its result has not changed.", True
        tool = next((tool for tool in tools if tool.name == name), None)
        if tool is None:
            return f"There is no tool called {name}.", True
        try:
            return tool.run(arguments), False
        except Exception as error:
            return f"{type(error).__name__}: {error}", True


def run_claude(client: Anthropic, model: str, tools: list[Tool], prompt: str, rule: StopRule) -> Outcome:
    messages: list[Any] = [{"role": "user", "content": prompt}]
    specs: Any = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
    while True:
        # Out of budget: one last request in which the model may only write.
        choice: Any = {"type": "none"} if rule.reason else {"type": "auto"}
        message = client.messages.create(
            model=model, max_tokens=4000, tools=specs, tool_choice=choice, messages=messages
        )
        stopped_by = rule.reason
        rule.count(message.usage.input_tokens + message.usage.output_tokens)
        calls = [block for block in message.content if block.type == "tool_use"]
        # Cut at max_tokens, the arguments of the last call may be half written: do not run them.
        if stopped_by or message.stop_reason != "tool_use" or not calls:
            text = "".join(block.text for block in message.content if block.type == "text")
            return Outcome(text, stopped_by or unfinished(message.stop_reason), rule.requests, rule.tokens)
        results = []
        for call in calls:
            result, failed = rule.run(tools, call.name, call.input)
            results.append(
                {"type": "tool_result", "tool_use_id": call.id, "content": result, "is_error": failed}
            )
        messages.append({"role": "assistant", "content": message.content})
        messages.append({"role": "user", "content": results})  # all of them, in one message, and nothing else


def run_chat(client: OpenAI, model: str, tools: list[Tool], prompt: str, rule: StopRule) -> Outcome:
    messages: list[Any] = [{"role": "user", "content": prompt}]
    specs: Any = [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]
    while True:
        completion: Any = client.chat.completions.create(
            model=model, tools=specs, tool_choice="none" if rule.reason else "auto", messages=messages
        )
        stopped_by = rule.reason
        rule.count(completion.usage.total_tokens)
        choice = completion.choices[0]
        calls = choice.message.tool_calls or []
        if stopped_by or choice.finish_reason == "length" or not calls:
            stopped_by = stopped_by or unfinished(choice.finish_reason)
            return Outcome(choice.message.content or "", stopped_by, rule.requests, rule.tokens)
        messages.append(choice.message)
        for call in calls:
            try:
                result, _ = rule.run(tools, call.function.name, json.loads(call.function.arguments or "{}"))
            except json.JSONDecodeError as error:
                result = f"The arguments are not JSON: {error}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})


def unfinished(stop: str | None) -> str | None:
    return None if stop in ("end_turn", "stop", "stop_sequence") else stop


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
    base = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
    key = os.environ["LLM_API_KEY"]
    city = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    # A tool that never has the answer: the classic way into an endless loop.
    weather = Tool("weather", "Current weather in a city.", city, lambda _: "Still loading, try again.")
    prompt = "What is the weather in Turin? Use the tool until it answers."
    if "claude" in model:
        client = Anthropic(base_url=base, api_key=key)
        print(run_claude(client, model, [weather], prompt, StopRule()))
    else:
        print(run_chat(OpenAI(base_url=f"{base}/v1", api_key=key), model, [weather], prompt, StopRule()))


if __name__ == "__main__":
    main()
