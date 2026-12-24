# Move from the OpenAI format to the Anthropic format

Anthropic has an endpoint that accepts OpenAI requests, made for trying a model. Prompt caching, among other things, is not there. To get those you need `/v1/messages`, and the two formats differ in places that do not raise an error.

`to_anthropic` translates a request and returns two things: the new request, and the list of parameters it had to leave out. `to_chat_completion` turns the answer back into the object the OpenAI SDK returns, so the code that reads it can stay as it is.

| OpenAI | Anthropic |
| --- | --- |
| `system` and `developer` messages, anywhere | one `system` field |
| `max_completion_tokens`, optional | `max_tokens`, required |
| one `tool` message for each result | all results in one user message |
| `arguments`, a string of JSON | `input`, an object |
| `tool_choice` with `"required"` or a function | `any` or `tool`, **refused by the newest models** |
| `parallel_tool_calls: false` | `disable_parallel_tool_use`, inside `tool_choice` |
| `response_format` with a schema | `output_config.format` |
| `finish_reason: "length"` | `stop_reason: "max_tokens"` |
| `prompt_tokens`, cache included | `input_tokens`, **cache left out** |

The last line breaks cost reports: add `cache_read_input_tokens` and `cache_creation_input_tokens`, or a cached prompt of 9,000 tokens looks like 50.

## Run it

```sh
python openai_to_anthropic.py claude-haiku-5-5
node openai-to-anthropic.ts claude-haiku-5-5
```

## Measured

`cases.json` holds five requests with their translation, and both languages are tested against the same file. A content part with no translation, such as audio, raises an error instead of vanishing.

## Limits

- Claude Opus and Sonnet 5.5 and 5.6, Fable 5.1 and 5.2 and Mythos 5.1 and 5.2 answer 400 to a forced tool call. For them the recipe sends `auto` and reports `tool_choice` as left out: ask for the tool in the prompt, and check that it was called.
- `temperature`, `top_p`, `seed`, the penalties and `logprobs` are reported as left out. Claude 4.7 and later refuse most values of the first two.
- `json_object` has no equivalent. Give a schema.
- An ending with no equivalent, such as a schema that was not kept to, becomes `length`, so it never passes for a whole answer.
- Streams have other events. Recipe [02](../02-stream-fallback) reads both kinds.
- A system message in the middle of a conversation moves to the top, where it applies from the start.

More: [Anthropic's own list](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk), [AIGROW](https://aigrow.gg/ai-api/guide#move).
