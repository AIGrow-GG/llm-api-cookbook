# Fall back to a second provider without losing the stream

Retrying a request is easy until half the answer is on the reader's screen. Start again and the text jumps back to the beginning. Give up and they keep half an answer.

This recipe keeps what was delivered, sends it to the second provider as the start of the answer, and asks for the rest. It drops the few words models like to repeat when they resume.

It also catches a quieter failure, a connection that closes politely before the answer is complete. An Anthropic stream is whole only after `message_stop`, an OpenAI one only after a `finish_reason`. Without that check half an answer passes for a whole one ([anthropic-sdk-typescript#1264](https://github.com/anthropics/anthropic-sdk-typescript/issues/1264), [litellm#54595](https://github.com/BerriAI/litellm/issues/54595)).

## Run it

```sh
export LLM_FALLBACK_BASE_URL=... LLM_FALLBACK_API_KEY=...
python stream_fallback.py claude-haiku-5-5 gpt-6-luna
node stream-fallback.ts claude-haiku-5-5 gpt-6-luna
```

To see the switch, give the first provider a wrong key.

## Measured

What the SDKs do when a stream of six words stops after two or three. Versions: `anthropic` 2.25.0, `openai` 3.76.1, `@anthropic-ai/sdk` 1.25.0, `openai` (Node) 7.82.1.

| | Closed early | Connection broken | Error event |
| --- | --- | --- | --- |
| Python, `stream=True`, both SDKs | half the text, **no exception** | `APIConnectionError` | `APIError` |
| Python, `.stream()` helper, both SDKs | half the text, stop reason `None` | `APIConnectionError` | `APIError` |
| Node, `stream: true`, Anthropic | half the text, **no exception** | `APIConnectionError` | `APIError` |
| Node, `stream: true`, OpenAI | half the text, **no exception** | `TypeError: terminated` | `APIError` |
| Node, `.stream()` helper, both SDKs | exception | exception | `APIError` |

An error event carries no useful status: it is missing, or 200 in the Python SDK of Anthropic. Recipe [04](../04-rate-limits) reads it by name.

## Limits

- Text only. A tool call cut in the middle cannot be continued: throw it away and send the request again.
- The second model goes on in its own voice. For JSON, use recipe [05](../05-structured-output) instead.
- The second provider bills the question again, plus the part of the answer it receives.
- Every error moves on to the next provider, a 400 included: a spending limit you set at Anthropic arrives as a 400, and a prompt too long for one model may fit another. A request that is simply wrong is then refused twice, and the error comes out.

More: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/streaming), [AIGROW](https://aigrow.gg/ai-api/guide#streaming).
