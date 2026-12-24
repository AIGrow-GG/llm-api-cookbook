# Read a 429 and a 529 before you retry

A 429 can mean "wait seven seconds" or "nobody has paid". Both arrive with the same status, and only the first goes away on its own. A 529, or a 503 at OpenAI, means the provider is full: your limits are fine. In a stream the same overload arrives after a 200, as an event with no useful status ([anthropic-sdk-typescript#1262](https://github.com/anthropics/anthropic-sdk-typescript/issues/1262)).

`read_error` turns all of these into one verdict: what happened, whether waiting helps, and how long the server asked for.

| Kind | Arrives as | What to do |
| --- | --- | --- |
| `rate_limit` | 429 | wait as long as asked |
| `ramp` | 429 with `slow_down` or `ramp_limit_exceeded` | wait, then grow more slowly |
| `no_credit` | 402, or 429 with a credit or spend limit code, or a 400 from Anthropic for a limit you set yourself | stop, tell a person |
| `overloaded` | 529, 503, or an error event in a stream | wait, or go to another provider |
| `server`, `network` | 5xx, 408, 409, no answer | try again |
| `auth`, `request` | 401, 403, other 4xx | stop, fix the request |

`call_with_retry` uses the verdict, with a deadline: when the wait asked for does not fit, it raises at once and your code can do something else.

## Run it

```sh
python rate_limits.py claude-haiku-5-5
node rate-limits.ts gpt-6-luna
```

## Measured

What the SDKs do by themselves, with their default of two retries:

| | No credit left (429) | `retry-after: 3600` |
| --- | --- | --- |
| `anthropic` 2.25.0 | sends it 3 times | sleeps for the hour |
| `@anthropic-ai/sdk` 1.25.0 | sends it 3 times | sleeps for the hour |
| `openai` 3.76.1, Python | sends it 3 times | raises at once |
| `openai` 7.82.1, Node | sends it 3 times | ignores it, sends it 3 times in under 5 seconds |

The sleep is not covered by `timeout`, so a web request can hang until the reader leaves ([anthropic-sdk-typescript#1332](https://github.com/anthropics/anthropic-sdk-typescript/issues/1332)). That is why the examples set `max_retries=0` and wait on their own.

## Limits

- The codes come from the two makers' documentation of December 2026. A gateway may send others: log the body of a 429 you do not recognise and add its code.
- Each process waits on its own. Many workers on one key need a shared limiter.

More: [Anthropic](https://platform.claude.com/docs/en/api/errors), [OpenAI](https://developers.openai.com/api/docs/guides/error-codes), [AIGROW](https://aigrow.gg/ai-api/guide#retries).
