# Prompt caching that hits, with a meter that proves it

A prompt cache fails without an error. The request works, the answer is right, and the whole prompt is billed at the full rate or above it. It has happened in [cline#15307](https://github.com/cline/cline/issues/15307), [opencode#65400](https://github.com/anomalyco/opencode/issues/65400), and [litellm#43324](https://github.com/BerriAI/litellm/issues/43324).

Look for these two mistakes first:

1. **Something that changes sits before the marker.** A date, a user name or a session id at the top of the system prompt makes every prefix new. Put the marker on the last block that never changes, and everything else after it.
2. **An agent adds more than 20 blocks in one turn.** Claude looks back 20 positions from a marker, then gives up ([opencode#61689](https://github.com/anomalyco/opencode/issues/61689)). Mark the end of what the previous request sent as well: `mark_history` does it.

`CacheMeter` adds up the usage of every answer, for both makers, and tells you how many requests hit and what the job cost.

## Run it

```sh
python prompt_cache.py claude-haiku-5-5
node prompt-cache.ts gpt-6-luna
```

It sends four questions on one long prompt, prints the meter after each and exits with 1 when nothing was read from the cache.

## Measured

Ten questions on the same 9,000 tokens, on the stub, at the list price of Claude Opus 5.6 on 24 December 2026 (input $4, cache write $5, cache read $0.20 per million tokens). Input only:

| | Requests that hit | Cost |
| --- | --- | --- |
| Marker after a line with the time in it | 0 of 10 | $0.4504 |
| No cache | 0 of 10 | $0.3604 |
| Marker before that line | 9 of 10 | $0.0616 |

A misplaced marker costs more than no cache, because each write is billed at 1.25 times the input rate.

## Limits

- The prefix has a minimum: 512 tokens on Claude 5.5 and later, 1,024 on GPT-5.6 and later. Below it nothing is cached and nothing tells you.
- An entry lasts five minutes from its last use on Claude and at least 30 minutes on GPT-5.6 and later. Both sell a longer life for a higher write price.
- `prompt_cache_breakpoint` exists since GPT-5.6. Older models and many compatible servers cache on their own or refuse the field: leave it out there and watch the meter.
- Tools and images are part of the prefix too. Changing one tool description empties the cache.

More: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching), [AIGROW](https://aigrow.gg/ai-api/guide#cache).
