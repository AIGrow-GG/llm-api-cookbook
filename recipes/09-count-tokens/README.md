# Count the tokens before you send them

Each maker counts in its own way, and a count made with another maker's tokenizer is wrong. `tiktoken` is OpenAI's: it says nothing about Claude, whose tokenizer since version 4.7 gives about 30% more tokens for the same text than the one before.

Both makers count for you, on an endpoint of their own:

| | Endpoint | SDK |
| --- | --- | --- |
| Anthropic | `/v1/messages/count_tokens` | `client.messages.count_tokens` |
| OpenAI | `/v1/responses/input_tokens` | `client.responses.input_tokens.count` |

Many compatible gateways have neither ([pydantic-ai#16385](https://github.com/pydantic/pydantic-ai/issues/16385)). `Counter` asks the maker first. On a 404 it estimates from the answers it has already seen from that model, and only before the first of those does it guess. Every count says which of the three it is, and `fits` leaves more room for a guess than for a real count.

## Run it

```sh
python count_tokens.py "How long is this?" claude-haiku-5-5
node count-tokens.ts "How long is this?" gpt-6-luna
```

## Measured

How far two rules of thumb are from the `o200k_base` tokenizer of GPT, by `python measure.py` on 24 December 2026:

| | Tokens | Characters / 4 | Bytes / 3 |
| --- | --- | --- | --- |
| English | 50 | +12% | +49% |
| Italian | 66 | -2% | +30% |
| Chinese | 51 | -64% | +45% |
| Python | 698 | 0% | +33% |
| JSON | 1,526 | -15% | +13% |

A quarter of the characters is close for prose, and far too low for Chinese. A third of the bytes was never too low here, so the recipe guesses with that. Claude has no public tokenizer to run the same test on: there, a guess is only a guess, and `fits` keeps half as much again in reserve.

## Limits

- A count is made without the answer. Check the prompt plus `max_tokens` against the window.
- Images and PDFs are not measured by their bytes ([cline#14512](https://github.com/cline/cline/issues/14512)). For those, use the maker's endpoint or do not trust the number.
- The endpoint is a request like any other, with its own rate limit. For short prompts far from the limit, skip it.

More: [Anthropic](https://platform.claude.com/docs/en/build-with-claude/token-counting), [OpenAI](https://developers.openai.com/api/docs/guides/token-counting), [AIGROW](https://aigrow.gg/ai-api/guide#usage).
