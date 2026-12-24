# LLM API cookbook

Twelve recipes for the parts of LLM APIs that break in production, in Python and TypeScript. Each one is a single file to copy, with no dependency beyond the official OpenAI and Anthropic SDKs, and it runs on any address that speaks one of the two formats.

| | Recipe | What you get |
| --- | --- | --- |
| 01 | [Prompt caching](recipes/01-prompt-cache) | a cache that hits, and a meter that proves it |
| 02 | [Stream fallback](recipes/02-stream-fallback) | a second provider finishes the answer that the first one dropped |
| 03 | [Budget guard](recipes/03-budget-guard) | a cap per user that holds when 20 requests arrive together |
| 04 | [Rate limits](recipes/04-rate-limits) | which 429 to wait for, which never ends, and what a 529 is |
| 05 | [Structured output](recipes/05-structured-output) | a JSON list that survives an answer cut in the middle |
| 06 | [Long documents](recipes/06-long-documents) | many questions on one document, paid in full once |
| 07 | [Tool loop](recipes/07-tool-loop) | a loop that always ends, with a last request for an answer |
| 08 | [Batch or live](recipes/08-batch-or-live) | the cost of both, and batch results sorted by what to do next |
| 09 | [Count tokens](recipes/09-count-tokens) | the count before you send, from the right maker |
| 10 | [Model check](recipes/10-model-check) | signs that another model is answering |
| 11 | [OpenAI to Anthropic](recipes/11-openai-to-anthropic) | requests and answers translated, with a list of what got lost |
| 12 | [Browser stream](recipes/12-browser-stream) | server, page and heartbeat, with no key in the browser |

## Run one

```sh
export LLM_BASE_URL=https://api.anthropic.com LLM_API_KEY=...

pip install anthropic openai            # Python 3.10 or later
python recipes/01-prompt-cache/prompt_cache.py claude-haiku-5-5

npm install                             # Node 22.18 or later
node recipes/01-prompt-cache/prompt-cache.ts claude-haiku-5-5
```

`LLM_BASE_URL` can be `https://api.openai.com`, `http://localhost:11434` for Ollama, `https://aigrow.gg`, or your own gateway. Write the model id as that address lists it. A name with `claude` in it goes to `/v1/messages`, any other to `/v1/chat/completions`.

The Anthropic SDKs now send the key as `Authorization: Bearer`, and `x-api-key` is the [older header](https://platform.claude.com/docs/en/api/overview). If your gateway reads only that one, it answers 401: give the client `default_headers={"x-api-key": key}` in Python, `defaultHeaders: { 'x-api-key': key }` in Node.

## Tests

`pytest` (after `pip install --group dev`) and `npm test` run without a key and without a network, against [a stub](stub/server.py) that follows the documented rules of both APIs: what a cache can read, how a stream ends, what an error looks like. Every number in a recipe comes from one of those tests, or from a script next to it. The stub cannot tell you what your provider does, so run the recipe there too.

Versions tested on 24 December 2026: `anthropic` 2.25.0 and `openai` 3.76.1 for Python, `@anthropic-ai/sdk` 1.25.0 and `openai` 7.82.1 for Node.

## Who maintains it

[AIGROW](https://aigrow.gg/ai-api/guide?utm_source=github&utm_medium=readme&utm_campaign=llm-api-cookbook), an independent reseller of API credit for these models, with no tie to their makers. Nothing here needs an account with us. If a recipe is wrong or a rule has changed, open an issue with the request and the answer. MIT licence.
